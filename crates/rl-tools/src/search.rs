//! Gitignore-aware workspace search tools (`glob` and `grep`).

use std::cmp::Ordering;
use std::path::Path;
use std::time::SystemTime;

use anyhow::Result;
use async_trait::async_trait;
use globset::Glob;
use grep_regex::RegexMatcherBuilder;
use grep_searcher::sinks::UTF8;
use grep_searcher::{BinaryDetection, SearcherBuilder};
use ignore::WalkBuilder;
use rl_core::{Tool, ToolContext};
use rl_protocol::{ToolDefinition, ToolResult};
use serde_json::{Value, json};

use crate::fs::resolve_path;

const DEFAULT_GLOB_LIMIT: usize = 200;
const DEFAULT_GREP_MAX_MATCHES: usize = 200;
const MAX_LINE_PREVIEW_CHARS: usize = 2000;

fn tool_error(name: &str, msg: impl Into<String>) -> ToolResult {
    ToolResult {
        call_id: String::new(),
        name: name.to_string(),
        content: msg.into(),
        is_error: true,
        metadata: None,
    }
}

fn rel_display(root: &Path, path: &Path) -> String {
    let rel = path.strip_prefix(root).unwrap_or(path);
    rel.to_string_lossy().replace('\\', "/")
}

/// Gitignore-aware file discovery sorted by modification time descending.
#[derive(Debug, Clone, Default)]
pub struct GlobTool;

#[async_trait]
impl Tool for GlobTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "glob".to_string(),
            description: "Find files matching a glob pattern while respecting .gitignore rules, sorted by mtime descending (fallback path ascending).".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Glob pattern (e.g. `**/*.rs`, `src/*.ts`, `Cargo.toml`)."
                    },
                    "path": {
                        "type": "string",
                        "description": "Optional root directory to search (defaults to workspace cwd)."
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Maximum number of file paths to return (default 200)."
                    }
                },
                "required": ["pattern"]
            }),
        }
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> Result<ToolResult> {
        let Some(pattern) = args.get("pattern").and_then(|v| v.as_str()) else {
            return Ok(tool_error("glob", "Missing required string parameter `pattern`."));
        };
        if pattern.trim().is_empty() {
            return Ok(tool_error("glob", "Parameter `pattern` must not be empty."));
        }
        let search_root = match args.get("path").and_then(|v| v.as_str()) {
            Some(p) => resolve_path(&ctx.cwd, p),
            None => ctx.cwd.clone(),
        };
        let limit = args
            .get("limit")
            .and_then(|v| v.as_u64())
            .map(|n| (n as usize).max(1))
            .unwrap_or(DEFAULT_GLOB_LIMIT);

        let matcher = match Glob::new(pattern) {
            Ok(g) => g.compile_matcher(),
            Err(e) => {
                return Ok(tool_error(
                    "glob",
                    format!("Invalid glob pattern `{pattern}`: {e}"),
                ));
            }
        };

        if !search_root.exists() {
            return Ok(tool_error(
                "glob",
                format!("Search path does not exist: {}", search_root.display()),
            ));
        }

        let pat_has_slash = pattern.contains('/');
        let root_clone = search_root.clone();

        let (matches, total_found) = tokio::task::spawn_blocking(move || {
            let mut entries: Vec<(String, Option<SystemTime>)> = Vec::new();
            let mut walker = WalkBuilder::new(&root_clone);
            walker.hidden(false).git_ignore(true).git_global(true).git_exclude(true);

            for dent_res in walker.build() {
                let Ok(dent) = dent_res else {
                    continue;
                };
                if !dent.file_type().is_some_and(|ft| ft.is_file()) {
                    continue;
                }
                let path = dent.path();
                let rel = rel_display(&root_clone, path);
                let is_match = matcher.is_match(&rel)
                    || (!pat_has_slash
                        && path
                            .file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|name| matcher.is_match(name)));
                if is_match {
                    let mtime = dent.metadata().ok().and_then(|m| m.modified().ok());
                    entries.push((rel, mtime));
                }
            }

            entries.sort_by(|a, b| match (b.1, a.1) {
                (Some(bm), Some(am)) => match bm.cmp(&am) {
                    Ordering::Equal => a.0.cmp(&b.0),
                    other => other,
                },
                (Some(_), None) => Ordering::Less,
                (None, Some(_)) => Ordering::Greater,
                (None, None) => a.0.cmp(&b.0),
            });

            let total = entries.len();
            let trimmed: Vec<String> = entries.into_iter().take(limit).map(|(p, _)| p).collect();
            (trimmed, total)
        })
        .await?;

        let truncated = total_found > matches.len();
        let content = if matches.is_empty() {
            format!("No files matched `{pattern}`.")
        } else if truncated {
            format!(
                "{}\n[showing {} of {} matches; raise `limit` or narrow `pattern`]",
                matches.join("\n"),
                matches.len(),
                total_found
            )
        } else {
            matches.join("\n")
        };

        Ok(ToolResult {
            call_id: String::new(),
            name: "glob".to_string(),
            content,
            is_error: false,
            metadata: Some(json!({
                "returned": matches.len(),
                "total": total_found,
                "truncated": truncated,
            })),
        })
    }
}

/// Gitignore-aware regex content search using `grep-regex` and `grep-searcher`.
#[derive(Debug, Clone, Default)]
pub struct GrepTool;

#[async_trait]
impl Tool for GrepTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "grep".to_string(),
            description: "Search text files with a regular expression while respecting .gitignore rules and skipping binary files. Returns `rel_path:line_num:line_text`.".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Regular expression pattern to search for."
                    },
                    "path": {
                        "type": "string",
                        "description": "Optional file or directory to search (defaults to workspace cwd)."
                    },
                    "include": {
                        "type": "string",
                        "description": "Optional glob filter for included filenames/paths (e.g. `*.rs`, `src/**/*.ts`)."
                    },
                    "case_insensitive": {
                        "type": "boolean",
                        "description": "Perform case-insensitive matching when true (default false)."
                    },
                    "max_matches": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Maximum number of matching lines to return (default 200)."
                    }
                },
                "required": ["pattern"]
            }),
        }
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> Result<ToolResult> {
        let Some(pattern) = args.get("pattern").and_then(|v| v.as_str()) else {
            return Ok(tool_error("grep", "Missing required string parameter `pattern`."));
        };
        if pattern.is_empty() {
            return Ok(tool_error("grep", "Parameter `pattern` must not be empty."));
        }
        let search_path = match args.get("path").and_then(|v| v.as_str()) {
            Some(p) => resolve_path(&ctx.cwd, p),
            None => ctx.cwd.clone(),
        };
        let include_str = args
            .get("include")
            .and_then(|v| v.as_str())
            .map(str::to_string);
        let case_insensitive = args
            .get("case_insensitive")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let max_matches = args
            .get("max_matches")
            .and_then(|v| v.as_u64())
            .map(|n| (n as usize).max(1))
            .unwrap_or(DEFAULT_GREP_MAX_MATCHES);

        let matcher = match RegexMatcherBuilder::new()
            .case_insensitive(case_insensitive)
            .build(pattern)
        {
            Ok(m) => m,
            Err(e) => {
                return Ok(tool_error(
                    "grep",
                    format!("Invalid regex pattern `{pattern}`: {e}"),
                ));
            }
        };

        let include_glob = match &include_str {
            Some(inc) => match Glob::new(inc) {
                Ok(g) => Some((g.compile_matcher(), inc.contains('/'))),
                Err(e) => {
                    return Ok(tool_error(
                        "grep",
                        format!("Invalid `include` glob `{inc}`: {e}"),
                    ));
                }
            },
            None => None,
        };

        if !search_path.exists() {
            return Ok(tool_error(
                "grep",
                format!("Search path does not exist: {}", search_path.display()),
            ));
        }

        let display_base = if search_path.is_dir() {
            search_path.clone()
        } else {
            ctx.cwd.clone()
        };

        let (results, truncated) = tokio::task::spawn_blocking(move || {
            let mut searcher = SearcherBuilder::new()
                .binary_detection(BinaryDetection::quit(b'\x00'))
                .line_number(true)
                .build();

            let mut out: Vec<String> = Vec::new();
            let mut hit_limit = false;

            let mut search_file = |file_path: &Path| -> bool {
                let rel = rel_display(&display_base, file_path);
                if let Some((ref inc_matcher, inc_has_slash)) = include_glob {
                    let ok = inc_matcher.is_match(&rel)
                        || (!inc_has_slash
                            && file_path
                                .file_name()
                                .and_then(|n| n.to_str())
                                .is_some_and(|n| inc_matcher.is_match(n)));
                    if !ok {
                        return false;
                    }
                }

                let _ = searcher.search_path(
                    &matcher,
                    file_path,
                    UTF8(|line_num, line| {
                        if out.len() >= max_matches {
                            hit_limit = true;
                            return Ok(false);
                        }
                        let trimmed = line.trim_end_matches(['\r', '\n']);
                        let preview = if trimmed.chars().count() > MAX_LINE_PREVIEW_CHARS {
                            let s: String = trimmed.chars().take(MAX_LINE_PREVIEW_CHARS).collect();
                            format!("{s}...")
                        } else {
                            trimmed.to_string()
                        };
                        out.push(format!("{rel}:{line_num}:{preview}"));
                        Ok(true)
                    }),
                );
                hit_limit
            };

            if search_path.is_file() {
                let _ = search_file(&search_path);
            } else {
                let mut walker = WalkBuilder::new(&search_path);
                walker
                    .hidden(false)
                    .git_ignore(true)
                    .git_global(true)
                    .git_exclude(true)
                    .sort_by_file_path(|a, b| a.cmp(b));

                for dent_res in walker.build() {
                    let Ok(dent) = dent_res else {
                        continue;
                    };
                    if !dent.file_type().is_some_and(|ft| ft.is_file()) {
                        continue;
                    }
                    if search_file(dent.path()) {
                        break;
                    }
                }
            }

            (out, hit_limit)
        })
        .await?;

        let content = if results.is_empty() {
            format!("No matches found for `{pattern}`.")
        } else if truncated {
            format!(
                "{}\n[truncated at {} matches; narrow `path`, `include`, or `pattern`]",
                results.join("\n"),
                max_matches
            )
        } else {
            results.join("\n")
        };

        Ok(ToolResult {
            call_id: String::new(),
            name: "grep".to_string(),
            content,
            is_error: false,
            metadata: Some(json!({
                "matches": results.len(),
                "truncated": truncated,
            })),
        })
    }
}
