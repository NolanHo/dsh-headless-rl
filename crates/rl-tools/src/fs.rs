//! Filesystem inspection and editing tools (`read`, `write`, `edit`, `apply_patch`).

use std::path::{Component, Path, PathBuf};

use anyhow::{Result, bail};
use async_trait::async_trait;
use rl_core::{Tool, ToolContext};
use rl_protocol::{ToolDefinition, ToolResult};
use serde_json::{Value, json};

use crate::syntax_check;

const DEFAULT_READ_MAX_LINES: usize = 500;
const DEFAULT_READ_MAX_BYTES: usize = 64 * 1024;
const BINARY_SNIFF_BYTES: usize = 8192;

/// Deterministic 2-hex-char content anchor hash over trimmed line text (OMP hashline format).
pub fn line_hash(line: &str) -> String {
    let mut h: u32 = 0x811c_9dc5;
    for b in line.trim().as_bytes() {
        h ^= u32::from(*b);
        h = h.wrapping_mul(0x0100_0193);
    }
    let folded = ((h >> 24) ^ (h >> 16) ^ (h >> 8) ^ h) as u8;
    format!("{folded:02x}")
}

fn parse_anchor(raw: &str) -> Result<(usize, String)> {
    let trimmed = raw.trim().trim_end_matches('|').trim();
    let Some((line_part, hash_part)) = trimmed.split_once(':') else {
        bail!("Invalid anchor {raw:?}: expected `<line>:<2-hex-hash>` (e.g. `12:a3`).");
    };
    let line_no: usize = line_part
        .trim()
        .parse()
        .map_err(|_| anyhow::anyhow!("Invalid line number in anchor {raw:?}."))?;
    if line_no == 0 {
        bail!("Anchor line number must be >= 1 in {raw:?}.");
    }
    let hash = hash_part.trim().to_ascii_lowercase();
    if hash.len() != 2 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
        bail!("Invalid 2-hex-char hash in anchor {raw:?}.");
    }
    Ok((line_no, hash))
}

fn format_anchor_window(lines: &[String], center: usize) -> String {
    if lines.is_empty() {
        return "(file is empty)".to_string();
    }
    let start = center.saturating_sub(2).max(1);
    let end = (center + 2).min(lines.len());
    let mut out = String::new();
    for ln in start..=end {
        let text = &lines[ln - 1];
        out.push_str(&format!("{ln}:{}| {text}\n", line_hash(text)));
    }
    out
}

/// Safe 3-tier unique fuzzy replacement when exact `old_string` has 0 matches:
/// Tier 2: line-trimmed right-whitespace equality (strict unique match `count == 1`).
/// Tier 3: common-indent-normalized equality (strict unique match `count == 1`),
/// re-indenting `new_str` to match the target window's base leading indentation.
fn try_safe_fuzzy_replace(content: &str, old_str: &str, new_str: &str) -> Option<(String, &'static str)> {
    let (content_lines, content_trailing_nl) = split_lines_preserve_meta(content);
    let (old_lines, _) = split_lines_preserve_meta(old_str);
    let (new_lines, _) = split_lines_preserve_meta(new_str);
    if old_lines.is_empty() || old_lines.len() > content_lines.len() {
        return None;
    }
    let win_len = old_lines.len();
    let max_start = content_lines.len() - win_len;

    // Tier 2: line-trimmed (ignore trailing whitespace per line)
    let mut trimmed_hits = Vec::new();
    for pos in 0..=max_start {
        let ok = old_lines
            .iter()
            .enumerate()
            .all(|(i, o)| content_lines[pos + i].trim_end() == o.trim_end());
        if ok {
            trimmed_hits.push(pos);
        }
    }
    if trimmed_hits.len() == 1 {
        let pos = trimmed_hits[0];
        let mut out = Vec::with_capacity(content_lines.len() - win_len + new_lines.len());
        out.extend_from_slice(&content_lines[..pos]);
        out.extend(new_lines);
        out.extend_from_slice(&content_lines[pos + win_len..]);
        let mut rendered = out.join("\n");
        if content_trailing_nl && !rendered.is_empty() {
            rendered.push('\n');
        }
        return Some((rendered, "line-trimmed"));
    }

    // Tier 3: indentation-flexible (strip minimum common leading whitespace on non-empty lines)
    let min_indent = |slice: &[String]| -> usize {
        slice
            .iter()
            .filter(|l| !l.trim().is_empty())
            .map(|l| l.bytes().take_while(|&b| b == b' ' || b == b'\t').count())
            .min()
            .unwrap_or(0)
    };
    let old_base = min_indent(&old_lines);
    let old_norm: Vec<&str> = old_lines
        .iter()
        .map(|l| {
            let cut = old_base.min(l.len());
            l[cut..].trim_end()
        })
        .collect();
    // Require at least one non-empty line to avoid ambiguous whitespace-only matches.
    if old_norm.iter().all(|l| l.is_empty()) {
        return None;
    }

    let mut indent_hits = Vec::new();
    for pos in 0..=max_start {
        let window = &content_lines[pos..pos + win_len];
        let win_base = min_indent(window);
        let ok = window.iter().enumerate().all(|(i, l)| {
            let cut = win_base.min(l.len());
            l[cut..].trim_end() == old_norm[i]
        });
        if ok {
            indent_hits.push((pos, win_base));
        }
    }
    if indent_hits.len() == 1 {
        let (pos, win_base) = indent_hits[0];
        let target_prefix: String = content_lines[pos..pos + win_len]
            .iter()
            .find(|l| !l.trim().is_empty())
            .map(|l| l[..win_base.min(l.len())].to_string())
            .unwrap_or_default();
        let reindented_new: Vec<String> = new_lines
            .iter()
            .map(|l| {
                if l.trim().is_empty() {
                    String::new()
                } else {
                    let cut = old_base.min(l.bytes().take_while(|&b| b == b' ' || b == b'\t').count());
                    format!("{target_prefix}{}", &l[cut..])
                }
            })
            .collect();
        let mut out = Vec::with_capacity(content_lines.len() - win_len + reindented_new.len());
        out.extend_from_slice(&content_lines[..pos]);
        out.extend(reindented_new);
        out.extend_from_slice(&content_lines[pos + win_len..]);
        let mut rendered = out.join("\n");
        if content_trailing_nl && !rendered.is_empty() {
            rendered.push('\n');
        }
        return Some((rendered, "indent-normalized"));
    }

    None
}

/// Resolve a relative or absolute path against `cwd`, normalizing `.` and `..` components
/// lexically without requiring the target path to already exist on disk.
pub fn resolve_path(cwd: &Path, raw_path: &str) -> PathBuf {
    let candidate = Path::new(raw_path);
    let joined = if candidate.is_absolute() {
        candidate.to_path_buf()
    } else {
        cwd.join(candidate)
    };
    normalize_lexically(&joined)
}

fn normalize_lexically(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::Prefix(p) => out.push(p.as_os_str()),
            Component::RootDir => out.push(comp.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                if !matches!(
                    out.components().next_back(),
                    None | Some(Component::RootDir | Component::Prefix(_))
                ) {
                    out.pop();
                }
            }
            Component::Normal(seg) => out.push(seg),
        }
    }
    if out.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        out
    }
}

fn looks_binary(bytes: &[u8]) -> bool {
    let sniff_len = bytes.len().min(BINARY_SNIFF_BYTES);
    bytes[..sniff_len].contains(&0)
}

fn tool_error(name: &str, msg: impl Into<String>) -> ToolResult {
    ToolResult {
        call_id: String::new(),
        name: name.to_string(),
        content: msg.into(),
        is_error: true,
        metadata: None,
    }
}

/// Read a UTF-8 text file with optional line range, line-number (or hashline) prefixes, and size caps.
#[derive(Debug, Clone, Default)]
pub struct FsReadTool {
    pub hashline: bool,
}

#[async_trait]
impl Tool for FsReadTool {
    fn definition(&self) -> ToolDefinition {
        let desc = if self.hashline {
            "Read a UTF-8 text file with `LINE:HASH|` content anchors (e.g. `12:a3| code`) for safe anchor-based editing with `edit`. Caps output to 500 lines or 64 KiB by default."
        } else {
            "Read a UTF-8 text file with 1-indexed line numbers and total line count. Caps output to 500 lines or 64 KiB by default."
        };
        ToolDefinition {
            name: "read".to_string(),
            description: desc.to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Path to file (relative to workspace cwd or absolute)."
                    },
                    "offset": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Optional 1-based start line to read (default 1)."
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Optional maximum number of lines to read."
                    }
                },
                "required": ["file_path"]
            }),
        }
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> Result<ToolResult> {
        let Some(raw_path) = args
            .get("file_path")
            .or_else(|| args.get("path"))
            .and_then(|v| v.as_str())
        else {
            return Ok(tool_error(
                "read",
                "Missing required string parameter `file_path`.",
            ));
        };
        let start_line = args
            .get("offset")
            .or_else(|| args.get("start_line"))
            .and_then(|v| v.as_u64())
            .map(|n| (n as usize).max(1))
            .unwrap_or(1);
        let limit_arg = args
            .get("limit")
            .and_then(|v| v.as_u64())
            .map(|n| n as usize);
        let end_line_arg = args
            .get("end_line")
            .and_then(|v| v.as_u64())
            .map(|n| n as usize);

        if let Some(0) = limit_arg {
            return Ok(tool_error("read", "Invalid parameter: `limit` must be >= 1."));
        }
        if limit_arg.is_none()
            && let Some(end) = end_line_arg
            && end < start_line
        {
            return Ok(tool_error(
                "read",
                format!("Invalid line range: end_line ({end}) < offset ({start_line})."),
            ));
        }

        let resolved = resolve_path(&ctx.cwd, raw_path);
        let bytes = match ctx.backend.read_file(&resolved).await {
            Ok(b) => b,
            Err(e) => {
                return Ok(tool_error(
                    "read",
                    format!("Failed to read {}: {e}", resolved.display()),
                ));
            }
        };

        if looks_binary(&bytes) {
            return Ok(tool_error(
                "read",
                format!(
                    "Cannot read binary file {} ({} bytes; NUL byte detected).",
                    resolved.display(),
                    bytes.len()
                ),
            ));
        }

        let text = match std::str::from_utf8(&bytes) {
            Ok(s) => s,
            Err(_) => {
                return Ok(tool_error(
                    "read",
                    format!(
                        "Cannot read non-UTF-8 / binary file {} ({} bytes).",
                        resolved.display(),
                        bytes.len()
                    ),
                ));
            }
        };

        let lines: Vec<&str> = text.lines().collect();
        let total_lines = lines.len();

        if total_lines == 0 {
            return Ok(ToolResult {
                call_id: String::new(),
                name: "read".to_string(),
                content: format!("File: {} (0 lines, empty)\n", raw_path),
                is_error: false,
                metadata: Some(json!({
                    "path": resolved.to_string_lossy(),
                    "total_lines": 0,
                    "returned_lines": 0,
                    "truncated": false,
                })),
            });
        }

        if start_line > total_lines {
            return Ok(tool_error(
                "read",
                format!(
                    "Requested offset {start_line} exceeds total line count {total_lines} in {raw_path}."
                ),
            ));
        }

        let requested_end = if let Some(limit) = limit_arg {
            start_line
                .saturating_add(limit)
                .saturating_sub(1)
                .min(total_lines)
        } else if let Some(end) = end_line_arg {
            end.min(total_lines)
        } else {
            total_lines
        };
        let capped_end = requested_end.min(start_line + DEFAULT_READ_MAX_LINES - 1);

        let mut body = String::new();
        let mut last_included = start_line - 1;
        let mut truncated_by_bytes = false;

        for line_no in start_line..=capped_end {
            let formatted = if self.hashline {
                let raw = lines[line_no - 1];
                format!("{line_no}:{}| {raw}\n", line_hash(raw))
            } else {
                format!("{line_no}: {}\n", lines[line_no - 1])
            };
            if !body.is_empty() && body.len() + formatted.len() > DEFAULT_READ_MAX_BYTES {
                truncated_by_bytes = true;
                break;
            }
            if body.is_empty() && formatted.len() > DEFAULT_READ_MAX_BYTES {
                let mut cut = DEFAULT_READ_MAX_BYTES;
                while cut > 0 && !formatted.is_char_boundary(cut) {
                    cut -= 1;
                }
                body.push_str(&formatted[..cut]);
                body.push('\n');
                last_included = line_no;
                truncated_by_bytes = true;
                break;
            }
            body.push_str(&formatted);
            last_included = line_no;
        }

        let truncated_by_lines = capped_end < requested_end
            || (capped_end < total_lines && limit_arg.is_none() && end_line_arg.is_none());
        let truncated = truncated_by_bytes || truncated_by_lines;

        let mut out = format!(
            "File: {} (lines {}-{} of {})\n{}",
            raw_path, start_line, last_included, total_lines, body
        );
        if truncated && last_included < total_lines {
            out.push_str(&format!(
                "[truncated; call read with offset={} to continue]\n",
                last_included + 1
            ));
        }

        Ok(ToolResult {
            call_id: String::new(),
            name: "read".to_string(),
            content: out,
            is_error: false,
            metadata: Some(json!({
                "path": resolved.to_string_lossy(),
                "total_lines": total_lines,
                "start_line": start_line,
                "end_line": last_included,
                "truncated": truncated,
            })),
        })
    }
}

/// Create or overwrite a UTF-8 file, creating missing parent directories automatically.
#[derive(Debug, Clone, Default)]
pub struct FsWriteTool {
    pub syntax_check: bool,
}

#[async_trait]
impl Tool for FsWriteTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "write".to_string(),
            description: "Write or overwrite a file, automatically creating parent directories.".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Target file path (relative to workspace cwd or absolute)."
                    },
                    "content": {
                        "type": "string",
                        "description": "Full text content to write."
                    }
                },
                "required": ["file_path", "content"]
            }),
        }
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> Result<ToolResult> {
        let Some(raw_path) = args
            .get("file_path")
            .or_else(|| args.get("path"))
            .and_then(|v| v.as_str())
        else {
            return Ok(tool_error(
                "write",
                "Missing required string parameter `file_path`.",
            ));
        };
        let Some(content) = args.get("content").and_then(|v| v.as_str()) else {
            return Ok(tool_error(
                "write",
                "Missing required string parameter `content`.",
            ));
        };

        let resolved = resolve_path(&ctx.cwd, raw_path);
        ctx.backend.write_file(&resolved, content.as_bytes()).await?;

        let byte_count = content.len();
        let line_count = content.lines().count();
        let mut msg = format!(
            "Wrote {} ({} bytes, {} lines).",
            raw_path, byte_count, line_count
        );
        if self.syntax_check
            && let Some(diag) = syntax_check::check_syntax(&resolved, content)
        {
            msg.push('\n');
            msg.push_str(&diag);
        }
        Ok(ToolResult {
            call_id: String::new(),
            name: "write".to_string(),
            content: msg,
            is_error: false,
            metadata: Some(json!({
                "path": resolved.to_string_lossy(),
                "bytes": byte_count,
                "lines": line_count,
            })),
        })
    }
}

/// String replacement tool with optional safe 3-tier fuzzy fallback, hashline anchors, and syntax diagnostics.
#[derive(Debug, Clone, Default)]
pub struct FsEditTool {
    pub fuzzy: bool,
    pub syntax_check: bool,
    pub hashline: bool,
}

#[async_trait]
impl Tool for FsEditTool {
    fn definition(&self) -> ToolDefinition {
        if self.hashline {
            return ToolDefinition {
                name: "edit".to_string(),
                description: "Edit a UTF-8 file using `start_anchor`/`end_anchor` (`LINE:HASH` from `read`, e.g. `start_anchor: \"12:a3\"`, `end_anchor: \"15:f1\"`) to replace an exact verified line range with `new_string`, OR fallback to exact `old_string`/`new_string` replacement. Stale anchors fail safely before modifying the file.".to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "file_path": {
                            "type": "string",
                            "description": "Path to file to edit."
                        },
                        "start_anchor": {
                            "type": "string",
                            "description": "Verified start anchor `LINE:HASH` from `read` (e.g. `12:a3`) for range replacement."
                        },
                        "end_anchor": {
                            "type": "string",
                            "description": "Optional inclusive end anchor `LINE:HASH` (defaults to `start_anchor` for single-line replacement)."
                        },
                        "old_string": {
                            "type": "string",
                            "description": "Optional exact existing text to replace (used when `start_anchor` is omitted)."
                        },
                        "new_string": {
                            "type": "string",
                            "description": "Replacement text (without `LINE:HASH|` prefixes)."
                        },
                        "replace_all": {
                            "type": "boolean",
                            "description": "Replace every occurrence of `old_string` when true (default false)."
                        }
                    },
                    "required": ["file_path", "new_string"]
                }),
            };
        }
        ToolDefinition {
            name: "edit".to_string(),
            description: "Perform exact string replacement in a UTF-8 file. Fails with diagnostics if `old_string` matches 0 times or more than once (unless `replace_all: true`).".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Path to file to edit."
                    },
                    "old_string": {
                        "type": "string",
                        "description": "Exact existing text to replace."
                    },
                    "new_string": {
                        "type": "string",
                        "description": "Replacement text."
                    },
                    "replace_all": {
                        "type": "boolean",
                        "description": "Replace every occurrence of `old_string` when true (default false)."
                    }
                },
                "required": ["file_path", "old_string", "new_string"]
            }),
        }
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> Result<ToolResult> {
        let Some(raw_path) = args
            .get("file_path")
            .or_else(|| args.get("path"))
            .and_then(|v| v.as_str())
        else {
            return Ok(tool_error(
                "edit",
                "Missing required string parameter `file_path`.",
            ));
        };
        let Some(new_str) = args
            .get("new_string")
            .or_else(|| args.get("new_str"))
            .and_then(|v| v.as_str())
        else {
            return Ok(tool_error(
                "edit",
                "Missing required string parameter `new_string`.",
            ));
        };

        let resolved = resolve_path(&ctx.cwd, raw_path);
        let bytes = match ctx.backend.read_file(&resolved).await {
            Ok(b) => b,
            Err(e) => {
                return Ok(tool_error(
                    "edit",
                    format!("Failed to read {}: {e}", resolved.display()),
                ));
            }
        };
        let content = match String::from_utf8(bytes) {
            Ok(s) => s,
            Err(_) => {
                return Ok(tool_error(
                    "edit",
                    format!("Cannot edit non-UTF-8 file {}.", resolved.display()),
                ));
            }
        };

        // Hashline anchor range replacement path (when enabled & start_anchor provided).
        if self.hashline
            && let Some(start_raw) = args.get("start_anchor").and_then(|v| v.as_str())
        {
            let (start_line, start_hash) = match parse_anchor(start_raw) {
                Ok(v) => v,
                Err(e) => return Ok(tool_error("edit", e.to_string())),
            };
            let (end_line, end_hash) = match args.get("end_anchor").and_then(|v| v.as_str()) {
                Some(end_raw) => match parse_anchor(end_raw) {
                    Ok(v) => v,
                    Err(e) => return Ok(tool_error("edit", e.to_string())),
                },
                None => (start_line, start_hash.clone()),
            };
            let (lines, trailing_nl) = split_lines_preserve_meta(&content);
            if start_line > lines.len() || end_line > lines.len() || end_line < start_line {
                return Ok(tool_error(
                    "edit",
                    format!(
                        "Anchor range {start_line}..={end_line} out of bounds for {raw_path} ({} lines).\nCurrent lines near {start_line}:\n{}",
                        lines.len(),
                        format_anchor_window(&lines, start_line.min(lines.len().max(1)))
                    ),
                ));
            }
            let actual_start = line_hash(&lines[start_line - 1]);
            if actual_start != start_hash {
                return Ok(tool_error(
                    "edit",
                    format!(
                        "Stale start_anchor `{start_raw}` in {raw_path}: line {start_line} now has hash `{actual_start}`. Re-read or use updated anchors:\n{}",
                        format_anchor_window(&lines, start_line)
                    ),
                ));
            }
            let actual_end = line_hash(&lines[end_line - 1]);
            if actual_end != end_hash {
                return Ok(tool_error(
                    "edit",
                    format!(
                        "Stale end_anchor `{end_line}:{end_hash}` in {raw_path}: line {end_line} now has hash `{actual_end}`. Re-read or use updated anchors:\n{}",
                        format_anchor_window(&lines, end_line)
                    ),
                ));
            }
            let (replacement_lines, _) = if new_str.is_empty() {
                (Vec::new(), false)
            } else {
                split_lines_preserve_meta(new_str)
            };
            let mut out_lines =
                Vec::with_capacity(lines.len() - (end_line - start_line + 1) + replacement_lines.len());
            out_lines.extend_from_slice(&lines[..start_line - 1]);
            out_lines.extend(replacement_lines);
            out_lines.extend_from_slice(&lines[end_line..]);
            let mut updated = out_lines.join("\n");
            if (trailing_nl || content.is_empty()) && !updated.is_empty() {
                updated.push('\n');
            }
            ctx.backend.write_file(&resolved, updated.as_bytes()).await?;
            let mut msg = format!(
                "Edited {raw_path}: replaced lines {start_line}..={end_line} (now {} lines).\nUpdated anchors near line {start_line}:\n{}",
                out_lines.len(),
                format_anchor_window(&out_lines, start_line.min(out_lines.len().max(1)))
            );
            if self.syntax_check
                && let Some(diag) = syntax_check::check_syntax(&resolved, &updated)
            {
                msg.push('\n');
                msg.push_str(&diag);
            }
            return Ok(ToolResult {
                call_id: String::new(),
                name: "edit".to_string(),
                content: msg,
                is_error: false,
                metadata: Some(json!({
                    "path": resolved.to_string_lossy(),
                    "replacements": 1,
                    "mode": "hashline",
                })),
            });
        }

        let Some(old_str) = args
            .get("old_string")
            .or_else(|| args.get("old_str"))
            .and_then(|v| v.as_str())
        else {
            return Ok(tool_error(
                "edit",
                "Missing required string parameter `old_string`.",
            ));
        };
        let replace_all = args
            .get("replace_all")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        if old_str.is_empty() {
            return Ok(tool_error(
                "edit",
                "Parameter `old_string` must not be empty; use `write` to create or overwrite a file.",
            ));
        }

        let match_offsets: Vec<usize> = content.match_indices(old_str).map(|(i, _)| i).collect();
        let count = match_offsets.len();

        let (updated, replacements, fuzzy_tier) = if count == 0 {
            if self.fuzzy && !replace_all
                && let Some((fuzzy_updated, tier)) = try_safe_fuzzy_replace(&content, old_str, new_str)
            {
                (fuzzy_updated, 1, Some(tier))
            } else {
                return Ok(tool_error(
                    "edit",
                    format!(
                        "`old_string` not found in {raw_path}. Re-read the file with `read` and verify exact whitespace, indentation, and line endings."
                    ),
                ));
            }
        } else if count > 1 && !replace_all {
            let match_lines: Vec<String> = match_offsets
                .iter()
                .take(10)
                .map(|&off| (content[..off].bytes().filter(|&b| b == b'\n').count() + 1).to_string())
                .collect();
            return Ok(tool_error(
                "edit",
                format!(
                    "`old_string` matched {count} times in {raw_path} (starting at lines {}). Include more surrounding context to make the match unique, or pass `replace_all: true`.",
                    match_lines.join(", ")
                ),
            ));
        } else if replace_all {
            (content.replace(old_str, new_str), count, None)
        } else {
            (content.replacen(old_str, new_str, 1), 1, None)
        };

        ctx.backend.write_file(&resolved, updated.as_bytes()).await?;

        let mut msg = match fuzzy_tier {
            Some(tier) => format!(
                "Edited {raw_path}: replaced {replacements} occurrence(s) [fuzzy: {tier}]."
            ),
            None => format!("Edited {raw_path}: replaced {replacements} occurrence(s)."),
        };
        if self.syntax_check
            && let Some(diag) = syntax_check::check_syntax(&resolved, &updated)
        {
            msg.push('\n');
            msg.push_str(&diag);
        }

        Ok(ToolResult {
            call_id: String::new(),
            name: "edit".to_string(),
            content: msg,
            is_error: false,
            metadata: Some(json!({
                "path": resolved.to_string_lossy(),
                "replacements": replacements,
                "fuzzy_tier": fuzzy_tier,
            })),
        })
    }
}

/// Apply DSH/Codex patches (`*** Begin Patch` ... `*** End Patch`) or standard unified diffs
/// supporting multi-file edits, creation, moves, and deletion with clear mismatch diagnostics.
#[derive(Debug, Clone, Default)]
pub struct ApplyPatchTool {
    pub syntax_check: bool,
}

#[derive(Debug, Clone)]
enum HunkLine {
    Context(String),
    Delete(String),
    Add(String),
    NoNewline,
}

#[derive(Debug, Clone)]
struct Hunk {
    old_start: usize,
    lines: Vec<HunkLine>,
}

#[derive(Debug, Clone)]
struct FilePatch {
    old_path: String,
    new_path: String,
    hunks: Vec<Hunk>,
}

#[derive(Debug, Clone)]
enum CodexLine {
    Context(String),
    Delete(String),
    Add(String),
}

#[derive(Debug, Clone)]
struct CodexChunk {
    hints: Vec<String>,
    lines: Vec<CodexLine>,
    is_eof: bool,
}

#[derive(Debug, Clone)]
enum CodexOp {
    Add {
        path: String,
        lines: Vec<String>,
    },
    Delete {
        path: String,
    },
    Update {
        path: String,
        move_to: Option<String>,
        chunks: Vec<CodexChunk>,
    },
}

#[async_trait]
impl Tool for ApplyPatchTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "apply_patch".to_string(),
            description: "Apply a multi-file patch in DSH/Codex patch format (`*** Begin Patch`, `*** Update File:`, `*** Add File:`, `*** Delete File:`, `*** Move to:`, `*** End Patch`) or standard unified diff format (`--- a/path`, `+++ b/path`, `@@ -l,s +l,s @@`).".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "input": {
                        "type": "string",
                        "description": "Patch text in DSH/Codex patch format or standard unified diff format."
                    }
                },
                "required": ["input"]
            }),
        }
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> Result<ToolResult> {
        let Some(patch_text) = args
            .get("input")
            .or_else(|| args.get("patch"))
            .and_then(|v| v.as_str())
        else {
            return Ok(tool_error(
                "apply_patch",
                "Missing required string parameter `input`.",
            ));
        };
        if patch_text.trim().is_empty() {
            return Ok(tool_error(
                "apply_patch",
                "Parameter `input` must not be empty.",
            ));
        }

        if is_codex_patch(patch_text) {
            return apply_codex_patch(ctx, patch_text, self.syntax_check).await;
        }

        let file_patches = match parse_unified_diff(patch_text) {
            Ok(fp) => fp,
            Err(e) => return Ok(tool_error("apply_patch", format!("Invalid unified diff: {e}"))),
        };
        if file_patches.is_empty() {
            return Ok(tool_error(
                "apply_patch",
                "No file patches found (`*** Begin Patch` or `---`/`+++` headers missing).",
            ));
        }

        let mut summary_lines = Vec::new();
        let mut applied_files = Vec::new();
        let mut syntax_diags = Vec::new();

        for fp in &file_patches {
            let is_create = fp.old_path == "/dev/null";
            let is_delete = fp.new_path == "/dev/null";

            if is_create && is_delete {
                return Ok(tool_error(
                    "apply_patch",
                    "Invalid patch entry: both old and new paths are /dev/null.",
                ));
            }

            if is_create {
                let rel = strip_diff_prefix(&fp.new_path);
                let target = resolve_path(&ctx.cwd, rel);
                let new_content = match apply_hunks_to_text("", &fp.hunks, rel) {
                    Ok(s) => s,
                    Err(e) => return Ok(tool_error("apply_patch", e.to_string())),
                };
                ctx.backend.write_file(&target, new_content.as_bytes()).await?;
                if self.syntax_check
                    && let Some(diag) = syntax_check::check_syntax(&target, &new_content)
                {
                    syntax_diags.push(diag);
                }
                summary_lines.push(format!("A {rel}"));
                applied_files.push(json!({ "action": "create", "path": rel }));
            } else if is_delete {
                let rel = strip_diff_prefix(&fp.old_path);
                let target = resolve_path(&ctx.cwd, rel);
                let old_bytes = match ctx.backend.read_file(&target).await {
                    Ok(b) => b,
                    Err(e) => {
                        return Ok(tool_error(
                            "apply_patch",
                            format!("Cannot delete {rel}: failed to read file: {e}"),
                        ));
                    }
                };
                let old_text = match String::from_utf8(old_bytes) {
                    Ok(s) => s,
                    Err(_) => {
                        return Ok(tool_error(
                            "apply_patch",
                            format!("Cannot patch non-UTF-8 file {rel}."),
                        ));
                    }
                };
                if !fp.hunks.is_empty()
                    && let Err(e) = apply_hunks_to_text(&old_text, &fp.hunks, rel) {
                        return Ok(tool_error("apply_patch", e.to_string()));
                    }
                tokio::fs::remove_file(&target).await?;
                summary_lines.push(format!("D {rel}"));
                applied_files.push(json!({ "action": "delete", "path": rel }));
            } else {
                let rel = strip_diff_prefix(&fp.new_path);
                let target = resolve_path(&ctx.cwd, rel);
                let old_bytes = match ctx.backend.read_file(&target).await {
                    Ok(b) => b,
                    Err(e) => {
                        return Ok(tool_error(
                            "apply_patch",
                            format!("Cannot patch {rel}: failed to read file: {e}"),
                        ));
                    }
                };
                let old_text = match String::from_utf8(old_bytes) {
                    Ok(s) => s,
                    Err(_) => {
                        return Ok(tool_error(
                            "apply_patch",
                            format!("Cannot patch non-UTF-8 file {rel}."),
                        ));
                    }
                };
                let new_content = match apply_hunks_to_text(&old_text, &fp.hunks, rel) {
                    Ok(s) => s,
                    Err(e) => return Ok(tool_error("apply_patch", e.to_string())),
                };
                ctx.backend.write_file(&target, new_content.as_bytes()).await?;
                if self.syntax_check
                    && let Some(diag) = syntax_check::check_syntax(&target, &new_content)
                {
                    syntax_diags.push(diag);
                }
                summary_lines.push(format!("M {rel}"));
                applied_files.push(json!({ "action": "modify", "path": rel }));
            }
        }

        let mut content = format!(
            "Applied patch to {} file(s):\n{}",
            applied_files.len(),
            summary_lines.join("\n")
        );
        if !syntax_diags.is_empty() {
            content.push('\n');
            content.push_str(&syntax_diags.join("\n"));
        }

        Ok(ToolResult {
            call_id: String::new(),
            name: "apply_patch".to_string(),
            content,
            is_error: false,
            metadata: Some(json!({ "files": applied_files })),
        })
    }
}

fn strip_diff_prefix(raw: &str) -> &str {
    raw.strip_prefix("a/")
        .or_else(|| raw.strip_prefix("b/"))
        .unwrap_or(raw)
}

fn parse_header_path(rest: &str) -> String {
    let trimmed = rest.trim();
    // Unified diffs may append a tab and timestamp after the filename.
    let path_part = trimmed.split('\t').next().unwrap_or(trimmed).trim();
    path_part.trim_matches('"').to_string()
}

fn parse_hunk_header(line: &str) -> Result<(usize, usize, usize, usize)> {
    let rest = line
        .strip_prefix("@@ ")
        .ok_or_else(|| anyhow::anyhow!("malformed hunk header: {line}"))?;
    let end = rest
        .find(" @@")
        .ok_or_else(|| anyhow::anyhow!("unterminated hunk header: {line}"))?;
    let range_spec = &rest[..end];
    let mut parts = range_spec.split_whitespace();
    let old_part = parts
        .next()
        .and_then(|s| s.strip_prefix('-'))
        .ok_or_else(|| anyhow::anyhow!("missing old range in hunk header: {line}"))?;
    let new_part = parts
        .next()
        .and_then(|s| s.strip_prefix('+'))
        .ok_or_else(|| anyhow::anyhow!("missing new range in hunk header: {line}"))?;

    let (old_start, old_count) = parse_range(old_part)?;
    let (new_start, new_count) = parse_range(new_part)?;
    Ok((old_start, old_count, new_start, new_count))
}

fn parse_range(spec: &str) -> Result<(usize, usize)> {
    if let Some((a, b)) = spec.split_once(',') {
        Ok((a.parse::<usize>()?, b.parse::<usize>()?))
    } else {
        Ok((spec.parse::<usize>()?, 1))
    }
}

fn parse_unified_diff(text: &str) -> Result<Vec<FilePatch>> {
    let raw_lines: Vec<&str> = text
        .split('\n')
        .map(|l| l.strip_suffix('\r').unwrap_or(l))
        .collect();
    let mut idx = 0usize;
    let mut files = Vec::new();

    while idx < raw_lines.len() {
        let line = raw_lines[idx];
        if !line.starts_with("--- ") {
            idx += 1;
            continue;
        }
        if idx + 1 >= raw_lines.len() || !raw_lines[idx + 1].starts_with("+++ ") {
            bail!("expected `+++ ` header after `{line}` at diff line {}", idx + 1);
        }

        let old_path = parse_header_path(&line[4..]);
        let new_path = parse_header_path(&raw_lines[idx + 1][4..]);
        idx += 2;

        let mut hunks = Vec::new();
        while idx < raw_lines.len() {
            let cur = raw_lines[idx];
            if cur.starts_with("diff --git ") || cur.starts_with("--- ") {
                break;
            }
            if cur.starts_with("@@ ") {
                let (old_start, old_count, new_start, new_count) = parse_hunk_header(cur)?;
                idx += 1;
                let mut hlines = Vec::new();
                let mut seen_old = 0usize;
                let mut seen_new = 0usize;

                while idx < raw_lines.len() {
                    let hl = raw_lines[idx];
                    if hl.starts_with("@@ ") || hl.starts_with("diff --git ") {
                        break;
                    }
                    if seen_old >= old_count
                        && seen_new >= new_count
                        && !hl.starts_with("\\ No newline")
                    {
                        break;
                    }

                    if let Some(rest) = hl.strip_prefix(' ') {
                        hlines.push(HunkLine::Context(rest.to_string()));
                        seen_old += 1;
                        seen_new += 1;
                    } else if let Some(rest) = hl.strip_prefix('-') {
                        hlines.push(HunkLine::Delete(rest.to_string()));
                        seen_old += 1;
                    } else if let Some(rest) = hl.strip_prefix('+') {
                        hlines.push(HunkLine::Add(rest.to_string()));
                        seen_new += 1;
                    } else if hl.starts_with("\\ No newline") {
                        hlines.push(HunkLine::NoNewline);
                    } else if hl.is_empty() && (seen_old < old_count || seen_new < new_count) {
                        // Tolerate stripped leading space on blank context lines.
                        hlines.push(HunkLine::Context(String::new()));
                        seen_old += 1;
                        seen_new += 1;
                    } else {
                        bail!(
                            "unexpected line inside hunk for {new_path} at diff line {}: `{hl}`",
                            idx + 1
                        );
                    }
                    idx += 1;
                }

                if seen_old != old_count || seen_new != new_count {
                    bail!(
                        "hunk line count mismatch in {new_path} (@@ -{old_start},{old_count} +{new_start},{new_count} @@): got old={seen_old}, new={seen_new}"
                    );
                }

                hunks.push(Hunk {
                    old_start,
                    lines: hlines,
                });
            } else {
                idx += 1;
            }
        }

        files.push(FilePatch {
            old_path,
            new_path,
            hunks,
        });
    }

    Ok(files)
}

fn split_lines_preserve_meta(text: &str) -> (Vec<String>, bool) {
    if text.is_empty() {
        return (Vec::new(), false);
    }
    let trailing_newline = text.ends_with('\n');
    let body = text.strip_suffix('\n').unwrap_or(text);
    let lines = body
        .split('\n')
        .map(|l| l.strip_suffix('\r').unwrap_or(l).to_string())
        .collect();
    (lines, trailing_newline)
}

fn apply_hunks_to_text(old_text: &str, hunks: &[Hunk], display_path: &str) -> Result<String> {
    let (old_lines, old_trailing_nl) = split_lines_preserve_meta(old_text);
    let mut out_lines: Vec<String> = Vec::new();
    let mut old_idx: usize = 0;
    let mut output_trailing_nl = if old_text.is_empty() { true } else { old_trailing_nl };

    for (hunk_num, hunk) in hunks.iter().enumerate() {
        let target_idx = if hunk.old_start == 0 {
            0
        } else {
            hunk.old_start - 1
        };
        if target_idx < old_idx {
            bail!(
                "Patch failed in {display_path} hunk #{}: overlapping hunk starting at line {} (previous hunk ended at line {}).",
                hunk_num + 1,
                hunk.old_start,
                old_idx
            );
        }
        if target_idx > old_lines.len() {
            bail!(
                "Patch failed in {display_path} hunk #{}: hunk starts at line {} but file only has {} line(s).",
                hunk_num + 1,
                hunk.old_start,
                old_lines.len()
            );
        }

        out_lines.extend_from_slice(&old_lines[old_idx..target_idx]);
        old_idx = target_idx;

        let mut last_kind: Option<&str> = None;
        for hl in &hunk.lines {
            match hl {
                HunkLine::Context(expected) => {
                    let actual = old_lines.get(old_idx);
                    if actual.map(|s| s.as_str()) != Some(expected.as_str()) {
                        bail!(
                            "Patch mismatch in {display_path} hunk #{} at line {}: expected context {:?}, found {:?}.",
                            hunk_num + 1,
                            old_idx + 1,
                            expected,
                            actual.map(|s| s.as_str())
                        );
                    }
                    out_lines.push(expected.clone());
                    old_idx += 1;
                    last_kind = Some("context");
                }
                HunkLine::Delete(expected) => {
                    let actual = old_lines.get(old_idx);
                    if actual.map(|s| s.as_str()) != Some(expected.as_str()) {
                        bail!(
                            "Patch mismatch in {display_path} hunk #{} at line {}: expected deletion {:?}, found {:?}.",
                            hunk_num + 1,
                            old_idx + 1,
                            expected,
                            actual.map(|s| s.as_str())
                        );
                    }
                    old_idx += 1;
                    last_kind = Some("delete");
                }
                HunkLine::Add(added) => {
                    out_lines.push(added.clone());
                    last_kind = Some("add");
                }
                HunkLine::NoNewline => {
                    if matches!(last_kind, Some("add" | "context")) {
                        output_trailing_nl = false;
                    }
                }
            }
        }
    }

    out_lines.extend_from_slice(&old_lines[old_idx..]);
    if out_lines.is_empty() {
        return Ok(String::new());
    }
    let mut rendered = out_lines.join("\n");
    if output_trailing_nl {
        rendered.push('\n');
    }
    Ok(rendered)
}

fn is_codex_file_directive(line: &str) -> bool {
    line == "*** End Patch"
        || line.starts_with("*** Add File:")
        || line.starts_with("*** Update File:")
        || line.starts_with("*** Delete File:")
}

fn is_codex_patch(text: &str) -> bool {
    for raw in text.lines() {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        return trimmed == "*** Begin Patch"
            || trimmed.starts_with("*** Add File:")
            || trimmed.starts_with("*** Update File:")
            || trimmed.starts_with("*** Delete File:");
    }
    false
}

fn parse_codex_patch(text: &str) -> Result<Vec<CodexOp>> {
    let raw_lines: Vec<&str> = text
        .split('\n')
        .map(|l| l.strip_suffix('\r').unwrap_or(l))
        .collect();
    let mut idx = 0usize;

    while idx < raw_lines.len() && raw_lines[idx].trim().is_empty() {
        idx += 1;
    }
    if idx < raw_lines.len() && raw_lines[idx].trim() == "*** Begin Patch" {
        idx += 1;
    }

    let mut ops = Vec::new();

    while idx < raw_lines.len() {
        let line = raw_lines[idx];
        let trimmed = line.trim();
        if trimmed == "*** End Patch" {
            break;
        }
        if trimmed.is_empty() {
            idx += 1;
            continue;
        }

        if let Some(rest) = line.strip_prefix("*** Add File:") {
            let path = rest.trim().to_string();
            if path.is_empty() {
                bail!("`*** Add File:` requires a file path at line {}", idx + 1);
            }
            idx += 1;
            let mut added_lines = Vec::new();
            while idx < raw_lines.len() && !is_codex_file_directive(raw_lines[idx]) {
                let cur = raw_lines[idx];
                if let Some(content) = cur.strip_prefix('+') {
                    added_lines.push(content.to_string());
                } else {
                    bail!(
                        "Add File `{path}` expected `+`-prefixed line at patch line {}, found {cur:?}",
                        idx + 1
                    );
                }
                idx += 1;
            }
            ops.push(CodexOp::Add {
                path,
                lines: added_lines,
            });
        } else if let Some(rest) = line.strip_prefix("*** Delete File:") {
            let path = rest.trim().to_string();
            if path.is_empty() {
                bail!("`*** Delete File:` requires a file path at line {}", idx + 1);
            }
            idx += 1;
            ops.push(CodexOp::Delete { path });
        } else if let Some(rest) = line.strip_prefix("*** Update File:") {
            let path = rest.trim().to_string();
            if path.is_empty() {
                bail!("`*** Update File:` requires a file path at line {}", idx + 1);
            }
            idx += 1;

            let move_to = if idx < raw_lines.len()
                && let Some(dest) = raw_lines[idx].strip_prefix("*** Move to:")
            {
                let dest_trimmed = dest.trim().to_string();
                if dest_trimmed.is_empty() {
                    bail!("`*** Move to:` requires a target path at line {}", idx + 1);
                }
                idx += 1;
                Some(dest_trimmed)
            } else {
                None
            };

            let mut chunks = Vec::new();
            while idx < raw_lines.len() && !is_codex_file_directive(raw_lines[idx]) {
                let mut hints = Vec::new();
                while idx < raw_lines.len() && raw_lines[idx].starts_with("@@") {
                    let hint = raw_lines[idx]
                        .strip_prefix("@@")
                        .unwrap_or("")
                        .trim()
                        .to_string();
                    if !hint.is_empty() {
                        hints.push(hint);
                    }
                    idx += 1;
                }

                let mut clines = Vec::new();
                let mut is_eof = false;
                while idx < raw_lines.len()
                    && !is_codex_file_directive(raw_lines[idx])
                    && !raw_lines[idx].starts_with("@@")
                {
                    let cur = raw_lines[idx];
                    if cur == "*** End of File" {
                        is_eof = true;
                        idx += 1;
                        break;
                    } else if let Some(c) = cur.strip_prefix(' ') {
                        clines.push(CodexLine::Context(c.to_string()));
                    } else if let Some(d) = cur.strip_prefix('-') {
                        clines.push(CodexLine::Delete(d.to_string()));
                    } else if let Some(a) = cur.strip_prefix('+') {
                        clines.push(CodexLine::Add(a.to_string()));
                    } else if cur.is_empty() {
                        // Tolerate stripped leading space on blank context lines unless at end of file section.
                        let next_is_boundary = raw_lines
                            .get(idx + 1)
                            .is_none_or(|n| is_codex_file_directive(n) || n.starts_with("@@"));
                        if next_is_boundary {
                            idx += 1;
                            break;
                        }
                        clines.push(CodexLine::Context(String::new()));
                    } else {
                        bail!(
                            "Update File `{path}` unexpected line at patch line {}: {cur:?}",
                            idx + 1
                        );
                    }
                    idx += 1;
                }

                if !clines.is_empty() {
                    chunks.push(CodexChunk {
                        hints,
                        lines: clines,
                        is_eof,
                    });
                } else if hints.is_empty() {
                    break;
                }
            }

            if chunks.is_empty() && move_to.is_none() {
                bail!("Update File `{path}` contains no hunks and no `*** Move to:` target.");
            }
            ops.push(CodexOp::Update {
                path,
                move_to,
                chunks,
            });
        } else {
            bail!(
                "Unexpected patch directive at line {}: {line:?}",
                idx + 1
            );
        }
    }

    Ok(ops)
}

fn find_codex_sequence(
    haystack: &[String],
    needle: &[&str],
    start: usize,
    eof: bool,
) -> Option<usize> {
    if needle.is_empty() {
        return Some(if eof { haystack.len() } else { start.min(haystack.len()) });
    }
    if needle.len() > haystack.len() {
        return None;
    }
    let max_start = haystack.len() - needle.len();
    if start > max_start {
        return None;
    }

    let matches_at = |pos: usize, mode: u8| -> bool {
        needle.iter().enumerate().all(|(off, exp)| {
            let act = haystack[pos + off].as_str();
            match mode {
                0 => act == *exp,
                1 => act.trim_end() == exp.trim_end(),
                _ => act.trim() == exp.trim(),
            }
        })
    };

    if eof {
        for mode in 0..3 {
            if matches_at(max_start, mode) {
                return Some(max_start);
            }
        }
    }

    for mode in 0..3 {
        for pos in start..=max_start {
            if matches_at(pos, mode) {
                return Some(pos);
            }
        }
    }
    None
}

fn apply_codex_chunks(old_text: &str, chunks: &[CodexChunk], display_path: &str) -> Result<String> {
    let (old_lines, old_trailing_nl) = split_lines_preserve_meta(old_text);
    let mut out_lines: Vec<String> = Vec::new();
    let mut cursor: usize = 0;
    let output_trailing_nl = if old_text.is_empty() {
        true
    } else {
        old_trailing_nl
    };

    for (chunk_idx, chunk) in chunks.iter().enumerate() {
        let mut search_start = cursor;
        for hint in &chunk.hints {
            let found = old_lines[search_start..]
                .iter()
                .position(|l| l == hint)
                .or_else(|| {
                    old_lines[search_start..]
                        .iter()
                        .position(|l| l.trim() == hint.trim())
                });
            if let Some(rel) = found {
                search_start += rel;
            }
        }

        let old_seq: Vec<&str> = chunk
            .lines
            .iter()
            .filter_map(|l| match l {
                CodexLine::Context(s) | CodexLine::Delete(s) => Some(s.as_str()),
                CodexLine::Add(_) => None,
            })
            .collect();

        if old_seq.is_empty() {
            let insert_at = if chunk.is_eof {
                old_lines.len()
            } else {
                search_start.min(old_lines.len())
            };
            out_lines.extend_from_slice(&old_lines[cursor..insert_at]);
            for l in &chunk.lines {
                if let CodexLine::Add(added) = l {
                    out_lines.push(added.clone());
                }
            }
            cursor = insert_at;
            continue;
        }

        let matched_pos = find_codex_sequence(&old_lines, &old_seq, search_start, chunk.is_eof)
            .or_else(|| {
                if search_start > cursor {
                    find_codex_sequence(&old_lines, &old_seq, cursor, chunk.is_eof)
                } else {
                    None
                }
            });

        let Some(match_idx) = matched_pos else {
            let preview = old_seq.first().copied().unwrap_or("");
            bail!(
                "Patch mismatch in {display_path} chunk #{}: could not locate expected lines starting with {preview:?}.",
                chunk_idx + 1
            );
        };

        out_lines.extend_from_slice(&old_lines[cursor..match_idx]);
        let mut old_pos = match_idx;
        for l in &chunk.lines {
            match l {
                CodexLine::Context(_) => {
                    out_lines.push(old_lines[old_pos].clone());
                    old_pos += 1;
                }
                CodexLine::Delete(_) => {
                    old_pos += 1;
                }
                CodexLine::Add(added) => {
                    out_lines.push(added.clone());
                }
            }
        }
        cursor = match_idx + old_seq.len();
    }

    out_lines.extend_from_slice(&old_lines[cursor..]);
    if out_lines.is_empty() {
        return Ok(String::new());
    }
    let mut rendered = out_lines.join("\n");
    if output_trailing_nl {
        rendered.push('\n');
    }
    Ok(rendered)
}

async fn apply_codex_patch(
    ctx: &ToolContext,
    patch_text: &str,
    syntax_check: bool,
) -> Result<ToolResult> {
    let ops = match parse_codex_patch(patch_text) {
        Ok(ops) => ops,
        Err(e) => return Ok(tool_error("apply_patch", format!("Invalid patch: {e}"))),
    };
    if ops.is_empty() {
        return Ok(tool_error(
            "apply_patch",
            "No file operations found in patch.",
        ));
    }

    let mut summary_lines = Vec::new();
    let mut applied_files = Vec::new();
    let mut syntax_diags = Vec::new();

    for op in &ops {
        match op {
            CodexOp::Add { path, lines } => {
                let target = resolve_path(&ctx.cwd, path);
                let mut content = lines.join("\n");
                if !lines.is_empty() {
                    content.push('\n');
                }
                ctx.backend.write_file(&target, content.as_bytes()).await?;
                if syntax_check
                    && let Some(diag) = syntax_check::check_syntax(&target, &content)
                {
                    syntax_diags.push(diag);
                }
                summary_lines.push(format!("A {path}"));
                applied_files.push(json!({ "action": "create", "path": path }));
            }
            CodexOp::Delete { path } => {
                let target = resolve_path(&ctx.cwd, path);
                if let Err(e) = ctx.backend.read_file(&target).await {
                    return Ok(tool_error(
                        "apply_patch",
                        format!("Cannot delete {path}: failed to read file: {e}"),
                    ));
                }
                tokio::fs::remove_file(&target).await?;
                summary_lines.push(format!("D {path}"));
                applied_files.push(json!({ "action": "delete", "path": path }));
            }
            CodexOp::Update {
                path,
                move_to,
                chunks,
            } => {
                let src = resolve_path(&ctx.cwd, path);
                let old_bytes = match ctx.backend.read_file(&src).await {
                    Ok(b) => b,
                    Err(e) => {
                        return Ok(tool_error(
                            "apply_patch",
                            format!("Cannot patch {path}: failed to read file: {e}"),
                        ));
                    }
                };
                let old_text = match String::from_utf8(old_bytes) {
                    Ok(s) => s,
                    Err(_) => {
                        return Ok(tool_error(
                            "apply_patch",
                            format!("Cannot patch non-UTF-8 file {path}."),
                        ));
                    }
                };
                let new_content = if chunks.is_empty() {
                    old_text
                } else {
                    match apply_codex_chunks(&old_text, chunks, path) {
                        Ok(s) => s,
                        Err(e) => return Ok(tool_error("apply_patch", e.to_string())),
                    }
                };

                if let Some(dest_rel) = move_to {
                    let dest = resolve_path(&ctx.cwd, dest_rel);
                    ctx.backend
                        .write_file(&dest, new_content.as_bytes())
                        .await?;
                    if dest != src {
                        tokio::fs::remove_file(&src).await?;
                    }
                    if syntax_check
                        && let Some(diag) = syntax_check::check_syntax(&dest, &new_content)
                    {
                        syntax_diags.push(diag);
                    }
                    summary_lines.push(format!("R {path} -> {dest_rel}"));
                    applied_files.push(json!({
                        "action": "move",
                        "from": path,
                        "path": dest_rel,
                    }));
                } else {
                    ctx.backend
                        .write_file(&src, new_content.as_bytes())
                        .await?;
                    if syntax_check
                        && let Some(diag) = syntax_check::check_syntax(&src, &new_content)
                    {
                        syntax_diags.push(diag);
                    }
                    summary_lines.push(format!("M {path}"));
                    applied_files.push(json!({ "action": "modify", "path": path }));
                }
            }
        }
    }

    let mut content = format!(
        "Applied patch to {} file(s):\n{}",
        applied_files.len(),
        summary_lines.join("\n")
    );
    if !syntax_diags.is_empty() {
        content.push('\n');
        content.push_str(&syntax_diags.join("\n"));
    }

    Ok(ToolResult {
        call_id: String::new(),
        name: "apply_patch".to_string(),
        content,
        is_error: false,
        metadata: Some(json!({ "files": applied_files })),
    })
}
