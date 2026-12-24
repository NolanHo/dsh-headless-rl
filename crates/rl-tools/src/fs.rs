//! Filesystem inspection and editing tools (`fs_read`, `fs_write`, `fs_edit`, `apply_patch`).

use std::path::{Component, Path, PathBuf};

use anyhow::{Result, bail};
use async_trait::async_trait;
use rl_core::{Tool, ToolContext};
use rl_protocol::{ToolDefinition, ToolResult};
use serde_json::{Value, json};

const DEFAULT_READ_MAX_LINES: usize = 500;
const DEFAULT_READ_MAX_BYTES: usize = 64 * 1024;
const BINARY_SNIFF_BYTES: usize = 8192;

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

/// Read a UTF-8 text file with optional line range, line-number prefixes, and size caps.
#[derive(Debug, Clone, Default)]
pub struct FsReadTool;

#[async_trait]
impl Tool for FsReadTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "fs_read".to_string(),
            description: "Read a UTF-8 text file with 1-indexed line numbers and total line count. Caps output to 500 lines or 64 KiB by default.".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to file (relative to workspace cwd or absolute)."
                    },
                    "start_line": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Optional 1-indexed first line to read (default 1)."
                    },
                    "end_line": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Optional 1-indexed inclusive last line to read."
                    }
                },
                "required": ["path"]
            }),
        }
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> Result<ToolResult> {
        let Some(raw_path) = args.get("path").and_then(|v| v.as_str()) else {
            return Ok(tool_error("fs_read", "Missing required string parameter `path`."));
        };
        let start_line = args
            .get("start_line")
            .and_then(|v| v.as_u64())
            .map(|n| (n as usize).max(1))
            .unwrap_or(1);
        let end_line_arg = args
            .get("end_line")
            .and_then(|v| v.as_u64())
            .map(|n| n as usize);

        if let Some(end) = end_line_arg
            && end < start_line {
                return Ok(tool_error(
                    "fs_read",
                    format!("Invalid line range: end_line ({end}) < start_line ({start_line})."),
                ));
            }

        let resolved = resolve_path(&ctx.cwd, raw_path);
        let bytes = match ctx.backend.read_file(&resolved).await {
            Ok(b) => b,
            Err(e) => {
                return Ok(tool_error(
                    "fs_read",
                    format!("Failed to read {}: {e}", resolved.display()),
                ));
            }
        };

        if looks_binary(&bytes) {
            return Ok(tool_error(
                "fs_read",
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
                    "fs_read",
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
                name: "fs_read".to_string(),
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
                "fs_read",
                format!(
                    "Requested start_line {start_line} exceeds total line count {total_lines} in {raw_path}."
                ),
            ));
        }

        let requested_end = end_line_arg.unwrap_or(total_lines).min(total_lines);
        let capped_end = requested_end.min(start_line + DEFAULT_READ_MAX_LINES - 1);

        let mut body = String::new();
        let mut last_included = start_line - 1;
        let mut truncated_by_bytes = false;

        for line_no in start_line..=capped_end {
            let formatted = format!("{line_no}: {}\n", lines[line_no - 1]);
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

        let truncated_by_lines = capped_end < requested_end || capped_end < total_lines && end_line_arg.is_none();
        let truncated = truncated_by_bytes || truncated_by_lines;

        let mut out = format!(
            "File: {} (lines {}-{} of {})\n{}",
            raw_path, start_line, last_included, total_lines, body
        );
        if truncated && last_included < total_lines {
            out.push_str(&format!(
                "[truncated; call fs_read with start_line={} to continue]\n",
                last_included + 1
            ));
        }

        Ok(ToolResult {
            call_id: String::new(),
            name: "fs_read".to_string(),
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
pub struct FsWriteTool;

#[async_trait]
impl Tool for FsWriteTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "fs_write".to_string(),
            description: "Write or overwrite a file, automatically creating parent directories.".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Target file path (relative to workspace cwd or absolute)."
                    },
                    "content": {
                        "type": "string",
                        "description": "Full text content to write."
                    }
                },
                "required": ["path", "content"]
            }),
        }
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> Result<ToolResult> {
        let Some(raw_path) = args.get("path").and_then(|v| v.as_str()) else {
            return Ok(tool_error("fs_write", "Missing required string parameter `path`."));
        };
        let Some(content) = args.get("content").and_then(|v| v.as_str()) else {
            return Ok(tool_error("fs_write", "Missing required string parameter `content`."));
        };

        let resolved = resolve_path(&ctx.cwd, raw_path);
        ctx.backend.write_file(&resolved, content.as_bytes()).await?;

        let byte_count = content.len();
        let line_count = content.lines().count();
        Ok(ToolResult {
            call_id: String::new(),
            name: "fs_write".to_string(),
            content: format!(
                "Wrote {} ({} bytes, {} lines).",
                raw_path, byte_count, line_count
            ),
            is_error: false,
            metadata: Some(json!({
                "path": resolved.to_string_lossy(),
                "bytes": byte_count,
                "lines": line_count,
            })),
        })
    }
}

/// Exact string replacement tool with unambiguous-match enforcement.
#[derive(Debug, Clone, Default)]
pub struct FsEditTool;

#[async_trait]
impl Tool for FsEditTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "fs_edit".to_string(),
            description: "Perform exact string replacement in a UTF-8 file. Fails with diagnostics if `old_str` matches 0 times or more than once (unless `replace_all: true`).".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to file to edit."
                    },
                    "old_str": {
                        "type": "string",
                        "description": "Exact existing text to replace."
                    },
                    "new_str": {
                        "type": "string",
                        "description": "Replacement text."
                    },
                    "replace_all": {
                        "type": "boolean",
                        "description": "Replace every occurrence of `old_str` when true (default false)."
                    }
                },
                "required": ["path", "old_str", "new_str"]
            }),
        }
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> Result<ToolResult> {
        let Some(raw_path) = args.get("path").and_then(|v| v.as_str()) else {
            return Ok(tool_error("fs_edit", "Missing required string parameter `path`."));
        };
        let Some(old_str) = args.get("old_str").and_then(|v| v.as_str()) else {
            return Ok(tool_error("fs_edit", "Missing required string parameter `old_str`."));
        };
        let Some(new_str) = args.get("new_str").and_then(|v| v.as_str()) else {
            return Ok(tool_error("fs_edit", "Missing required string parameter `new_str`."));
        };
        let replace_all = args
            .get("replace_all")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        if old_str.is_empty() {
            return Ok(tool_error(
                "fs_edit",
                "Parameter `old_str` must not be empty; use `fs_write` to create or overwrite a file.",
            ));
        }

        let resolved = resolve_path(&ctx.cwd, raw_path);
        let bytes = match ctx.backend.read_file(&resolved).await {
            Ok(b) => b,
            Err(e) => {
                return Ok(tool_error(
                    "fs_edit",
                    format!("Failed to read {}: {e}", resolved.display()),
                ));
            }
        };
        let content = match String::from_utf8(bytes) {
            Ok(s) => s,
            Err(_) => {
                return Ok(tool_error(
                    "fs_edit",
                    format!("Cannot edit non-UTF-8 file {}.", resolved.display()),
                ));
            }
        };

        let match_offsets: Vec<usize> = content.match_indices(old_str).map(|(i, _)| i).collect();
        let count = match_offsets.len();

        if count == 0 {
            return Ok(tool_error(
                "fs_edit",
                format!(
                    "`old_str` not found in {raw_path}. Re-read the file with `fs_read` and verify exact whitespace, indentation, and line endings."
                ),
            ));
        }
        if count > 1 && !replace_all {
            let match_lines: Vec<String> = match_offsets
                .iter()
                .take(10)
                .map(|&off| (content[..off].bytes().filter(|&b| b == b'\n').count() + 1).to_string())
                .collect();
            return Ok(tool_error(
                "fs_edit",
                format!(
                    "`old_str` matched {count} times in {raw_path} (starting at lines {}). Include more surrounding context to make the match unique, or pass `replace_all: true`.",
                    match_lines.join(", ")
                ),
            ));
        }

        let (updated, replacements) = if replace_all {
            (content.replace(old_str, new_str), count)
        } else {
            (content.replacen(old_str, new_str, 1), 1)
        };

        ctx.backend.write_file(&resolved, updated.as_bytes()).await?;

        Ok(ToolResult {
            call_id: String::new(),
            name: "fs_edit".to_string(),
            content: format!("Edited {raw_path}: replaced {replacements} occurrence(s)."),
            is_error: false,
            metadata: Some(json!({
                "path": resolved.to_string_lossy(),
                "replacements": replacements,
            })),
        })
    }
}

/// Apply standard unified diffs supporting multi-file edits, creation (`/dev/null`),
/// and deletion with atomic per-file validation and clear line mismatch diagnostics.
#[derive(Debug, Clone, Default)]
pub struct ApplyPatchTool;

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

#[async_trait]
impl Tool for ApplyPatchTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "apply_patch".to_string(),
            description: "Apply a standard unified diff patch (`--- a/path`, `+++ b/path`, `@@ -l,s +l,s @@` hunks). Supports multi-file patches, file creation (`/dev/null`), and file deletion.".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "patch": {
                        "type": "string",
                        "description": "Unified diff text to apply."
                    }
                },
                "required": ["patch"]
            }),
        }
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> Result<ToolResult> {
        let Some(patch_text) = args.get("patch").and_then(|v| v.as_str()) else {
            return Ok(tool_error("apply_patch", "Missing required string parameter `patch`."));
        };
        if patch_text.trim().is_empty() {
            return Ok(tool_error("apply_patch", "Parameter `patch` must not be empty."));
        }

        let file_patches = match parse_unified_diff(patch_text) {
            Ok(fp) => fp,
            Err(e) => return Ok(tool_error("apply_patch", format!("Invalid unified diff: {e}"))),
        };
        if file_patches.is_empty() {
            return Ok(tool_error(
                "apply_patch",
                "No file patches found (`---` / `+++` headers missing).",
            ));
        }

        let mut summary_lines = Vec::new();
        let mut applied_files = Vec::new();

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
                summary_lines.push(format!("M {rel}"));
                applied_files.push(json!({ "action": "modify", "path": rel }));
            }
        }

        Ok(ToolResult {
            call_id: String::new(),
            name: "apply_patch".to_string(),
            content: format!(
                "Applied patch to {} file(s):\n{}",
                applied_files.len(),
                summary_lines.join("\n")
            ),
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
