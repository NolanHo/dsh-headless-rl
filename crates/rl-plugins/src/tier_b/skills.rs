//! Filesystem skill discovery (`SKILL.md` YAML frontmatter), prompt catalog injection,
//! and on-demand skill loader tool (`skill`).

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::Result;
use async_trait::async_trait;
use rl_core::{PromptSection, Tool, ToolContext};
use rl_protocol::{ToolDefinition, ToolResult};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

const MAX_SCAN_DEPTH: usize = 3;

/// Configuration for scanning filesystem roots for `SKILL.md` packages.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SkillsConfig {
    /// Root directories to scan recursively (depth <= 3) for `SKILL.md` files.
    #[serde(default)]
    pub roots: Vec<PathBuf>,
}

/// Discovered metadata and content location for one `SKILL.md` entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillEntry {
    pub name: String,
    pub description: String,
    pub path: PathBuf,
    pub dir: PathBuf,
    pub body: String,
}

/// Immutable catalog of skills discovered from configured filesystem roots.
#[derive(Debug, Clone, Default)]
pub struct SkillsCatalog {
    entries: Vec<SkillEntry>,
}

impl SkillsCatalog {
    /// Scan all roots in `config` recursively (up to depth 3) for `SKILL.md` files.
    ///
    /// Missing or unreadable root directories are skipped cleanly. When duplicate skill
    /// names exist across roots, the first discovered root wins.
    pub fn discover(config: &SkillsConfig) -> Self {
        let mut entries = Vec::new();
        let mut seen_names = HashSet::new();

        for root in &config.roots {
            if !root.exists() {
                continue;
            }
            let mut skill_files = Vec::new();
            collect_skill_files(root, 0, MAX_SCAN_DEPTH, &mut skill_files);
            skill_files.sort();

            for file_path in skill_files {
                if let Ok(raw) = std::fs::read_to_string(&file_path)
                    && let Some(entry) = parse_skill_file(&file_path, &raw)
                        && seen_names.insert(entry.name.clone()) {
                            entries.push(entry);
                        }
            }
        }

        entries.sort_by(|a, b| a.name.cmp(&b.name));
        Self { entries }
    }

    /// Build a catalog directly from pre-built entries (useful in tests or custom loaders).
    pub fn from_entries(mut entries: Vec<SkillEntry>) -> Self {
        entries.sort_by(|a, b| a.name.cmp(&b.name));
        Self { entries }
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn entries(&self) -> &[SkillEntry] {
        &self.entries
    }

    pub fn get(&self, name: &str) -> Option<&SkillEntry> {
        self.entries
            .iter()
            .find(|e| e.name == name)
            .or_else(|| self.entries.iter().find(|e| e.name.eq_ignore_ascii_case(name)))
    }
}

fn collect_skill_files(dir: &Path, depth: usize, max_depth: usize, out: &mut Vec<PathBuf>) {
    let Ok(read_dir) = std::fs::read_dir(dir) else {
        return;
    };

    let mut subdirs = Vec::new();
    for entry in read_dir.flatten() {
        let path = entry.path();
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_file() {
            if entry.file_name() == "SKILL.md" {
                out.push(path);
            }
        } else if ft.is_dir() && depth < max_depth {
            let name = entry.file_name();
            let name_str = name.to_string_lossy();
            if matches!(name_str.as_ref(), ".git" | "node_modules" | "target") {
                continue;
            }
            subdirs.push(path);
        }
    }

    subdirs.sort();
    for sub in subdirs {
        collect_skill_files(&sub, depth + 1, max_depth, out);
    }
}

/// Parse a `SKILL.md` file with optional YAML frontmatter (`--- ... ---`).
pub fn parse_skill_file(path: &Path, raw: &str) -> Option<SkillEntry> {
    let (fm_name, fm_desc, body) = parse_skill_frontmatter(raw);
    let dir = path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));

    let name = fm_name
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            dir.file_name()
                .and_then(|n| n.to_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
        })?;

    let description = fm_desc
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| first_body_summary(&body));

    Some(SkillEntry {
        name,
        description,
        path: path.to_path_buf(),
        dir,
        body,
    })
}

fn first_body_summary(body: &str) -> String {
    for line in body.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        return trimmed.chars().take(200).collect();
    }
    String::new()
}

/// Parse YAML frontmatter (`name` and `description`) plus markdown body without external YAML crates.
///
/// Supports single-line quoted/unquoted values, folded (`>`, `>-`, `>+`) and literal (`|`, `|-`, `|+`)
/// block scalars, and indented multiline plain continuations.
pub fn parse_skill_frontmatter(raw: &str) -> (Option<String>, Option<String>, String) {
    let normalized = raw.strip_prefix('\u{feff}').unwrap_or(raw).replace("\r\n", "\n");
    let lines: Vec<&str> = normalized.split('\n').collect();

    if lines.first().map(|l| l.trim()) != Some("---") {
        return (None, None, normalized.trim_start_matches('\n').to_string());
    }

    let mut close_idx = None;
    for (idx, line) in lines.iter().enumerate().skip(1) {
        let t = line.trim();
        if t == "---" || t == "..." {
            close_idx = Some(idx);
            break;
        }
    }

    let Some(end_idx) = close_idx else {
        return (None, None, normalized.trim_start_matches('\n').to_string());
    };

    let fm_lines = &lines[1..end_idx];
    let body = lines[end_idx + 1..]
        .join("\n")
        .trim_start_matches('\n')
        .to_string();

    let mut name: Option<String> = None;
    let mut description: Option<String> = None;

    let mut i = 0;
    while i < fm_lines.len() {
        let line = fm_lines[i];
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            i += 1;
            continue;
        }
        let indent = leading_spaces(line);
        if indent > 0 {
            i += 1;
            continue;
        }
        let Some((raw_key, raw_rest)) = line.split_once(':') else {
            i += 1;
            continue;
        };
        let key = raw_key.trim();
        let rest = raw_rest.trim();

        let (value, next_i) = parse_yaml_scalar(rest, fm_lines, i + 1);
        match key {
            "name" => name = Some(value),
            "description" => description = Some(value),
            _ => {}
        }
        i = next_i;
    }

    (name, description, body)
}

fn leading_spaces(s: &str) -> usize {
    s.bytes().take_while(|&b| b == b' ' || b == b'\t').count()
}

fn parse_yaml_scalar(rest: &str, lines: &[&str], start_idx: usize) -> (String, usize) {
    // Handle block scalar headers: `|`, `|-`, `|+`, `>`, `>-`, `>+` (optionally with indent digit).
    if let Some(first) = rest.chars().next()
        && (first == '|' || first == '>')
            && rest[1..]
                .chars()
                .all(|c| matches!(c, '-' | '+' | '0'..='9' | ' '))
        {
            let folded = first == '>';
            let chomp = if rest.contains('-') {
                Chomp::Strip
            } else if rest.contains('+') {
                Chomp::Keep
            } else {
                Chomp::Clip
            };
            return read_block_scalar(lines, start_idx, folded, chomp);
        }

    // Empty inline value might be followed by indented continuation lines.
    if rest.is_empty() {
        let mut parts = Vec::new();
        let mut idx = start_idx;
        while idx < lines.len() {
            let line = lines[idx];
            if line.trim().is_empty() {
                idx += 1;
                continue;
            }
            if leading_spaces(line) == 0 {
                break;
            }
            parts.push(line.trim());
            idx += 1;
        }
        return (parts.join(" "), idx);
    }

    // Single-line quoted string.
    if (rest.starts_with('"') && rest.ends_with('"') && rest.len() >= 2)
        || (rest.starts_with('\'') && rest.ends_with('\'') && rest.len() >= 2)
    {
        return (unquote_yaml(rest), start_idx);
    }

    // Plain scalar with optional indented continuation lines.
    let mut parts = vec![rest.to_string()];
    let mut idx = start_idx;
    while idx < lines.len() {
        let line = lines[idx];
        let trimmed = line.trim();
        if trimmed.is_empty() {
            idx += 1;
            continue;
        }
        if leading_spaces(line) == 0 {
            break;
        }
        parts.push(trimmed.to_string());
        idx += 1;
    }
    (parts.join(" "), idx)
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum Chomp {
    Strip,
    Clip,
    Keep,
}

fn read_block_scalar(
    lines: &[&str],
    start_idx: usize,
    folded: bool,
    chomp: Chomp,
) -> (String, usize) {
    let mut block_lines: Vec<String> = Vec::new();
    let mut block_indent: Option<usize> = None;
    let mut idx = start_idx;

    while idx < lines.len() {
        let line = lines[idx];
        if line.trim().is_empty() {
            block_lines.push(String::new());
            idx += 1;
            continue;
        }
        let ind = leading_spaces(line);
        if ind == 0 {
            break;
        }
        let base = *block_indent.get_or_insert(ind);
        let strip = base.min(ind);
        block_lines.push(line[strip..].to_string());
        idx += 1;
    }

    // Trim trailing empty lines according to chomp mode.
    let mut trailing_empty = 0usize;
    while block_lines.last().is_some_and(|l| l.is_empty()) {
        block_lines.pop();
        trailing_empty += 1;
    }

    let mut out = if folded {
        fold_yaml_lines(&block_lines)
    } else {
        block_lines.join("\n")
    };

    match chomp {
        Chomp::Strip => {}
        Chomp::Clip => {
            if !out.is_empty() && trailing_empty > 0 {
                // Keep clean trimmed scalar for prompt/catalog display.
            }
        }
        Chomp::Keep => {
            for _ in 0..trailing_empty {
                out.push('\n');
            }
        }
    }

    (out, idx)
}

fn fold_yaml_lines(lines: &[String]) -> String {
    let mut out = String::new();
    let mut prev_blank = false;
    for (i, line) in lines.iter().enumerate() {
        if line.is_empty() {
            if !out.is_empty() {
                out.push('\n');
            }
            prev_blank = true;
            continue;
        }
        if i > 0 && !out.is_empty() && !prev_blank {
            out.push(' ');
        }
        out.push_str(line);
        prev_blank = false;
    }
    out
}

fn unquote_yaml(s: &str) -> String {
    if s.starts_with('\'') && s.ends_with('\'') && s.len() >= 2 {
        return s[1..s.len() - 1].replace("''", "'");
    }
    if s.starts_with('"') && s.ends_with('"') && s.len() >= 2 {
        let inner = &s[1..s.len() - 1];
        let mut out = String::with_capacity(inner.len());
        let mut chars = inner.chars();
        while let Some(c) = chars.next() {
            if c == '\\' {
                match chars.next() {
                    Some('n') => out.push('\n'),
                    Some('r') => out.push('\r'),
                    Some('t') => out.push('\t'),
                    Some('"') => out.push('"'),
                    Some('\\') => out.push('\\'),
                    Some(other) => {
                        out.push('\\');
                        out.push(other);
                    }
                    None => out.push('\\'),
                }
            } else {
                out.push(c);
            }
        }
        return out;
    }
    s.to_string()
}

/// System prompt section listing discovered skills inside `<available_skills>`.
pub struct SkillsPromptSection {
    catalog: Arc<SkillsCatalog>,
}

impl SkillsPromptSection {
    pub fn new(catalog: Arc<SkillsCatalog>) -> Self {
        Self { catalog }
    }
}

impl PromptSection for SkillsPromptSection {
    fn id(&self) -> &str {
        "skills_catalog"
    }

    fn order(&self) -> i32 {
        40
    }

    fn render(&self, _ctx: &ToolContext) -> Option<String> {
        if self.catalog.is_empty() {
            return None;
        }
        let mut lines = Vec::with_capacity(self.catalog.len() + 3);
        lines.push("<available_skills>".to_string());
        lines.push(
            "Call the `skill` tool with `{\"name\": \"<skill-name>\"}` to load a skill's full instructions before following it."
                .to_string(),
        );
        for entry in self.catalog.entries() {
            if entry.description.is_empty() {
                lines.push(format!("- {}", entry.name));
            } else {
                lines.push(format!("- {}: {}", entry.name, entry.description));
            }
        }
        lines.push("</available_skills>".to_string());
        Some(lines.join("\n"))
    }
}

/// Model-facing tool (`skill`) that loads a discovered skill's full `SKILL.md` body and directory.
pub struct SkillTool {
    catalog: Arc<SkillsCatalog>,
}

impl SkillTool {
    pub fn new(catalog: Arc<SkillsCatalog>) -> Self {
        Self { catalog }
    }
}

#[async_trait]
impl Tool for SkillTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "skill".to_string(),
            description: "Load the full SKILL.md instructions and base directory path for a named skill from `<available_skills>`."
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Name of the skill to load."
                    }
                },
                "required": ["name"]
            }),
        }
    }

    async fn execute(&self, _ctx: &ToolContext, args: Value) -> Result<ToolResult> {
        let name = args
            .get("name")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .unwrap_or("");

        if name.is_empty() {
            return Ok(ToolResult {
                call_id: String::new(),
                name: "skill".to_string(),
                content: "Missing required `name` argument.".to_string(),
                is_error: true,
                metadata: None,
            });
        }

        if let Some(entry) = self.catalog.get(name) {
            let body = std::fs::read_to_string(&entry.path)
                .ok()
                .map(|raw| parse_skill_frontmatter(&raw).2)
                .unwrap_or_else(|| entry.body.clone());

            let content = format!(
                "# Skill: {}\nDirectory: {}\n\n{}",
                entry.name,
                entry.dir.display(),
                body
            );
            return Ok(ToolResult {
                call_id: String::new(),
                name: "skill".to_string(),
                content,
                is_error: false,
                metadata: Some(json!({
                    "name": entry.name,
                    "path": entry.path.to_string_lossy(),
                    "dir": entry.dir.to_string_lossy(),
                })),
            });
        }

        let available: Vec<&str> = self
            .catalog
            .entries()
            .iter()
            .map(|e| e.name.as_str())
            .collect();
        let message = if available.is_empty() {
            format!("Skill `{name}` not found. No skills are currently available.")
        } else {
            format!(
                "Skill `{name}` not found. Available skills: {}",
                available.join(", ")
            )
        };
        Ok(ToolResult {
            call_id: String::new(),
            name: "skill".to_string(),
            content: message,
            is_error: true,
            metadata: Some(json!({ "available": available })),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::bail;
    use rl_llm::{CompletionRequest, CompletionResponse, LlmClient};
    use rl_sandbox::LocalBackend;
    use std::collections::HashMap;
    use tempfile::tempdir;

    struct DummyLlm;

    #[async_trait]
    impl LlmClient for DummyLlm {
        async fn complete(&self, _req: &CompletionRequest) -> Result<CompletionResponse> {
            bail!("unused in unit test")
        }
    }

    fn make_ctx(dir: &Path) -> ToolContext {
        ToolContext {
            session_id: "skills-test".to_string(),
            cwd: dir.to_path_buf(),
            scratch_dir: dir.to_path_buf(),
            step: 1,
            delegation_depth: 0,
            max_delegation_depth: 2,
            backend: Arc::new(LocalBackend),
            llm: Arc::new(DummyLlm),
            model: "test-model".to_string(),
            env: HashMap::new(),
        }
    }

    #[test]
    fn parses_single_line_folded_and_literal_frontmatter() {
        let folded = "---\nname: \"folded-skill\"\ndescription: >\n  First line of\n  folded description.\n\n  Second paragraph.\n---\n# Body\nHello world\n";
        let (name, desc, body) = parse_skill_frontmatter(folded);
        assert_eq!(name.as_deref(), Some("folded-skill"));
        assert_eq!(
            desc.as_deref(),
            Some("First line of folded description.\nSecond paragraph.")
        );
        assert_eq!(body, "# Body\nHello world\n");

        let literal = "---\nname: 'literal-skill'\ndescription: |-\n  line one\n  line two\n---\nInstructions here";
        let (name2, desc2, body2) = parse_skill_frontmatter(literal);
        assert_eq!(name2.as_deref(), Some("literal-skill"));
        assert_eq!(desc2.as_deref(), Some("line one\nline two"));
        assert_eq!(body2, "Instructions here");
    }

    #[tokio::test]
    async fn discovers_renders_prompt_and_loads_skills() {
        let root = tempdir().unwrap();

        let s1_dir = root.path().join("rust-review");
        std::fs::create_dir_all(&s1_dir).unwrap();
        std::fs::write(
            s1_dir.join("SKILL.md"),
            "---\nname: rust-review\ndescription: Audit Rust crates for safety and perf.\n---\nRun clippy and check unsafe blocks.",
        )
        .unwrap();

        let s2_dir = root.path().join("group").join("nested").join("deep-skill");
        std::fs::create_dir_all(&s2_dir).unwrap();
        std::fs::write(
            s2_dir.join("SKILL.md"),
            "---\nname: deep-skill\ndescription: >\n  Discovered at\n  depth 3.\n---\nDeep instructions.",
        )
        .unwrap();

        // Depth 4 must be ignored.
        let too_deep = root.path().join("a").join("b").join("c").join("d");
        std::fs::create_dir_all(&too_deep).unwrap();
        std::fs::write(
            too_deep.join("SKILL.md"),
            "---\nname: too-deep\ndescription: Should not be scanned.\n---\nIgnored.",
        )
        .unwrap();

        let catalog = Arc::new(SkillsCatalog::discover(&SkillsConfig {
            roots: vec![root.path().to_path_buf()],
        }));
        assert_eq!(catalog.len(), 2);
        assert!(catalog.get("too-deep").is_none());

        let ctx = make_ctx(root.path());
        let section = SkillsPromptSection::new(catalog.clone());
        assert_eq!(section.order(), 40);
        let rendered = section.render(&ctx).expect("should render catalog");
        assert!(rendered.contains("<available_skills>"));
        assert!(rendered.contains("rust-review: Audit Rust crates for safety and perf."));
        assert!(rendered.contains("deep-skill: Discovered at depth 3."));
        assert!(rendered.contains("</available_skills>"));

        // Empty catalog renders None.
        let empty_section = SkillsPromptSection::new(Arc::new(SkillsCatalog::default()));
        assert!(empty_section.render(&ctx).is_none());

        let tool = SkillTool::new(catalog);
        let loaded = tool
            .execute(&ctx, json!({ "name": "rust-review" }))
            .await
            .unwrap();
        assert!(!loaded.is_error);
        assert!(loaded.content.contains("Run clippy and check unsafe blocks."));
        assert!(loaded.content.contains(&s1_dir.display().to_string()));

        let missing = tool
            .execute(&ctx, json!({ "name": "nonexistent" }))
            .await
            .unwrap();
        assert!(missing.is_error);
        assert!(missing.content.contains("rust-review"));
        assert!(missing.content.contains("deep-skill"));
    }
}
