//! Native Rust `tree-sitter` AST structure tool (`code_structure`).
//!
//! Extracts functions, methods, structs, enums, traits, impls, classes, interfaces,
//! and type aliases across Rust, Python, TypeScript/TSX, JavaScript, Go, C, and C++.

use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use async_trait::async_trait;
use rl_core::{Tool, ToolContext};
use rl_protocol::{ToolDefinition, ToolResult};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tree_sitter::{Language, Node, Parser};

/// A single structural symbol extracted from an AST.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CodeSymbol {
    pub kind: String,
    pub name: String,
    pub start_line: usize,
    pub end_line: usize,
    pub signature: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LangKind {
    Rust,
    Python,
    TypeScript,
    Tsx,
    JavaScript,
    Go,
    C,
    Cpp,
}

impl LangKind {
    fn from_path(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?.to_ascii_lowercase();
        match ext.as_str() {
            "rs" => Some(Self::Rust),
            "py" => Some(Self::Python),
            "ts" => Some(Self::TypeScript),
            "tsx" => Some(Self::Tsx),
            "js" | "jsx" | "mjs" | "cjs" => Some(Self::JavaScript),
            "go" => Some(Self::Go),
            "c" | "h" => Some(Self::C),
            "cc" | "cpp" | "hpp" => Some(Self::Cpp),
            _ => None,
        }
    }

    fn language(self) -> Language {
        match self {
            Self::Rust => tree_sitter_rust::LANGUAGE.into(),
            Self::Python => tree_sitter_python::LANGUAGE.into(),
            Self::TypeScript => tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into(),
            Self::Tsx => tree_sitter_typescript::LANGUAGE_TSX.into(),
            Self::JavaScript => tree_sitter_javascript::LANGUAGE.into(),
            Self::Go => tree_sitter_go::LANGUAGE.into(),
            Self::C => tree_sitter_c::LANGUAGE.into(),
            Self::Cpp => tree_sitter_cpp::LANGUAGE.into(),
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Rust => "rust",
            Self::Python => "python",
            Self::TypeScript => "typescript",
            Self::Tsx => "tsx",
            Self::JavaScript => "javascript",
            Self::Go => "go",
            Self::C => "c",
            Self::Cpp => "cpp",
        }
    }
}

/// Model-facing native `tree-sitter` outline & symbol inspection tool.
#[derive(Debug, Default, Clone)]
pub struct CodeStructureTool;

impl CodeStructureTool {
    pub fn new() -> Self {
        Self
    }

    /// Parse `source` for the language inferred from `path` and extract structural symbols.
    pub fn extract_symbols(path: &Path, source: &str) -> Result<(String, Vec<CodeSymbol>)> {
        let Some(lang_kind) = LangKind::from_path(path) else {
            bail!(
                "Unsupported file extension for code_structure: {:?}",
                path.extension().and_then(|e| e.to_str()).unwrap_or("")
            );
        };
        let mut parser = Parser::new();
        parser.set_language(&lang_kind.language())?;
        let Some(tree) = parser.parse(source, None) else {
            bail!("tree-sitter failed to parse {:?}", path);
        };
        let mut out = Vec::new();
        walk_node(tree.root_node(), source, lang_kind, false, &mut out);
        Ok((lang_kind.label().to_string(), out))
    }
}

fn node_text<'a>(node: Node<'_>, src: &'a str) -> &'a str {
    node.utf8_text(src.as_bytes()).unwrap_or("").trim()
}

fn first_line_signature(node: Node<'_>, src: &str) -> String {
    let raw = node_text(node, src);
    let line = raw
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("");
    let capped: String = line.chars().take(160).collect();
    if line.chars().count() > 160 {
        format!("{capped}...")
    } else {
        capped
    }
}

fn make_symbol(kind: &str, name: impl Into<String>, node: Node<'_>, src: &str) -> CodeSymbol {
    CodeSymbol {
        kind: kind.to_string(),
        name: name.into(),
        start_line: node.start_position().row + 1,
        end_line: node.end_position().row + 1,
        signature: first_line_signature(node, src),
    }
}

fn walk_children(
    node: Node<'_>,
    src: &str,
    lang: LangKind,
    in_container: bool,
    out: &mut Vec<CodeSymbol>,
) {
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        walk_node(child, src, lang, in_container, out);
    }
}

fn walk_node(
    node: Node<'_>,
    src: &str,
    lang: LangKind,
    in_container: bool,
    out: &mut Vec<CodeSymbol>,
) {
    match lang {
        LangKind::Rust => walk_rust(node, src, in_container, out),
        LangKind::Python => walk_python(node, src, in_container, out),
        LangKind::TypeScript | LangKind::Tsx | LangKind::JavaScript => {
            walk_ts_js(node, src, lang, in_container, out)
        }
        LangKind::Go => walk_go(node, src, out),
        LangKind::C | LangKind::Cpp => walk_c_cpp(node, src, lang, in_container, out),
    }
}

fn walk_rust(node: Node<'_>, src: &str, in_container: bool, out: &mut Vec<CodeSymbol>) {
    match node.kind() {
        "function_item" | "function_signature_item" => {
            if let Some(name_node) = node.child_by_field_name("name") {
                let kind = if in_container { "method" } else { "function" };
                out.push(make_symbol(kind, node_text(name_node, src), node, src));
            }
        }
        "struct_item" => {
            if let Some(name_node) = node.child_by_field_name("name") {
                out.push(make_symbol("struct", node_text(name_node, src), node, src));
            }
        }
        "enum_item" => {
            if let Some(name_node) = node.child_by_field_name("name") {
                out.push(make_symbol("enum", node_text(name_node, src), node, src));
            }
        }
        "trait_item" => {
            if let Some(name_node) = node.child_by_field_name("name") {
                out.push(make_symbol("trait", node_text(name_node, src), node, src));
            }
            if let Some(body) = node.child_by_field_name("body") {
                walk_children(body, src, LangKind::Rust, true, out);
            }
        }
        "impl_item" => {
            let target = node
                .child_by_field_name("type")
                .map(|n| node_text(n, src))
                .unwrap_or("unknown");
            let name = match node.child_by_field_name("trait") {
                Some(tr) => format!("{} for {target}", node_text(tr, src)),
                None => target.to_string(),
            };
            out.push(make_symbol("impl", name, node, src));
            if let Some(body) = node.child_by_field_name("body") {
                walk_children(body, src, LangKind::Rust, true, out);
            }
        }
        "type_item" => {
            if let Some(name_node) = node.child_by_field_name("name") {
                out.push(make_symbol("type_alias", node_text(name_node, src), node, src));
            }
        }
        "mod_item" => {
            if let Some(body) = node.child_by_field_name("body") {
                walk_children(body, src, LangKind::Rust, false, out);
            }
        }
        _ => walk_children(node, src, LangKind::Rust, in_container, out),
    }
}

fn walk_python(node: Node<'_>, src: &str, in_class: bool, out: &mut Vec<CodeSymbol>) {
    match node.kind() {
        "class_definition" => {
            if let Some(name_node) = node.child_by_field_name("name") {
                out.push(make_symbol("class", node_text(name_node, src), node, src));
            }
            if let Some(body) = node.child_by_field_name("body") {
                walk_children(body, src, LangKind::Python, true, out);
            }
        }
        "function_definition" => {
            if let Some(name_node) = node.child_by_field_name("name") {
                let kind = if in_class { "method" } else { "function" };
                out.push(make_symbol(kind, node_text(name_node, src), node, src));
            }
        }
        _ => walk_children(node, src, LangKind::Python, in_class, out),
    }
}

fn walk_ts_js(
    node: Node<'_>,
    src: &str,
    lang: LangKind,
    in_container: bool,
    out: &mut Vec<CodeSymbol>,
) {
    match node.kind() {
        "function_declaration" | "generator_function_declaration" | "function_signature" => {
            if let Some(name_node) = node.child_by_field_name("name") {
                out.push(make_symbol("function", node_text(name_node, src), node, src));
            }
        }
        "method_definition" | "method_signature" | "abstract_method_signature" => {
            if let Some(name_node) = node.child_by_field_name("name") {
                out.push(make_symbol("method", node_text(name_node, src), node, src));
            }
        }
        "class_declaration" | "abstract_class_declaration" => {
            if let Some(name_node) = node.child_by_field_name("name") {
                out.push(make_symbol("class", node_text(name_node, src), node, src));
            }
            if let Some(body) = node.child_by_field_name("body") {
                walk_children(body, src, lang, true, out);
            }
        }
        "interface_declaration" => {
            if let Some(name_node) = node.child_by_field_name("name") {
                out.push(make_symbol("interface", node_text(name_node, src), node, src));
            }
            if let Some(body) = node.child_by_field_name("body") {
                walk_children(body, src, lang, true, out);
            }
        }
        "type_alias_declaration" => {
            if let Some(name_node) = node.child_by_field_name("name") {
                out.push(make_symbol("type_alias", node_text(name_node, src), node, src));
            }
        }
        "enum_declaration" => {
            if let Some(name_node) = node.child_by_field_name("name") {
                out.push(make_symbol("enum", node_text(name_node, src), node, src));
            }
        }
        "lexical_declaration" | "variable_declaration" => {
            let mut cursor = node.walk();
            for child in node.children(&mut cursor) {
                if child.kind() == "variable_declarator" {
                    let is_fn_val = child.child_by_field_name("value").is_some_and(|v| {
                        matches!(v.kind(), "arrow_function" | "function_expression" | "function")
                    });
                    if is_fn_val
                        && let Some(name_node) = child.child_by_field_name("name") {
                            out.push(make_symbol("function", node_text(name_node, src), node, src));
                        }
                }
            }
        }
        _ => walk_children(node, src, lang, in_container, out),
    }
}

fn walk_go(node: Node<'_>, src: &str, out: &mut Vec<CodeSymbol>) {
    match node.kind() {
        "function_declaration" => {
            if let Some(name_node) = node.child_by_field_name("name") {
                out.push(make_symbol("function", node_text(name_node, src), node, src));
            }
        }
        "method_declaration" => {
            if let Some(name_node) = node.child_by_field_name("name") {
                out.push(make_symbol("method", node_text(name_node, src), node, src));
            }
        }
        "type_spec" => {
            if let Some(name_node) = node.child_by_field_name("name") {
                let kind = match node.child_by_field_name("type").map(|t| t.kind()) {
                    Some("struct_type") => "struct",
                    Some("interface_type") => "interface",
                    _ => "type_alias",
                };
                out.push(make_symbol(kind, node_text(name_node, src), node, src));
            }
        }
        _ => walk_children(node, src, LangKind::Go, false, out),
    }
}

fn extract_c_declarator_name(node: Node<'_>, src: &str) -> Option<String> {
    match node.kind() {
        "identifier" | "field_identifier" | "type_identifier" | "qualified_identifier"
        | "destructor_name" | "operator_name" => Some(node_text(node, src).to_string()),
        _ => {
            if let Some(inner) = node.child_by_field_name("declarator") {
                return extract_c_declarator_name(inner, src);
            }
            let mut cursor = node.walk();
            for child in node.children(&mut cursor) {
                if let Some(found) = extract_c_declarator_name(child, src) {
                    return Some(found);
                }
            }
            None
        }
    }
}

fn walk_c_cpp(
    node: Node<'_>,
    src: &str,
    lang: LangKind,
    in_container: bool,
    out: &mut Vec<CodeSymbol>,
) {
    match node.kind() {
        "function_definition" => {
            let name = node
                .child_by_field_name("declarator")
                .and_then(|d| extract_c_declarator_name(d, src))
                .unwrap_or_else(|| "anonymous".to_string());
            let kind = if in_container { "method" } else { "function" };
            out.push(make_symbol(kind, name, node, src));
        }
        "struct_specifier" => {
            if let Some(body) = node.child_by_field_name("body") {
                if let Some(name_node) = node.child_by_field_name("name") {
                    out.push(make_symbol("struct", node_text(name_node, src), node, src));
                }
                walk_children(body, src, lang, true, out);
            }
        }
        "class_specifier" => {
            if let Some(body) = node.child_by_field_name("body") {
                if let Some(name_node) = node.child_by_field_name("name") {
                    out.push(make_symbol("class", node_text(name_node, src), node, src));
                }
                walk_children(body, src, lang, true, out);
            }
        }
        "enum_specifier" => {
            if node.child_by_field_name("body").is_some()
                && let Some(name_node) = node.child_by_field_name("name") {
                    out.push(make_symbol("enum", node_text(name_node, src), node, src));
                }
        }
        "type_definition" => {
            if let Some(decl) = node.child_by_field_name("declarator")
                && let Some(name) = extract_c_declarator_name(decl, src) {
                    out.push(make_symbol("type_alias", name, node, src));
                }
        }
        "alias_declaration" => {
            if let Some(name_node) = node.child_by_field_name("name") {
                out.push(make_symbol("type_alias", node_text(name_node, src), node, src));
            }
        }
        _ => walk_children(node, src, lang, in_container, out),
    }
}

fn extract_line_slice(source: &str, start_line: usize, end_line: usize, max_lines: usize) -> String {
    let lines: Vec<&str> = source.lines().collect();
    let s = start_line.saturating_sub(1).min(lines.len());
    let e = end_line.min(lines.len());
    let capped_end = e.min(s.saturating_add(max_lines));
    let mut out = String::new();
    for (offset, line) in lines[s..capped_end].iter().enumerate() {
        out.push_str(&format!("{:>4} | {line}\n", s + offset + 1));
    }
    if capped_end < e {
        out.push_str(&format!("... [{} more lines truncated]\n", e - capped_end));
    }
    out
}

#[async_trait]
impl Tool for CodeStructureTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "code_structure".to_string(),
            description: "Inspect source file AST structure (outline or symbol lookup) using native tree-sitter for Rust, Python, TypeScript/JavaScript, Go, C, and C++.".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to source file (relative to workspace cwd or absolute)."
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["outline", "symbol"],
                        "description": "Extraction mode: 'outline' lists symbols; 'symbol' filters by name and includes line snippets."
                    },
                    "symbol": {
                        "type": "string",
                        "description": "Target symbol name (exact or substring match) when mode is 'symbol'."
                    },
                    "max_items": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Maximum number of symbols to return (default: 150)."
                    }
                },
                "required": ["path"]
            }),
        }
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> Result<ToolResult> {
        let Some(path_str) = args.get("path").and_then(|v| v.as_str()) else {
            return Ok(ToolResult {
                call_id: String::new(),
                name: "code_structure".into(),
                content: "Missing required argument `path`.".into(),
                is_error: true,
                metadata: None,
            });
        };

        let mode = args
            .get("mode")
            .and_then(|v| v.as_str())
            .unwrap_or("outline");
        let max_items = args
            .get("max_items")
            .and_then(|v| v.as_u64())
            .unwrap_or(150)
            .max(1) as usize;

        let full_path = if Path::new(path_str).is_absolute() {
            PathBuf::from(path_str)
        } else {
            ctx.cwd.join(path_str)
        };

        let bytes = match ctx.backend.read_file(&full_path).await {
            Ok(b) => b,
            Err(e) => {
                return Ok(ToolResult {
                    call_id: String::new(),
                    name: "code_structure".into(),
                    content: format!("Failed to read `{path_str}`: {e}"),
                    is_error: true,
                    metadata: None,
                });
            }
        };
        let source = String::from_utf8_lossy(&bytes);

        let (language, mut symbols) = match Self::extract_symbols(&full_path, &source) {
            Ok(res) => res,
            Err(e) => {
                return Ok(ToolResult {
                    call_id: String::new(),
                    name: "code_structure".into(),
                    content: e.to_string(),
                    is_error: true,
                    metadata: None,
                });
            }
        };

        if mode == "symbol" {
            let Some(query) = args
                .get("symbol")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                return Ok(ToolResult {
                    call_id: String::new(),
                    name: "code_structure".into(),
                    content: "Mode `symbol` requires a non-empty `symbol` argument.".into(),
                    is_error: true,
                    metadata: None,
                });
            };
            let query_lower = query.to_ascii_lowercase();
            symbols.retain(|s| s.name.to_ascii_lowercase().contains(&query_lower));
            symbols.sort_by_key(|s| if s.name == query { 0u8 } else { 1u8 });
        } else if mode != "outline" {
            return Ok(ToolResult {
                call_id: String::new(),
                name: "code_structure".into(),
                content: format!("Invalid mode `{mode}`; expected `outline` or `symbol`."),
                is_error: true,
                metadata: None,
            });
        }

        let total_matched = symbols.len();
        let truncated = total_matched > max_items;
        symbols.truncate(max_items);

        let mut text = format!(
            "File: {path_str} ({language}, {} symbols{})\n",
            symbols.len(),
            if truncated {
                format!(" of {total_matched} matched")
            } else {
                String::new()
            }
        );

        for sym in &symbols {
            text.push_str(&format!(
                "- [{}] {} (L{}-L{}): {}\n",
                sym.kind, sym.name, sym.start_line, sym.end_line, sym.signature
            ));
            if mode == "symbol" {
                text.push_str(&extract_line_slice(&source, sym.start_line, sym.end_line, 80));
            }
        }

        Ok(ToolResult {
            call_id: String::new(),
            name: "code_structure".into(),
            content: text.trim_end().to_string(),
            is_error: false,
            metadata: Some(json!({
                "language": language,
                "totalMatched": total_matched,
                "truncated": truncated,
                "symbols": symbols,
            })),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rl_llm::{CompletionRequest, CompletionResponse, LlmClient};
    use rl_sandbox::LocalBackend;
    use std::collections::HashMap;
    use std::sync::Arc;
    use tempfile::tempdir;

    struct DummyLlm;
    #[async_trait]
    impl LlmClient for DummyLlm {
        async fn complete(&self, _req: &CompletionRequest) -> Result<CompletionResponse> {
            Ok(CompletionResponse::default())
        }
    }

    fn test_ctx(cwd: PathBuf) -> ToolContext {
        ToolContext {
            session_id: "sess-ast".into(),
            cwd: cwd.clone(),
            scratch_dir: cwd,
            step: 1,
            delegation_depth: 0,
            max_delegation_depth: 2,
            backend: Arc::new(LocalBackend),
            llm: Arc::new(DummyLlm),
            model: "test-model".into(),
            env: HashMap::new(),
        }
    }

    #[tokio::test]
    async fn parses_rust_python_and_typescript_structures() {
        let dir = tempdir().unwrap();
        let rs_code = r#"
pub type ItemId = u64;

pub struct Engine {
    count: usize,
}

pub enum Mode {
    Fast,
    Safe,
}

pub trait Runner {
    fn start(&self);
}

impl Runner for Engine {
    fn start(&self) {}
}

pub fn helper(x: i32) -> i32 {
    x + 1
}
"#;
        let py_code = r#"
class Planner:
    def __init__(self, limit: int):
        self.limit = limit

    def plan(self, goal: str) -> str:
        return goal

def run_cli(argv):
    return len(argv)
"#;
        let ts_code = r#"
export interface Config {
    retries: number;
}

export type WorkerId = string;

export class Worker {
    execute(task: string): boolean {
        return task.length > 0;
    }
}

export function bootstrap(cfg: Config): void {}

export const summarize = (items: string[]) => items.join(",");
"#;

        std::fs::write(dir.path().join("sample.rs"), rs_code).unwrap();
        std::fs::write(dir.path().join("sample.py"), py_code).unwrap();
        std::fs::write(dir.path().join("sample.ts"), ts_code).unwrap();

        let tool = CodeStructureTool::new();
        let ctx = test_ctx(dir.path().to_path_buf());

        // Rust outline
        let rs_res = tool
            .execute(&ctx, json!({"path": "sample.rs"}))
            .await
            .unwrap();
        assert!(!rs_res.is_error);
        let rs_syms: Vec<CodeSymbol> =
            serde_json::from_value(rs_res.metadata.unwrap()["symbols"].clone()).unwrap();
        assert!(rs_syms.iter().any(|s| s.kind == "type_alias" && s.name == "ItemId"));
        assert!(rs_syms.iter().any(|s| s.kind == "struct" && s.name == "Engine"));
        assert!(rs_syms.iter().any(|s| s.kind == "enum" && s.name == "Mode"));
        assert!(rs_syms.iter().any(|s| s.kind == "trait" && s.name == "Runner"));
        assert!(rs_syms.iter().any(|s| s.kind == "impl" && s.name == "Runner for Engine"));
        assert!(rs_syms.iter().any(|s| s.kind == "method" && s.name == "start"));
        assert!(rs_syms.iter().any(|s| s.kind == "function" && s.name == "helper"));

        // Python outline + symbol lookup
        let py_res = tool
            .execute(&ctx, json!({"path": "sample.py", "mode": "symbol", "symbol": "plan"}))
            .await
            .unwrap();
        assert!(!py_res.is_error);
        let py_syms: Vec<CodeSymbol> =
            serde_json::from_value(py_res.metadata.unwrap()["symbols"].clone()).unwrap();
        assert!(py_syms.iter().any(|s| s.kind == "class" && s.name == "Planner"));
        assert!(py_syms.iter().any(|s| s.kind == "method" && s.name == "plan"));
        assert!(py_res.content.contains("def plan(self, goal: str)"));

        // TypeScript outline
        let ts_res = tool
            .execute(&ctx, json!({"path": "sample.ts"}))
            .await
            .unwrap();
        assert!(!ts_res.is_error);
        let ts_syms: Vec<CodeSymbol> =
            serde_json::from_value(ts_res.metadata.unwrap()["symbols"].clone()).unwrap();
        assert!(ts_syms.iter().any(|s| s.kind == "interface" && s.name == "Config"));
        assert!(ts_syms.iter().any(|s| s.kind == "type_alias" && s.name == "WorkerId"));
        assert!(ts_syms.iter().any(|s| s.kind == "class" && s.name == "Worker"));
        assert!(ts_syms.iter().any(|s| s.kind == "method" && s.name == "execute"));
        assert!(ts_syms.iter().any(|s| s.kind == "function" && s.name == "bootstrap"));
        assert!(ts_syms.iter().any(|s| s.kind == "function" && s.name == "summarize"));
    }
}
