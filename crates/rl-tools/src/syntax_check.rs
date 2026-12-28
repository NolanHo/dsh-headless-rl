//! Zero-LSP sub-millisecond syntax diagnostics for edited workspace files.
//!
//! Uses in-process `tree-sitter` parsers (Python, Rust, Go, JavaScript, TypeScript/TSX,
//! C, C++) and `serde_json` to report concrete syntax errors immediately inside `edit`,
//! `write`, and `apply_patch` tool results with zero subprocesses and zero output on clean files.

use std::collections::HashSet;
use std::path::Path;

const MAX_CHECK_BYTES: usize = 1024 * 1024;
const MAX_ERRORS_REPORTED: usize = 5;

/// Return a concise `<syntax_diagnostics>` block if `content` has syntax errors for its
/// file extension, or `None` when the file is syntactically clean or unsupported.
pub fn check_syntax(path: &Path, content: &str) -> Option<String> {
    if content.is_empty() || content.len() > MAX_CHECK_BYTES {
        return None;
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())?;

    if ext == "json" {
        return check_json(path, content);
    }

    let language = match ext.as_str() {
        "py" | "pyi" => tree_sitter_python::LANGUAGE.into(),
        "rs" => tree_sitter_rust::LANGUAGE.into(),
        "go" => tree_sitter_go::LANGUAGE.into(),
        "js" | "mjs" | "cjs" | "jsx" => tree_sitter_javascript::LANGUAGE.into(),
        "ts" | "mts" | "cts" => tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into(),
        "tsx" => tree_sitter_typescript::LANGUAGE_TSX.into(),
        "c" | "h" => tree_sitter_c::LANGUAGE.into(),
        "cc" | "cpp" | "cxx" | "hpp" | "hxx" | "hh" => tree_sitter_cpp::LANGUAGE.into(),
        _ => return None,
    };

    check_tree_sitter(path, content, language)
}

fn check_json(path: &Path, content: &str) -> Option<String> {
    match serde_json::from_str::<serde_json::Value>(content) {
        Ok(_) => None,
        Err(err) => Some(format!(
            "<syntax_diagnostics file=\"{}\">\n- line {}:{}: JSON syntax error: {}\n</syntax_diagnostics>",
            path.display(),
            err.line(),
            err.column(),
            err
        )),
    }
}

fn check_tree_sitter(
    path: &Path,
    content: &str,
    language: tree_sitter::Language,
) -> Option<String> {
    let mut parser = tree_sitter::Parser::new();
    parser.set_language(&language).ok()?;
    let tree = parser.parse(content, None)?;
    let root = tree.root_node();
    if !root.has_error() {
        return None;
    }

    let lines: Vec<&str> = content.lines().collect();
    let mut findings: Vec<String> = Vec::new();
    let mut seen_lines: HashSet<usize> = HashSet::new();
    collect_errors(root, &lines, &mut seen_lines, &mut findings);

    if findings.is_empty() {
        return None;
    }
    Some(format!(
        "<syntax_diagnostics file=\"{}\">\n{}\n</syntax_diagnostics>",
        path.display(),
        findings.join("\n")
    ))
}

fn collect_errors(
    node: tree_sitter::Node<'_>,
    lines: &[&str],
    seen_lines: &mut HashSet<usize>,
    findings: &mut Vec<String>,
) {
    if findings.len() >= MAX_ERRORS_REPORTED || !node.has_error() {
        return;
    }

    if node.is_error() || node.is_missing() {
        let pos = node.start_position();
        let line_no = pos.row + 1;
        let col_no = pos.column + 1;
        if seen_lines.insert(line_no) {
            let snippet = lines
                .get(pos.row)
                .map(|l| l.trim())
                .unwrap_or("");
            let preview = if snippet.len() > 100 {
                let mut cut = 100;
                while cut > 0 && !snippet.is_char_boundary(cut) {
                    cut -= 1;
                }
                format!("{}...", &snippet[..cut])
            } else {
                snippet.to_string()
            };
            let kind = if node.is_missing() {
                format!("missing `{}`", node.kind())
            } else {
                "syntax error".to_string()
            };
            findings.push(format!("- line {line_no}:{col_no}: {kind} near `{preview}`"));
        }
        return;
    }

    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        if findings.len() >= MAX_ERRORS_REPORTED {
            break;
        }
        if child.has_error() {
            collect_errors(child, lines, seen_lines, findings);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_files_emit_zero_diagnostics() {
        assert_eq!(check_syntax(Path::new("a.py"), "def foo(x):\n    return x + 1\n"), None);
        assert_eq!(check_syntax(Path::new("a.rs"), "pub fn foo(x: i32) -> i32 { x + 1 }\n"), None);
        assert_eq!(check_syntax(Path::new("a.ts"), "export const x: number = 42;\n"), None);
        assert_eq!(check_syntax(Path::new("a.json"), "{\"ok\": true}\n"), None);
        assert_eq!(check_syntax(Path::new("a.txt"), "not code {{{{"), None);
    }

    #[test]
    fn broken_python_rust_ts_json_emit_concise_line_diagnostics() {
        let py = check_syntax(Path::new("bad.py"), "def foo(x:\n    return x\n").unwrap();
        assert!(py.contains("line 1:"));
        assert!(py.contains("<syntax_diagnostics"));

        let rs = check_syntax(Path::new("bad.rs"), "fn main() {\n    let x = ;\n}\n").unwrap();
        assert!(rs.contains("line 2:"));

        let ts = check_syntax(Path::new("bad.ts"), "export function f(a: number { return a; }\n").unwrap();
        assert!(ts.contains("line 1:"));

        let js = check_syntax(Path::new("bad.json"), "{\"a\": 1,}\n").unwrap();
        assert!(js.contains("JSON syntax error"));
    }
}
