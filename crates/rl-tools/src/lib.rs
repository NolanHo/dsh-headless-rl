//! Built-in workspace tools for `dsh-headless-rl`:
//! - Shell & background job management (`bash`, `job_output`, `job_list`, `job_kill`)
//! - Filesystem operations (`read`, `write`, `edit`, `apply_patch`)
//! - Gitignore-aware search (`glob`, `grep`)
//! - Structured task tracking (`todo_write`)

pub mod bash;
pub mod fs;
pub mod search;
pub mod syntax_check;
pub mod todo;

use std::sync::Arc;

use rl_core::PluginRegistry;
use serde::{Deserialize, Serialize};

pub use bash::{
    BashTool, JobKillTool, JobListTool, JobManager, JobOutputSnapshot, JobOutputTool, JobStatus,
    JobSummary,
};
pub use fs::{ApplyPatchTool, FsEditTool, FsReadTool, FsWriteTool, line_hash, resolve_path};
pub use search::{GlobTool, GrepTool};
pub use todo::{TodoItem, TodoStore, TodoTool};

fn default_true() -> bool {
    true
}

/// Fine-grained enable/disable toggles for built-in workspace tool groups (for RL ablations).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct BuiltinToolsConfig {
    /// Register `bash`.
    #[serde(default = "default_true")]
    pub enable_bash: bool,
    /// Register background job tools (`job_output`, `job_list`, `job_kill`).
    #[serde(default = "default_true")]
    pub enable_jobs: bool,
    /// Register filesystem tools (`read`, `write`, `edit`).
    #[serde(default = "default_true")]
    pub enable_fs: bool,
    /// Register `apply_patch` (independently toggleable for `edit` vs `apply_patch` ablations).
    #[serde(default = "default_true")]
    pub enable_apply_patch: bool,
    /// Register gitignore-aware search tools (`glob`, `grep`).
    #[serde(default = "default_true")]
    pub enable_search: bool,
    /// Register `todo_write`.
    #[serde(default = "default_true")]
    pub enable_todo: bool,
    /// Opt-in (Wave 15): enable safe 3-tier fuzzy fallback (line-trimmed + indent-normalized,
    /// strict unique match required) in `edit` when exact `old_string` has 0 matches.
    #[serde(default)]
    pub edit_fuzzy: bool,
    /// Opt-in (Wave 15): append sub-ms zero-LSP tree-sitter/JSON syntax diagnostics to
    /// `edit`, `write`, and `apply_patch` responses whenever a modified file has syntax errors.
    #[serde(default)]
    pub edit_syntax_check: bool,
    /// Opt-in (Wave 15): enable OMP-style `LINE:HASH|` anchors in `read` and anchor-based
    /// `start_anchor`/`end_anchor` range replacement in `edit`.
    #[serde(default)]
    pub edit_hashline: bool,
}

impl Default for BuiltinToolsConfig {
    fn default() -> Self {
        Self {
            enable_bash: true,
            enable_jobs: true,
            enable_fs: true,
            enable_apply_patch: true,
            enable_search: true,
            enable_todo: true,
            edit_fuzzy: false,
            edit_syntax_check: false,
            edit_hashline: false,
        }
    }
}

/// Shared handles to stateful built-in tool subsystems so plugins (e.g. compaction)
/// and runtime teardown can inspect todos and manage background jobs.
pub struct BuiltinToolsHandles {
    pub jobs: Arc<JobManager>,
    pub todos: TodoStore,
}

/// Register all built-in tools into `registry` using default configuration.
pub fn register_builtin_tools(registry: &mut PluginRegistry) -> BuiltinToolsHandles {
    register_builtin_tools_with_config(registry, &BuiltinToolsConfig::default())
}

/// Register built-in tool groups selectively according to `cfg` (for RL ablations).
pub fn register_builtin_tools_with_config(
    registry: &mut PluginRegistry,
    cfg: &BuiltinToolsConfig,
) -> BuiltinToolsHandles {
    let jobs = Arc::new(JobManager::new());
    let todos = TodoStore::new();

    if cfg.enable_bash {
        registry.register_tool(Arc::new(BashTool::new(jobs.clone())));
    }
    if cfg.enable_jobs {
        registry.register_tool(Arc::new(JobOutputTool::new(jobs.clone())));
        registry.register_tool(Arc::new(JobListTool::new(jobs.clone())));
        registry.register_tool(Arc::new(JobKillTool::new(jobs.clone())));
    }
    if cfg.enable_fs {
        registry.register_tool(Arc::new(FsReadTool {
            hashline: cfg.edit_hashline,
        }));
        registry.register_tool(Arc::new(FsWriteTool {
            syntax_check: cfg.edit_syntax_check,
        }));
        registry.register_tool(Arc::new(FsEditTool {
            fuzzy: cfg.edit_fuzzy,
            syntax_check: cfg.edit_syntax_check,
            hashline: cfg.edit_hashline,
        }));
    }
    if cfg.enable_apply_patch {
        registry.register_tool(Arc::new(ApplyPatchTool {
            syntax_check: cfg.edit_syntax_check,
        }));
    }
    if cfg.enable_search {
        registry.register_tool(Arc::new(GlobTool));
        registry.register_tool(Arc::new(GrepTool));
    }
    if cfg.enable_todo {
        registry.register_tool(Arc::new(TodoTool::new(todos.clone())));
    }

    BuiltinToolsHandles { jobs, todos }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::path::Path;
    use std::time::Duration;

    use anyhow::bail;
    use async_trait::async_trait;
    use rl_core::{Tool, ToolContext};
    use rl_llm::{CompletionRequest, CompletionResponse, LlmClient};
    use rl_sandbox::LocalBackend;
    use serde_json::json;
    use tempfile::tempdir;

    struct NoopLlm;

    #[async_trait]
    impl LlmClient for NoopLlm {
        async fn complete(&self, _req: &CompletionRequest) -> anyhow::Result<CompletionResponse> {
            bail!("NoopLlm should not be called in tool unit tests")
        }
    }

    fn make_ctx(cwd: &Path, scratch: &Path) -> ToolContext {
        ToolContext {
            session_id: "test-session".to_string(),
            cwd: cwd.to_path_buf(),
            scratch_dir: scratch.to_path_buf(),
            step: 1,
            delegation_depth: 0,
            max_delegation_depth: 2,
            backend: Arc::new(LocalBackend),
            llm: Arc::new(NoopLlm),
            model: "test-model".to_string(),
            env: HashMap::new(),
        }
    }

    #[test]
    fn register_builtin_tools_exposes_all_expected_tools() {
        let mut reg = PluginRegistry::new();
        let _handles = register_builtin_tools(&mut reg);
        let names: Vec<String> = reg
            .tool_definitions()
            .into_iter()
            .map(|d| d.name)
            .collect();
        for expected in [
            "bash",
            "job_output",
            "job_list",
            "job_kill",
            "read",
            "write",
            "edit",
            "apply_patch",
            "glob",
            "grep",
            "todo_write",
        ] {
            assert!(
                names.iter().any(|n| n == expected),
                "missing expected tool {expected} in {names:?}"
            );
        }
        assert_eq!(names.len(), 11);
    }

    #[tokio::test]
    async fn bash_foreground_and_timeout() {
        let dir = tempdir().unwrap();
        let scratch = tempdir().unwrap();
        let ctx = make_ctx(dir.path(), scratch.path());
        let jobs = Arc::new(JobManager::new());
        let bash = BashTool::new(jobs);

        let ok = bash
            .execute(&ctx, json!({ "command": "printf 'hi-there\\n'" }))
            .await
            .unwrap();
        assert!(!ok.is_error);
        assert!(ok.content.contains("hi-there"));
        assert_eq!(ok.metadata.as_ref().unwrap()["exit_code"], 0);

        let fail = bash
            .execute(&ctx, json!({ "command": "echo oops >&2; exit 7" }))
            .await
            .unwrap();
        assert!(fail.is_error);
        assert!(fail.content.contains("oops"));
        assert_eq!(fail.metadata.as_ref().unwrap()["exit_code"], 7);

        let timed_out = bash
            .execute(&ctx, json!({ "command": "sleep 5", "timeout_ms": 150 }))
            .await
            .unwrap();
        assert!(timed_out.is_error);
        assert_eq!(timed_out.metadata.as_ref().unwrap()["timed_out"], true);
    }

    #[tokio::test]
    async fn bash_background_output_list_and_kill() {
        let dir = tempdir().unwrap();
        let scratch = tempdir().unwrap();
        let ctx = make_ctx(dir.path(), scratch.path());
        let jobs = Arc::new(JobManager::new());
        let bash = BashTool::new(jobs.clone());
        let job_out = JobOutputTool::new(jobs.clone());
        let job_list = JobListTool::new(jobs.clone());
        let job_kill = JobKillTool::new(jobs.clone());

        // Short background job that finishes on its own
        let spawned = bash
            .execute(
                &ctx,
                json!({
                    "command": "printf 'line1\\nline2\\nline3\\n'",
                    "background": true
                }),
            )
            .await
            .unwrap();
        assert!(!spawned.is_error);
        let jid1 = spawned.metadata.as_ref().unwrap()["job_id"]
            .as_str()
            .unwrap()
            .to_string();
        assert_eq!(spawned.metadata.as_ref().unwrap()["status"], "running");

        let out1 = job_out
            .execute(&ctx, json!({ "job_id": jid1, "wait_ms": 3000 }))
            .await
            .unwrap();
        assert!(!out1.is_error);
        assert_eq!(out1.metadata.as_ref().unwrap()["status"], "exited");
        assert_eq!(out1.metadata.as_ref().unwrap()["exit_code"], 0);
        assert!(out1.content.contains("line1"));
        assert!(out1.content.contains("line3"));

        // Tail read works even after incremental cursor reached EOF
        let tail = job_out
            .execute(&ctx, json!({ "job_id": jid1, "tail_lines": 1 }))
            .await
            .unwrap();
        assert!(tail.content.contains("line3"));
        assert!(!tail.content.contains("line1"));

        // Verify output file was persisted under scratch_dir/jobs
        assert!(scratch.path().join("jobs").join(format!("{jid1}.out")).exists());

        // Long-running background job -> list -> kill (testing DSH primary params too)
        let long = bash
            .execute(
                &ctx,
                json!({
                    "command": "sleep 30",
                    "workdir": ".",
                    "run_in_background": true
                }),
            )
            .await
            .unwrap();
        let jid2 = long.metadata.as_ref().unwrap()["job_id"]
            .as_str()
            .unwrap()
            .to_string();

        let listed = job_list.execute(&ctx, json!({})).await.unwrap();
        assert!(!listed.is_error);
        assert!(listed.content.contains(&jid1));
        assert!(listed.content.contains(&jid2));

        let killed = job_kill
            .execute(&ctx, json!({ "job_id": jid2, "reason": "test cleanup" }))
            .await
            .unwrap();
        assert!(!killed.is_error);
        assert_eq!(killed.metadata.as_ref().unwrap()["killed"], true);
        assert!(killed.content.contains("test cleanup"));

        let after_kill = job_out
            .execute(&ctx, json!({ "job_id": jid2, "wait": true, "timeout_ms": 1000 }))
            .await
            .unwrap();
        assert_eq!(after_kill.metadata.as_ref().unwrap()["status"], "exited");
    }

    #[tokio::test]
    async fn job_manager_drop_cleans_up_running_children() {
        let dir = tempdir().unwrap();
        let scratch = tempdir().unwrap();
        let pid_file = dir.path().join("bg.pid");
        {
            let jobs = JobManager::new();
            let cmd = format!("sleep 30 & echo $! > {:?}; wait", pid_file);
            let _jid = jobs
                .spawn(cmd, dir.path().to_path_buf(), &HashMap::new(), scratch.path())
                .await
                .unwrap();
            // Wait briefly for the pid file to be written
            for _ in 0..30 {
                if std::fs::read_to_string(&pid_file)
                    .ok()
                    .is_some_and(|s| !s.trim().is_empty())
                {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        }
        // After JobManager drops, the process group should have been terminated.
        tokio::time::sleep(Duration::from_millis(150)).await;
        if let Ok(pid_str) = std::fs::read_to_string(&pid_file) {
            let pid = pid_str.trim();
            if !pid.is_empty() {
                let ps = std::process::Command::new("ps")
                    .args(["-o", "stat=", "-p", pid])
                    .output()
                    .unwrap();
                let stat = String::from_utf8_lossy(&ps.stdout).trim().to_string();
                assert!(
                    !ps.status.success() || stat.is_empty() || stat.starts_with('Z'),
                    "child pid {pid} should not remain alive after JobManager drop (stat={stat:?})"
                );
            }
        }
    }

    #[tokio::test]
    async fn fs_read_write_edit_and_binary_rejection() {
        let dir = tempdir().unwrap();
        let scratch = tempdir().unwrap();
        let ctx = make_ctx(dir.path(), scratch.path());

        let write_tool = FsWriteTool::default();
        let read_tool = FsReadTool::default();
        let edit_tool = FsEditTool::default();

        let w = write_tool
            .execute(
                &ctx,
                json!({
                    "file_path": "nested/hello.txt",
                    "content": "alpha\nbeta\ngamma\nbeta\n"
                }),
            )
            .await
            .unwrap();
        assert!(!w.is_error);
        assert_eq!(w.name, "write");
        assert_eq!(w.metadata.as_ref().unwrap()["lines"], 4);

        // Primary DSH params: file_path + offset + limit
        let r = read_tool
            .execute(&ctx, json!({ "file_path": "nested/hello.txt", "offset": 2, "limit": 2 }))
            .await
            .unwrap();
        assert!(!r.is_error);
        assert_eq!(r.name, "read");
        assert!(r.content.contains("lines 2-3 of 4"));
        assert!(r.content.contains("2: beta"));
        assert!(r.content.contains("3: gamma"));
        assert!(!r.content.contains("1: alpha"));

        // Legacy alias params: path + start_line + end_line
        let r_legacy = read_tool
            .execute(&ctx, json!({ "path": "nested/hello.txt", "start_line": 2, "end_line": 3 }))
            .await
            .unwrap();
        assert!(!r_legacy.is_error);
        assert!(r_legacy.content.contains("lines 2-3 of 4"));

        // Binary rejection
        std::fs::write(dir.path().join("bin.dat"), b"\x00\x01\x02binary").unwrap();
        let bin_r = read_tool
            .execute(&ctx, json!({ "file_path": "bin.dat" }))
            .await
            .unwrap();
        assert!(bin_r.is_error);
        assert!(bin_r.content.to_lowercase().contains("binary"));

        // Edit with 0 matches -> error (primary params)
        let e0 = edit_tool
            .execute(
                &ctx,
                json!({ "file_path": "nested/hello.txt", "old_string": "missing", "new_string": "x" }),
            )
            .await
            .unwrap();
        assert!(e0.is_error);
        assert_eq!(e0.name, "edit");

        // Edit with >1 matches and replace_all=false -> error with diagnostics (legacy aliases)
        let em = edit_tool
            .execute(
                &ctx,
                json!({ "path": "nested/hello.txt", "old_str": "beta", "new_str": "BETA" }),
            )
            .await
            .unwrap();
        assert!(em.is_error);
        assert!(em.content.contains("matched 2 times"));

        // Edit with replace_all=true -> succeeds (primary params)
        let e_all = edit_tool
            .execute(
                &ctx,
                json!({
                    "file_path": "nested/hello.txt",
                    "old_string": "beta",
                    "new_string": "BETA",
                    "replace_all": true
                }),
            )
            .await
            .unwrap();
        assert!(!e_all.is_error);
        assert_eq!(e_all.metadata.as_ref().unwrap()["replacements"], 2);
        let final_text = std::fs::read_to_string(dir.path().join("nested/hello.txt")).unwrap();
        assert_eq!(final_text, "alpha\nBETA\ngamma\nBETA\n");
    }

    #[tokio::test]
    async fn apply_patch_codex_format_add_update_move_delete() {
        let dir = tempdir().unwrap();
        let scratch = tempdir().unwrap();
        let ctx = make_ctx(dir.path(), scratch.path());
        let patch_tool = ApplyPatchTool::default();

        std::fs::write(
            dir.path().join("src.rs"),
            "fn alpha() {\n    let x = 1;\n}\n\nfn beta() {\n    let y = 2;\n}\n",
        )
        .unwrap();
        std::fs::write(dir.path().join("obsolete.txt"), "remove me\n").unwrap();

        let codex_patch = "\
*** Begin Patch
*** Update File: src.rs
*** Move to: moved/src_renamed.rs
@@ fn beta()
 fn beta() {
-    let y = 2;
+    let y = 42;
 }
*** Add File: added/hello.txt
+line one
+line two
*** Delete File: obsolete.txt
*** End Patch
";
        let res = patch_tool
            .execute(&ctx, json!({ "input": codex_patch }))
            .await
            .unwrap();
        assert!(!res.is_error, "unexpected codex patch error: {}", res.content);
        assert!(!dir.path().join("src.rs").exists());
        assert_eq!(
            std::fs::read_to_string(dir.path().join("moved/src_renamed.rs")).unwrap(),
            "fn alpha() {\n    let x = 1;\n}\n\nfn beta() {\n    let y = 42;\n}\n"
        );
        assert_eq!(
            std::fs::read_to_string(dir.path().join("added/hello.txt")).unwrap(),
            "line one\nline two\n"
        );
        assert!(!dir.path().join("obsolete.txt").exists());
    }

    #[tokio::test]
    async fn apply_patch_modify_create_delete_and_mismatch() {
        let dir = tempdir().unwrap();
        let scratch = tempdir().unwrap();
        let ctx = make_ctx(dir.path(), scratch.path());
        let patch_tool = ApplyPatchTool::default();

        std::fs::write(dir.path().join("a.txt"), "one\ntwo\nthree\nfour\n").unwrap();
        std::fs::write(dir.path().join("old.txt"), "goodbye\n").unwrap();

        let multi_patch = "\
--- a/a.txt
+++ b/a.txt
@@ -1,4 +1,4 @@
 one
-two
+TWO
 three
 four
--- /dev/null
+++ b/created/new.txt
@@ -0,0 +1,2 @@
+hello
+world
--- a/old.txt
+++ /dev/null
@@ -1,1 +0,0 @@
-goodbye
";

        let res = patch_tool
            .execute(&ctx, json!({ "patch": multi_patch }))
            .await
            .unwrap();
        assert!(!res.is_error, "unexpected patch error: {}", res.content);
        assert_eq!(
            std::fs::read_to_string(dir.path().join("a.txt")).unwrap(),
            "one\nTWO\nthree\nfour\n"
        );
        assert_eq!(
            std::fs::read_to_string(dir.path().join("created/new.txt")).unwrap(),
            "hello\nworld\n"
        );
        assert!(!dir.path().join("old.txt").exists());

        // Mismatch leaves file untouched and reports clear line error
        let bad_patch = "\
--- a/a.txt
+++ b/a.txt
@@ -1,3 +1,3 @@
 one
-wrong_line
+CHANGED
 three
";
        let bad = patch_tool
            .execute(&ctx, json!({ "patch": bad_patch }))
            .await
            .unwrap();
        assert!(bad.is_error);
        assert!(bad.content.contains("line 2"));
        assert_eq!(
            std::fs::read_to_string(dir.path().join("a.txt")).unwrap(),
            "one\nTWO\nthree\nfour\n"
        );
    }

    #[tokio::test]
    async fn glob_and_grep_respect_gitignore_and_filters() {
        let dir = tempdir().unwrap();
        let scratch = tempdir().unwrap();
        let ctx = make_ctx(dir.path(), scratch.path());

        // Initialize minimal .git dir so `ignore` honors .gitignore cleanly.
        std::fs::create_dir_all(dir.path().join(".git")).unwrap();
        std::fs::write(dir.path().join(".gitignore"), "ignored_dir/\n*.log\n").unwrap();

        std::fs::create_dir_all(dir.path().join("src")).unwrap();
        std::fs::create_dir_all(dir.path().join("ignored_dir")).unwrap();
        std::fs::write(dir.path().join("src/lib.rs"), "pub fn HelloWorld() {}\n").unwrap();
        std::fs::write(dir.path().join("src/notes.md"), "helloworld in docs\n").unwrap();
        std::fs::write(dir.path().join("ignored_dir/skip.rs"), "HelloWorld ignored\n").unwrap();
        std::fs::write(dir.path().join("debug.log"), "HelloWorld log\n").unwrap();
        std::fs::write(dir.path().join("src/blob.bin"), b"\x00HelloWorld\x00").unwrap();

        let glob_tool = GlobTool;
        let g = glob_tool
            .execute(&ctx, json!({ "pattern": "**/*.rs" }))
            .await
            .unwrap();
        assert!(!g.is_error);
        assert!(g.content.contains("src/lib.rs"));
        assert!(!g.content.contains("ignored_dir/skip.rs"));

        let grep_tool = GrepTool;
        let gr = grep_tool
            .execute(
                &ctx,
                json!({
                    "pattern": "helloworld",
                    "case_insensitive": true
                }),
            )
            .await
            .unwrap();
        assert!(!gr.is_error);
        assert!(gr.content.contains("src/lib.rs:1:pub fn HelloWorld() {}"));
        assert!(gr.content.contains("src/notes.md:1:helloworld in docs"));
        assert!(!gr.content.contains("ignored_dir"));
        assert!(!gr.content.contains("debug.log"));
        assert!(!gr.content.contains("blob.bin"));

        let gr_inc = grep_tool
            .execute(
                &ctx,
                json!({
                    "pattern": "HelloWorld",
                    "include": "*.rs"
                }),
            )
            .await
            .unwrap();
        assert!(!gr_inc.is_error);
        assert!(gr_inc.content.contains("src/lib.rs:1:"));
        assert!(!gr_inc.content.contains("notes.md"));
    }

    #[tokio::test]
    async fn todo_read_write_validation_and_snapshot_lines() {
        let dir = tempdir().unwrap();
        let scratch = tempdir().unwrap();
        let ctx = make_ctx(dir.path(), scratch.path());
        let store = TodoStore::new();
        let todo_tool = TodoTool::new(store.clone());

        let initial = todo_tool
            .execute(&ctx, json!({ "action": "read" }))
            .await
            .unwrap();
        assert!(!initial.is_error);
        assert!(initial.content.contains("No todo items"));

        // Invalid status rejected
        let invalid = todo_tool
            .execute(
                &ctx,
                json!({
                    "action": "write",
                    "items": [{ "content": "bad", "status": "bogus" }]
                }),
            )
            .await
            .unwrap();
        assert!(invalid.is_error);
        assert!(invalid.content.contains("Invalid status"));

        // Valid write using primary DSH `todos` param
        let written = todo_tool
            .execute(
                &ctx,
                json!({
                    "todos": [
                        { "content": "Write tools", "status": "completed", "priority": "high" },
                        { "id": "t2", "content": "Run cargo test", "status": "in_progress", "priority": "high" },
                        { "content": "Polish docs", "status": "pending" }
                    ]
                }),
            )
            .await
            .unwrap();
        assert!(!written.is_error);
        assert_eq!(written.name, "todo_write");
        assert_eq!(written.metadata.as_ref().unwrap()["count"], 3);

        // Legacy `{ action: "read" }` still works
        let read_back = todo_tool
            .execute(&ctx, json!({ "action": "read" }))
            .await
            .unwrap();
        assert!(!read_back.is_error);
        assert!(read_back.content.contains("Run cargo test"));

        // snapshot_lines returns only active (pending / in_progress) items
        let snap = store.snapshot_lines();
        assert_eq!(snap.len(), 2);
        assert!(snap[0].contains("t2"));
        assert!(snap[1].contains("Polish docs"));

        // Legacy `{ action: "write", items: [...] }` still works
        let legacy_write = todo_tool
            .execute(
                &ctx,
                json!({
                    "action": "write",
                    "items": [{ "content": "Legacy item", "status": "pending" }]
                }),
            )
            .await
            .unwrap();
        assert!(!legacy_write.is_error);
        assert_eq!(store.snapshot_lines().len(), 1);
    }

    #[tokio::test]
    async fn wave15_fuzzy_edit_syntax_check_and_hashline() {
        let dir = tempdir().unwrap();
        let scratch = tempdir().unwrap();
        let ctx = make_ctx(dir.path(), scratch.path());

        let write_tool = FsWriteTool { syntax_check: true };
        let read_hl = FsReadTool { hashline: true };
        let edit_fuzzy_diag = FsEditTool {
            fuzzy: true,
            syntax_check: true,
            hashline: false,
        };
        let edit_hl = FsEditTool {
            fuzzy: false,
            syntax_check: true,
            hashline: true,
        };

        // 1) Write valid python -> zero syntax diagnostics
        let ok_w = write_tool
            .execute(
                &ctx,
                json!({
                    "file_path": "app.py",
                    "content": "def greet(name):\n    if name:\n        return f'hi {name}'\n    return 'hi'\n"
                }),
            )
            .await
            .unwrap();
        assert!(!ok_w.is_error);
        assert!(!ok_w.content.contains("<syntax_diagnostics"));

        // 2) Safe 3-tier fuzzy edit (indent-normalized) succeeds on unique match & detects syntax error
        let fuzzy_res = edit_fuzzy_diag
            .execute(
                &ctx,
                json!({
                    "file_path": "app.py",
                    "old_string": "if name:\n    return f'hi {name}'",
                    "new_string": "if name:\n    return f'hello {name}'"
                }),
            )
            .await
            .unwrap();
        assert!(!fuzzy_res.is_error, "fuzzy edit failed: {}", fuzzy_res.content);
        assert!(fuzzy_res.content.contains("[fuzzy: indent-normalized]"));
        assert!(!fuzzy_res.content.contains("<syntax_diagnostics"));
        let after_fuzzy = std::fs::read_to_string(dir.path().join("app.py")).unwrap();
        assert!(after_fuzzy.contains("        return f'hello {name}'"));

        // 3) Introducing a syntax error immediately appends <syntax_diagnostics>
        let bad_edit = edit_fuzzy_diag
            .execute(
                &ctx,
                json!({
                    "file_path": "app.py",
                    "old_string": "def greet(name):",
                    "new_string": "def greet(name:"
                }),
            )
            .await
            .unwrap();
        assert!(!bad_edit.is_error);
        assert!(bad_edit.content.contains("<syntax_diagnostics"));

        // 4) Hashline read emits LINE:HASH| and edit validates/replaces anchors cleanly
        let read_res = read_hl
            .execute(&ctx, json!({ "file_path": "app.py" }))
            .await
            .unwrap();
        let l1_hash = line_hash("def greet(name:");
        assert!(read_res.content.contains(&format!("1:{l1_hash}| def greet(name:")));

        // Stale anchor rejected before writing
        let stale = edit_hl
            .execute(
                &ctx,
                json!({
                    "file_path": "app.py",
                    "start_anchor": "1:00",
                    "new_string": "def greet(name):"
                }),
            )
            .await
            .unwrap();
        if l1_hash != "00" {
            assert!(stale.is_error);
            assert!(stale.content.contains("Stale start_anchor"));
        }

        // Valid anchor fixes the syntax error cleanly -> 0 diagnostics!
        let fixed = edit_hl
            .execute(
                &ctx,
                json!({
                    "file_path": "app.py",
                    "start_anchor": format!("1:{l1_hash}"),
                    "new_string": "def greet(name):"
                }),
            )
            .await
            .unwrap();
        assert!(!fixed.is_error, "hashline edit failed: {}", fixed.content);
        assert!(!fixed.content.contains("<syntax_diagnostics"));
    }
}
