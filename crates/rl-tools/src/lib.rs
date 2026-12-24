//! Built-in workspace tools for `dsh-headless-rl`:
//! - Shell & background job management (`bash`, `job_output`, `job_list`, `job_kill`)
//! - Filesystem operations (`fs_read`, `fs_write`, `fs_edit`, `apply_patch`)
//! - Gitignore-aware search (`glob`, `grep`)
//! - Structured task tracking (`todo`)

pub mod bash;
pub mod fs;
pub mod search;
pub mod todo;

use std::sync::Arc;

use rl_core::PluginRegistry;

pub use bash::{
    BashTool, JobKillTool, JobListTool, JobManager, JobOutputSnapshot, JobOutputTool, JobStatus,
    JobSummary,
};
pub use fs::{ApplyPatchTool, FsEditTool, FsReadTool, FsWriteTool, resolve_path};
pub use search::{GlobTool, GrepTool};
pub use todo::{TodoItem, TodoStore, TodoTool};

/// Shared handles to stateful built-in tool subsystems so plugins (e.g. compaction)
/// and runtime teardown can inspect todos and manage background jobs.
pub struct BuiltinToolsHandles {
    pub jobs: Arc<JobManager>,
    pub todos: TodoStore,
}

/// Register all built-in tools into `registry` and return their shared state handles.
pub fn register_builtin_tools(registry: &mut PluginRegistry) -> BuiltinToolsHandles {
    let jobs = Arc::new(JobManager::new());
    let todos = TodoStore::new();

    registry.register_tool(Arc::new(BashTool::new(jobs.clone())));
    registry.register_tool(Arc::new(JobOutputTool::new(jobs.clone())));
    registry.register_tool(Arc::new(JobListTool::new(jobs.clone())));
    registry.register_tool(Arc::new(JobKillTool::new(jobs.clone())));
    registry.register_tool(Arc::new(FsReadTool));
    registry.register_tool(Arc::new(FsWriteTool));
    registry.register_tool(Arc::new(FsEditTool));
    registry.register_tool(Arc::new(ApplyPatchTool));
    registry.register_tool(Arc::new(GlobTool));
    registry.register_tool(Arc::new(GrepTool));
    registry.register_tool(Arc::new(TodoTool::new(todos.clone())));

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
            "fs_read",
            "fs_write",
            "fs_edit",
            "apply_patch",
            "glob",
            "grep",
            "todo",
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

        // Long-running background job -> list -> kill
        let long = bash
            .execute(&ctx, json!({ "command": "sleep 30", "background": true }))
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

        let killed = job_kill.execute(&ctx, json!({ "job_id": jid2 })).await.unwrap();
        assert!(!killed.is_error);
        assert_eq!(killed.metadata.as_ref().unwrap()["killed"], true);

        let after_kill = job_out.execute(&ctx, json!({ "job_id": jid2 })).await.unwrap();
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

        let write_tool = FsWriteTool;
        let read_tool = FsReadTool;
        let edit_tool = FsEditTool;

        let w = write_tool
            .execute(
                &ctx,
                json!({
                    "path": "nested/hello.txt",
                    "content": "alpha\nbeta\ngamma\nbeta\n"
                }),
            )
            .await
            .unwrap();
        assert!(!w.is_error);
        assert_eq!(w.metadata.as_ref().unwrap()["lines"], 4);

        let r = read_tool
            .execute(&ctx, json!({ "path": "nested/hello.txt", "start_line": 2, "end_line": 3 }))
            .await
            .unwrap();
        assert!(!r.is_error);
        assert!(r.content.contains("lines 2-3 of 4"));
        assert!(r.content.contains("2: beta"));
        assert!(r.content.contains("3: gamma"));
        assert!(!r.content.contains("1: alpha"));

        // Binary rejection
        std::fs::write(dir.path().join("bin.dat"), b"\x00\x01\x02binary").unwrap();
        let bin_r = read_tool
            .execute(&ctx, json!({ "path": "bin.dat" }))
            .await
            .unwrap();
        assert!(bin_r.is_error);
        assert!(bin_r.content.to_lowercase().contains("binary"));

        // Edit with 0 matches -> error
        let e0 = edit_tool
            .execute(
                &ctx,
                json!({ "path": "nested/hello.txt", "old_str": "missing", "new_str": "x" }),
            )
            .await
            .unwrap();
        assert!(e0.is_error);

        // Edit with >1 matches and replace_all=false -> error with diagnostics
        let em = edit_tool
            .execute(
                &ctx,
                json!({ "path": "nested/hello.txt", "old_str": "beta", "new_str": "BETA" }),
            )
            .await
            .unwrap();
        assert!(em.is_error);
        assert!(em.content.contains("matched 2 times"));

        // Edit with replace_all=true -> succeeds
        let e_all = edit_tool
            .execute(
                &ctx,
                json!({
                    "path": "nested/hello.txt",
                    "old_str": "beta",
                    "new_str": "BETA",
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
    async fn apply_patch_modify_create_delete_and_mismatch() {
        let dir = tempdir().unwrap();
        let scratch = tempdir().unwrap();
        let ctx = make_ctx(dir.path(), scratch.path());
        let patch_tool = ApplyPatchTool;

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

        // Valid write
        let written = todo_tool
            .execute(
                &ctx,
                json!({
                    "action": "write",
                    "items": [
                        { "content": "Write tools", "status": "completed", "priority": "high" },
                        { "id": "t2", "content": "Run cargo test", "status": "in_progress", "priority": "high" },
                        { "content": "Polish docs", "status": "pending" }
                    ]
                }),
            )
            .await
            .unwrap();
        assert!(!written.is_error);
        assert_eq!(written.metadata.as_ref().unwrap()["count"], 3);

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
    }
}
