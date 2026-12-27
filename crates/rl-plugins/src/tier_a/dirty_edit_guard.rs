//! Deterministic Host "Dirty-Edit Verification Gate" (`DirtyEditGuardPlugin`).
//!
//! Enforces a 100% deterministic engineering state-machine invariant at zero LLM cost and
//! zero KV-cache penalty:
//! - Tracks every workspace mutation (`edit`, `write`, `apply_patch`, `edit_and_run`, and
//!   mutating `bash` commands) across both Standard and Pure-PTC (`run_code`) modes.
//! - Tracks verification / build / test / benchmark executions (`pytest`, `cargo test/check`,
//!   `go test`, `rspec`, `npm test`, `unittest`, `python -c`, etc.) and clears dirty state
//!   only when verification succeeds cleanly (and snapshots the git diff fingerprint).
//! - On `TurnGuard::on_turn_end`, deterministically refuses exit (up to `max_nudges`) if:
//!   1. Files were edited after the last passing verification,
//!   2. The most recent verification command failed without a subsequent passing run, or
//!   3. Ground-truth `git diff --stat` changed after the last verified snapshot.

use std::collections::{BTreeSet, HashMap};
use std::sync::Mutex;

use anyhow::Result;
use async_trait::async_trait;
use rl_core::{
    PostToolHook, PreToolDecision, PreToolHook, ToolContext, TurnGuard, TurnGuardDecision,
};
use rl_protocol::{ChatMessage, ToolCall, ToolResult};
use rl_sandbox::ExecRequest;
use serde::{Deserialize, Serialize};

const EDIT_TOOLS: &[&str] = &["edit", "write", "apply_patch", "edit_and_run"];

const VERIFY_PATTERNS: &[&str] = &[
    "pytest",
    "py.test",
    "unittest",
    "cargo test",
    "cargo check",
    "cargo build",
    "cargo clippy",
    "go test",
    "go build",
    "rspec",
    "bundle exec rspec",
    "npm test",
    "pnpm test",
    "yarn test",
    "vitest",
    "jest",
    "make test",
    "make check",
    "ctest",
    "mvn test",
    "gradle test",
    "tox",
    "nox",
    "mypy",
    "ruff check",
    "flake8",
    "eslint",
    "tsc ",
    "timeit",
    "benchmark",
    "python3 -c",
    "python -c",
    "python3 ",
    "python ",
    "node -e",
    "node ",
    "ruby -e",
    "ruby -I",
    "ruby ",
    "cargo run",
    "go run",
    "verify",
    "check",
    "phpunit",
    "dotnet test",
    "zig test",
    "run_tests",
    "test_",
];

const SHELL_MUTATION_PATTERNS: &[&str] = &[
    "sed -i",
    "git apply",
    "patch -p",
    "tee ",
    "cat >",
    "cat <<",
    "git checkout",
    "git reset",
    "rm -",
    "mv ",
    "cp ",
    "write_text(",
    "write_bytes(",
    "fs.writefile",
];

const FAILURE_OUTPUT_MARKERS: &[&str] = &[
    "traceback (most recent call last)",
    "assertionerror",
    "syntaxerror:",
    "importerror:",
    "modulenotfounderror:",
    "nameerror:",
    "typeerror:",
    "error[e",
    "compilation failed",
    "build failed",
    "command failed",
    "failed (",
    " failed in ",
    "test result: failed",
    "--- fail:",
    "failures:",
    "error: could not compile",
];

/// Configuration for [`DirtyEditGuardPlugin`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DirtyEditGuardConfig {
    /// Maximum deterministic exit refusals per session (default: `2`).
    pub max_nudges: u32,
    /// Cross-check live `git diff --stat` against the last verified snapshot (default: `true`).
    pub check_git_fingerprint: bool,
}

impl Default for DirtyEditGuardConfig {
    fn default() -> Self {
        Self {
            max_nudges: 2,
            check_git_fingerprint: true,
        }
    }
}

#[derive(Debug, Default, Clone)]
struct SessionEditState {
    dirty: bool,
    dirty_files: BTreeSet<String>,
    pending_verify_cmd: Option<String>,
    ever_verified_pass: bool,
    last_verification_failed: bool,
    last_failed_cmd: Option<String>,
    verified_git_fingerprint: Option<String>,
    nudges_used: u32,
}

/// Zero-LLM deterministic host state machine preventing unverified post-edit exits.
pub struct DirtyEditGuardPlugin {
    config: DirtyEditGuardConfig,
    states: Mutex<HashMap<String, SessionEditState>>,
}

impl DirtyEditGuardPlugin {
    pub fn new(config: DirtyEditGuardConfig) -> Self {
        Self {
            config,
            states: Mutex::new(HashMap::new()),
        }
    }

    fn is_verification_command(cmd: &str) -> bool {
        let low = cmd.to_ascii_lowercase();
        VERIFY_PATTERNS.iter().any(|p| low.contains(p))
            || low.trim_start().starts_with("./")
    }

    fn is_shell_mutation_command(cmd: &str) -> bool {
        let low = cmd.to_ascii_lowercase();
        if SHELL_MUTATION_PATTERNS.iter().any(|p| low.contains(p)) {
            return true;
        }
        // Detect output redirection (`>` / `>>`) while ignoring `2>&1`, `>/dev/null`, `>=`, `=>`, `->`.
        let sanitized = low
            .replace("2>&1", "")
            .replace("1>&2", "")
            .replace(">/dev/null", "")
            .replace("> /dev/null", "")
            .replace(">=", "")
            .replace("=>", "")
            .replace("->", "");
        if sanitized.contains(" > ") || sanitized.contains(">>") {
            return true;
        }
        false
    }

    fn extract_file_paths(call: &ToolCall) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(map) = call.arguments.as_object() {
            for key in ["file_path", "path", "target_file"] {
                if let Some(p) = map.get(key).and_then(|v| v.as_str()) {
                    let trimmed = p.trim();
                    if !trimmed.is_empty() {
                        out.push(trimmed.to_string());
                    }
                }
            }
            if call.name == "apply_patch"
                && let Some(patch) = map
                    .get("input")
                    .or_else(|| map.get("patch"))
                    .and_then(|v| v.as_str())
            {
                for line in patch.lines() {
                    for prefix in ["*** Update File: ", "*** Add File: ", "*** Delete File: ", "+++ b/"] {
                        if let Some(rest) = line.strip_prefix(prefix) {
                            let p = rest.trim();
                            if !p.is_empty() {
                                out.push(p.to_string());
                            }
                        }
                    }
                }
            }
        }
        out
    }

    fn output_indicates_failure(result: &ToolResult) -> bool {
        if result.is_error {
            return true;
        }
        let low = result.content.to_ascii_lowercase();
        // Check explicit non-zero exit code patterns emitted by bash tool
        if low.contains("exit code:") {
            for line in low.lines() {
                if let Some(idx) = line.find("exit code:") {
                    let rest = line[idx + "exit code:".len()..].trim();
                    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit() || *c == '-').collect();
                    if let Ok(code) = digits.parse::<i32>()
                        && code != 0
                    {
                        return true;
                    }
                }
            }
        }
        FAILURE_OUTPUT_MARKERS.iter().any(|m| low.contains(m))
    }

    async fn snapshot_git_fingerprint(ctx: &ToolContext) -> Option<String> {
        let req = ExecRequest {
            command: "git rev-parse --is-inside-work-tree >/dev/null 2>&1 && { git status --porcelain; echo '---'; git diff --stat; }".to_string(),
            cwd: ctx.cwd.clone(),
            timeout_ms: 5_000,
            env: ctx.env.clone(),
            max_output_bytes: 16 * 1024,
        };
        match ctx.backend.exec(req).await {
            Ok(out) if out.exit_code == 0 => Some(out.stdout.trim().to_string()),
            _ => None,
        }
    }
}

#[async_trait]
impl PreToolHook for DirtyEditGuardPlugin {
    fn id(&self) -> &str {
        "dirty_edit_guard_pre"
    }

    async fn before_tool(&self, ctx: &ToolContext, call: &ToolCall) -> Result<PreToolDecision> {
        if ctx.delegation_depth > 0 {
            return Ok(PreToolDecision::Allow);
        }
        let mut map = self.states.lock().unwrap();
        let st = map.entry(ctx.session_id.clone()).or_default();

        if EDIT_TOOLS.contains(&call.name.as_str()) {
            st.dirty = true;
            st.last_verification_failed = false;
            st.pending_verify_cmd = None;
            for p in Self::extract_file_paths(call) {
                st.dirty_files.insert(p);
            }
            if call.name == "edit_and_run" {
                st.pending_verify_cmd = Some("edit_and_run".to_string());
            }
        } else if call.name == "bash" {
            if let Some(cmd) = call
                .arguments
                .get("command")
                .or_else(|| call.arguments.get("cmd"))
                .and_then(|v| v.as_str())
            {
                if Self::is_shell_mutation_command(cmd) {
                    st.dirty = true;
                    st.pending_verify_cmd = None;
                } else if Self::is_verification_command(cmd) {
                    let preview: String = cmd.chars().take(120).collect();
                    st.pending_verify_cmd = Some(preview);
                }
            }
        }

        Ok(PreToolDecision::Allow)
    }
}

#[async_trait]
impl PostToolHook for DirtyEditGuardPlugin {
    fn id(&self) -> &str {
        "dirty_edit_guard_post"
    }

    async fn after_tool(
        &self,
        ctx: &ToolContext,
        call: &ToolCall,
        result: &mut ToolResult,
    ) -> Result<()> {
        if ctx.delegation_depth > 0 {
            return Ok(());
        }
        if !matches!(call.name.as_str(), "bash" | "run_code" | "edit_and_run") {
            return Ok(());
        }

        let pending_cmd = {
            let mut map = self.states.lock().unwrap();
            let st = map.entry(ctx.session_id.clone()).or_default();
            st.pending_verify_cmd.take()
        };

        let Some(cmd_preview) = pending_cmd else {
            return Ok(());
        };

        let failed = Self::output_indicates_failure(result);
        if failed {
            let mut map = self.states.lock().unwrap();
            let st = map.entry(ctx.session_id.clone()).or_default();
            st.dirty = true;
            st.last_verification_failed = true;
            st.last_failed_cmd = Some(cmd_preview);
            return Ok(());
        }

        let fp = if self.config.check_git_fingerprint {
            Self::snapshot_git_fingerprint(ctx).await
        } else {
            None
        };

        let mut map = self.states.lock().unwrap();
        let st = map.entry(ctx.session_id.clone()).or_default();
        st.dirty = false;
        st.dirty_files.clear();
        st.ever_verified_pass = true;
        st.last_verification_failed = false;
        st.last_failed_cmd = None;
        if let Some(f) = fp {
            st.verified_git_fingerprint = Some(f);
        }
        Ok(())
    }
}

#[async_trait]
impl TurnGuard for DirtyEditGuardPlugin {
    fn id(&self) -> &str {
        "dirty_edit_guard"
    }

    async fn on_turn_end(
        &self,
        ctx: &ToolContext,
        _messages: &[ChatMessage],
        _final_text: Option<&str>,
    ) -> Result<TurnGuardDecision> {
        if ctx.delegation_depth > 0 || self.config.max_nudges == 0 {
            return Ok(TurnGuardDecision::AllowFinish);
        }

        let snapshot = {
            let map = self.states.lock().unwrap();
            map.get(&ctx.session_id).cloned().unwrap_or_default()
        };

        if snapshot.nudges_used >= self.config.max_nudges {
            return Ok(TurnGuardDecision::AllowFinish);
        }

        let live_fp = if self.config.check_git_fingerprint {
            Self::snapshot_git_fingerprint(ctx).await
        } else {
            None
        };

        // Detect unverified git workspace drift even if edits bypassed edit/write tools (e.g., via script).
        let git_drifted = match (&live_fp, &snapshot.verified_git_fingerprint) {
            (Some(live), Some(verified)) => !live.is_empty() && live != verified,
            (Some(live), None) => !live.is_empty() && !snapshot.ever_verified_pass,
            _ => false,
        };

        if !snapshot.dirty && !snapshot.last_verification_failed && !git_drifted {
            return Ok(TurnGuardDecision::AllowFinish);
        }

        let nudge_num = {
            let mut map = self.states.lock().unwrap();
            let st = map.entry(ctx.session_id.clone()).or_default();
            st.nudges_used = st.nudges_used.saturating_add(1);
            st.nudges_used
        };

        let mut reasons = Vec::new();
        if snapshot.last_verification_failed {
            let cmd = snapshot
                .last_failed_cmd
                .as_deref()
                .unwrap_or("recent verification command");
            reasons.push(format!(
                "The last verification command (`{cmd}`) failed and no clean passing verification run was observed afterwards."
            ));
        }
        if snapshot.dirty || git_drifted {
            if !snapshot.dirty_files.is_empty() {
                let files: Vec<&str> = snapshot.dirty_files.iter().map(String::as_str).collect();
                reasons.push(format!(
                    "Workspace files were modified after the last passing verification: {}.",
                    files.join(", ")
                ));
            } else {
                reasons.push(
                    "Workspace diff changed after the last passing verification (unverified modifications detected in `git status`/`git diff`)."
                        .to_string(),
                );
            }
        }

        let mut msg = format!(
            "[dirty_edit_guard check={}/{}] Exit blocked by deterministic host verification gate:\n- {}\n",
            nudge_num,
            self.config.max_nudges,
            reasons.join("\n- ")
        );
        if let Some(fp) = live_fp
            && !fp.is_empty()
        {
            let preview: String = fp.chars().take(1200).collect();
            msg.push_str(&format!("\nCurrent workspace changes:\n```\n{preview}\n```\n"));
        }
        msg.push_str(
            "\nBefore finishing, rebuild any compiled/extension artifacts if applicable, run the real automated test/verification command against your final changes, and confirm clean passing output.",
        );

        Ok(TurnGuardDecision::ContinueWithMessage(msg))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rl_llm::{CompletionRequest, CompletionResponse, LlmClient};
    use rl_sandbox::LocalBackend;
    use serde_json::json;
    use std::path::PathBuf;
    use std::sync::Arc;

    struct DummyLlm;
    #[async_trait]
    impl LlmClient for DummyLlm {
        async fn complete(&self, _req: &CompletionRequest) -> Result<CompletionResponse> {
            unreachable!()
        }
    }

    fn make_ctx(cwd: PathBuf) -> ToolContext {
        ToolContext {
            session_id: "sess-dirty".into(),
            cwd,
            scratch_dir: std::env::temp_dir().join("dirty-guard-test"),
            step: 5,
            delegation_depth: 0,
            max_delegation_depth: 2,
            backend: Arc::new(LocalBackend::default()),
            llm: Arc::new(DummyLlm),
            model: "test".into(),
            env: Default::default(),
        }
    }

    #[tokio::test]
    async fn blocks_unverified_edit_and_allows_after_clean_test_pass() {
        let tmp = tempfile::tempdir().unwrap();
        let ctx = make_ctx(tmp.path().to_path_buf());
        let guard = DirtyEditGuardPlugin::new(DirtyEditGuardConfig {
            max_nudges: 2,
            check_git_fingerprint: false,
        });

        // No edits yet -> AllowFinish
        assert_eq!(
            guard.on_turn_end(&ctx, &[], None).await.unwrap(),
            TurnGuardDecision::AllowFinish
        );

        // Agent edits a file -> dirty
        let edit_call = ToolCall {
            id: "1".into(),
            name: "edit".into(),
            arguments: json!({"file_path": "src/foo.py"}),
        };
        guard.before_tool(&ctx, &edit_call).await.unwrap();

        match guard.on_turn_end(&ctx, &[], None).await.unwrap() {
            TurnGuardDecision::ContinueWithMessage(msg) => {
                assert!(msg.contains("dirty_edit_guard"));
                assert!(msg.contains("src/foo.py"));
            }
            other => panic!("expected ContinueWithMessage, got {other:?}"),
        }

        // Agent runs pytest inside PTC (pre_tool sees inner bash, post_tool sees run_code)
        let bash_call = ToolCall {
            id: "2".into(),
            name: "bash".into(),
            arguments: json!({"command": "pytest tests/test_foo.py"}),
        };
        guard.before_tool(&ctx, &bash_call).await.unwrap();

        // Failing test run keeps dirty=true
        let run_code_call = ToolCall {
            id: "3".into(),
            name: "run_code".into(),
            arguments: json!({"code": "..."}),
        };
        let mut fail_res = ToolResult {
            call_id: "3".into(),
            name: "run_code".into(),
            content: "FAILED tests/test_foo.py::test_bar - AssertionError".into(),
            is_error: false,
            metadata: None,
        };
        guard.after_tool(&ctx, &run_code_call, &mut fail_res).await.unwrap();
        assert!(matches!(
            guard.on_turn_end(&ctx, &[], None).await.unwrap(),
            TurnGuardDecision::ContinueWithMessage(_)
        ));

        // Passing test run clears dirty state -> AllowFinish
        guard.before_tool(&ctx, &bash_call).await.unwrap();
        let mut pass_res = ToolResult {
            call_id: "4".into(),
            name: "run_code".into(),
            content: "5 passed in 0.42s".into(),
            is_error: false,
            metadata: None,
        };
        guard.after_tool(&ctx, &run_code_call, &mut pass_res).await.unwrap();
        assert_eq!(
            guard.on_turn_end(&ctx, &[], None).await.unwrap(),
            TurnGuardDecision::AllowFinish
        );
    }

    #[tokio::test]
    async fn allows_clean_non_git_script_verification_and_blocks_edit_after_test() {
        let tmp = tempfile::tempdir().unwrap();
        let ctx = make_ctx(tmp.path().to_path_buf());
        let guard = DirtyEditGuardPlugin::new(DirtyEditGuardConfig::default());

        // Write a non-git script in /app-like directory
        let write_call = ToolCall {
            id: "w1".into(),
            name: "write".into(),
            arguments: json!({"file_path": "verify_outputs.py"}),
        };
        guard.before_tool(&ctx, &write_call).await.unwrap();

        // Running `python3 verify_outputs.py` cleanly clears dirty state
        let verify_bash = ToolCall {
            id: "b1".into(),
            name: "bash".into(),
            arguments: json!({"command": "python3 verify_outputs.py"}),
        };
        guard.before_tool(&ctx, &verify_bash).await.unwrap();
        let run_code_call = ToolCall {
            id: "rc1".into(),
            name: "run_code".into(),
            arguments: json!({"code": "..."}),
        };
        let mut ok_res = ToolResult {
            call_id: "rc1".into(),
            name: "run_code".into(),
            content: "ALL CHECKS PASSED".into(),
            is_error: false,
            metadata: None,
        };
        guard
            .after_tool(&ctx, &run_code_call, &mut ok_res)
            .await
            .unwrap();
        assert_eq!(
            guard.on_turn_end(&ctx, &[], None).await.unwrap(),
            TurnGuardDecision::AllowFinish
        );

        // Edit AFTER test inside same turn invalidates pending verification
        guard.before_tool(&ctx, &verify_bash).await.unwrap();
        guard.before_tool(&ctx, &write_call).await.unwrap();
        guard
            .after_tool(&ctx, &run_code_call, &mut ok_res)
            .await
            .unwrap();
        assert!(matches!(
            guard.on_turn_end(&ctx, &[], None).await.unwrap(),
            TurnGuardDecision::ContinueWithMessage(_)
        ));
    }
}
