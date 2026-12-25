//! `action_fusion` (`edit_and_run` tool) — pure-Rust port of SoL-Pi Action Fusion.
//!
//! Fuses a workspace file mutation (`edit`, `write`, or `apply_patch`) with an
//! immediate follow-up validation command (`then_run`) in one round-trip while:
//! - serializing concurrent calls on the canonical realpath of each target file
//!   (anchored at the nearest existing ancestor directory for new files & symlinks),
//! - delegating the mutation to the registered underlying tool via [`RegistryHandle`],
//! - checking post-mutation SHA-256 across an async yield to catch concurrent
//!   external edits before running `then_run`,
//! - enforcing all registered `PreToolHook`s (including `admission`) on `then_run.command`,
//! - executing `then_run` with bounded timeout and output caps.

use std::collections::{BTreeSet, HashMap};
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Instant;

use anyhow::Result;
use async_trait::async_trait;
use rl_core::{RegistryHandle, Tool, ToolContext};
use rl_protocol::{ToolCall, ToolDefinition, ToolResult};
use rl_sandbox::ExecRequest;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::sync::Mutex as AsyncMutex;

use super::ledger::{EfficiencyLedger, EfficiencyLedgerEntry};

pub const THEN_RUN_SUCCEEDED: &str = "[then_run:succeeded]";
pub const THEN_RUN_FAILED: &str = "[then_run:failed]";
pub const THEN_RUN_SKIPPED_PREFIX: &str = "[then_run:skipped:";

const DEFAULT_TIMEOUT_MS: u64 = 60_000;
const HARD_MAX_TIMEOUT_MS: u64 = 120_000;
const DEFAULT_MAX_OUTPUT_BYTES: usize = 65_536;
const MISSING_FILE_SENTINEL: &str = "<missing>";

/// Configuration for [`ActionFusionTool`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ActionFusionConfig {
    pub default_timeout_ms: u64,
    pub max_timeout_ms: u64,
    pub max_output_bytes: usize,
}

impl Default for ActionFusionConfig {
    fn default() -> Self {
        Self {
            default_timeout_ms: DEFAULT_TIMEOUT_MS,
            max_timeout_ms: HARD_MAX_TIMEOUT_MS,
            max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
        }
    }
}

/// Optional async yield hook run between post-mutation SHA-256 snapshot and pre-run verification.
pub type YieldHook = Arc<dyn Fn() -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>> + Send + Sync>;

/// Normalize a raw path against `cwd` without requiring the target to exist.
fn resolve_tool_path(cwd: &Path, raw: &str) -> PathBuf {
    let trimmed = raw.trim().trim_start_matches('@');
    let stripped = trimmed.strip_prefix("file://").unwrap_or(trimmed);
    let candidate = PathBuf::from(stripped);
    let joined = if candidate.is_absolute() {
        candidate
    } else {
        cwd.join(candidate)
    };
    normalize_lexical(&joined)
}

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Canonicalize a target path by resolving symlinks on its nearest existing ancestor
/// so new files and symlink aliases map to the exact same serialization lock key.
pub async fn canonical_queue_key(path: &Path) -> PathBuf {
    let normalized = normalize_lexical(path);
    let mut current = normalized.clone();
    let mut missing: Vec<std::ffi::OsString> = Vec::new();
    loop {
        match tokio::fs::canonicalize(&current).await {
            Ok(mut real) => {
                for seg in missing.into_iter().rev() {
                    real.push(seg);
                }
                return real;
            }
            Err(_) => {
                let Some(file_name) = current.file_name() else {
                    return normalized;
                };
                missing.push(file_name.to_os_string());
                match current.parent() {
                    Some(parent) if parent != current => current = parent.to_path_buf(),
                    _ => return normalized,
                }
            }
        }
    }
}

/// Per-canonical-realpath mutex table ensuring deterministic lock ordering across multi-file patches.
#[derive(Default)]
struct FileMutationLocks {
    locks: StdMutex<HashMap<PathBuf, Arc<AsyncMutex<()>>>>,
}

impl FileMutationLocks {
    async fn acquire_all(
        &self,
        paths: &[PathBuf],
    ) -> Vec<tokio::sync::OwnedMutexGuard<()>> {
        let mut keys = BTreeSet::new();
        for p in paths {
            keys.insert(canonical_queue_key(p).await);
        }
        let mutexes: Vec<Arc<AsyncMutex<()>>> = {
            let mut map = self.locks.lock().unwrap();
            keys.into_iter()
                .map(|k| {
                    map.entry(k)
                        .or_insert_with(|| Arc::new(AsyncMutex::new(())))
                        .clone()
                })
                .collect()
        };
        let mut guards = Vec::with_capacity(mutexes.len());
        for m in mutexes {
            guards.push(m.lock_owned().await);
        }
        guards
    }
}

async fn snapshot_sha256_or_missing(path: &Path) -> String {
    match tokio::fs::read(path).await {
        Ok(bytes) => format!("{:x}", Sha256::digest(&bytes)),
        Err(_) => MISSING_FILE_SENTINEL.to_string(),
    }
}

fn extract_patch_targets(input: &str, cwd: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for raw in input.lines() {
        let line = raw.trim();
        let candidate = line
            .strip_prefix("*** Update File:")
            .or_else(|| line.strip_prefix("*** Add File:"))
            .or_else(|| line.strip_prefix("*** Delete File:"))
            .or_else(|| line.strip_prefix("*** Move to:"))
            .map(str::trim)
            .or_else(|| {
                line.strip_prefix("+++ ")
                    .map(|rest| {
                        let part = rest.split('\t').next().unwrap_or(rest).trim().trim_matches('"');
                        part.strip_prefix("b/").unwrap_or(part)
                    })
            });
        if let Some(p) = candidate
            && !p.is_empty()
            && p != "/dev/null"
        {
            out.push(resolve_tool_path(cwd, p));
        }
    }
    out
}

fn cap_utf8_bytes(text: &str, max_bytes: usize) -> (&str, bool) {
    if text.len() <= max_bytes {
        return (text, false);
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    (&text[..end], true)
}

/// Fused `edit_and_run` tool combining file mutation + verified `then_run` shell check.
pub struct ActionFusionTool {
    config: ActionFusionConfig,
    registry: RegistryHandle,
    ledger: EfficiencyLedger,
    locks: FileMutationLocks,
    yield_hook: Option<YieldHook>,
}

impl ActionFusionTool {
    pub fn new(
        config: ActionFusionConfig,
        registry: RegistryHandle,
        ledger: EfficiencyLedger,
    ) -> Self {
        Self {
            config,
            registry,
            ledger,
            locks: FileMutationLocks::default(),
            yield_hook: None,
        }
    }

    /// Attach a custom yield hook between post-mutation hash and pre-command re-hash (for tests).
    pub fn with_yield_hook(mut self, hook: YieldHook) -> Self {
        self.yield_hook = Some(hook);
        self
    }

    #[allow(clippy::too_many_arguments)]
    fn build_skipped(
        &self,
        operation: &str,
        primary_path: &str,
        command: &str,
        mutation_ok: bool,
        mutation_summary: &str,
        skip_reason: &str,
        duration_ms: u64,
    ) -> ToolResult {
        self.ledger.record(EfficiencyLedgerEntry::ActionFusion {
            operation: operation.to_string(),
            file_path: primary_path.to_string(),
            command: command.to_string(),
            outcome: "skipped".to_string(),
            duration_ms,
            saved_turns: 0,
            reason: Some(skip_reason.to_string()),
        });
        let mut parts = Vec::new();
        if !mutation_summary.is_empty() {
            parts.push(mutation_summary.to_string());
        }
        parts.push(format!("{THEN_RUN_SKIPPED_PREFIX} {skip_reason}]"));
        ToolResult {
            call_id: String::new(),
            name: "edit_and_run".to_string(),
            content: parts.join("\n"),
            is_error: !mutation_ok,
            metadata: Some(json!({
                "operation": operation,
                "filePath": primary_path,
                "mutationOk": mutation_ok,
                "thenRun": {
                    "command": command,
                    "status": "skipped",
                    "skipReason": skip_reason,
                    "durationMs": duration_ms,
                }
            })),
        }
    }
}

#[async_trait]
impl Tool for ActionFusionTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "edit_and_run".to_string(),
            description: concat!(
                "Fuse one file mutation (`edit`, `write`, or `apply_patch`) with an immediate ",
                "follow-up validation command (`then_run`) in a single tool call. ",
                "Serializes per canonical file path, checks SHA-256 against concurrent edits, ",
                "enforces shell admission policy, and runs `then_run` with bounded timeout and output."
            )
            .to_string(),
            parameters: json!({
                "type": "object",
                "required": ["operation", "then_run"],
                "properties": {
                    "operation": {
                        "type": "string",
                        "enum": ["edit", "write", "apply_patch"],
                        "description": "Underlying filesystem mutation tool to run before `then_run`."
                    },
                    "file_path": {
                        "type": "string",
                        "description": "Target file path (required for `edit` and `write`)."
                    },
                    "old_string": {
                        "type": "string",
                        "description": "Exact text to replace (required for `edit`)."
                    },
                    "new_string": {
                        "type": "string",
                        "description": "Replacement text (required for `edit`)."
                    },
                    "replace_all": {
                        "type": "boolean",
                        "description": "Replace all occurrences (optional for `edit`)."
                    },
                    "content": {
                        "type": "string",
                        "description": "Full file contents (required for `write`)."
                    },
                    "input": {
                        "type": "string",
                        "description": "Patch text (required for `apply_patch`)."
                    },
                    "then_run": {
                        "type": "object",
                        "required": ["command"],
                        "properties": {
                            "command": {
                                "type": "string",
                                "description": "Validation command to run after the mutation succeeds."
                            },
                            "timeout_ms": {
                                "type": "integer",
                                "minimum": 100,
                                "maximum": 120000,
                                "description": "Optional timeout in ms (capped at 120000)."
                            },
                            "workdir": {
                                "type": "string",
                                "description": "Optional working directory for `then_run`."
                            }
                        }
                    }
                }
            }),
        }
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> Result<ToolResult> {
        let Some(operation) = args.get("operation").and_then(|v| v.as_str()) else {
            return Ok(error_result(
                r#"edit_and_run: "operation" must be "edit", "write", or "apply_patch""#,
            ));
        };
        if !matches!(operation, "edit" | "write" | "apply_patch") {
            return Ok(error_result(
                r#"edit_and_run: "operation" must be "edit", "write", or "apply_patch""#,
            ));
        }

        let Some(then_run) = args.get("then_run").and_then(|v| v.as_object()) else {
            return Ok(error_result(
                r#"edit_and_run: "then_run" object with non-empty "command" is required"#,
            ));
        };
        let command = then_run
            .get("command")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        if command.is_empty() {
            return Ok(error_result(
                r#"edit_and_run: "then_run.command" must be a non-empty string"#,
            ));
        }

        let mutation_args = match operation {
            "edit" => {
                let Some(fp) = args.get("file_path").and_then(|v| v.as_str()).filter(|s| !s.trim().is_empty()) else {
                    return Ok(error_result(r#"edit_and_run: "file_path" is required for operation "edit""#));
                };
                let (Some(old_s), Some(new_s)) = (
                    args.get("old_string").and_then(|v| v.as_str()),
                    args.get("new_string").and_then(|v| v.as_str()),
                ) else {
                    return Ok(error_result(r#"edit_and_run: "old_string" and "new_string" are required for "edit""#));
                };
                let mut m = json!({
                    "file_path": fp,
                    "old_string": old_s,
                    "new_string": new_s,
                });
                if let Some(ra) = args.get("replace_all").and_then(|v| v.as_bool()) {
                    m["replace_all"] = json!(ra);
                }
                m
            }
            "write" => {
                let Some(fp) = args.get("file_path").and_then(|v| v.as_str()).filter(|s| !s.trim().is_empty()) else {
                    return Ok(error_result(r#"edit_and_run: "file_path" is required for operation "write""#));
                };
                let Some(content) = args.get("content").and_then(|v| v.as_str()) else {
                    return Ok(error_result(r#"edit_and_run: "content" is required for operation "write""#));
                };
                json!({ "file_path": fp, "content": content })
            }
            "apply_patch" => {
                let Some(input) = args.get("input").and_then(|v| v.as_str()).filter(|s| !s.trim().is_empty()) else {
                    return Ok(error_result(r#"edit_and_run: "input" is required for operation "apply_patch""#));
                };
                json!({ "input": input })
            }
            _ => unreachable!(),
        };

        let target_paths = if operation == "apply_patch" {
            extract_patch_targets(
                args.get("input").and_then(|v| v.as_str()).unwrap_or(""),
                &ctx.cwd,
            )
        } else {
            vec![resolve_tool_path(
                &ctx.cwd,
                args.get("file_path").and_then(|v| v.as_str()).unwrap_or(""),
            )]
        };
        let primary_path = target_paths
            .first()
            .cloned()
            .unwrap_or_else(|| ctx.cwd.clone())
            .to_string_lossy()
            .to_string();

        let Some(registry) = self.registry.upgrade() else {
            return Ok(error_result("edit_and_run: plugin registry is unavailable"));
        };
        let Some(underlying) = registry.get_tool(operation) else {
            return Ok(error_result(&format!(
                "edit_and_run: underlying tool {:?} is not registered (enable `fs` / `apply_patch`)",
                operation
            )));
        };

        let _guards = self.locks.acquire_all(&target_paths).await;
        let started = Instant::now();

        let mut_res = match underlying.execute(ctx, mutation_args).await {
            Ok(r) => r,
            Err(err) => {
                return Ok(self.build_skipped(
                    operation,
                    &primary_path,
                    &command,
                    false,
                    &format!("Tool execution error: {err}"),
                    "mutation failed",
                    started.elapsed().as_millis() as u64,
                ));
            }
        };

        if mut_res.is_error {
            return Ok(self.build_skipped(
                operation,
                &primary_path,
                &command,
                false,
                &mut_res.content,
                "mutation failed",
                started.elapsed().as_millis() as u64,
            ));
        }

        // Post-mutation SHA-256 interference guard across an async yield.
        if !target_paths.is_empty() {
            let mut before = Vec::with_capacity(target_paths.len());
            for p in &target_paths {
                before.push((p.clone(), snapshot_sha256_or_missing(p).await));
            }
            if let Some(hook) = &self.yield_hook {
                (hook)().await;
            } else {
                tokio::task::yield_now().await;
            }
            for (p, expected) in before {
                let after = snapshot_sha256_or_missing(&p).await;
                if after != expected {
                    return Ok(self.build_skipped(
                        operation,
                        &p.to_string_lossy(),
                        &command,
                        true,
                        &mut_res.content,
                        "concurrent external modification detected",
                        started.elapsed().as_millis() as u64,
                    ));
                }
            }
        }

        // Enforce all registered PreToolHooks (especially `admission`) on `then_run.command`.
        let mut synthetic_bash = ToolCall {
            id: format!("fused_{}", uuid::Uuid::new_v4().simple()),
            name: "bash".to_string(),
            arguments: json!({ "command": command }),
        };
        if let Some(denied) = registry.run_pre_tool_hooks(ctx, &mut synthetic_bash).await? {
            return Ok(self.build_skipped(
                operation,
                &primary_path,
                &command,
                true,
                &mut_res.content,
                &denied.content,
                started.elapsed().as_millis() as u64,
            ));
        }
        let final_command = synthetic_bash
            .arguments
            .get("command")
            .and_then(|v| v.as_str())
            .unwrap_or(&command)
            .to_string();

        let max_to = self.config.max_timeout_ms.clamp(100, HARD_MAX_TIMEOUT_MS);
        let default_to = self.config.default_timeout_ms.clamp(100, max_to);
        let timeout_ms = then_run
            .get("timeout_ms")
            .and_then(|v| v.as_u64())
            .map(|ms| ms.clamp(100, max_to))
            .unwrap_or(default_to);
        let cmd_cwd = match then_run.get("workdir").and_then(|v| v.as_str()) {
            Some(wd) if !wd.trim().is_empty() => resolve_tool_path(&ctx.cwd, wd),
            _ => ctx.cwd.clone(),
        };
        let max_output = self.config.max_output_bytes.max(1024);

        let exec_out = ctx
            .backend
            .exec(ExecRequest {
                command: final_command.clone(),
                cwd: cmd_cwd,
                env: ctx.env.clone(),
                timeout_ms,
                max_output_bytes: max_output,
            })
            .await?;

        let duration_ms = started.elapsed().as_millis() as u64;
        let (capped_out, out_trunc) = cap_utf8_bytes(&exec_out.stdout, max_output);
        let rem = max_output.saturating_sub(capped_out.len());
        let (capped_err, err_trunc) = cap_utf8_bytes(&exec_out.stderr, rem);
        let truncated = exec_out.truncated || out_trunc || err_trunc;
        let succeeded = !exec_out.timed_out && exec_out.exit_code == 0;
        let status = if succeeded { "succeeded" } else { "failed" };

        self.ledger.record(EfficiencyLedgerEntry::ActionFusion {
            operation: operation.to_string(),
            file_path: primary_path.clone(),
            command: final_command.clone(),
            outcome: status.to_string(),
            duration_ms,
            saved_turns: 1,
            reason: None,
        });

        let mut parts = Vec::new();
        if !mut_res.content.is_empty() {
            parts.push(mut_res.content.clone());
        }
        parts.push(if succeeded {
            THEN_RUN_SUCCEEDED.to_string()
        } else {
            THEN_RUN_FAILED.to_string()
        });
        if !capped_out.is_empty() {
            parts.push(capped_out.trim_end_matches('\n').to_string());
        }
        if !capped_err.is_empty() {
            parts.push(format!("[stderr]\n{}", capped_err.trim_end_matches('\n')));
        }
        if truncated {
            parts.push("[then_run output truncated]".to_string());
        }
        if exec_out.timed_out {
            parts.push("[timed out]".to_string());
        } else if exec_out.exit_code != 0 {
            parts.push(format!("[exit code: {}]", exec_out.exit_code));
        }

        Ok(ToolResult {
            call_id: String::new(),
            name: "edit_and_run".to_string(),
            content: parts.join("\n"),
            is_error: false,
            metadata: Some(json!({
                "operation": operation,
                "filePath": primary_path,
                "mutationOk": true,
                "thenRun": {
                    "command": final_command,
                    "status": status,
                    "exitCode": exec_out.exit_code,
                    "timedOut": exec_out.timed_out,
                    "truncated": truncated,
                    "durationMs": duration_ms,
                }
            })),
        })
    }
}

fn error_result(msg: &str) -> ToolResult {
    ToolResult {
        call_id: String::new(),
        name: "edit_and_run".to_string(),
        content: msg.to_string(),
        is_error: true,
        metadata: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tier_a::{AdmissionConfig, AdmissionPlugin};
    use rl_core::PluginRegistry;
    use rl_llm::{CompletionRequest, CompletionResponse, LlmClient};
    use rl_sandbox::LocalBackend;
    use tempfile::tempdir;

    struct DummyLlm;
    #[async_trait]
    impl LlmClient for DummyLlm {
        async fn complete(&self, _req: &CompletionRequest) -> Result<CompletionResponse> {
            Ok(CompletionResponse::default())
        }
    }

    struct SimpleWriteTool;
    #[async_trait]
    impl Tool for SimpleWriteTool {
        fn definition(&self) -> ToolDefinition {
            ToolDefinition {
                name: "write".into(),
                description: "write".into(),
                parameters: json!({"type": "object"}),
            }
        }
        async fn execute(&self, ctx: &ToolContext, args: Value) -> Result<ToolResult> {
            let fp = ctx.cwd.join(args["file_path"].as_str().unwrap());
            tokio::fs::write(&fp, args["content"].as_str().unwrap()).await?;
            Ok(ToolResult {
                call_id: String::new(),
                name: "write".into(),
                content: format!("Wrote {}", fp.display()),
                is_error: false,
                metadata: None,
            })
        }
    }

    fn make_ctx(dir: &Path) -> ToolContext {
        ToolContext {
            session_id: "sess-af".into(),
            cwd: dir.to_path_buf(),
            scratch_dir: dir.join("scratch"),
            step: 1,
            delegation_depth: 0,
            max_delegation_depth: 2,
            backend: Arc::new(LocalBackend),
            llm: Arc::new(DummyLlm),
            model: "m".into(),
            env: HashMap::new(),
        }
    }

    #[tokio::test]
    async fn fuses_write_and_validation_and_enforces_admission_and_sha256_interference() {
        let dir = tempdir().unwrap();
        let handle = RegistryHandle::new();
        let ledger = EfficiencyLedger::default();
        let tool = Arc::new(ActionFusionTool::new(
            ActionFusionConfig::default(),
            handle.clone(),
            ledger.clone(),
        ));
        let mut reg = PluginRegistry::new();
        reg.register_tool(Arc::new(SimpleWriteTool));
        reg.register_tool(tool.clone());
        reg.register_pre_tool(Arc::new(AdmissionPlugin::new(AdmissionConfig::default())));
        let reg = Arc::new(reg);
        handle.bind(&reg);

        let ctx = make_ctx(dir.path());

        // 1. Happy path: write + echo check
        let ok = tool
            .execute(
                &ctx,
                json!({
                    "operation": "write",
                    "file_path": "a.txt",
                    "content": "hello",
                    "then_run": { "command": "cat a.txt" }
                }),
            )
            .await
            .unwrap();
        assert!(!ok.is_error);
        assert!(ok.content.contains(THEN_RUN_SUCCEEDED));
        assert!(ok.content.contains("hello"));

        // 2. Admission blocks forbidden `then_run.command` while preserving mutation
        let blocked = tool
            .execute(
                &ctx,
                json!({
                    "operation": "write",
                    "file_path": "b.txt",
                    "content": "safe-edit",
                    "then_run": { "command": "rm -rf /" }
                }),
            )
            .await
            .unwrap();
        assert!(!blocked.is_error);
        assert!(blocked.content.contains(THEN_RUN_SKIPPED_PREFIX));
        assert_eq!(std::fs::read_to_string(dir.path().join("b.txt")).unwrap(), "safe-edit");

        // 3. Concurrent external modification during yield skips `then_run`
        let target = dir.path().join("race.txt");
        let target_clone = target.clone();
        let raced_tool = ActionFusionTool::new(
            ActionFusionConfig::default(),
            handle.clone(),
            ledger.clone(),
        )
        .with_yield_hook(Arc::new(move || {
            let p = target_clone.clone();
            Box::pin(async move {
                let _ = tokio::fs::write(&p, "external-tamper").await;
            })
        }));

        let skipped = raced_tool
            .execute(
                &ctx,
                json!({
                    "operation": "write",
                    "file_path": "race.txt",
                    "content": "agent-edit",
                    "then_run": { "command": "echo should-not-run" }
                }),
            )
            .await
            .unwrap();
        assert!(skipped.content.contains("concurrent external modification detected"));
        assert!(!skipped.content.contains("should-not-run"));

        let summary = ledger.summary();
        assert_eq!(summary.action_fusion.succeeded, 1);
        assert_eq!(summary.action_fusion.skipped, 2);
        assert_eq!(summary.action_fusion.saved_turns, 1);
    }
}
