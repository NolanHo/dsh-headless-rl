//! Native Rust E2B live MicroVM logarithmic turn-snapshot plugin (`turn_snapshot`).
//!
//! Mirrors `@isotope/dsh-turn-snapshot` v0.1.0 for pure-Rust `dsh-headless-rl`:
//! - Fires `POST <base_url>/v1/_sandbox/snapshot` before LLM steps matching the logarithmic
//!   checkpoint schedule (`2, 5, 9, 14, 20, 28, 38, 50, 65, 85, 115, 150`), staying within
//!   the default 16-snapshot E2B quota with zero mutation to RL prompt/response traces.
//! - On non-E2B Docker workers (`HTTP 501`) or quota exhaustion (`HTTP 429`), disables itself
//!   silently after the first response so rollouts are never blocked or failed.
//! - When an E2B MicroVM snapshot is later forked/resumed (`resumed == true`), increments
//!   `tree_depth` (preventing nested snapshots when `tree_depth >= max_tree_depth`) and returns
//!   `PreStepDecision::Reconfigure { seed, .. }` to hot-rebind the live `RolloutConfig.seed`
//!   so counterfactual forks diverge cleanly on the very next LLM step.

use std::collections::{BTreeSet, HashMap};
use std::fs::{OpenOptions, create_dir_all};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::Result;
use async_trait::async_trait;
use reqwest::Client;
use rl_core::{PreStepDecision, PreStepHook, StepUsageContext, ToolContext};
use rl_protocol::ChatMessage;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

pub const PLUGIN_ID: &str = "turn_snapshot";

/// Default logarithmic checkpoint schedule (12 checkpoints within default 16-snapshot E2B quota).
pub const DEFAULT_SCHEDULE_STEPS: &[u32] = &[2, 5, 9, 14, 20, 28, 38, 50, 65, 85, 115, 150];

/// Configuration for [`TurnSnapshotPlugin`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct TurnSnapshotConfig {
    pub schedule_steps: Vec<u32>,
    pub max_snapshots: u32,
    pub max_tree_depth: u32,
    pub timeout_ms: u64,
    pub events_log_path: PathBuf,
    pub label_prefix: String,
    pub base_url: Option<String>,
    pub api_key: Option<String>,
}

impl Default for TurnSnapshotConfig {
    fn default() -> Self {
        let schedule_steps = std::env::var("DSH_RL_SNAPSHOT_STEPS")
            .ok()
            .map(|raw| {
                raw.split(',')
                    .filter_map(|s| s.trim().parse::<u32>().ok())
                    .filter(|&n| n >= 1)
                    .collect::<Vec<_>>()
            })
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| DEFAULT_SCHEDULE_STEPS.to_vec());
        let max_tree_depth = std::env::var("DSH_RL_SNAPSHOT_MAX_TREE_DEPTH")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .map(|n| n.clamp(1, 8))
            .unwrap_or(1);
        Self {
            schedule_steps,
            max_snapshots: 12,
            max_tree_depth,
            timeout_ms: 360_000,
            events_log_path: PathBuf::from("/logs/agent/turn-snapshots.jsonl"),
            label_prefix: "log-step".to_string(),
            base_url: None,
            api_key: None,
        }
    }
}

/// Resolve `POST /v1/_sandbox/snapshot` from `DSH_RL_BASE_URL` / `DSH_BASE_URL`.
pub fn resolve_snapshot_url(base_url: &str) -> Option<String> {
    let trimmed = base_url.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return None;
    }
    if !(trimmed.starts_with("http://") || trimmed.starts_with("https://")) {
        return None;
    }
    if trimmed.ends_with("/v1") {
        Some(format!("{trimmed}/_sandbox/snapshot"))
    } else if trimmed.ends_with("/v1/chat/completions") {
        let prefix = trimmed.trim_end_matches("/chat/completions");
        Some(format!("{prefix}/_sandbox/snapshot"))
    } else {
        Some(format!("{trimmed}/v1/_sandbox/snapshot"))
    }
}

#[derive(Debug, Default)]
struct SnapshotState {
    snapshots_taken: u32,
    tree_depth: u32,
    disabled_by_proxy: bool,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct SnapshotResponse {
    #[allow(dead_code)]
    ok: Option<bool>,
    snapshot_id: Option<String>,
    e2b_snapshot_id: Option<String>,
    resumed: Option<bool>,
    run_id: Option<String>,
    sandbox_id: Option<String>,
    task_name: Option<String>,
    rollout_index: Option<u64>,
    seed: Option<u64>,
    resume_context: Option<Value>,
}

/// Zero-trace-mutation `PreStepHook` that drops live E2B MicroVM checkpoints on a
/// logarithmic step schedule and rebinds `seed` on snapshot fork resume.
pub struct TurnSnapshotPlugin {
    cfg: TurnSnapshotConfig,
    schedule: BTreeSet<u32>,
    states: Mutex<HashMap<String, SnapshotState>>,
}

impl TurnSnapshotPlugin {
    pub fn new(cfg: TurnSnapshotConfig) -> Self {
        let schedule = cfg.schedule_steps.iter().copied().filter(|&n| n >= 1).collect();
        Self {
            cfg,
            schedule,
            states: Mutex::new(HashMap::new()),
        }
    }

    fn resolve_base_url(&self, ctx: &ToolContext) -> Option<String> {
        self.cfg
            .base_url
            .clone()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| ctx.env.get("DSH_RL_BASE_URL").cloned().filter(|s| !s.trim().is_empty()))
            .or_else(|| ctx.env.get("DSH_BASE_URL").cloned().filter(|s| !s.trim().is_empty()))
            .or_else(|| std::env::var("DSH_RL_BASE_URL").ok().filter(|s| !s.trim().is_empty()))
            .or_else(|| std::env::var("DSH_BASE_URL").ok().filter(|s| !s.trim().is_empty()))
    }

    fn resolve_api_key(&self, ctx: &ToolContext) -> Option<String> {
        self.cfg
            .api_key
            .clone()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| ctx.env.get("DSH_RL_API_KEY").cloned().filter(|s| !s.trim().is_empty()))
            .or_else(|| ctx.env.get("DSH_API_KEY").cloned().filter(|s| !s.trim().is_empty()))
            .or_else(|| std::env::var("DSH_RL_API_KEY").ok().filter(|s| !s.trim().is_empty()))
            .or_else(|| std::env::var("DSH_API_KEY").ok().filter(|s| !s.trim().is_empty()))
    }

    fn append_event(path: &Path, mut rec: Value) {
        let ts_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        if let Some(obj) = rec.as_object_mut() {
            obj.entry("tsMs".to_string()).or_insert_with(|| json!(ts_ms));
        }
        if let Some(parent) = path.parent() {
            let _ = create_dir_all(parent);
        }
        if let Ok(mut fh) = OpenOptions::new().create(true).append(true).open(path) {
            let _ = writeln!(fh, "{rec}");
        }
    }
}

#[async_trait]
impl PreStepHook for TurnSnapshotPlugin {
    fn id(&self) -> &str {
        PLUGIN_ID
    }

    async fn before_step(
        &self,
        ctx: &ToolContext,
        _messages: &mut Vec<ChatMessage>,
        usage: &StepUsageContext,
    ) -> Result<PreStepDecision> {
        if ctx.delegation_depth > 0 {
            return Ok(PreStepDecision::Continue);
        }
        let global_step = usage.steps_taken;
        if !self.schedule.contains(&global_step) {
            return Ok(PreStepDecision::Continue);
        }

        let tree_depth = {
            let guard = self.states.lock().unwrap_or_else(|e| e.into_inner());
            let st = guard.get(&ctx.session_id);
            if let Some(st) = st {
                if st.disabled_by_proxy
                    || st.tree_depth >= self.cfg.max_tree_depth
                    || st.snapshots_taken >= self.cfg.max_snapshots
                {
                    return Ok(PreStepDecision::Continue);
                }
                st.tree_depth
            } else {
                0
            }
        };

        let Some(snap_url) = self
            .resolve_base_url(ctx)
            .as_deref()
            .and_then(resolve_snapshot_url)
        else {
            if let Ok(mut guard) = self.states.lock() {
                guard.entry(ctx.session_id.clone()).or_default().disabled_by_proxy = true;
            }
            eprintln!("[{PLUGIN_ID}] disabled_no_base_url globalStep={global_step}");
            return Ok(PreStepDecision::Continue);
        };

        let label = format!("{}-{global_step}", self.cfg.label_prefix);
        let body = json!({
            "label": label,
            "metadata": {
                "plugin": PLUGIN_ID,
                "version": "0.1.0",
                "globalStep": global_step,
                "step": global_step,
                "treeDepth": tree_depth,
                "sessionId": ctx.session_id,
            }
        });

        // Fresh no-proxy, zero-idle-pool client prevents stale keep-alive sockets across
        // E2B MicroVM freeze/resume cycles.
        let client = match Client::builder()
            .no_proxy()
            .pool_max_idle_per_host(0)
            .timeout(Duration::from_millis(self.cfg.timeout_ms))
            .build()
        {
            Ok(c) => c,
            Err(err) => {
                eprintln!("[{PLUGIN_ID}] client_build_error: {err}");
                return Ok(PreStepDecision::Continue);
            }
        };

        let mut req = client.post(&snap_url).json(&body);
        if let Some(key) = self.resolve_api_key(ctx) {
            req = req.bearer_auth(key.trim());
        }

        let t0 = Instant::now();
        let resp = match req.send().await {
            Ok(r) => r,
            Err(err) => {
                let rec = json!({
                    "event": "snapshot_exception",
                    "globalStep": global_step,
                    "elapsedMs": t0.elapsed().as_millis() as u64,
                    "error": err.to_string(),
                });
                eprintln!("[{PLUGIN_ID}] {rec}");
                Self::append_event(&self.cfg.events_log_path, rec);
                return Ok(PreStepDecision::Continue);
            }
        };

        let status = resp.status().as_u16();
        let elapsed_ms = t0.elapsed().as_millis() as u64;
        if status == 429 || status == 501 {
            if let Ok(mut guard) = self.states.lock() {
                guard.entry(ctx.session_id.clone()).or_default().disabled_by_proxy = true;
            }
            let rec = json!({
                "event": "disabled_by_proxy",
                "status": status,
                "globalStep": global_step,
                "elapsedMs": elapsed_ms,
            });
            eprintln!("[{PLUGIN_ID}] {rec}");
            Self::append_event(&self.cfg.events_log_path, rec);
            return Ok(PreStepDecision::Continue);
        }

        if !resp.status().is_success() {
            let err_body = resp.text().await.unwrap_or_default();
            let rec = json!({
                "event": "snapshot_http_error",
                "status": status,
                "globalStep": global_step,
                "elapsedMs": elapsed_ms,
                "body": err_body.chars().take(200).collect::<String>(),
            });
            eprintln!("[{PLUGIN_ID}] {rec}");
            Self::append_event(&self.cfg.events_log_path, rec);
            return Ok(PreStepDecision::Continue);
        }

        let data: SnapshotResponse = match resp.json().await {
            Ok(d) => d,
            Err(err) => {
                let rec = json!({
                    "event": "snapshot_json_parse_error",
                    "status": status,
                    "globalStep": global_step,
                    "elapsedMs": elapsed_ms,
                    "error": err.to_string(),
                });
                eprintln!("[{PLUGIN_ID}] {rec}");
                Self::append_event(&self.cfg.events_log_path, rec);
                return Ok(PreStepDecision::Continue);
            }
        };
        if data.resumed == Some(true) {
            let new_depth = {
                let mut guard = self.states.lock().unwrap_or_else(|e| e.into_inner());
                let st = guard.entry(ctx.session_id.clone()).or_default();
                st.tree_depth = st.tree_depth.saturating_add(1);
                st.tree_depth
            };
            let rec = json!({
                "event": "fork_resumed",
                "snapshotId": data.snapshot_id,
                "e2bSnapshotId": data.e2b_snapshot_id,
                "globalStep": global_step,
                "treeDepth": new_depth,
                "runId": data.run_id,
                "sandboxId": data.sandbox_id,
                "taskName": data.task_name,
                "rolloutIndex": data.rollout_index,
                "seed": data.seed,
                "resumeContext": data.resume_context,
            });
            eprintln!("[{PLUGIN_ID}] {rec}");
            Self::append_event(&self.cfg.events_log_path, rec);

            // Optional guided continuation message (pure_fork leaves this None).
            let inject_msg = data
                .resume_context
                .as_ref()
                .and_then(|v| v.get("injectUserMessage"))
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);

            return Ok(PreStepDecision::Reconfigure {
                seed: data.seed,
                inject_user_message: inject_msg,
                reset_wall_clock: true,
            });
        }

        let taken = {
            let mut guard = self.states.lock().unwrap_or_else(|e| e.into_inner());
            let st = guard.entry(ctx.session_id.clone()).or_default();
            st.snapshots_taken = st.snapshots_taken.saturating_add(1);
            st.snapshots_taken
        };
        let rec = json!({
            "event": "snapshot_created",
            "snapshotId": data.snapshot_id,
            "e2bSnapshotId": data.e2b_snapshot_id,
            "label": label,
            "globalStep": global_step,
            "treeDepth": tree_depth,
            "snapshotsTaken": taken,
            "elapsedMs": elapsed_ms,
        });
        eprintln!("[{PLUGIN_ID}] {rec}");
        Self::append_event(&self.cfg.events_log_path, rec);
        Ok(PreStepDecision::Continue)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::Arc;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    fn dummy_ctx(base_url: Option<String>, delegation_depth: u32) -> ToolContext {
        struct NullLlm;
        #[async_trait]
        impl rl_llm::LlmClient for NullLlm {
            async fn complete(
                &self,
                _req: &rl_llm::CompletionRequest,
            ) -> Result<rl_llm::CompletionResponse> {
                unreachable!()
            }
        }
        let mut env = HashMap::new();
        if let Some(u) = base_url {
            env.insert("DSH_RL_BASE_URL".into(), u);
        }
        ToolContext {
            session_id: "sess-test".into(),
            cwd: PathBuf::from("."),
            scratch_dir: PathBuf::from("/tmp"),
            step: 1,
            delegation_depth,
            max_delegation_depth: 2,
            backend: Arc::new(rl_sandbox::LocalBackend),
            llm: Arc::new(NullLlm),
            model: "test-model".into(),
            env,
        }
    }

    async fn spawn_mock_proxy(status_line: &'static str, body: &'static str) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            for _ in 0..4 {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = [0u8; 4096];
                let _ = sock.read(&mut buf).await;
                let resp = format!(
                    "HTTP/1.1 {status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        });
        format!("http://{addr}/v1")
    }

    #[test]
    fn resolves_snapshot_urls() {
        assert_eq!(
            resolve_snapshot_url("http://127.0.0.1:18080"),
            Some("http://127.0.0.1:18080/v1/_sandbox/snapshot".to_string())
        );
        assert_eq!(
            resolve_snapshot_url("http://127.0.0.1:18080/v1/"),
            Some("http://127.0.0.1:18080/v1/_sandbox/snapshot".to_string())
        );
        assert_eq!(
            resolve_snapshot_url("https://proxy.example.com/api/v1"),
            Some("https://proxy.example.com/api/v1/_sandbox/snapshot".to_string())
        );
        assert_eq!(resolve_snapshot_url(""), None);
    }

    #[tokio::test]
    async fn creates_snapshot_on_scheduled_step_and_rebinds_seed_on_resume() {
        let dir = tempfile::tempdir().unwrap();
        let log_path = dir.path().join("turn-snapshots.jsonl");
        let base_url = spawn_mock_proxy(
            "200 OK",
            r#"{"ok":true,"snapshotId":"snap_1","e2bSnapshotId":"e2b_1","resumed":false}"#,
        )
        .await;
        let plugin = TurnSnapshotPlugin::new(TurnSnapshotConfig {
            schedule_steps: vec![2, 5],
            events_log_path: log_path.clone(),
            base_url: Some(base_url),
            ..Default::default()
        });
        let ctx = dummy_ctx(None, 0);
        let mut msgs = Vec::new();

        // Step 1: not scheduled
        let u1 = StepUsageContext { steps_taken: 1, ..Default::default() };
        assert_eq!(
            plugin.before_step(&ctx, &mut msgs, &u1).await.unwrap(),
            PreStepDecision::Continue
        );
        assert_eq!(
            plugin.states.lock().unwrap().get(&ctx.session_id).map(|s| s.snapshots_taken).unwrap_or(0),
            0
        );

        // Step 2: scheduled -> snapshot created
        let u2 = StepUsageContext { steps_taken: 2, ..Default::default() };
        assert_eq!(
            plugin.before_step(&ctx, &mut msgs, &u2).await.unwrap(),
            PreStepDecision::Continue
        );
        assert_eq!(
            plugin.states.lock().unwrap().get(&ctx.session_id).map(|s| s.snapshots_taken).unwrap_or(0),
            1
        );

        // Resumed fork -> rebinds seed, resets wall clock & caps tree_depth
        let resume_url = spawn_mock_proxy(
            "200 OK",
            r#"{"ok":true,"snapshotId":"snap_1","resumed":true,"seed":9001,"rolloutIndex":3,"resumeContext":{"mode":"pure_fork"}}"#,
        )
        .await;
        let plugin2 = TurnSnapshotPlugin::new(TurnSnapshotConfig {
            schedule_steps: vec![2, 5],
            events_log_path: log_path.clone(),
            base_url: Some(resume_url),
            ..Default::default()
        });
        let dec = plugin2.before_step(&ctx, &mut msgs, &u2).await.unwrap();
        assert_eq!(
            dec,
            PreStepDecision::Reconfigure {
                seed: Some(9001),
                inject_user_message: None,
                reset_wall_clock: true,
            }
        );
        assert_eq!(
            plugin2.states.lock().unwrap().get(&ctx.session_id).map(|s| s.tree_depth).unwrap_or(0),
            1
        );

        // Step 5 in resumed fork: tree_depth == max_tree_depth (1) -> no nested snapshot
        let u5 = StepUsageContext { steps_taken: 5, ..Default::default() };
        assert_eq!(
            plugin2.before_step(&ctx, &mut msgs, &u5).await.unwrap(),
            PreStepDecision::Continue
        );
        assert_eq!(
            plugin2.states.lock().unwrap().get(&ctx.session_id).map(|s| s.snapshots_taken).unwrap_or(0),
            0
        );
    }

    #[tokio::test]
    async fn disables_silently_on_501_non_e2b_proxy() {
        let dir = tempfile::tempdir().unwrap();
        let base_url = spawn_mock_proxy("501 Not Implemented", r#"{"error":"docker"}"#).await;
        let plugin = TurnSnapshotPlugin::new(TurnSnapshotConfig {
            schedule_steps: vec![2, 5],
            events_log_path: dir.path().join("snaps.jsonl"),
            base_url: Some(base_url),
            ..Default::default()
        });
        let ctx = dummy_ctx(None, 0);
        let mut msgs = Vec::new();
        let u2 = StepUsageContext { steps_taken: 2, ..Default::default() };
        assert_eq!(
            plugin.before_step(&ctx, &mut msgs, &u2).await.unwrap(),
            PreStepDecision::Continue
        );
        assert!(plugin.states.lock().unwrap().get(&ctx.session_id).is_some_and(|s| s.disabled_by_proxy));
    }
}
