//! Clean-slate Stuck-Escalation Diagnoser (`StuckEscalationPlugin` / Wave 15).
//!
//! Inspired by Goose's `LeadWorker` failure-threshold escalation, upgraded with our
//! Wave 13 clean-slate zero-parent-history architecture so main-thread KV-Cache is
//! NEVER invalidated:
//! - Tracks consecutive failing verification/execution rounds (`PostToolHook`).
//! - Resets cleanly whenever a build/test command passes (`exit_code == 0`).
//! - Once `consecutive_failures >= failure_threshold` (default `4`), runs a bounded
//!   clean-slate read-only root-cause diagnoser (`PreStepHook`) with `<SESSION_TURN_INDEX>`,
//!   `<RECENT_FAILURE_LOG>`, `<WORKSPACE_GROUND_TRUTH>`, and `read_session_turns` (max 6 steps,
//!   unbounded output), then appends `<STUCK_ESCALATION_DIAGNOSIS>` as a user message to
//!   break debug spirals without mutating prior history.

use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use anyhow::Result;
use async_trait::async_trait;
use rl_core::{
    PostToolHook, PreStepDecision, PreStepHook, RegistryHandle, StepUsageContext, ToolContext,
};
use rl_llm::CompletionRequest;
use rl_protocol::{ChatMessage, MessageRole, ToolCall, ToolResult};
use serde::{Deserialize, Serialize};

use super::fork_inspector::{ForkInspectorPlugin, MUTATING_TOOLS};

/// Configuration for [`StuckEscalationPlugin`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct StuckEscalationConfig {
    /// Consecutive failing execution steps required to trigger a clean-slate diagnosis (default: `4`).
    pub failure_threshold: u32,
    /// Maximum clean-slate diagnoses per rollout (default: `2`).
    pub max_escalations: u32,
    /// Minimum rollout step before escalation may trigger (default: `6`).
    pub min_steps: u32,
    /// Maximum read-only tool steps per diagnosis call (default: `6`).
    pub max_diagnoser_steps: u32,
    /// Sampling temperature for the diagnoser (default: `0.6`; avoids greedy `T=0.0` repetition loops on reasoning models).
    pub temperature: f32,
    /// Optional reasoning effort for diagnoser calls (default: `Some("medium")`).
    pub reasoning_effort: Option<String>,
    /// Optional stronger/different model ID for the diagnoser (`None` = current rollout model).
    pub diagnoser_model: Option<String>,
    /// Wall-clock timeout in ms for one diagnosis (default: `240_000`).
    pub timeout_ms: u64,
}

impl Default for StuckEscalationConfig {
    fn default() -> Self {
        Self {
            failure_threshold: 4,
            max_escalations: 2,
            min_steps: 6,
            max_diagnoser_steps: 6,
            temperature: 0.6,
            reasoning_effort: Some("medium".to_string()),
            diagnoser_model: None,
            timeout_ms: 240_000,
        }
    }
}

#[derive(Debug, Default, Clone)]
struct SessionStuckState {
    consecutive_failures: u32,
    escalations_used: u32,
    pending_escalation: bool,
    recent_failures: VecDeque<String>,
}

pub struct StuckEscalationPlugin {
    config: StuckEscalationConfig,
    registry: RegistryHandle,
    state: Mutex<HashMap<String, SessionStuckState>>,
}

impl StuckEscalationPlugin {
    pub fn new(config: StuckEscalationConfig, registry: RegistryHandle) -> Self {
        Self {
            config,
            registry,
            state: Mutex::new(HashMap::new()),
        }
    }

    fn looks_like_failure(call: &ToolCall, result: &ToolResult) -> bool {
        if !matches!(call.name.as_str(), "bash" | "run_code" | "edit" | "apply_patch") {
            return false;
        }
        if result.is_error {
            return true;
        }
        if let Some(code) = result
            .metadata
            .as_ref()
            .and_then(|m| m.get("exit_code"))
            .and_then(|v| v.as_i64())
            && code != 0
        {
            return true;
        }
        let body = result.content.as_str();
        body.contains("ToolCallError:")
            || body.contains("Traceback (most recent call last)")
            || body.contains("AssertionError")
            || body.contains("FAILED")
            || body.contains("error[E")
            || body.contains("SyntaxError:")
            || body.contains("IndentationError:")
            || body.contains("panic:")
    }

    fn looks_like_clean_verification_pass(call: &ToolCall, result: &ToolResult) -> bool {
        if result.is_error || Self::looks_like_failure(call, result) {
            return false;
        }
        let args_str = call.arguments.to_string().to_ascii_lowercase();
        let is_verify_cmd = args_str.contains("pytest")
            || args_str.contains("unittest")
            || args_str.contains("cargo test")
            || args_str.contains("cargo check")
            || args_str.contains("go test")
            || args_str.contains("npm test")
            || args_str.contains("pnpm test")
            || args_str.contains("jest")
            || args_str.contains("vitest")
            || args_str.contains("ctest")
            || args_str.contains("make test");
        if !is_verify_cmd {
            return false;
        }
        let body = result.content.to_ascii_lowercase();
        body.contains("passed")
            || body.contains("test result: ok")
            || body.contains("ok (")
            || body.contains("0 failed")
            || result
                .metadata
                .as_ref()
                .and_then(|m| m.get("exit_code"))
                .and_then(|v| v.as_i64())
                == Some(0)
    }

    async fn run_clean_slate_diagnosis(
        &self,
        ctx: &ToolContext,
        parent_messages: &[ChatMessage],
        recent_failures: &[String],
        escalation_idx: u32,
    ) -> Result<Option<String>> {
        let Some(registry) = self.registry.upgrade() else {
            return Ok(None);
        };
        let mut tool_defs = registry.tool_definitions();
        let ptc_mode = tool_defs.len() == 1 && tool_defs[0].name == "run_code";
        tool_defs.push(ForkInspectorPlugin::read_session_turns_tool_def());

        let (ground_truth, _) = ForkInspectorPlugin::collect_workspace_ground_truth(ctx).await;
        let turn_index = ForkInspectorPlugin::build_session_turn_index(parent_messages, false);
        let ro_hint = if ptc_mode {
            "Use `run_code` strictly for READ-ONLY inspection (reading files, git diff, or inline read-only probes). NEVER modify workspace files."
        } else {
            "Use strictly READ-ONLY tools (`read`, `grep`, `glob`, or read-only `bash`). NEVER modify workspace files."
        };
        let mut sys = format!(
            concat!(
                "You are a CLEAN-SLATE ROOT-CAUSE DIAGNOSER (escalation {}/{}).\n",
                "The primary coding agent has failed {} consecutive execution attempts and may be stuck on a wrong assumption.\n",
                "Rules:\n",
                "- You have at most {} read-only tool calls. Stop early as soon as you pinpoint the violated assumption.\n",
                "- {}\n",
                "- Use `read_session_turns` if you need earlier user requirements or what approaches the agent already tried.\n",
                "- Do NOT write patches or modify files. Output a concise, evidence-backed Root Cause & Pivot Plan:\n",
                "  1. Violated assumption / true root cause (cite exact file/line/symbol/error).\n",
                "  2. Why the recent attempts kept failing.\n",
                "  3. Concrete next step to break the loop."
            ),
            escalation_idx,
            self.config.max_escalations,
            self.config.failure_threshold,
            self.config.max_diagnoser_steps.max(1),
            ro_hint
        );
        if ptc_mode
            && let Some(parent_sys) = parent_messages
                .first()
                .filter(|m| m.role == MessageRole::System)
                .and_then(|m| m.content.as_deref())
            && let Some(idx) = parent_sys.find("## Writing code for run_code")
        {
            sys.push_str("\n\n");
            sys.push_str(&parent_sys[idx..]);
        }

        let failures_block = recent_failures
            .iter()
            .enumerate()
            .map(|(i, s)| format!("--- Failure #{} ---\n{}", i + 1, s))
            .collect::<Vec<_>>()
            .join("\n\n");

        let user_payload = format!(
            "<SESSION_TURN_INDEX>\n{turn_index}\n</SESSION_TURN_INDEX>\n\n<RECENT_FAILURE_LOG>\n{failures_block}\n</RECENT_FAILURE_LOG>\n\n<WORKSPACE_GROUND_TRUTH cwd=\"{}\">\n{ground_truth}\n</WORKSPACE_GROUND_TRUTH>\n\nIndependently diagnose the true root cause behind these consecutive failures and provide a concrete pivot plan.",
            ctx.cwd.display()
        );

        let mut diag_messages = vec![
            ChatMessage::system(sys),
            ChatMessage::user(user_payload),
        ];

        let model = self
            .config
            .diagnoser_model
            .clone()
            .unwrap_or_else(|| ctx.model.clone());
        let deadline = Instant::now() + Duration::from_millis(self.config.timeout_ms.max(15_000));
        let max_steps = self.config.max_diagnoser_steps.max(1);

        for step in 0..=max_steps {
            let final_only = step == max_steps;
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Ok(None);
            }
            if final_only {
                diag_messages.push(ChatMessage::user(
                    "Read-only budget exhausted. Output your concise Root Cause & Pivot Plan now.",
                ));
            }
            let req = CompletionRequest {
                model: model.clone(),
                messages: diag_messages.clone(),
                tools: if final_only {
                    Vec::new()
                } else {
                    tool_defs.clone()
                },
                temperature: Some(self.config.temperature),
                top_p: None,
                max_tokens: None,
                seed: None,
                reasoning_effort: self.config.reasoning_effort.clone(),
                stream: true,
                logprobs: false,
                top_logprobs: None,
                return_token_ids: false,
                prompt_token_ids: None,
                extra_body: serde_json::Map::new(),
            };
            let resp = match tokio::time::timeout(remaining, ctx.llm.complete(&req)).await {
                Ok(Ok(r)) => r,
                _ => return Ok(None),
            };
            diag_messages.push(ChatMessage::assistant(
                resp.content.clone(),
                None,
                resp.tool_calls.clone(),
            ));

            if resp.tool_calls.is_empty() || final_only {
                let text = resp.content.unwrap_or_default().trim().to_string();
                if text.is_empty() {
                    return Ok(None);
                }
                return Ok(Some(ForkInspectorPlugin::truncate_utf8(&text, 6_000)));
            }

            for tc in &resp.tool_calls {
                if tc.name == "read_session_turns" {
                    let out = ForkInspectorPlugin::execute_read_session_turns(
                        parent_messages,
                        &tc.arguments,
                    );
                    diag_messages.push(ChatMessage::tool(&tc.id, &tc.name, out));
                    continue;
                }
                if MUTATING_TOOLS.contains(&tc.name.as_str()) {
                    diag_messages.push(ChatMessage::tool(
                        &tc.id,
                        &tc.name,
                        format!("Denied: `{}` is mutating and disabled during read-only diagnosis.", tc.name),
                    ));
                    continue;
                }
                let Some(tool) = registry.get_tool(&tc.name) else {
                    diag_messages.push(ChatMessage::tool(
                        &tc.id,
                        &tc.name,
                        format!("Tool `{}` is unavailable.", tc.name),
                    ));
                    continue;
                };
                let rem_tool = deadline.saturating_duration_since(Instant::now());
                if rem_tool.is_zero() {
                    return Ok(None);
                }
                let out = match tokio::time::timeout(rem_tool, tool.execute(ctx, tc.arguments.clone())).await {
                    Ok(Ok(res)) => ForkInspectorPlugin::truncate_utf8(&res.content, 12_000),
                    Ok(Err(e)) => format!("Tool error: {e}"),
                    Err(_) => "Tool timed out during diagnosis.".to_string(),
                };
                diag_messages.push(ChatMessage::tool(&tc.id, &tc.name, out));
            }
        }
        Ok(None)
    }
}

#[async_trait]
impl PostToolHook for StuckEscalationPlugin {
    fn id(&self) -> &str {
        "stuck_escalation"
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
        let mut guard = self.state.lock().unwrap();
        let st = guard.entry(ctx.session_id.clone()).or_default();

        if Self::looks_like_clean_verification_pass(call, result) {
            st.consecutive_failures = 0;
            st.pending_escalation = false;
            st.recent_failures.clear();
            return Ok(());
        }

        if Self::looks_like_failure(call, result) {
            st.consecutive_failures += 1;
            let snippet = format!(
                "[step {} tool={}] {}",
                ctx.step,
                call.name,
                ForkInspectorPlugin::truncate_utf8(result.content.trim(), 1_400)
            );
            if st.recent_failures.len() >= 4 {
                st.recent_failures.pop_front();
            }
            st.recent_failures.push_back(snippet);

            if st.consecutive_failures >= self.config.failure_threshold
                && st.escalations_used < self.config.max_escalations
            {
                st.pending_escalation = true;
            }
        }
        Ok(())
    }
}

#[async_trait]
impl PreStepHook for StuckEscalationPlugin {
    fn id(&self) -> &str {
        "stuck_escalation"
    }

    async fn before_step(
        &self,
        ctx: &ToolContext,
        messages: &mut Vec<ChatMessage>,
        _usage: &StepUsageContext,
    ) -> Result<PreStepDecision> {
        if ctx.delegation_depth > 0 || ctx.step < self.config.min_steps {
            return Ok(PreStepDecision::Continue);
        }

        let (escalation_idx, recent_failures) = {
            let mut guard = self.state.lock().unwrap();
            let Some(st) = guard.get_mut(&ctx.session_id) else {
                return Ok(PreStepDecision::Continue);
            };
            if !st.pending_escalation || st.escalations_used >= self.config.max_escalations {
                return Ok(PreStepDecision::Continue);
            }
            st.pending_escalation = false;
            st.consecutive_failures = 0;
            st.escalations_used += 1;
            let failures: Vec<String> = st.recent_failures.iter().cloned().collect();
            st.recent_failures.clear();
            (st.escalations_used, failures)
        };

        tracing::info!(
            session_id = %ctx.session_id,
            step = ctx.step,
            escalation = escalation_idx,
            "StuckEscalationPlugin triggering clean-slate root-cause diagnosis"
        );

        match self
            .run_clean_slate_diagnosis(ctx, messages, &recent_failures, escalation_idx)
            .await
        {
            Ok(Some(diag)) => Ok(PreStepDecision::InjectUserMessage(format!(
                "<STUCK_ESCALATION_DIAGNOSIS round=\"{escalation_idx}/{}\">\n{}\n</STUCK_ESCALATION_DIAGNOSIS>\n\nUse this independent root-cause diagnosis to verify or revise your hypothesis before making the next edit.",
                self.config.max_escalations, diag
            ))),
            Ok(None) => Ok(PreStepDecision::Continue),
            Err(err) => {
                tracing::warn!(error = %err, "StuckEscalationPlugin failed open");
                Ok(PreStepDecision::Continue)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use rl_core::PluginRegistry;
    use rl_llm::{CompletionResponse, LlmClient};
    use rl_protocol::TokenUsage;
    use rl_sandbox::LocalBackend;
    use serde_json::json;
    use tempfile::tempdir;

    struct StubLlm;

    #[async_trait]
    impl LlmClient for StubLlm {
        async fn complete(&self, _req: &CompletionRequest) -> Result<CompletionResponse> {
            Ok(CompletionResponse {
                id: Some("diag-1".to_string()),
                content: Some(
                    "Root cause: missing export in parser.py line 12. Pivot: export parse_expr."
                        .to_string(),
                ),
                reasoning_content: None,
                tool_calls: Vec::new(),
                usage: TokenUsage::default(),
                finish_reason: Some("stop".to_string()),
                prompt_token_ids: Vec::new(),
                response_token_ids: Vec::new(),
                response_logprobs: Vec::new(),
                response_top_logprobs: Vec::new(),
                upstream_retry_wait_ms: 0,
            })
        }
    }

    #[tokio::test]
    async fn triggers_clean_slate_diagnosis_after_failure_threshold_and_resets_on_pass() {
        let dir = tempdir().unwrap();
        let scratch = tempdir().unwrap();
        let reg = Arc::new(PluginRegistry::new());
        let handle = RegistryHandle::new();
        handle.bind(&reg);
        let plugin = StuckEscalationPlugin::new(
            StuckEscalationConfig {
                failure_threshold: 3,
                max_escalations: 2,
                min_steps: 2,
                ..Default::default()
            },
            handle,
        );
        let ctx = ToolContext {
            session_id: "s-stuck".to_string(),
            cwd: dir.path().to_path_buf(),
            scratch_dir: scratch.path().to_path_buf(),
            step: 4,
            delegation_depth: 0,
            max_delegation_depth: 2,
            backend: Arc::new(LocalBackend),
            llm: Arc::new(StubLlm),
            model: "test-model".to_string(),
            env: HashMap::new(),
        };

        let call = ToolCall {
            id: "c1".into(),
            name: "bash".into(),
            arguments: json!({ "command": "pytest" }),
        };
        let mut fail_res = ToolResult {
            call_id: "c1".into(),
            name: "bash".into(),
            content: "FAILED tests/test_a.py".into(),
            is_error: true,
            metadata: Some(json!({ "exit_code": 1 })),
        };
        let mut msgs = vec![ChatMessage::user("Fix parser bug")];
        let usage = StepUsageContext::default();

        // 2 failures -> not yet triggered
        plugin.after_tool(&ctx, &call, &mut fail_res).await.unwrap();
        plugin.after_tool(&ctx, &call, &mut fail_res).await.unwrap();
        assert_eq!(
            plugin.before_step(&ctx, &mut msgs, &usage).await.unwrap(),
            PreStepDecision::Continue
        );

        // Clean pass resets streak!
        let mut ok_res = ToolResult {
            call_id: "c2".into(),
            name: "bash".into(),
            content: "3 passed in 0.1s".into(),
            is_error: false,
            metadata: Some(json!({ "exit_code": 0 })),
        };
        plugin.after_tool(&ctx, &call, &mut ok_res).await.unwrap();
        plugin.after_tool(&ctx, &call, &mut fail_res).await.unwrap();
        assert_eq!(
            plugin.before_step(&ctx, &mut msgs, &usage).await.unwrap(),
            PreStepDecision::Continue
        );

        // 2 more failures (total 3 consecutive) -> triggers clean-slate diagnosis!
        plugin.after_tool(&ctx, &call, &mut fail_res).await.unwrap();
        plugin.after_tool(&ctx, &call, &mut fail_res).await.unwrap();
        match plugin.before_step(&ctx, &mut msgs, &usage).await.unwrap() {
            PreStepDecision::InjectUserMessage(text) => {
                assert!(text.contains("<STUCK_ESCALATION_DIAGNOSIS round=\"1/2\">"));
                assert!(text.contains("missing export in parser.py"));
            }
            other => panic!("expected InjectUserMessage, got {other:?}"),
        }
    }
}
