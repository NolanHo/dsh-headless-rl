//! Agent Handoff hook (`PreStepHook`) — replaces lossy `better-compact` / summarization.
//!
//! Instead of "compressing" (which biases the model toward discarding details), `HandoffPlugin`
//! frames context rollover as **handing off a complete, self-contained engineering baton** to a
//! successor agent continuing the exact same task:
//! - Default trigger threshold is **`600_000` tokens** (configurable via `--handoff-trigger-tokens`
//!   or `--compaction-trigger-tokens`) so normal sessions keep 100% raw history and KV-cache.
//! - Uses a **7-section anti-failure-mode Handoff Brief** (`[Agent Handoff Brief]`) designed to
//!   prevent the 6 recurring handoff failure modes:
//!   1. Spec Drift (original contract & hard constraints)
//!   2. Baseline / Environment Loss (venv/conda, build cmds, baseline timings)
//!   3. Unverified Claim Drift (strict separation of verified evidence vs unverified items)
//!   4. Anchor Loss (exact touched file paths, symbols, line ranges)
//!   5. Dead-End Amnesia (tried & failed hypotheses + why, so successor never repeats them)
//!   6. Cold-Start Stutter (exact immediate next command/edit)
//! - Supports `--handoff-mode structured|no-dead-ends|legacy-compact` for direct ablation of
//!   handoff failure modes.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use anyhow::{Result, bail};
use async_trait::async_trait;
use regex::Regex;
use rl_core::{PreStepDecision, PreStepHook, StepUsageContext, ToolContext};
use rl_llm::CompletionRequest;
use rl_protocol::{ChatMessage, MessageRole};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tracing::warn;

use crate::sol_pi::economic_compact::{EconomicCompactionController, EconomicCompactionInput};

/// Callback supplying active TODO items to preserve across agent handoffs.
pub type TodoProvider = Arc<dyn Fn() -> Vec<String> + Send + Sync>;

/// Handoff prompt strategy for controlled failure-mode ablations.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HandoffMode {
    /// Full 7-section structured engineering handoff brief (default).
    #[default]
    Structured,
    /// Structured handoff omitting the "Failed Hypotheses & Dead Ends" section (ablation arm).
    NoDeadEnds,
    /// Legacy generic 4-bullet compaction summary (control arm for handoff vs compaction ablation).
    LegacyCompact,
}

impl HandoffMode {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "structured" | "handoff" | "full" => Ok(Self::Structured),
            "no_dead_ends" | "no-dead-ends" => Ok(Self::NoDeadEnds),
            "legacy_compact" | "legacy-compact" | "legacy" | "compact" => Ok(Self::LegacyCompact),
            other => bail!(
                "unknown handoff mode {:?}; expected `structured`, `no-dead-ends`, or `legacy-compact`",
                other
            ),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Structured => "structured",
            Self::NoDeadEnds => "no-dead-ends",
            Self::LegacyCompact => "legacy-compact",
        }
    }
}

/// Configuration for [`HandoffPlugin`] (aliased as `CompactionConfig` for backward compatibility).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct HandoffConfig {
    /// Explicit token threshold that triggers handoff (default: `Some(600_000)`).
    pub trigger_tokens: Option<u64>,
    /// Context window fraction fallback used only if `trigger_tokens` is explicitly `None` (default: `0.80`).
    pub trigger_ratio: f64,
    /// Minimum number of trailing messages kept verbatim (default: `10`).
    pub keep_recent_messages: usize,
    /// Optional hard output token cap for the handoff brief LLM request (`None` by default = no artificial truncation; lets the serving endpoint / thinking model use its full output limit).
    pub summary_max_tokens: Option<u32>,
    /// Consecutive handoff generation failures before deterministic fallback (default: `2`).
    pub max_pressure_failures: u32,
    /// Prompt framing mode (`structured`, `no-dead-ends`, or `legacy-compact`).
    pub mode: HandoffMode,
    /// Optional cumulative token-budget milestone interval triggering adaptive O(N^2)-preventing
    /// handoffs (e.g. `Some(0.25)` triggers at 25%, 50%, 75% of `max_total_tokens` whenever
    /// active context exceeds `adaptive_min_context_tokens`). `None` by default so short tasks
    /// keep 100% raw history until `trigger_tokens` (`600K`).
    pub adaptive_budget_ratio: Option<f64>,
    /// Minimum active single-turn context tokens required before adaptive budget-slope handoff
    /// may fire (default: `55_000`). Prevents premature handoff on short/medium sessions.
    pub adaptive_min_context_tokens: u64,
    /// Maximum number of adaptive budget-slope handoffs per session (default: `3`).
    pub adaptive_max_handoffs: u32,
}

impl Default for HandoffConfig {
    fn default() -> Self {
        Self {
            trigger_tokens: Some(600_000),
            trigger_ratio: 0.80,
            keep_recent_messages: 10,
            summary_max_tokens: None,
            max_pressure_failures: 2,
            mode: HandoffMode::Structured,
            adaptive_budget_ratio: None,
            adaptive_min_context_tokens: 55_000,
            adaptive_max_handoffs: 3,
        }
    }
}

/// Backward-compatible alias for [`HandoffConfig`].
pub type CompactionConfig = HandoffConfig;

#[derive(Debug, Default)]
struct HandoffState {
    pressure_failures: u32,
    handed_off_last_step: bool,
    handoff_count: u32,
}

/// Pre-step hook generating a complete structured Agent Handoff Brief (with deterministic fallback).
pub struct HandoffPlugin {
    config: HandoffConfig,
    todo_provider: Option<TodoProvider>,
    economic_gate: Option<Arc<EconomicCompactionController>>,
    states: Mutex<HashMap<String, HandoffState>>,
}

/// Backward-compatible alias for [`HandoffPlugin`].
pub type CompactionPlugin = HandoffPlugin;

impl HandoffPlugin {
    pub fn new(config: HandoffConfig, todo_provider: Option<TodoProvider>) -> Self {
        Self {
            config,
            todo_provider,
            economic_gate: None,
            states: Mutex::new(HashMap::new()),
        }
    }

    pub fn with_economic_gate(mut self, gate: Option<Arc<EconomicCompactionController>>) -> Self {
        self.economic_gate = gate;
        self
    }

    fn estimate_tokens(messages: &[ChatMessage]) -> u64 {
        let mut total_chars: usize = 0;
        for msg in messages {
            total_chars = total_chars.saturating_add(16);
            if let Some(c) = &msg.content {
                total_chars = total_chars.saturating_add(c.len());
            }
            if let Some(rc) = &msg.reasoning_content {
                total_chars = total_chars.saturating_add(rc.len());
            }
            for tc in &msg.tool_calls {
                total_chars = total_chars
                    .saturating_add(tc.name.len())
                    .saturating_add(tc.arguments.to_string().len());
            }
        }
        (total_chars / 4) as u64
    }

    fn compute_split_index(&self, messages: &[ChatMessage], prefix_end: usize) -> Option<usize> {
        let desired = messages
            .len()
            .saturating_sub(self.config.keep_recent_messages);
        if desired <= prefix_end {
            return None;
        }
        let mut split = desired;
        while split > prefix_end && messages[split].role == MessageRole::Tool {
            split -= 1;
        }
        if split <= prefix_end {
            split = desired;
            while split < messages.len() && messages[split].role == MessageRole::Tool {
                split += 1;
            }
        }
        if split <= prefix_end || split >= messages.len() {
            return None;
        }
        Some(split)
    }

    fn build_handoff_prompt(
        &self,
        transcript: &str,
        touched_files: &[String],
        active_todos: &[String],
    ) -> (String, String) {
        let mut extra_context = String::new();
        if !touched_files.is_empty() {
            extra_context.push_str("Known touched/inspected file paths:\n");
            for path in touched_files.iter().take(40) {
                extra_context.push_str("- ");
                extra_context.push_str(path);
                extra_context.push('\n');
            }
            extra_context.push('\n');
        }
        if !active_todos.is_empty() {
            extra_context.push_str("Active TODOs:\n");
            for todo in active_todos {
                extra_context.push_str("- ");
                extra_context.push_str(todo);
                extra_context.push('\n');
            }
            extra_context.push('\n');
        }

        match self.config.mode {
            HandoffMode::LegacyCompact => (
                "You produce compact, accurate working-memory summaries for an autonomous coding agent."
                    .to_string(),
                format!(
                    "Summarize the following earlier agent conversation concisely for continuation.\n\
                     Preserve: (1) user goal and constraints, (2) verified discoveries and root causes, \
                     (3) code edits made and test outcomes, (4) remaining next steps.\n\
                     Be factual and concise; omit verbose logs.\n\n{extra_context}{transcript}"
                ),
            ),
            HandoffMode::Structured => (
                "You are writing a high-fidelity Engineering Handoff Brief for a successor autonomous coding agent taking over your active workspace. Your priority is ZERO information loss of reusable technical state, exact anchors, verified vs unverified facts, and failed dead ends — NOT terse compression."
                    .to_string(),
                format!(
                    concat!(
                        "You are handing off this active engineering session to a fresh successor agent who will immediately continue the task in the SAME workspace without seeing the older transcript.\n\n",
                        "Write a complete, structured Handoff Brief using EXACTLY these 7 sections so the successor loses ZERO critical state and never repeats a failed experiment:\n\n",
                        "## 1. Original Task Contract & Hard Constraints\n",
                        "- Restate the exact user goal, required deliverables/output paths, invariants, performance targets, and explicit prohibitions.\n\n",
                        "## 2. Environment, Build Commands & Baseline Metrics\n",
                        "- Exact working directory, active virtualenv/conda/compiler/runtime paths, exact working build/test/benchmark commands, and any measured baseline numbers.\n\n",
                        "## 3. Verified Facts & Passing Evidence\n",
                        "- ONLY facts directly observed from command outputs (cite exact command, exit code, and key result/metric). Never mark an unrun check as passing.\n\n",
                        "## 4. Touched Files & Exact Code Anchors\n",
                        "- Every modified or critical file with exact path, key symbols/functions, approximate line ranges, and what was changed vs still unmodified.\n\n",
                        "## 5. Failed Hypotheses & Dead Ends (DO NOT REPEAT)\n",
                        "- Every approach, build flag, patch, or hypothesis that was already tried and failed, with the exact error or reason it failed, so the successor does NOT waste steps re-trying them.\n\n",
                        "## 6. Unverified Items & Open Risks\n",
                        "- What has been edited but not yet compiled/tested, edge cases not yet checked, failing tests still unresolved, or background jobs still running.\n\n",
                        "## 7. Immediate Next Action\n",
                        "- The single most concrete first command or code edit the successor should run right now (no vague \"explore the repo\").\n\n",
                        "{extra_context}OLDER TRANSCRIPT TO HAND OFF:\n{transcript}"
                    ),
                    extra_context = extra_context,
                    transcript = transcript
                ),
            ),
            HandoffMode::NoDeadEnds => (
                "You are writing a high-fidelity Engineering Handoff Brief for a successor autonomous coding agent taking over your active workspace."
                    .to_string(),
                format!(
                    concat!(
                        "You are handing off this active engineering session to a fresh successor agent continuing the task in the SAME workspace.\n\n",
                        "Write a structured Handoff Brief using these sections:\n\n",
                        "## 1. Original Task Contract & Hard Constraints\n",
                        "## 2. Environment, Build Commands & Baseline Metrics\n",
                        "## 3. Verified Facts & Passing Evidence\n",
                        "## 4. Touched Files & Exact Code Anchors\n",
                        "## 5. Unverified Items & Open Risks\n",
                        "## 6. Immediate Next Action\n\n",
                        "{extra_context}OLDER TRANSCRIPT TO HAND OFF:\n{transcript}"
                    ),
                    extra_context = extra_context,
                    transcript = transcript
                ),
            ),
        }
    }

    fn build_handoff_message(
        &self,
        body: &str,
        touched_files: &[String],
        todos: &[String],
        handoff_idx: u32,
    ) -> ChatMessage {
        let header = match self.config.mode {
            HandoffMode::LegacyCompact => "[Context Compaction Summary]\n".to_string(),
            HandoffMode::Structured | HandoffMode::NoDeadEnds => format!(
                "[Agent Handoff Brief #{} mode={}]\n\
                 You are taking over this task mid-flight from the prior agent. \
                 Treat the verified facts and dead ends below as authoritative working state and execute the Immediate Next Action directly without redoing completed exploration.\n\n",
                handoff_idx,
                self.config.mode.as_str()
            ),
        };
        let mut out = header;
        out.push_str(body.trim());

        if !touched_files.is_empty() {
            out.push_str("\n\nTouched files:\n");
            for path in touched_files {
                out.push_str("- ");
                out.push_str(path);
                out.push('\n');
            }
        }
        if !todos.is_empty() {
            out.push_str("\n\nActive TODOs:\n");
            for item in todos {
                out.push_str("- ");
                out.push_str(item);
                out.push('\n');
            }
        }
        ChatMessage::user(out.trim_end().to_string())
    }

    fn deterministic_fallback_body(older: &[ChatMessage]) -> String {
        let mut lines = vec![format!(
            "Deterministic fallback handoff: condensed {} earlier messages after handoff generation failure.",
            older.len()
        )];
        for msg in older.iter().take(8) {
            let role = match msg.role {
                MessageRole::System => "system",
                MessageRole::User => "user",
                MessageRole::Assistant => "assistant",
                MessageRole::Tool => "tool",
            };
            if let Some(c) = &msg.content {
                let snippet = truncate_chars(c.trim(), 200).replace('\n', " ");
                if !snippet.is_empty() {
                    lines.push(format!("- [{role}] {snippet}"));
                }
            }
        }
        lines.join("\n")
    }
}

fn truncate_chars(s: &str, max_chars: usize) -> &str {
    match s.char_indices().nth(max_chars) {
        Some((idx, _)) => &s[..idx],
        None => s,
    }
}

fn extract_patch_paths(patch_text: &str, seen: &mut HashSet<String>, paths: &mut Vec<String>) {
    for raw in patch_text.lines() {
        let line = raw.trim();
        let candidate = line
            .strip_prefix("*** Update File:")
            .or_else(|| line.strip_prefix("*** Add File:"))
            .or_else(|| line.strip_prefix("*** Delete File:"))
            .or_else(|| line.strip_prefix("*** Move to:"))
            .map(str::trim)
            .or_else(|| {
                line.strip_prefix("+++ ")
                    .or_else(|| line.strip_prefix("--- "))
                    .map(|rest| {
                        let part = rest
                            .split('\t')
                            .next()
                            .unwrap_or(rest)
                            .trim()
                            .trim_matches('"');
                        part.strip_prefix("a/")
                            .or_else(|| part.strip_prefix("b/"))
                            .unwrap_or(part)
                    })
            });

        if let Some(p) = candidate
            && !p.is_empty()
            && p != "/dev/null"
            && seen.insert(p.to_string())
        {
            paths.push(p.to_string());
        }
    }
}

fn extract_touched_files(messages: &[ChatMessage]) -> Vec<String> {
    const PATH_KEYS: [&str; 6] = [
        "file_path",
        "path",
        "filepath",
        "target_path",
        "filename",
        "file",
    ];
    let ptc_path_re =
        Regex::new(r#"(?:file_path|path)\s*[:=]\s*["']([^"'\n]{2,180})["']"#).ok();
    let mut seen = HashSet::new();
    let mut paths = Vec::new();

    for msg in messages {
        for tc in &msg.tool_calls {
            let Value::Object(map) = &tc.arguments else {
                continue;
            };
            if tc.name == "run_code"
                && let Some(code) = map.get("code").and_then(|v| v.as_str())
                && let Some(re) = &ptc_path_re
            {
                for cap in re.captures_iter(code) {
                    if let Some(m) = cap.get(1) {
                        let p = m.as_str().trim();
                        if !p.is_empty() && seen.insert(p.to_string()) {
                            paths.push(p.to_string());
                        }
                    }
                }
            }
            let is_file_tool = matches!(
                tc.name.as_str(),
                "write"
                    | "edit"
                    | "read"
                    | "fs_write"
                    | "fs_edit"
                    | "fs_read"
                    | "edit_file"
                    | "write_file"
                    | "read_file"
                    | "code_structure"
            );
            if is_file_tool || map.contains_key("file_path") || map.contains_key("path") {
                for key in PATH_KEYS {
                    if let Some(p) = map.get(key).and_then(|v| v.as_str()) {
                        let trimmed = p.trim();
                        if !trimmed.is_empty() && seen.insert(trimmed.to_string()) {
                            paths.push(trimmed.to_string());
                        }
                    }
                }
                if let Some(arr) = map.get("paths").and_then(|v| v.as_array()) {
                    for item in arr {
                        if let Some(p) = item.as_str() {
                            let trimmed = p.trim();
                            if !trimmed.is_empty() && seen.insert(trimmed.to_string()) {
                                paths.push(trimmed.to_string());
                            }
                        }
                    }
                }
            }
            if tc.name == "apply_patch"
                && let Some(patch_text) = map
                    .get("input")
                    .or_else(|| map.get("patch"))
                    .and_then(|v| v.as_str())
            {
                extract_patch_paths(patch_text, &mut seen, &mut paths);
            }
        }
    }
    paths
}

fn format_older_transcript(older: &[ChatMessage]) -> String {
    let mut buf = String::new();
    for (idx, msg) in older.iter().enumerate() {
        let role = match msg.role {
            MessageRole::System => "SYSTEM",
            MessageRole::User => "USER",
            MessageRole::Assistant => "ASSISTANT",
            MessageRole::Tool => "TOOL",
        };
        buf.push_str(&format!("### [{idx}] {role}"));
        if let Some(name) = &msg.tool_name {
            buf.push_str(&format!(" ({name})"));
        }
        buf.push('\n');
        if let Some(content) = &msg.content {
            let cap = if idx <= 1 { 4_000 } else { 2_400 };
            let trimmed = truncate_chars(content, cap);
            buf.push_str(trimmed);
            if trimmed.len() < content.len() {
                buf.push_str("\n...[truncated]...");
            }
            buf.push('\n');
        }
        if !msg.tool_calls.is_empty() {
            for tc in &msg.tool_calls {
                let args_str = tc.arguments.to_string();
                let args_preview = truncate_chars(&args_str, 600);
                buf.push_str(&format!("-> tool_call {}({})\n", tc.name, args_preview));
            }
        }
        buf.push('\n');
    }
    buf
}

#[async_trait]
impl PreStepHook for HandoffPlugin {
    fn id(&self) -> &str {
        "handoff"
    }

    async fn before_step(
        &self,
        ctx: &ToolContext,
        messages: &mut Vec<ChatMessage>,
        usage_ctx: &StepUsageContext,
    ) -> Result<PreStepDecision> {
        let est_tokens = Self::estimate_tokens(messages);
        let last_step_input = usage_ctx
            .last_step_usage
            .as_ref()
            .map(|u| u.input_tokens)
            .unwrap_or(0);
        let handed_off_prev = {
            let mut map = self.states.lock().unwrap();
            let st = map.entry(ctx.session_id.clone()).or_default();
            let prev = st.handed_off_last_step;
            st.handed_off_last_step = false;
            prev
        };
        let effective_tokens = if handed_off_prev {
            est_tokens
        } else {
            est_tokens.max(last_step_input)
        };

        if let Some(gate) = &self.economic_gate
            && last_step_input > 0
        {
            gate.record_request(&ctx.session_id, last_step_input);
        }

        if messages.len() <= self.config.keep_recent_messages.saturating_add(2) {
            return Ok(PreStepDecision::Continue);
        }

        let context_window = usage_ctx.context_window.max(16_384);
        let threshold = self.config.trigger_tokens.unwrap_or_else(|| {
            ((context_window as f64) * self.config.trigger_ratio.clamp(0.1, 0.95)) as u64
        });

        let prefix_end = if messages
            .first()
            .is_some_and(|m| m.role == MessageRole::System)
        {
            1
        } else {
            0
        };
        let Some(split_idx) = self.compute_split_index(messages, prefix_end) else {
            return Ok(PreStepDecision::Continue);
        };

        let older = &messages[prefix_end..split_idx];
        let mut economic_eval = None;
        let mut adaptive_triggered = false;
        if let Some(gate) = &self.economic_gate {
            let window_near = effective_tokens
                >= context_window.saturating_sub(gate.config().reserve_tokens);
            if effective_tokens < threshold && !window_near {
                return Ok(PreStepDecision::Continue);
            }
            let archive_tokens = Self::estimate_tokens(older);
            let remaining_steps = if usage_ctx.max_steps > 0 {
                Some(usage_ctx.max_steps.saturating_sub(usage_ctx.steps_taken) as f64)
            } else {
                None
            };
            let eval = gate.evaluate(
                &ctx.session_id,
                &EconomicCompactionInput {
                    context_tokens: effective_tokens,
                    context_window,
                    archive_tokens,
                    write_tokens: Some(effective_tokens),
                    remaining_steps_estimate: remaining_steps,
                    cache_write_read_ratio: None,
                },
            );
            if !eval.should_compact {
                return Ok(PreStepDecision::Continue);
            }
            economic_eval = Some(eval);
        } else if effective_tokens < threshold {
            // Check structural budget-slope adaptive trigger (breaks O(N^2) exploration burn
            // on long-horizon tasks without ever disturbing short/medium sessions).
            let should_adaptive = if let Some(ratio) = self.config.adaptive_budget_ratio
                && ratio > 0.0
                && usage_ctx.max_total_tokens > 0
                && effective_tokens >= self.config.adaptive_min_context_tokens
            {
                let prev_handoffs = {
                    let map = self.states.lock().unwrap();
                    map.get(&ctx.session_id)
                        .map(|s| s.handoff_count)
                        .unwrap_or(0)
                };
                if prev_handoffs < self.config.adaptive_max_handoffs {
                    let next_milestone = ((usage_ctx.max_total_tokens as f64)
                        * ratio
                        * ((prev_handoffs + 1) as f64))
                        as u64;
                    usage_ctx.cumulative_usage.total_tokens() >= next_milestone
                } else {
                    false
                }
            } else {
                false
            };
            if !should_adaptive {
                return Ok(PreStepDecision::Continue);
            }
            adaptive_triggered = true;
        }
        let _ = adaptive_triggered;

        let touched_files = extract_touched_files(older);
        let active_todos = self
            .todo_provider
            .as_ref()
            .map(|p| (p)())
            .unwrap_or_default();

        let transcript = format_older_transcript(older);
        let (sys_prompt, user_prompt) =
            self.build_handoff_prompt(&transcript, &touched_files, &active_todos);

        let req = CompletionRequest {
            model: ctx.model.clone(),
            messages: vec![
                ChatMessage::system(sys_prompt),
                ChatMessage::user(user_prompt),
            ],
            tools: Vec::new(),
            temperature: Some(0.0),
            top_p: None,
            max_tokens: self.config.summary_max_tokens,
            seed: None,
            reasoning_effort: None,
            stream: false,
            logprobs: false,
            top_logprobs: None,
            return_token_ids: false,
            prompt_token_ids: None,
            extra_body: serde_json::Map::new(),
        };

        let body = match ctx.llm.complete(&req).await {
            Ok(resp) => {
                let text = resp.content.unwrap_or_default().trim().to_string();
                if text.is_empty() {
                    let failures = {
                        let mut map = self.states.lock().unwrap();
                        let st = map.entry(ctx.session_id.clone()).or_default();
                        st.pressure_failures += 1;
                        st.pressure_failures
                    };
                    if failures >= self.config.max_pressure_failures {
                        Self::deterministic_fallback_body(older)
                    } else {
                        warn!("handoff LLM returned empty content; deferring");
                        return Ok(PreStepDecision::Continue);
                    }
                } else {
                    self.states
                        .lock()
                        .unwrap()
                        .entry(ctx.session_id.clone())
                        .or_default()
                        .pressure_failures = 0;
                    text
                }
            }
            Err(err) => {
                let failures = {
                    let mut map = self.states.lock().unwrap();
                    let st = map.entry(ctx.session_id.clone()).or_default();
                    st.pressure_failures += 1;
                    st.pressure_failures
                };
                if failures >= self.config.max_pressure_failures {
                    warn!(error = %err, "handoff LLM failed repeatedly; applying deterministic fallback");
                    Self::deterministic_fallback_body(older)
                } else {
                    warn!(error = %err, "handoff LLM call failed; deferring");
                    return Ok(PreStepDecision::Continue);
                }
            }
        };

        let handoff_idx = {
            let mut map = self.states.lock().unwrap();
            let st = map.entry(ctx.session_id.clone()).or_default();
            st.handed_off_last_step = true;
            st.handoff_count = st.handoff_count.saturating_add(1);
            st.handoff_count
        };

        let handoff_msg =
            self.build_handoff_message(&body, &touched_files, &active_todos, handoff_idx);
        let mut rebuilt = Vec::with_capacity(prefix_end + 1 + (messages.len() - split_idx));
        rebuilt.extend_from_slice(&messages[..prefix_end]);
        rebuilt.push(handoff_msg);
        rebuilt.extend_from_slice(&messages[split_idx..]);
        *messages = rebuilt;

        if let (Some(gate), Some(eval)) = (&self.economic_gate, economic_eval) {
            gate.record_compaction(&ctx.session_id, eval.saving_tokens, eval.new_debt_tokens);
        }

        Ok(PreStepDecision::Continue)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::bail;
    use rl_llm::{CompletionResponse, LlmClient};
    use rl_protocol::{TokenUsage, ToolCall};
    use rl_sandbox::LocalBackend;
    use serde_json::json;

    struct FakeLlm {
        reply: Option<String>,
        fail: bool,
        last_prompt: Mutex<String>,
    }

    #[async_trait]
    impl LlmClient for FakeLlm {
        async fn complete(&self, req: &CompletionRequest) -> Result<CompletionResponse> {
            if let Some(last) = req.messages.last().and_then(|m| m.content.as_ref()) {
                *self.last_prompt.lock().unwrap() = last.clone();
            }
            if self.fail {
                bail!("upstream overload");
            }
            Ok(CompletionResponse {
                id: Some("fake-handoff".into()),
                content: self.reply.clone(),
                reasoning_content: None,
                tool_calls: Vec::new(),
                usage: TokenUsage::default(),
                finish_reason: Some("stop".into()),
                prompt_token_ids: Vec::new(),
                response_token_ids: Vec::new(),
                response_logprobs: Vec::new(),
                response_top_logprobs: Vec::new(),
                upstream_retry_wait_ms: 0,
            })
        }
    }

    fn make_ctx(llm: Arc<dyn LlmClient>) -> ToolContext {
        ToolContext {
            session_id: "sess-handoff".into(),
            cwd: std::env::temp_dir(),
            scratch_dir: std::env::temp_dir(),
            step: 10,
            delegation_depth: 0,
            max_delegation_depth: 2,
            backend: Arc::new(LocalBackend),
            llm,
            model: "test-model".into(),
            env: HashMap::new(),
        }
    }

    #[test]
    fn default_handoff_trigger_is_600k() {
        let cfg = HandoffConfig::default();
        assert_eq!(cfg.trigger_tokens, Some(600_000));
        assert_eq!(cfg.mode, HandoffMode::Structured);
        assert_eq!(cfg.summary_max_tokens, None);
    }

    #[test]
    fn extracts_touched_files_from_dsh_ptc_and_apply_patch() {
        let mut a1 = ChatMessage::assistant(
            None,
            None,
            vec![
                ToolCall {
                    id: "1".into(),
                    name: "edit".into(),
                    arguments: json!({ "file_path": "src/lib.rs" }),
                },
                ToolCall {
                    id: "2".into(),
                    name: "run_code".into(),
                    arguments: json!({ "code": "await tools.read({ file_path: \"src/core.rs\" })" }),
                },
                ToolCall {
                    id: "3".into(),
                    name: "apply_patch".into(),
                    arguments: json!({ "input": "*** Update File: Cargo.toml\n@@\n" }),
                },
            ],
        );
        a1.role = MessageRole::Assistant;
        let files = extract_touched_files(&[a1]);
        assert!(files.contains(&"src/lib.rs".to_string()));
        assert!(files.contains(&"src/core.rs".to_string()));
        assert!(files.contains(&"Cargo.toml".to_string()));
    }

    #[tokio::test]
    async fn structured_handoff_replaces_older_turns_and_preserves_dead_ends_prompt() {
        let llm = Arc::new(FakeLlm {
            reply: Some("## 1. Original Task Contract\nFix parser.\n## 5. Failed Hypotheses & Dead Ends\nRegex approach failed.".into()),
            fail: false,
            last_prompt: Mutex::new(String::new()),
        });
        let plugin = HandoffPlugin::new(
            HandoffConfig {
                trigger_tokens: Some(100),
                keep_recent_messages: 2,
                mode: HandoffMode::Structured,
                ..Default::default()
            },
            Some(Arc::new(|| vec!["run cargo test".to_string()])),
        );
        let ctx = make_ctx(llm.clone());
        let mut msgs = vec![
            ChatMessage::system("sys"),
            ChatMessage::user("Original task: fix parser".repeat(40)),
            ChatMessage::assistant(Some("working".into()), None, vec![]),
            ChatMessage::user("follow up 1"),
            ChatMessage::assistant(Some("recent".into()), None, vec![]),
            ChatMessage::user("recent 2"),
        ];
        let usage = StepUsageContext {
            last_step_usage: Some(TokenUsage {
                input_tokens: 150,
                ..Default::default()
            }),
            cumulative_usage: TokenUsage::default(),
            context_window: 750_000,
            steps_taken: 10,
            max_steps: 200,
            max_total_tokens: 8_000_000,
        };
        plugin.before_step(&ctx, &mut msgs, &usage).await.unwrap();
        assert!(llm.last_prompt.lock().unwrap().contains("Failed Hypotheses & Dead Ends"));
        assert!(msgs[1].content.as_deref().unwrap().contains("[Agent Handoff Brief #1 mode=structured]"));
        assert!(msgs[1].content.as_deref().unwrap().contains("run cargo test"));
    }

    #[tokio::test]
    async fn handoff_falls_back_deterministically_after_max_pressure_failures() {
        let llm = Arc::new(FakeLlm {
            reply: None,
            fail: true,
            last_prompt: Mutex::new(String::new()),
        });
        let plugin = HandoffPlugin::new(
            HandoffConfig {
                trigger_tokens: Some(50),
                keep_recent_messages: 2,
                max_pressure_failures: 2,
                ..Default::default()
            },
            None,
        );
        let ctx = make_ctx(llm);
        let mut msgs = vec![
            ChatMessage::system("sys"),
            ChatMessage::user("long prompt ".repeat(40)),
            ChatMessage::assistant(Some("a1".into()), None, vec![]),
            ChatMessage::user("u2"),
            ChatMessage::assistant(Some("a2".into()), None, vec![]),
        ];
        let usage = StepUsageContext {
            last_step_usage: Some(TokenUsage {
                input_tokens: 200,
                ..Default::default()
            }),
            cumulative_usage: TokenUsage::default(),
            context_window: 750_000,
            steps_taken: 10,
            max_steps: 200,
            max_total_tokens: 8_000_000,
        };
        plugin.before_step(&ctx, &mut msgs, &usage).await.unwrap();
        assert_eq!(msgs.len(), 5);
        plugin.before_step(&ctx, &mut msgs, &usage).await.unwrap();
        assert_eq!(msgs.len(), 4);
        assert!(msgs[1].content.as_deref().unwrap().contains("Deterministic fallback handoff"));
    }

    #[tokio::test]
    async fn adaptive_budget_slope_handoff_skips_short_tasks_and_fires_at_milestone() {
        let llm = Arc::new(FakeLlm {
            reply: Some("1. Task\n7. Immediate Next Action: finish edits".into()),
            fail: false,
            last_prompt: Mutex::new(String::new()),
        });
        let plugin = HandoffPlugin::new(
            HandoffConfig {
                trigger_tokens: Some(600_000),
                keep_recent_messages: 2,
                adaptive_budget_ratio: Some(0.25),
                adaptive_min_context_tokens: 55_000,
                adaptive_max_handoffs: 3,
                ..Default::default()
            },
            None,
        );
        let ctx = make_ctx(llm);
        let mut msgs = vec![
            ChatMessage::system("sys"),
            ChatMessage::user("task"),
            ChatMessage::assistant(Some("explore 1".into()), None, vec![]),
            ChatMessage::user("u1"),
            ChatMessage::assistant(Some("recent".into()), None, vec![]),
            ChatMessage::user("recent 2"),
        ];

        // Short task: cumulative < 25% of 8M -> must NOT fire even if active ctx >= 55K
        let short_usage = StepUsageContext {
            last_step_usage: Some(TokenUsage {
                input_tokens: 70_000,
                ..Default::default()
            }),
            cumulative_usage: TokenUsage {
                input_tokens: 1_000_000,
                ..Default::default()
            },
            context_window: 750_000,
            steps_taken: 15,
            max_steps: 200,
            max_total_tokens: 8_000_000,
        };
        plugin.before_step(&ctx, &mut msgs, &short_usage).await.unwrap();
        assert_eq!(msgs.len(), 6, "short task below 25% burn must keep raw history");

        // Long task: cumulative >= 2M (25% of 8M) AND active ctx >= 55K -> MUST fire!
        let long_usage = StepUsageContext {
            last_step_usage: Some(TokenUsage {
                input_tokens: 80_000,
                ..Default::default()
            }),
            cumulative_usage: TokenUsage {
                input_tokens: 2_100_000,
                ..Default::default()
            },
            context_window: 750_000,
            steps_taken: 40,
            max_steps: 200,
            max_total_tokens: 8_000_000,
        };
        plugin.before_step(&ctx, &mut msgs, &long_usage).await.unwrap();
        assert!(msgs[1].content.as_deref().unwrap().contains("[Agent Handoff Brief #1 mode=structured]"));
    }
}
