//! Context compaction hook (`PreStepHook`) inspired by `dsh-better-compact`.
//!
//! When conversation token pressure exceeds `trigger_tokens`, summarizes older
//! turns into a single structured `[Context Compaction Summary]` user message while:
//! - preserving the leading system prompt,
//! - preserving the most recent `keep_recent_messages` without splitting an
//!   assistant `tool_calls` message from its matching `Tool` responses,
//! - preserving active TODOs (via optional `todo_provider`) and touched file paths,
//! - falling back to deterministic truncation after `max_pressure_failures`.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use anyhow::Result;
use async_trait::async_trait;
use rl_core::{PreStepDecision, PreStepHook, StepUsageContext, ToolContext};
use rl_llm::CompletionRequest;
use rl_protocol::{ChatMessage, MessageRole};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tracing::warn;

use crate::sol_pi::economic_compact::{EconomicCompactionController, EconomicCompactionInput};

/// Callback supplying active TODO items to preserve across context compactions.
pub type TodoProvider = Arc<dyn Fn() -> Vec<String> + Send + Sync>;

/// Configuration for [`CompactionPlugin`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CompactionConfig {
    /// Explicit token threshold that triggers compaction. When `None`, derives
    /// `(context_window as f64 * trigger_ratio)` from `StepUsageContext.context_window`.
    pub trigger_tokens: Option<u64>,
    /// Context window fraction used when `trigger_tokens` is `None` (default: `0.5`).
    pub trigger_ratio: f64,
    /// Minimum number of trailing messages kept verbatim (default: `10`).
    pub keep_recent_messages: usize,
    /// Max output tokens for the summarization LLM request (default: `2048`).
    pub summary_max_tokens: u32,
    /// Consecutive summarization failures before deterministic fallback truncation (default: `2`).
    pub max_pressure_failures: u32,
}

impl Default for CompactionConfig {
    fn default() -> Self {
        Self {
            trigger_tokens: None,
            trigger_ratio: 0.5,
            keep_recent_messages: 10,
            summary_max_tokens: 2048,
            max_pressure_failures: 2,
        }
    }
}

#[derive(Debug, Default)]
struct CompactionState {
    pressure_failures: u32,
    compacted_last_step: bool,
}

/// Pre-step hook performing LLM-driven (with deterministic fallback) context compaction,
/// optionally gated by [`EconomicCompactionController`].
pub struct CompactionPlugin {
    config: CompactionConfig,
    todo_provider: Option<TodoProvider>,
    economic_gate: Option<Arc<EconomicCompactionController>>,
    states: Mutex<HashMap<String, CompactionState>>,
}

impl CompactionPlugin {
    pub fn new(config: CompactionConfig, todo_provider: Option<TodoProvider>) -> Self {
        Self {
            config,
            todo_provider,
            economic_gate: None,
            states: Mutex::new(HashMap::new()),
        }
    }

    pub fn with_economic_gate(
        mut self,
        gate: Option<Arc<EconomicCompactionController>>,
    ) -> Self {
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
        let desired = messages.len().saturating_sub(self.config.keep_recent_messages);
        if desired <= prefix_end {
            return None;
        }

        // Walk backward if landing on Tool responses so an assistant tool_calls message
        // is never separated from its Tool results.
        let mut split = desired;
        while split > prefix_end && messages[split].role == MessageRole::Tool {
            split -= 1;
        }
        // If walking backward collapsed onto prefix_end, walk forward past the tool group instead.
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

    fn build_summary_message(
        &self,
        body: &str,
        touched_files: &[String],
        todos: &[String],
    ) -> ChatMessage {
        let mut out = String::from("[Context Compaction Summary]\n");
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
            "Deterministic fallback compaction: condensed {} earlier messages after summarization pressure failure.",
            older.len()
        )];
        for msg in older.iter().take(6) {
            let role = match msg.role {
                MessageRole::System => "system",
                MessageRole::User => "user",
                MessageRole::Assistant => "assistant",
                MessageRole::Tool => "tool",
            };
            if let Some(c) = &msg.content {
                let snippet = truncate_chars(c.trim(), 160).replace('\n', " ");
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
                        let part = rest.split('\t').next().unwrap_or(rest).trim().trim_matches('"');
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
    let mut seen = HashSet::new();
    let mut paths = Vec::new();

    for msg in messages {
        for tc in &msg.tool_calls {
            let Value::Object(map) = &tc.arguments else {
                continue;
            };
            // Track explicit file-path arguments across DSH (`write`, `edit`, `read`)
            // and legacy (`fs_write`, `fs_edit`, `edit_file`, `read_file`) tools.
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
            let trimmed = truncate_chars(content, 2_000);
            buf.push_str(trimmed);
            if trimmed.len() < content.len() {
                buf.push_str("\n...[truncated]...");
            }
            buf.push('\n');
        }
        if !msg.tool_calls.is_empty() {
            for tc in &msg.tool_calls {
                let args_str = tc.arguments.to_string();
                let args_preview = truncate_chars(&args_str, 400);
                buf.push_str(&format!("-> tool_call {}({})\n", tc.name, args_preview));
            }
        }
        buf.push('\n');
    }
    buf
}

#[async_trait]
impl PreStepHook for CompactionPlugin {
    fn id(&self) -> &str {
        "compaction"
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
        let compacted_prev = {
            let mut map = self.states.lock().unwrap();
            let st = map.entry(ctx.session_id.clone()).or_default();
            let prev = st.compacted_last_step;
            st.compacted_last_step = false;
            prev
        };
        let effective_tokens = if compacted_prev {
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
            return Ok(PreStepDecision::Continue);
        }
        let touched_files = extract_touched_files(older);
        let active_todos = self
            .todo_provider
            .as_ref()
            .map(|p| (p)())
            .unwrap_or_default();

        let transcript = format_older_transcript(older);
        let mut prompt = String::from(
            "Summarize the following earlier agent conversation concisely for continuation.\n\
             Preserve: (1) user goal and constraints, (2) verified discoveries and root causes, \
             (3) code edits made and test outcomes, (4) remaining next steps.\n\
             Be factual and concise; omit verbose logs.\n\n",
        );
        if !active_todos.is_empty() {
            prompt.push_str("Active TODOs to keep in mind:\n");
            for todo in &active_todos {
                prompt.push_str("- ");
                prompt.push_str(todo);
                prompt.push('\n');
            }
            prompt.push('\n');
        }
        prompt.push_str(&transcript);

        let req = CompletionRequest {
            model: ctx.model.clone(),
            messages: vec![
                ChatMessage::system(
                    "You produce compact, accurate working-memory summaries for an autonomous coding agent.",
                ),
                ChatMessage::user(prompt),
            ],
            tools: Vec::new(),
            temperature: Some(0.0),
            top_p: None,
            max_tokens: Some(self.config.summary_max_tokens),
            seed: None,
            reasoning_effort: None,
            stream: false,
            logprobs: false,
            top_logprobs: None,
            return_token_ids: false,
            prompt_token_ids: None,
            extra_body: serde_json::Map::new(),
        };

        let summary_text = match ctx.llm.complete(&req).await {
            Ok(resp) => match resp.content.map(|s| s.trim().to_string()) {
                Some(text) if !text.is_empty() => {
                    let mut map = self.states.lock().unwrap();
                    let st = map.entry(ctx.session_id.clone()).or_default();
                    st.pressure_failures = 0;
                    st.compacted_last_step = true;
                    Some(text)
                }
                _ => {
                    warn!(session_id = %ctx.session_id, "compaction LLM returned empty summary");
                    None
                }
            },
            Err(err) => {
                warn!(session_id = %ctx.session_id, error = %err, "compaction LLM call failed");
                None
            }
        };

        let final_body = match summary_text {
            Some(text) => text,
            None => {
                let should_fallback = {
                    let mut map = self.states.lock().unwrap();
                    let st = map.entry(ctx.session_id.clone()).or_default();
                    st.pressure_failures = st.pressure_failures.saturating_add(1);
                    if st.pressure_failures >= self.config.max_pressure_failures.max(1) {
                        st.compacted_last_step = true;
                        true
                    } else {
                        false
                    }
                };
                if !should_fallback {
                    return Ok(PreStepDecision::Continue);
                }
                Self::deterministic_fallback_body(older)
            }
        };

        let summary_msg = self.build_summary_message(&final_body, &touched_files, &active_todos);
        let mut compacted = Vec::with_capacity(prefix_end + 1 + (messages.len() - split_idx));
        compacted.extend_from_slice(&messages[..prefix_end]);
        compacted.push(summary_msg);
        compacted.extend_from_slice(&messages[split_idx..]);
        *messages = compacted;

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
    use rl_protocol::ToolCall;
    use rl_sandbox::LocalBackend;
    use serde_json::json;
    use std::path::PathBuf;

    struct MockSummaryLlm {
        summary: Option<String>,
    }

    #[async_trait]
    impl LlmClient for MockSummaryLlm {
        async fn complete(&self, _req: &CompletionRequest) -> Result<CompletionResponse> {
            match &self.summary {
                Some(s) => Ok(CompletionResponse {
                    content: Some(s.clone()),
                    ..Default::default()
                }),
                None => bail!("upstream timeout"),
            }
        }
    }

    fn make_ctx(llm: Arc<dyn LlmClient>) -> ToolContext {
        ToolContext {
            session_id: "sess-compact".into(),
            cwd: PathBuf::from("."),
            scratch_dir: std::env::temp_dir().join("dsh-rl-test-compact"),
            step: 5,
            delegation_depth: 0,
            max_delegation_depth: 2,
            backend: Arc::new(LocalBackend),
            llm,
            model: "test-model".into(),
            env: HashMap::new(),
        }
    }

    #[tokio::test]
    async fn compacts_older_messages_preserving_system_tool_pairs_files_and_todos() {
        let llm = Arc::new(MockSummaryLlm {
            summary: Some("Investigated parser bug and edited src/lib.rs.".into()),
        });
        let ctx = make_ctx(llm);
        let todos: TodoProvider = Arc::new(|| vec!["Run unit tests".into(), "Verify edge case".into()]);

        let plugin = CompactionPlugin::new(
            CompactionConfig {
                trigger_tokens: Some(100),
                trigger_ratio: 0.5,
                keep_recent_messages: 3,
                summary_max_tokens: 512,
                max_pressure_failures: 2,
            },
            Some(todos),
        );

        let mut messages = vec![
            ChatMessage::system("SYSTEM PROMPT"),
            ChatMessage::user("Fix the parser bug."),
            ChatMessage::assistant(
                None,
                None,
                vec![ToolCall {
                    id: "c1".into(),
                    name: "read_file".into(),
                    arguments: json!({"path": "src/lib.rs"}),
                }],
            ),
            ChatMessage::tool("c1", "read_file", "x".repeat(600)),
            // Recent boundary cuts across this assistant+tool pair; hook must keep them together!
            ChatMessage::assistant(
                None,
                None,
                vec![
                    ToolCall {
                        id: "c2".into(),
                        name: "edit_file".into(),
                        arguments: json!({"path": "src/parser.rs"}),
                    },
                    ToolCall {
                        id: "c3".into(),
                        name: "bash".into(),
                        arguments: json!({"command": "cargo test"}),
                    },
                ],
            ),
            ChatMessage::tool("c2", "edit_file", "edited"),
            ChatMessage::tool("c3", "bash", "test ok"),
            ChatMessage::assistant(Some("Almost done".into()), None, vec![]),
        ];

        let dec = plugin
            .before_step(&ctx, &mut messages, &StepUsageContext::default())
            .await
            .unwrap();
        assert_eq!(dec, PreStepDecision::Continue);

        // Index 0: system prompt preserved.
        assert_eq!(messages[0].role, MessageRole::System);
        assert_eq!(messages[0].content.as_deref(), Some("SYSTEM PROMPT"));

        // Index 1: compaction summary with LLM output, touched file, and active todos.
        assert_eq!(messages[1].role, MessageRole::User);
        let summary = messages[1].content.as_deref().unwrap();
        assert!(summary.starts_with("[Context Compaction Summary]"));
        assert!(summary.contains("Investigated parser bug"));
        assert!(summary.contains("src/lib.rs"));
        assert!(summary.contains("Run unit tests"));
        assert!(summary.contains("Verify edge case"));

        // Index 2.. must keep the assistant tool_calls message together with both Tool results!
        assert_eq!(messages[2].role, MessageRole::Assistant);
        assert_eq!(messages[2].tool_calls.len(), 2);
        assert_eq!(messages[3].role, MessageRole::Tool);
        assert_eq!(messages[3].tool_call_id.as_deref(), Some("c2"));
        assert_eq!(messages[4].role, MessageRole::Tool);
        assert_eq!(messages[4].tool_call_id.as_deref(), Some("c3"));
        assert_eq!(messages[5].role, MessageRole::Assistant);
    }

    #[tokio::test]
    async fn falls_back_deterministically_after_max_pressure_failures() {
        let llm = Arc::new(MockSummaryLlm { summary: None });
        let ctx = make_ctx(llm);
        let plugin = CompactionPlugin::new(
            CompactionConfig {
                trigger_tokens: Some(50),
                trigger_ratio: 0.5,
                keep_recent_messages: 2,
                summary_max_tokens: 256,
                max_pressure_failures: 2,
            },
            None,
        );

        let mut messages = vec![
            ChatMessage::system("SYS"),
            ChatMessage::user("a".repeat(300)),
            ChatMessage::assistant(Some("b".repeat(300)), None, vec![]),
            ChatMessage::user("recent 1"),
            ChatMessage::assistant(Some("recent 2".into()), None, vec![]),
        ];

        // First failure: leaves messages unchanged.
        plugin
            .before_step(&ctx, &mut messages, &StepUsageContext::default())
            .await
            .unwrap();
        assert_eq!(messages.len(), 5);

        // Second failure reaches max_pressure_failures -> deterministic compaction!
        plugin
            .before_step(&ctx, &mut messages, &StepUsageContext::default())
            .await
            .unwrap();
        assert_eq!(messages.len(), 4);
        assert_eq!(messages[0].role, MessageRole::System);
        assert!(messages[1]
            .content
            .as_deref()
            .unwrap()
            .contains("Deterministic fallback compaction"));
    }

    #[test]
    fn extracts_touched_files_from_dsh_and_legacy_tools_and_apply_patch() {
        let messages = vec![ChatMessage::assistant(
            None,
            None,
            vec![
                ToolCall {
                    id: "1".into(),
                    name: "write".into(),
                    arguments: json!({"file_path": "src/a.rs", "content": "x"}),
                },
                ToolCall {
                    id: "2".into(),
                    name: "edit".into(),
                    arguments: json!({"file_path": "src/b.rs", "old_string": "a", "new_string": "b"}),
                },
                ToolCall {
                    id: "3".into(),
                    name: "fs_write".into(),
                    arguments: json!({"path": "src/legacy_w.rs", "content": "x"}),
                },
                ToolCall {
                    id: "4".into(),
                    name: "fs_edit".into(),
                    arguments: json!({"path": "src/legacy_e.rs", "old_str": "a", "new_str": "b"}),
                },
                ToolCall {
                    id: "5".into(),
                    name: "edit_file".into(),
                    arguments: json!({"path": "src/legacy_ef.rs"}),
                },
                ToolCall {
                    id: "6".into(),
                    name: "apply_patch".into(),
                    arguments: json!({
                        "input": "*** Begin Patch\n*** Update File: src/patched.rs\n*** Move to: src/moved.rs\n*** Add File: src/added.rs\n+hi\n*** End Patch\n"
                    }),
                },
                ToolCall {
                    id: "7".into(),
                    name: "apply_patch".into(),
                    arguments: json!({
                        "patch": "--- a/src/udiff.rs\n+++ b/src/udiff.rs\n@@ -1,1 +1,1 @@\n-a\n+b\n"
                    }),
                },
            ],
        )];
        let touched = extract_touched_files(&messages);
        for expected in [
            "src/a.rs",
            "src/b.rs",
            "src/legacy_w.rs",
            "src/legacy_e.rs",
            "src/legacy_ef.rs",
            "src/patched.rs",
            "src/moved.rs",
            "src/added.rs",
            "src/udiff.rs",
        ] {
            assert!(
                touched.iter().any(|p| p == expected),
                "expected {expected} in {touched:?}"
            );
        }
    }
}
