//! Repetitive-call and consecutive-error thrash detection (`PostToolHook` + `PreStepHook`).
//!
//! Tracks per-session tool call signatures `(tool_name, sha256(canonical_args), is_error)`.
//! When a threshold is hit, first injects a strategy-change nudge (if configured),
//! and early-stops with [`RolloutStopReason::LoopDetected`] if thrashing continues.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::Mutex;

use anyhow::Result;
use async_trait::async_trait;
use rl_core::{PostToolHook, PreStepDecision, PreStepHook, StepUsageContext, ToolContext};
use rl_protocol::{ChatMessage, RolloutStopReason, ToolCall, ToolResult};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

/// Configuration for [`ThrashGuardPlugin`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ThrashGuardConfig {
    /// Maximum consecutive calls with identical `(tool_name, canonical_args)` before intervention.
    pub max_consecutive_identical_calls: usize,
    /// Maximum consecutive failing tool calls (`is_error == true`) before intervention.
    pub max_consecutive_errors: usize,
    /// If true, inject a user nudge on the first breach and only stop on continued thrashing.
    pub nudge_before_stop: bool,
}

impl Default for ThrashGuardConfig {
    fn default() -> Self {
        Self {
            max_consecutive_identical_calls: 3,
            max_consecutive_errors: 6,
            nudge_before_stop: true,
        }
    }
}

#[derive(Debug, Clone)]
struct CallRecord {
    tool_name: String,
    args_hash: String,
    is_error: bool,
}

#[derive(Debug, Default)]
struct SessionState {
    nudged: bool,
    total_recorded: u64,
    last_evaluated_count: u64,
}

/// Plugin tracking per-session tool call history to detect and break thrashing loops.
pub struct ThrashGuardPlugin {
    config: ThrashGuardConfig,
    records: Mutex<HashMap<String, VecDeque<CallRecord>>>,
    session_states: Mutex<HashMap<String, SessionState>>,
}

impl ThrashGuardPlugin {
    pub fn new(config: ThrashGuardConfig) -> Self {
        Self {
            config,
            records: Mutex::new(HashMap::new()),
            session_states: Mutex::new(HashMap::new()),
        }
    }

    fn max_history_len(&self) -> usize {
        self.config
            .max_consecutive_identical_calls
            .max(self.config.max_consecutive_errors)
            .max(16)
            .saturating_mul(4)
    }
}

fn canonicalize_json(value: &Value) -> String {
    match value {
        Value::Object(map) => {
            let sorted: BTreeMap<&String, &Value> = map.iter().collect();
            let mut out = String::from("{");
            for (idx, (k, v)) in sorted.into_iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                out.push_str(&serde_json::to_string(k).unwrap_or_default());
                out.push(':');
                out.push_str(&canonicalize_json(v));
            }
            out.push('}');
            out
        }
        Value::Array(items) => {
            let mut out = String::from("[");
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                out.push_str(&canonicalize_json(item));
            }
            out.push(']');
            out
        }
        other => other.to_string(),
    }
}

fn hash_canonical_args(args: &Value) -> String {
    let canonical = canonicalize_json(args);
    format!("{:x}", Sha256::digest(canonical.as_bytes()))
}

fn count_consecutive_identical(history: &VecDeque<CallRecord>) -> (usize, Option<&str>) {
    let Some(last) = history.back() else {
        return (0, None);
    };
    let mut count = 0usize;
    for rec in history.iter().rev() {
        if rec.tool_name == last.tool_name && rec.args_hash == last.args_hash {
            count += 1;
        } else {
            break;
        }
    }
    (count, Some(last.tool_name.as_str()))
}

fn count_consecutive_errors(history: &VecDeque<CallRecord>) -> usize {
    let mut count = 0usize;
    for rec in history.iter().rev() {
        if rec.is_error {
            count += 1;
        } else {
            break;
        }
    }
    count
}

#[async_trait]
impl PostToolHook for ThrashGuardPlugin {
    fn id(&self) -> &str {
        "thrash_guard"
    }

    async fn after_tool(
        &self,
        ctx: &ToolContext,
        call: &ToolCall,
        result: &mut ToolResult,
    ) -> Result<()> {
        let record = CallRecord {
            tool_name: call.name.clone(),
            args_hash: hash_canonical_args(&call.arguments),
            is_error: result.is_error,
        };
        let cap = self.max_history_len();
        {
            let mut map = self.records.lock().unwrap();
            let q = map.entry(ctx.session_id.clone()).or_default();
            q.push_back(record);
            while q.len() > cap {
                q.pop_front();
            }
        }
        {
            let mut states = self.session_states.lock().unwrap();
            let st = states.entry(ctx.session_id.clone()).or_default();
            st.total_recorded = st.total_recorded.saturating_add(1);
        }
        Ok(())
    }
}

#[async_trait]
impl PreStepHook for ThrashGuardPlugin {
    fn id(&self) -> &str {
        "thrash_guard"
    }

    async fn before_step(
        &self,
        ctx: &ToolContext,
        _messages: &mut Vec<ChatMessage>,
        _usage: &StepUsageContext,
    ) -> Result<PreStepDecision> {
        let (identical_count, last_tool, error_count) = {
            let map = self.records.lock().unwrap();
            let Some(q) = map.get(&ctx.session_id) else {
                return Ok(PreStepDecision::Continue);
            };
            let (id_cnt, tool) = count_consecutive_identical(q);
            let err_cnt = count_consecutive_errors(q);
            (id_cnt, tool.map(str::to_string), err_cnt)
        };

        let mut states = self.session_states.lock().unwrap();
        let st = states.entry(ctx.session_id.clone()).or_default();
        if st.total_recorded == st.last_evaluated_count {
            return Ok(PreStepDecision::Continue);
        }
        st.last_evaluated_count = st.total_recorded;

        let identical_breach = self.config.max_consecutive_identical_calls > 0
            && identical_count >= self.config.max_consecutive_identical_calls;
        let error_breach = self.config.max_consecutive_errors > 0
            && error_count >= self.config.max_consecutive_errors;

        if !identical_breach && !error_breach {
            // Agent made progress (changed call or succeeded); clear prior nudge warning.
            st.nudged = false;
            return Ok(PreStepDecision::Continue);
        }

        let summary = if identical_breach {
            format!(
                "Tool `{}` was invoked {} consecutive times with identical arguments.",
                last_tool.as_deref().unwrap_or("unknown"),
                identical_count
            )
        } else {
            format!("{} consecutive tool calls failed with errors.", error_count)
        };

        if self.config.nudge_before_stop && !st.nudged {
            st.nudged = true;
            return Ok(PreStepDecision::InjectUserMessage(format!(
                "[Thrash Guard Warning] {summary} Stop repeating the same failing approach. Re-read the error output, inspect the relevant code or state differently, and change strategy immediately."
            )));
        }

        Ok(PreStepDecision::Stop {
            reason: format!("Thrashing loop detected: {summary}"),
            stop_kind: RolloutStopReason::LoopDetected,
        })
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
            Ok(CompletionResponse::default())
        }
    }

    fn test_ctx(session_id: &str) -> ToolContext {
        ToolContext {
            session_id: session_id.into(),
            cwd: PathBuf::from("."),
            scratch_dir: std::env::temp_dir().join("dsh-rl-test-thrash"),
            step: 1,
            delegation_depth: 0,
            max_delegation_depth: 2,
            backend: Arc::new(LocalBackend),
            llm: Arc::new(DummyLlm),
            model: "test-model".into(),
            env: HashMap::new(),
        }
    }

    async fn record_call(
        plugin: &ThrashGuardPlugin,
        ctx: &ToolContext,
        name: &str,
        args: Value,
        is_error: bool,
    ) {
        let call = ToolCall {
            id: "c".into(),
            name: name.into(),
            arguments: args,
        };
        let mut res = ToolResult {
            call_id: "c".into(),
            name: name.into(),
            content: if is_error { "err".into() } else { "ok".into() },
            is_error,
            metadata: None,
        };
        plugin.after_tool(ctx, &call, &mut res).await.unwrap();
    }

    #[tokio::test]
    async fn nudges_then_stops_on_repeated_identical_calls() {
        let plugin = ThrashGuardPlugin::new(ThrashGuardConfig {
            max_consecutive_identical_calls: 3,
            max_consecutive_errors: 6,
            nudge_before_stop: true,
        });
        let ctx = test_ctx("sess-loop");
        let mut msgs = Vec::new();
        let usage = StepUsageContext::default();

        // Key order differs in JSON but canonical hash matches.
        record_call(&plugin, &ctx, "bash", json!({"a": 1, "b": 2}), true).await;
        assert_eq!(
            plugin.before_step(&ctx, &mut msgs, &usage).await.unwrap(),
            PreStepDecision::Continue
        );

        record_call(&plugin, &ctx, "bash", json!({"b": 2, "a": 1}), true).await;
        assert_eq!(
            plugin.before_step(&ctx, &mut msgs, &usage).await.unwrap(),
            PreStepDecision::Continue
        );

        record_call(&plugin, &ctx, "bash", json!({"a": 1, "b": 2}), true).await;
        let third = plugin.before_step(&ctx, &mut msgs, &usage).await.unwrap();
        assert!(matches!(third, PreStepDecision::InjectUserMessage(_)));

        // Still repeating -> hard stop with LoopDetected.
        record_call(&plugin, &ctx, "bash", json!({"a": 1, "b": 2}), true).await;
        let fourth = plugin.before_step(&ctx, &mut msgs, &usage).await.unwrap();
        assert!(matches!(
            fourth,
            PreStepDecision::Stop {
                stop_kind: RolloutStopReason::LoopDetected,
                ..
            }
        ));
    }

    #[tokio::test]
    async fn resets_nudge_state_when_agent_makes_progress() {
        let plugin = ThrashGuardPlugin::new(ThrashGuardConfig {
            max_consecutive_identical_calls: 2,
            max_consecutive_errors: 5,
            nudge_before_stop: true,
        });
        let ctx = test_ctx("sess-reset");
        let mut msgs = Vec::new();
        let usage = StepUsageContext::default();

        record_call(&plugin, &ctx, "bash", json!({"command": "pytest"}), true).await;
        record_call(&plugin, &ctx, "bash", json!({"command": "pytest"}), true).await;
        assert!(matches!(
            plugin.before_step(&ctx, &mut msgs, &usage).await.unwrap(),
            PreStepDecision::InjectUserMessage(_)
        ));

        // Agent switches tool and succeeds -> clears thrash state.
        record_call(
            &plugin,
            &ctx,
            "read_file",
            json!({"path": "main.py"}),
            false,
        )
        .await;
        assert_eq!(
            plugin.before_step(&ctx, &mut msgs, &usage).await.unwrap(),
            PreStepDecision::Continue
        );

        // New repetition starts fresh with a nudge rather than immediate stop.
        record_call(&plugin, &ctx, "bash", json!({"command": "pytest"}), true).await;
        assert_eq!(
            plugin.before_step(&ctx, &mut msgs, &usage).await.unwrap(),
            PreStepDecision::Continue
        );
        record_call(&plugin, &ctx, "bash", json!({"command": "pytest"}), true).await;
        assert!(matches!(
            plugin.before_step(&ctx, &mut msgs, &usage).await.unwrap(),
            PreStepDecision::InjectUserMessage(_)
        ));
    }
}
