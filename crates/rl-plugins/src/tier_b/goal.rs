//! Goal-driven multi-round autonomous continuation plugin (headless port of `dsh-better-goal`).
//!
//! Coordinates three hooks over shared per-session `GoalState`:
//! - `GoalTool` (`goal`): `"get"`, `"set"`, `"complete"`, `"clear"`.
//! - `GoalPromptSection`: injects the active goal, round progress, and acceptance criteria.
//! - `GoalTurnGuard`: keeps the agent running when it tries to finish early before calling
//!   `goal(action="complete", summary=...)` or exhausting `max_rounds`.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use anyhow::Result;
use async_trait::async_trait;
use rl_core::{PluginRegistry, PromptSection, Tool, ToolContext, TurnGuard, TurnGuardDecision};
use rl_protocol::{ChatMessage, ToolDefinition, ToolResult};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

fn default_max_rounds() -> u32 {
    3
}

/// Configuration for `GoalPlugin`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoalConfig {
    /// Maximum continuation rounds allowed before `GoalTurnGuard` lets the turn finish.
    #[serde(default = "default_max_rounds")]
    pub max_rounds: u32,
    /// Optional goal pre-seeded for every new session.
    #[serde(default)]
    pub initial_goal: Option<String>,
    /// Optional acceptance criteria pre-seeded alongside `initial_goal`.
    #[serde(default)]
    pub success_criteria: Vec<String>,
    /// When true (Pure-PTC mode), continuation reminders use `tools.goal(...)` syntax.
    #[serde(default)]
    pub ptc_mode: bool,
}

impl Default for GoalConfig {
    fn default() -> Self {
        Self {
            max_rounds: default_max_rounds(),
            initial_goal: None,
            success_criteria: Vec::new(),
            ptc_mode: false,
        }
    }
}

/// Mutable per-session goal tracking state.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GoalState {
    pub goal: Option<String>,
    pub criteria: Vec<String>,
    pub round: u32,
    pub completed: bool,
    pub completion_summary: Option<String>,
}

impl GoalState {
    fn from_config(cfg: &GoalConfig) -> Self {
        Self {
            goal: cfg
                .initial_goal
                .as_ref()
                .map(|g| g.trim().to_string())
                .filter(|g| !g.is_empty()),
            criteria: cfg
                .success_criteria
                .iter()
                .map(|c| c.trim().to_string())
                .filter(|c| !c.is_empty())
                .collect(),
            round: 0,
            completed: false,
            completion_summary: None,
        }
    }
}

#[derive(Clone)]
struct GoalStore {
    config: GoalConfig,
    sessions: Arc<Mutex<HashMap<String, GoalState>>>,
}

impl GoalStore {
    fn new(config: GoalConfig) -> Self {
        Self {
            config,
            sessions: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    fn with_session<F, R>(&self, session_id: &str, f: F) -> R
    where
        F: FnOnce(&mut GoalState, &GoalConfig) -> R,
    {
        let mut map = self
            .sessions
            .lock()
            .expect("goal state mutex poisoned");
        let state = map
            .entry(session_id.to_string())
            .or_insert_with(|| GoalState::from_config(&self.config));
        f(state, &self.config)
    }

    fn snapshot(&self, session_id: &str) -> GoalState {
        self.with_session(session_id, |state, _| state.clone())
    }
}

/// Coordinator owning shared per-session goal state and producing its tool, prompt section,
/// and turn guard.
#[derive(Clone)]
pub struct GoalPlugin {
    store: GoalStore,
}

impl GoalPlugin {
    pub fn new(config: GoalConfig) -> Self {
        Self {
            store: GoalStore::new(config),
        }
    }

    pub fn tool(&self) -> Arc<GoalTool> {
        Arc::new(GoalTool {
            store: self.store.clone(),
        })
    }

    pub fn prompt_section(&self) -> Arc<GoalPromptSection> {
        Arc::new(GoalPromptSection {
            store: self.store.clone(),
        })
    }

    pub fn turn_guard(&self) -> Arc<GoalTurnGuard> {
        Arc::new(GoalTurnGuard {
            store: self.store.clone(),
        })
    }

    /// Register `GoalTool`, `GoalPromptSection`, and `GoalTurnGuard` onto `registry`.
    pub fn register(&self, registry: &mut PluginRegistry) {
        registry.register_tool(self.tool());
        registry.register_prompt_section(self.prompt_section());
        registry.register_turn_guard(self.turn_guard());
    }

    /// Return a cloned snapshot of the current `GoalState` for `session_id`.
    pub fn state_snapshot(&self, session_id: &str) -> GoalState {
        self.store.snapshot(session_id)
    }
}

/// Model-facing tool (`goal`) for inspecting, updating, completing, or clearing the active goal.
pub struct GoalTool {
    store: GoalStore,
}

#[async_trait]
impl Tool for GoalTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "goal".to_string(),
            description: concat!(
                "Manage the active autonomous task goal and acceptance criteria. ",
                "Actions: `get` (view status), `set` (define a goal and optional criteria), ",
                "`complete` (mark goal done with verification summary), `clear` (remove goal)."
            )
            .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["get", "set", "complete", "clear"],
                        "description": "Goal operation to perform."
                    },
                    "goal": {
                        "type": "string",
                        "description": "Goal description (required when action is `set`; alias: `objective`)."
                    },
                    "objective": {
                        "type": "string",
                        "description": "Alias for `goal` when action is `set`."
                    },
                    "criteria": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional list of acceptance criteria (used when action is `set`)."
                    },
                    "summary": {
                        "type": "string",
                        "description": "Verification summary explaining how the goal was satisfied (required when action is `complete`)."
                    }
                },
                "required": ["action"]
            }),
        }
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> Result<ToolResult> {
        let action = args
            .get("action")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .unwrap_or("");

        match action {
            "get" => {
                let (state, max_rounds) = self
                    .store
                    .with_session(&ctx.session_id, |s, cfg| (s.clone(), cfg.max_rounds));
                let content = format_goal_status(&state, max_rounds);
                Ok(ToolResult {
                    call_id: String::new(),
                    name: "goal".to_string(),
                    content,
                    is_error: false,
                    metadata: Some(json!({ "state": state, "max_rounds": max_rounds })),
                })
            }
            "set" => {
                let goal_text = args
                    .get("goal")
                    .or_else(|| args.get("objective"))
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .unwrap_or("");
                if goal_text.is_empty() {
                    return Ok(ToolResult {
                        call_id: String::new(),
                        name: "goal".to_string(),
                        content: "`goal` action `set` requires a non-empty `goal` (or `objective`) string."
                            .to_string(),
                        is_error: true,
                        metadata: None,
                    });
                }
                let criteria: Vec<String> = args
                    .get("criteria")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|item| item.as_str())
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(str::to_string)
                            .collect()
                    })
                    .unwrap_or_default();

                let (state, max_rounds) =
                    self.store.with_session(&ctx.session_id, |s, cfg| {
                        s.goal = Some(goal_text.to_string());
                        s.criteria = criteria;
                        s.round = 0;
                        s.completed = false;
                        s.completion_summary = None;
                        (s.clone(), cfg.max_rounds)
                    });

                Ok(ToolResult {
                    call_id: String::new(),
                    name: "goal".to_string(),
                    content: format!("Goal updated.\n{}", format_goal_status(&state, max_rounds)),
                    is_error: false,
                    metadata: Some(json!({ "state": state, "max_rounds": max_rounds })),
                })
            }
            "complete" => {
                let summary = args
                    .get("summary")
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .unwrap_or("");
                if summary.is_empty() {
                    return Ok(ToolResult {
                        call_id: String::new(),
                        name: "goal".to_string(),
                        content: "`goal` action `complete` requires a non-empty `summary` string."
                            .to_string(),
                        is_error: true,
                        metadata: None,
                    });
                }

                let outcome = self.store.with_session(&ctx.session_id, |s, cfg| {
                    if s.goal.is_none() {
                        return Err("No active goal to complete.".to_string());
                    }
                    s.completed = true;
                    s.completion_summary = Some(summary.to_string());
                    Ok((s.clone(), cfg.max_rounds))
                });

                match outcome {
                    Ok((state, max_rounds)) => Ok(ToolResult {
                        call_id: String::new(),
                        name: "goal".to_string(),
                        content: format!(
                            "Goal marked completed.\n{}",
                            format_goal_status(&state, max_rounds)
                        ),
                        is_error: false,
                        metadata: Some(json!({ "state": state, "max_rounds": max_rounds })),
                    }),
                    Err(msg) => Ok(ToolResult {
                        call_id: String::new(),
                        name: "goal".to_string(),
                        content: msg,
                        is_error: true,
                        metadata: None,
                    }),
                }
            }
            "clear" => {
                let state = self.store.with_session(&ctx.session_id, |s, _| {
                    s.goal = None;
                    s.criteria.clear();
                    s.round = 0;
                    s.completed = false;
                    s.completion_summary = None;
                    s.clone()
                });
                Ok(ToolResult {
                    call_id: String::new(),
                    name: "goal".to_string(),
                    content: "Goal cleared.".to_string(),
                    is_error: false,
                    metadata: Some(json!({ "state": state })),
                })
            }
            other => Ok(ToolResult {
                call_id: String::new(),
                name: "goal".to_string(),
                content: format!(
                    "Unknown goal action `{other}`. Valid actions: get, set, complete, clear."
                ),
                is_error: true,
                metadata: None,
            }),
        }
    }
}

fn format_goal_status(state: &GoalState, max_rounds: u32) -> String {
    let Some(goal) = &state.goal else {
        return "No active goal.".to_string();
    };
    let mut lines = vec![
        format!("Goal: {goal}"),
        format!("Round: {}/{max_rounds}", state.round),
        format!(
            "Status: {}",
            if state.completed { "completed" } else { "active" }
        ),
    ];
    if !state.criteria.is_empty() {
        lines.push("Acceptance criteria:".to_string());
        for c in &state.criteria {
            lines.push(format!("- {c}"));
        }
    }
    if let Some(summary) = &state.completion_summary {
        lines.push(format!("Completion summary: {summary}"));
    }
    lines.join("\n")
}

/// System prompt section injecting the active goal, round progress, and acceptance criteria.
pub struct GoalPromptSection {
    store: GoalStore,
}

impl PromptSection for GoalPromptSection {
    fn id(&self) -> &str {
        "goal"
    }

    fn order(&self) -> i32 {
        30
    }

    fn render(&self, _ctx: &ToolContext) -> Option<String> {
        // Keep the System Prompt 100% immutable across steps so KV-cache prefixes are never
        // invalidated mid-episode. Only render pre-seeded static `initial_goal` (no mutable
        // round counter); dynamically set goals live in the append-only conversation history
        // and `GoalTurnGuard` continuation messages.
        let cfg = &self.store.config;
        let goal = cfg
            .initial_goal
            .as_deref()
            .map(str::trim)
            .filter(|g| !g.is_empty())?;

        let complete_call = if cfg.ptc_mode {
            "tools.goal(action=\"complete\", summary=\"...\")"
        } else {
            "goal(action=\"complete\", summary=\"...\")"
        };

        let mut lines = vec![
            "<active_goal>".to_string(),
            format!("Goal: {goal}"),
            format!("Max continuation rounds: {}", cfg.max_rounds),
        ];
        let criteria: Vec<&str> = cfg
            .success_criteria
            .iter()
            .map(|c| c.trim())
            .filter(|c| !c.is_empty())
            .collect();
        if !criteria.is_empty() {
            lines.push("Acceptance criteria:".to_string());
            for criterion in criteria {
                lines.push(format!("- {criterion}"));
            }
        }
        lines.push(format!(
            "Verify every criterion with observed command/test evidence before finishing. Once satisfied, call `{complete_call}`."
        ));
        lines.push("</active_goal>".to_string());
        Some(lines.join("\n"))
    }
}

/// Turn guard that continues the rollout while an active goal remains uncompleted within `max_rounds`.
pub struct GoalTurnGuard {
    store: GoalStore,
}

#[async_trait]
impl TurnGuard for GoalTurnGuard {
    fn id(&self) -> &str {
        "goal_turn_guard"
    }

    async fn on_turn_end(
        &self,
        ctx: &ToolContext,
        _messages: &[ChatMessage],
        _final_text: Option<&str>,
    ) -> Result<TurnGuardDecision> {
        let decision = self.store.with_session(&ctx.session_id, |state, cfg| {
            let Some(goal) = state.goal.clone() else {
                return TurnGuardDecision::AllowFinish;
            };
            if state.completed || state.round >= cfg.max_rounds {
                return TurnGuardDecision::AllowFinish;
            }
            state.round += 1;
            let mut prompt = format!(
                "Goal round {}/{} is still active: {goal}\n",
                state.round, cfg.max_rounds
            );
            if !state.criteria.is_empty() {
                prompt.push_str("Remaining acceptance criteria to verify:\n");
                for c in &state.criteria {
                    prompt.push_str(&format!("- {c}\n"));
                }
            }
            let complete_call = if cfg.ptc_mode {
                "tools.goal(action=\"complete\", summary=\"...\")"
            } else {
                "goal(action=\"complete\", summary=\"...\")"
            };
            prompt.push_str(&format!(
                "Continue working to verify all criteria with real command/test output, or call `{complete_call}` citing observed verification evidence if everything is already verified."
            ));
            TurnGuardDecision::ContinueWithMessage(prompt)
        });

        Ok(decision)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::bail;
    use rl_core::{AgentRunner, RolloutConfig};
    use rl_llm::{CompletionRequest, CompletionResponse, LlmClient};
    use rl_protocol::{RolloutStopReason, TokenUsage, ToolCall};
    use rl_sandbox::LocalBackend;
    use std::path::Path;
    use tempfile::tempdir;

    struct ScriptedLlm {
        responses: Mutex<Vec<CompletionResponse>>,
    }

    #[async_trait]
    impl LlmClient for ScriptedLlm {
        async fn complete(&self, _req: &CompletionRequest) -> Result<CompletionResponse> {
            let mut guard = self.responses.lock().unwrap();
            if guard.is_empty() {
                bail!("no scripted responses left");
            }
            Ok(guard.remove(0))
        }
    }

    fn make_ctx(dir: &Path, session_id: &str) -> ToolContext {
        ToolContext {
            session_id: session_id.to_string(),
            cwd: dir.to_path_buf(),
            scratch_dir: dir.to_path_buf(),
            step: 1,
            delegation_depth: 0,
            max_delegation_depth: 2,
            backend: Arc::new(LocalBackend),
            llm: Arc::new(ScriptedLlm {
                responses: Mutex::new(Vec::new()),
            }),
            model: "test-model".to_string(),
            env: HashMap::new(),
        }
    }

    #[tokio::test]
    async fn continues_until_goal_completed_and_updates_prompt() {
        let dir = tempdir().unwrap();
        let plugin = GoalPlugin::new(GoalConfig {
            max_rounds: 5,
            initial_goal: Some("Implement feature X".to_string()),
            success_criteria: vec!["Unit tests pass".to_string(), "Zero warnings".to_string()],
            ptc_mode: false,
        });
        let tool = plugin.tool();
        let prompt = plugin.prompt_section();
        let guard = plugin.turn_guard();
        let ctx = make_ctx(dir.path(), "goal-complete-session");

        let rendered_before = prompt.render(&ctx).expect("static initial_goal should render");
        assert!(rendered_before.contains("Implement feature X"));
        assert!(rendered_before.contains("Max continuation rounds: 5"));
        assert!(rendered_before.contains("Unit tests pass"));

        // First early stop attempt -> round 1/5 continuation.
        let d1 = guard.on_turn_end(&ctx, &[], Some("draft")).await.unwrap();
        match d1 {
            TurnGuardDecision::ContinueWithMessage(msg) => {
                assert!(msg.contains("1/5"));
                assert!(msg.contains("goal(action=\"complete\""));
            }
            other => panic!("expected ContinueWithMessage, got {other:?}"),
        }

        // System prompt remains byte-identical across rounds to preserve KV-cache prefix.
        assert_eq!(prompt.render(&ctx).as_deref(), Some(rendered_before.as_str()));

        // Complete the goal via tool.
        let complete_res = tool
            .execute(
                &ctx,
                json!({ "action": "complete", "summary": "All tests pass with zero warnings" }),
            )
            .await
            .unwrap();
        assert!(!complete_res.is_error);

        // Prompt section stays immutable for KV-cache; turn guard allows finish.
        assert_eq!(prompt.render(&ctx).as_deref(), Some(rendered_before.as_str()));
        let d2 = guard.on_turn_end(&ctx, &[], Some("done")).await.unwrap();
        assert_eq!(d2, TurnGuardDecision::AllowFinish);

        let snap = plugin.state_snapshot("goal-complete-session");
        assert!(snap.completed);
        assert_eq!(snap.round, 1);
    }

    #[tokio::test]
    async fn terminates_when_max_rounds_exhausted() {
        let dir = tempdir().unwrap();
        let plugin = GoalPlugin::new(GoalConfig {
            max_rounds: 2,
            initial_goal: Some("Hard optimization".to_string()),
            success_criteria: vec!["Benchmark < 10ms".to_string()],
            ptc_mode: false,
        });
        let guard = plugin.turn_guard();
        let ctx = make_ctx(dir.path(), "goal-max-rounds");

        assert!(matches!(
            guard.on_turn_end(&ctx, &[], None).await.unwrap(),
            TurnGuardDecision::ContinueWithMessage(_)
        ));
        assert!(matches!(
            guard.on_turn_end(&ctx, &[], None).await.unwrap(),
            TurnGuardDecision::ContinueWithMessage(_)
        ));
        assert_eq!(
            guard.on_turn_end(&ctx, &[], None).await.unwrap(),
            TurnGuardDecision::AllowFinish
        );
        assert_eq!(plugin.state_snapshot("goal-max-rounds").round, 2);
    }

    #[tokio::test]
    async fn end_to_end_agent_loop_with_goal_turn_guard() {
        let dir = tempdir().unwrap();
        let plugin = GoalPlugin::new(GoalConfig {
            max_rounds: 3,
            initial_goal: Some("Verify output".to_string()),
            success_criteria: vec!["Call goal complete".to_string()],
            ptc_mode: false,
        });

        let mut reg = PluginRegistry::new();
        plugin.register(&mut reg);

        let llm = Arc::new(ScriptedLlm {
            responses: Mutex::new(vec![
                // Step 1: assistant tries to finish without completing goal -> turn guard nudges.
                CompletionResponse {
                    content: Some("I think I am done.".to_string()),
                    finish_reason: Some("stop".to_string()),
                    usage: TokenUsage {
                        input_tokens: 10,
                        output_tokens: 5,
                        ..Default::default()
                    },
                    ..Default::default()
                },
                // Step 2: assistant calls goal(action="complete").
                CompletionResponse {
                    tool_calls: vec![ToolCall {
                        id: "tc-goal-1".to_string(),
                        name: "goal".to_string(),
                        arguments: json!({
                            "action": "complete",
                            "summary": "Verified all criteria."
                        }),
                    }],
                    finish_reason: Some("tool_calls".to_string()),
                    usage: TokenUsage {
                        input_tokens: 12,
                        output_tokens: 8,
                        ..Default::default()
                    },
                    ..Default::default()
                },
                // Step 3: assistant finishes cleanly.
                CompletionResponse {
                    content: Some("All verified and complete.".to_string()),
                    finish_reason: Some("stop".to_string()),
                    usage: TokenUsage {
                        input_tokens: 14,
                        output_tokens: 6,
                        ..Default::default()
                    },
                    ..Default::default()
                },
            ]),
        });

        let runner = AgentRunner::new(llm, Arc::new(LocalBackend), Arc::new(reg));
        let cfg = RolloutConfig {
            session_id: "goal-e2e".to_string(),
            cwd: dir.path().to_path_buf(),
            scratch_dir: dir.path().join("scratch"),
            ..Default::default()
        };

        let traj = runner.run(cfg, "Please finish the task.").await.unwrap();
        assert_eq!(traj.stop_reason, RolloutStopReason::Completed);
        assert_eq!(traj.steps, 3);
        assert_eq!(
            traj.final_answer.as_deref(),
            Some("All verified and complete.")
        );
        assert!(plugin.state_snapshot("goal-e2e").completed);
    }

    #[tokio::test]
    async fn tool_set_get_and_clear_roundtrip() {
        let dir = tempdir().unwrap();
        let plugin = GoalPlugin::new(GoalConfig::default());
        let tool = plugin.tool();
        let ctx = make_ctx(dir.path(), "goal-crud");

        let set_res = tool
            .execute(
                &ctx,
                json!({
                    "action": "set",
                    "goal": "Ship Tier B",
                    "criteria": ["ptc", "skills", "mcp", "goal"]
                }),
            )
            .await
            .unwrap();
        assert!(!set_res.is_error);

        let get_res = tool.execute(&ctx, json!({ "action": "get" })).await.unwrap();
        assert!(!get_res.is_error);
        assert!(get_res.content.contains("Ship Tier B"));
        assert!(get_res.content.contains("- mcp"));

        let clear_res = tool
            .execute(&ctx, json!({ "action": "clear" }))
            .await
            .unwrap();
        assert!(!clear_res.is_error);
        assert!(plugin.state_snapshot("goal-crud").goal.is_none());

        let err_complete = tool
            .execute(&ctx, json!({ "action": "complete", "summary": "done" }))
            .await
            .unwrap();
        assert!(err_complete.is_error);

        // `objective` alias on `set`
        let obj_res = tool
            .execute(
                &ctx,
                json!({
                    "action": "set",
                    "objective": "Verify objective alias"
                }),
            )
            .await
            .unwrap();
        assert!(!obj_res.is_error);
        assert_eq!(
            plugin.state_snapshot("goal-crud").goal.as_deref(),
            Some("Verify objective alias")
        );
    }
}
