//! Lightweight in-process async Rust subagent orchestration.
//!
//! Provides:
//! - [`SubagentManager`]: tracks per-parent background children and holds a [`RegistryHandle`].
//! - [`SubagentTool`] (`subagent`): spawns foreground or background child [`AgentRunner`] rollouts.
//! - [`WaitAgentTool`] (`wait_agent`): awaits one or all background children with optional timeout.
//! - [`ListAgentsTool`] (`list_agents`): inspects child statuses for the current session.
//! - [`SubagentTurnGuard`]: prevents parent turn completion while children are running or unread.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::Result;
use async_trait::async_trait;
use rl_core::{
    AgentRunner, RegistryHandle, RolloutBudget, RolloutConfig, Tool, ToolContext, TurnGuard,
    TurnGuardDecision,
};
use rl_protocol::{ChatMessage, RolloutStopReason, TokenUsage, ToolDefinition, ToolResult};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::watch;

/// Configuration for in-process subagent delegation.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SubagentConfig {
    /// Default step budget granted to a child subagent (default: `16`).
    pub default_max_steps: u32,
    /// Hard upper bound on `max_steps` a parent may request for a child (default: `64`).
    pub max_allowed_steps: u32,
    /// Default timeout in milliseconds for `wait_agent` (default: `300_000`).
    pub default_wait_timeout_ms: u64,
}

impl Default for SubagentConfig {
    fn default() -> Self {
        Self {
            default_max_steps: 16,
            max_allowed_steps: 64,
            default_wait_timeout_ms: 300_000,
        }
    }
}

/// Lifecycle state of a background subagent.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SubagentStatus {
    Running,
    Completed,
    Failed,
}

/// Collected outcome of a finished (or still-running on timeout) subagent.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubagentOutput {
    pub agent_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    pub task: String,
    pub status: SubagentStatus,
    pub final_answer: Option<String>,
    pub stop_reason: Option<RolloutStopReason>,
    pub steps: u32,
    pub usage: TokenUsage,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

struct ChildEntry {
    agent_id: String,
    name: Option<String>,
    description: Option<String>,
    task: String,
    status: SubagentStatus,
    output: Option<SubagentOutput>,
    consumed: bool,
    done_rx: watch::Receiver<bool>,
}

/// Shared registry of active and completed background subagents keyed by parent `session_id`.
pub struct SubagentManager {
    registry_handle: RegistryHandle,
    config: SubagentConfig,
    children: Mutex<HashMap<String, Vec<ChildEntry>>>,
}

impl SubagentManager {
    pub fn new(registry_handle: RegistryHandle, config: SubagentConfig) -> Self {
        Self {
            registry_handle,
            config,
            children: Mutex::new(HashMap::new()),
        }
    }

    fn build_child_config(
        &self,
        ctx: &ToolContext,
        agent_id: &str,
        max_steps: u32,
        system_prompt: Option<String>,
    ) -> RolloutConfig {
        let clamped_steps = max_steps.clamp(1, self.config.max_allowed_steps.max(1));
        RolloutConfig {
            session_id: format!("{}-{}", ctx.session_id, agent_id),
            model: ctx.model.clone(),
            cwd: ctx.cwd.clone(),
            scratch_dir: ctx.scratch_dir.join("subagents").join(agent_id),
            system_prompt: system_prompt.unwrap_or_else(|| {
                "You are a focused subagent delegated a specific task. Execute concisely using the available tools and return a clear final answer.".to_string()
            }),
            budget: RolloutBudget {
                max_steps: clamped_steps,
                ..RolloutBudget::default()
            },
            delegation_depth: ctx.delegation_depth.saturating_add(1),
            max_delegation_depth: ctx.max_delegation_depth,
            env: ctx.env.clone(),
            ..Default::default()
        }
    }

    async fn run_foreground(
        &self,
        ctx: &ToolContext,
        task: &str,
        name: Option<String>,
        description: Option<String>,
        max_steps: u32,
        system_prompt: Option<String>,
    ) -> Result<SubagentOutput> {
        let Some(registry) = self.registry_handle.upgrade() else {
            anyhow::bail!("PluginRegistry handle is no longer bound");
        };
        let agent_id = format!("agent-{}", &uuid::Uuid::new_v4().simple().to_string()[..8]);
        let child_cfg = self.build_child_config(ctx, &agent_id, max_steps, system_prompt);
        let runner = AgentRunner::new(ctx.llm.clone(), ctx.backend.clone(), registry);

        match runner.run(child_cfg, task).await {
            Ok(rec) => Ok(SubagentOutput {
                agent_id,
                name,
                description,
                task: task.to_string(),
                status: SubagentStatus::Completed,
                final_answer: rec.final_answer,
                stop_reason: Some(rec.stop_reason),
                steps: rec.steps,
                usage: rec.usage,
                error: None,
            }),
            Err(err) => Ok(SubagentOutput {
                agent_id,
                name,
                description,
                task: task.to_string(),
                status: SubagentStatus::Failed,
                final_answer: None,
                stop_reason: Some(RolloutStopReason::Error),
                steps: 0,
                usage: TokenUsage::default(),
                error: Some(err.to_string()),
            }),
        }
    }

    fn spawn_background(
        self: &Arc<Self>,
        ctx: &ToolContext,
        task: String,
        name: Option<String>,
        description: Option<String>,
        max_steps: u32,
        system_prompt: Option<String>,
    ) -> Result<String> {
        let Some(registry) = self.registry_handle.upgrade() else {
            anyhow::bail!("PluginRegistry handle is no longer bound");
        };
        let agent_id = format!("agent-{}", &uuid::Uuid::new_v4().simple().to_string()[..8]);
        let child_cfg = self.build_child_config(ctx, &agent_id, max_steps, system_prompt);
        let (done_tx, done_rx) = watch::channel(false);

        {
            let mut map = self.children.lock().unwrap();
            map.entry(ctx.session_id.clone()).or_default().push(ChildEntry {
                agent_id: agent_id.clone(),
                name: name.clone(),
                description: description.clone(),
                task: task.clone(),
                status: SubagentStatus::Running,
                output: None,
                consumed: false,
                done_rx,
            });
        }

        let manager = Arc::clone(self);
        let parent_session = ctx.session_id.clone();
        let aid = agent_id.clone();
        let llm = ctx.llm.clone();
        let backend = ctx.backend.clone();

        tokio::spawn(async move {
            let runner = AgentRunner::new(llm, backend, registry);
            let (status, output) = match runner.run(child_cfg, &task).await {
                Ok(rec) => (
                    SubagentStatus::Completed,
                    SubagentOutput {
                        agent_id: aid.clone(),
                        name: name.clone(),
                        description: description.clone(),
                        task: task.clone(),
                        status: SubagentStatus::Completed,
                        final_answer: rec.final_answer,
                        stop_reason: Some(rec.stop_reason),
                        steps: rec.steps,
                        usage: rec.usage,
                        error: None,
                    },
                ),
                Err(err) => (
                    SubagentStatus::Failed,
                    SubagentOutput {
                        agent_id: aid.clone(),
                        name: name.clone(),
                        description: description.clone(),
                        task: task.clone(),
                        status: SubagentStatus::Failed,
                        final_answer: None,
                        stop_reason: Some(RolloutStopReason::Error),
                        steps: 0,
                        usage: TokenUsage::default(),
                        error: Some(err.to_string()),
                    },
                ),
            };

            {
                let mut map = manager.children.lock().unwrap();
                if let Some(entries) = map.get_mut(&parent_session)
                    && let Some(entry) = entries.iter_mut().find(|e| e.agent_id == aid) {
                        entry.status = status;
                        entry.output = Some(output);
                    }
            }
            let _ = done_tx.send(true);
        });

        Ok(agent_id)
    }

    async fn wait_for(
        &self,
        parent_session: &str,
        target_agent_id: Option<&str>,
        timeout_ms: Option<u64>,
    ) -> Result<(Vec<SubagentOutput>, bool)> {
        let receivers: Vec<watch::Receiver<bool>> = {
            let map = self.children.lock().unwrap();
            let Some(entries) = map.get(parent_session) else {
                if let Some(aid) = target_agent_id {
                    anyhow::bail!("Unknown subagent `{aid}` for session `{parent_session}`.");
                }
                return Ok((Vec::new(), false));
            };
            if let Some(aid) = target_agent_id {
                let Some(entry) = entries.iter().find(|e| e.agent_id == aid) else {
                    anyhow::bail!("Unknown subagent `{aid}` for session `{parent_session}`.");
                };
                vec![entry.done_rx.clone()]
            } else {
                entries
                    .iter()
                    .filter(|e| e.status == SubagentStatus::Running)
                    .map(|e| e.done_rx.clone())
                    .collect()
            }
        };

        let timeout = Duration::from_millis(timeout_ms.unwrap_or(self.config.default_wait_timeout_ms));
        let wait_all = async move {
            for mut rx in receivers {
                let _ = rx.wait_for(|&done| done).await;
            }
        };

        let timed_out = tokio::time::timeout(timeout, wait_all).await.is_err();

        let mut results = Vec::new();
        {
            let mut map = self.children.lock().unwrap();
            if let Some(entries) = map.get_mut(parent_session) {
                for entry in entries.iter_mut() {
                    let selected = match target_agent_id {
                        Some(aid) => entry.agent_id == aid,
                        None => entry.status == SubagentStatus::Running || !entry.consumed,
                    };
                    if !selected {
                        continue;
                    }
                    if let Some(out) = &entry.output {
                        entry.consumed = true;
                        results.push(out.clone());
                    } else {
                        results.push(SubagentOutput {
                            agent_id: entry.agent_id.clone(),
                            name: entry.name.clone(),
                            description: entry.description.clone(),
                            task: entry.task.clone(),
                            status: entry.status,
                            final_answer: None,
                            stop_reason: None,
                            steps: 0,
                            usage: TokenUsage::default(),
                            error: Some("Subagent is still running (wait timed out).".into()),
                        });
                    }
                }
            }
        }

        Ok((results, timed_out))
    }

    fn list_for(&self, parent_session: &str) -> Vec<Value> {
        let map = self.children.lock().unwrap();
        let Some(entries) = map.get(parent_session) else {
            return Vec::new();
        };
        entries
            .iter()
            .map(|e| {
                json!({
                    "agent_id": e.agent_id,
                    "name": e.name,
                    "description": e.description,
                    "task": e.task,
                    "status": e.status,
                    "consumed": e.consumed,
                    "steps": e.output.as_ref().map(|o| o.steps).unwrap_or(0),
                    "stop_reason": e.output.as_ref().and_then(|o| o.stop_reason.clone()),
                })
            })
            .collect()
    }

    fn pending_counts(&self, parent_session: &str) -> (Vec<String>, Vec<String>) {
        let map = self.children.lock().unwrap();
        let Some(entries) = map.get(parent_session) else {
            return (Vec::new(), Vec::new());
        };
        let mut running = Vec::new();
        let mut unread = Vec::new();
        for e in entries {
            if e.status == SubagentStatus::Running {
                running.push(e.agent_id.clone());
            } else if !e.consumed {
                unread.push(e.agent_id.clone());
            }
        }
        (running, unread)
    }
}

/// Model-facing `subagent` delegation tool.
pub struct SubagentTool {
    manager: Arc<SubagentManager>,
}

impl SubagentTool {
    pub fn new(manager: Arc<SubagentManager>) -> Self {
        Self { manager }
    }
}

#[async_trait]
impl Tool for SubagentTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "subagent".to_string(),
            description: "Delegate a scoped subtask to an in-process child agent. Set background=true to run concurrently and later collect with wait_agent.".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "Clear prompt / task instructions for the child agent."
                    },
                    "description": {
                        "type": "string",
                        "description": "Optional short summary describing what the subagent will do."
                    },
                    "name": {
                        "type": "string",
                        "description": "Optional human-readable label for the subagent."
                    },
                    "background": {
                        "type": "boolean",
                        "description": "If true, spawn asynchronously and return agent_id immediately (default: false)."
                    },
                    "max_steps": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Maximum LLM steps for the child agent (default: 16)."
                    },
                    "system_prompt": {
                        "type": "string",
                        "description": "Optional custom system prompt for the child agent."
                    }
                },
                "required": ["prompt"]
            }),
        }
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> Result<ToolResult> {
        if ctx.delegation_depth >= ctx.max_delegation_depth {
            return Ok(ToolResult {
                call_id: String::new(),
                name: "subagent".into(),
                content: format!(
                    "Subagent delegation denied: delegation_depth ({}) reached max_delegation_depth ({}). Complete this work directly instead.",
                    ctx.delegation_depth, ctx.max_delegation_depth
                ),
                is_error: true,
                metadata: None,
            });
        }

        let Some(task) = args
            .get("prompt")
            .or_else(|| args.get("task"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            return Ok(ToolResult {
                call_id: String::new(),
                name: "subagent".into(),
                content: "Missing required non-empty argument `prompt`.".into(),
                is_error: true,
                metadata: None,
            });
        };

        let name = args
            .get("name")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let description = args
            .get("description")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let background = args
            .get("background")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let max_steps = args
            .get("max_steps")
            .and_then(|v| v.as_u64())
            .map(|n| n as u32)
            .unwrap_or(self.manager.config.default_max_steps);
        let system_prompt = args
            .get("system_prompt")
            .and_then(|v| v.as_str())
            .map(str::to_string);

        if background {
            match self.manager.spawn_background(
                ctx,
                task.to_string(),
                name,
                description,
                max_steps,
                system_prompt,
            ) {
                Ok(agent_id) => {
                    let payload = json!({
                        "agent_id": agent_id,
                        "status": "running",
                    });
                    Ok(ToolResult {
                        call_id: String::new(),
                        name: "subagent".into(),
                        content: payload.to_string(),
                        is_error: false,
                        metadata: Some(payload),
                    })
                }
                Err(err) => Ok(ToolResult {
                    call_id: String::new(),
                    name: "subagent".into(),
                    content: format!("Failed to spawn background subagent: {err}"),
                    is_error: true,
                    metadata: None,
                }),
            }
        } else {
            match self
                .manager
                .run_foreground(ctx, task, name, description, max_steps, system_prompt)
                .await
            {
                Ok(out) => {
                    let is_error = out.status == SubagentStatus::Failed;
                    let payload = serde_json::to_value(&out)?;
                    Ok(ToolResult {
                        call_id: String::new(),
                        name: "subagent".into(),
                        content: serde_json::to_string_pretty(&out)?,
                        is_error,
                        metadata: Some(payload),
                    })
                }
                Err(err) => Ok(ToolResult {
                    call_id: String::new(),
                    name: "subagent".into(),
                    content: format!("Failed to run foreground subagent: {err}"),
                    is_error: true,
                    metadata: None,
                }),
            }
        }
    }
}

/// Model-facing `wait_agent` tool collecting background subagent outputs.
pub struct WaitAgentTool {
    manager: Arc<SubagentManager>,
}

impl WaitAgentTool {
    pub fn new(manager: Arc<SubagentManager>) -> Self {
        Self { manager }
    }
}

#[async_trait]
impl Tool for WaitAgentTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "wait_agent".to_string(),
            description: "Wait for a specific background subagent (or all running/unread subagents) and collect their results.".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "agent_id": {
                        "type": "string",
                        "description": "Optional subagent ID to wait for. If omitted, waits for all running/unread children."
                    },
                    "timeout_ms": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Optional timeout in milliseconds."
                    }
                }
            }),
        }
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> Result<ToolResult> {
        let agent_id = args.get("agent_id").and_then(|v| v.as_str());
        let timeout_ms = args.get("timeout_ms").and_then(|v| v.as_u64());

        match self
            .manager
            .wait_for(&ctx.session_id, agent_id, timeout_ms)
            .await
        {
            Ok((results, timed_out)) => {
                let payload = json!({
                    "timed_out": timed_out,
                    "results": results,
                });
                Ok(ToolResult {
                    call_id: String::new(),
                    name: "wait_agent".into(),
                    content: serde_json::to_string_pretty(&payload)?,
                    is_error: false,
                    metadata: Some(payload),
                })
            }
            Err(err) => Ok(ToolResult {
                call_id: String::new(),
                name: "wait_agent".into(),
                content: err.to_string(),
                is_error: true,
                metadata: None,
            }),
        }
    }
}

/// Model-facing `list_agents` tool reporting all subagents spawned by the current session.
pub struct ListAgentsTool {
    manager: Arc<SubagentManager>,
}

impl ListAgentsTool {
    pub fn new(manager: Arc<SubagentManager>) -> Self {
        Self { manager }
    }
}

#[async_trait]
impl Tool for ListAgentsTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "list_agents".to_string(),
            description: "List all background subagents spawned by the current session and their statuses.".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {}
            }),
        }
    }

    async fn execute(&self, ctx: &ToolContext, _args: Value) -> Result<ToolResult> {
        let agents = self.manager.list_for(&ctx.session_id);
        let payload = json!({ "agents": agents });
        Ok(ToolResult {
            call_id: String::new(),
            name: "list_agents".into(),
            content: serde_json::to_string_pretty(&payload)?,
            is_error: false,
            metadata: Some(payload),
        })
    }
}

/// Turn guard preventing a parent session from finishing while background children are
/// still running or have unread completed outputs.
pub struct SubagentTurnGuard {
    manager: Arc<SubagentManager>,
}

impl SubagentTurnGuard {
    pub fn new(manager: Arc<SubagentManager>) -> Self {
        Self { manager }
    }
}

#[async_trait]
impl TurnGuard for SubagentTurnGuard {
    fn id(&self) -> &str {
        "subagent_turn_guard"
    }

    async fn on_turn_end(
        &self,
        ctx: &ToolContext,
        _messages: &[ChatMessage],
        _final_text: Option<&str>,
    ) -> Result<TurnGuardDecision> {
        let (running, unread) = self.manager.pending_counts(&ctx.session_id);
        if running.is_empty() && unread.is_empty() {
            return Ok(TurnGuardDecision::AllowFinish);
        }

        let mut parts = Vec::new();
        if !running.is_empty() {
            parts.push(format!("running: [{}]", running.join(", ")));
        }
        if !unread.is_empty() {
            parts.push(format!("completed but unread: [{}]", unread.join(", ")));
        }
        Ok(TurnGuardDecision::ContinueWithMessage(format!(
            "You still have background subagents pending ({}). Call `wait_agent` to collect their outputs and integrate them into your final answer before finishing.",
            parts.join("; ")
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rl_core::PluginRegistry;
    use rl_llm::{CompletionRequest, CompletionResponse, LlmClient};
    use rl_sandbox::LocalBackend;
    use tempfile::tempdir;

    struct DelayedAnswerLlm {
        delay_ms: u64,
        answer: String,
    }

    #[async_trait]
    impl LlmClient for DelayedAnswerLlm {
        async fn complete(&self, _req: &CompletionRequest) -> Result<CompletionResponse> {
            if self.delay_ms > 0 {
                tokio::time::sleep(Duration::from_millis(self.delay_ms)).await;
            }
            Ok(CompletionResponse {
                id: Some("resp-sub".into()),
                content: Some(self.answer.clone()),
                reasoning_content: None,
                tool_calls: Vec::new(),
                finish_reason: Some("stop".into()),
                usage: TokenUsage {
                    input_tokens: 12,
                    output_tokens: 8,
                    ..Default::default()
                },
                ..Default::default()
            })
        }
    }

    fn setup(
        llm: Arc<dyn LlmClient>,
        cwd: std::path::PathBuf,
        depth: u32,
        max_depth: u32,
    ) -> (Arc<SubagentManager>, Arc<PluginRegistry>, ToolContext) {
        let handle = RegistryHandle::new();
        let manager = Arc::new(SubagentManager::new(handle.clone(), SubagentConfig::default()));
        let mut reg = PluginRegistry::new();
        reg.register_tool(Arc::new(SubagentTool::new(manager.clone())));
        reg.register_tool(Arc::new(WaitAgentTool::new(manager.clone())));
        reg.register_tool(Arc::new(ListAgentsTool::new(manager.clone())));
        reg.register_turn_guard(Arc::new(SubagentTurnGuard::new(manager.clone())));
        let reg = Arc::new(reg);
        handle.bind(&reg);

        let ctx = ToolContext {
            session_id: "parent-sess".into(),
            cwd: cwd.clone(),
            scratch_dir: cwd,
            step: 1,
            delegation_depth: depth,
            max_delegation_depth: max_depth,
            backend: Arc::new(LocalBackend),
            llm,
            model: "test-model".into(),
            env: HashMap::new(),
        };
        (manager, reg, ctx)
    }

    #[tokio::test]
    async fn foreground_delegation_returns_child_answer_and_usage() {
        let dir = tempdir().unwrap();
        let llm = Arc::new(DelayedAnswerLlm {
            delay_ms: 0,
            answer: "child computed 42".into(),
        });
        let (manager, _reg, ctx) = setup(llm, dir.path().to_path_buf(), 0, 2);
        let tool = SubagentTool::new(manager);

        let res = tool
            .execute(
                &ctx,
                json!({
                    "prompt": "compute answer",
                    "name": "math-worker",
                    "description": "Compute 42"
                }),
            )
            .await
            .unwrap();
        assert!(!res.is_error);
        let out: SubagentOutput = serde_json::from_value(res.metadata.unwrap()).unwrap();
        assert_eq!(out.status, SubagentStatus::Completed);
        assert_eq!(out.name.as_deref(), Some("math-worker"));
        assert_eq!(out.description.as_deref(), Some("Compute 42"));
        assert_eq!(out.final_answer.as_deref(), Some("child computed 42"));
        assert_eq!(out.stop_reason, Some(RolloutStopReason::Completed));
        assert_eq!(out.steps, 1);
        assert_eq!(out.usage.total_tokens(), 20);

        // Legacy `task` alias continues to work.
        let legacy = tool
            .execute(&ctx, json!({"task": "compute legacy"}))
            .await
            .unwrap();
        assert!(!legacy.is_error);
    }

    #[tokio::test]
    async fn enforces_max_delegation_depth() {
        let dir = tempdir().unwrap();
        let llm = Arc::new(DelayedAnswerLlm {
            delay_ms: 0,
            answer: "unreachable".into(),
        });
        let (manager, _reg, ctx) = setup(llm, dir.path().to_path_buf(), 2, 2);
        let tool = SubagentTool::new(manager);

        let res = tool
            .execute(&ctx, json!({"task": "nested task"}))
            .await
            .unwrap();
        assert!(res.is_error);
        assert!(res.content.contains("max_delegation_depth"));
    }

    #[tokio::test]
    async fn background_subagent_triggers_turn_guard_until_waited() {
        let dir = tempdir().unwrap();
        let llm = Arc::new(DelayedAnswerLlm {
            delay_ms: 40,
            answer: "bg result ok".into(),
        });
        let (manager, _reg, ctx) = setup(llm, dir.path().to_path_buf(), 0, 2);
        let spawn_tool = SubagentTool::new(manager.clone());
        let list_tool = ListAgentsTool::new(manager.clone());
        let wait_tool = WaitAgentTool::new(manager.clone());
        let guard = SubagentTurnGuard::new(manager.clone());

        let spawned = spawn_tool
            .execute(&ctx, json!({"task": "bg work", "background": true}))
            .await
            .unwrap();
        assert!(!spawned.is_error);
        let aid = spawned.metadata.unwrap()["agent_id"]
            .as_str()
            .unwrap()
            .to_string();

        // Turn guard blocks finish while child is running or unread.
        let guard_before = guard.on_turn_end(&ctx, &[], Some("done")).await.unwrap();
        assert!(matches!(
            guard_before,
            TurnGuardDecision::ContinueWithMessage(_)
        ));

        // list_agents reports the spawned child.
        let listed = list_tool.execute(&ctx, json!({})).await.unwrap();
        assert!(listed.content.contains(&aid));

        // wait_agent awaits completion and marks it consumed.
        let waited = wait_tool
            .execute(&ctx, json!({"agent_id": aid, "timeout_ms": 5_000}))
            .await
            .unwrap();
        assert!(!waited.is_error);
        assert!(waited.content.contains("bg result ok"));

        // After collecting results, turn guard allows finish.
        let guard_after = guard.on_turn_end(&ctx, &[], Some("done")).await.unwrap();
        assert_eq!(guard_after, TurnGuardDecision::AllowFinish);
    }
}
