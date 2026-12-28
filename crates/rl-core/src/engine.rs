//! Deterministic AgentLoop state machine, static plugin registry, and seq-level Trajectory Fork.

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock, Weak};
use std::time::Instant;

use anyhow::{Result, bail};
use rl_llm::{CompletionRequest, LlmClient};
use rl_protocol::{
    ChatMessage, MessageRole, RolloutStopReason, SessionEvent, SessionHeader, SessionLogWriter,
    StepTokenTrace, TokenUsage, ToolCall, ToolResult, VerlTrajectoryRecord, read_session_log,
};
use rl_sandbox::ExecutionBackend;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::sync::Semaphore;

use crate::traits::{
    PostToolHook, PreStepDecision, PreStepHook, PreToolDecision, PreToolHook, PromptSection,
    RolloutBudget, StepUsageContext, Tool, ToolContext, TurnGuard, TurnGuardDecision,
};

/// Weak back-reference handle to a frozen `Arc<PluginRegistry>` so tools like
/// `subagent` and `ptc` (`run_code`) can invoke sibling tools without creating an `Arc` cycle.
#[derive(Clone, Default)]
pub struct RegistryHandle(Arc<OnceLock<Weak<PluginRegistry>>>);

impl RegistryHandle {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn bind(&self, registry: &Arc<PluginRegistry>) {
        let _ = self.0.set(Arc::downgrade(registry));
    }

    pub fn upgrade(&self) -> Option<Arc<PluginRegistry>> {
        self.0.get().and_then(|w| w.upgrade())
    }
}

/// Registry holding all tools, prompt sections, and lifecycle hooks for an agent runtime.
#[derive(Default, Clone)]
pub struct PluginRegistry {
    tools: Vec<Arc<dyn Tool>>,
    tool_index: HashMap<String, usize>,
    exposed_tools_allowlist: Option<BTreeSet<String>>,
    prompt_sections: Vec<Arc<dyn PromptSection>>,
    pre_step_hooks: Vec<Arc<dyn PreStepHook>>,
    pre_tool_hooks: Vec<Arc<dyn PreToolHook>>,
    post_tool_hooks: Vec<Arc<dyn PostToolHook>>,
    turn_guards: Vec<Arc<dyn TurnGuard>>,
}

impl PluginRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register_tool(&mut self, tool: Arc<dyn Tool>) {
        let name = tool.definition().name;
        if let Some(&idx) = self.tool_index.get(&name) {
            self.tools[idx] = tool;
        } else {
            let idx = self.tools.len();
            self.tools.push(tool);
            self.tool_index.insert(name, idx);
        }
    }

    pub fn register_prompt_section(&mut self, section: Arc<dyn PromptSection>) {
        self.prompt_sections.push(section);
        self.prompt_sections.sort_by_key(|s| s.order());
    }

    pub fn register_pre_step(&mut self, hook: Arc<dyn PreStepHook>) {
        self.pre_step_hooks.push(hook);
    }

    pub fn register_pre_tool(&mut self, hook: Arc<dyn PreToolHook>) {
        self.pre_tool_hooks.push(hook);
    }

    pub fn register_post_tool(&mut self, hook: Arc<dyn PostToolHook>) {
        self.post_tool_hooks.push(hook);
    }

    pub fn register_turn_guard(&mut self, guard: Arc<dyn TurnGuard>) {
        self.turn_guards.push(guard);
    }

    pub fn get_tool(&self, name: &str) -> Option<Arc<dyn Tool>> {
        self.tool_index.get(name).map(|&i| self.tools[i].clone())
    }

    /// Run all registered `PreToolHook`s against `call`, returning `Some(denied_result)` if
    /// any hook blocks execution. Used by `AgentRunner` and fused composite tools like `edit_and_run`.
    pub async fn run_pre_tool_hooks(
        &self,
        ctx: &ToolContext,
        call: &mut ToolCall,
    ) -> Result<Option<ToolResult>> {
        for hook in &self.pre_tool_hooks {
            match hook.before_tool(ctx, call).await? {
                PreToolDecision::Allow => {}
                PreToolDecision::ModifyArgs(new_args) => {
                    call.arguments = new_args;
                }
                PreToolDecision::Deny { reason } => {
                    return Ok(Some(ToolResult {
                        call_id: call.id.clone(),
                        name: call.name.clone(),
                        content: format!("Denied by {}: {}", hook.id(), reason),
                        is_error: true,
                        metadata: Some(json!({ "deniedBy": hook.id() })),
                    }));
                }
            }
        }
        Ok(None)
    }

    /// Restrict model-facing tool definitions to `names` while keeping all registered
    /// tools callable internally (e.g. via Pure-PTC `run_code` `tools.<name>(...)`).
    pub fn set_exposed_tools_allowlist(&mut self, names: impl IntoIterator<Item = String>) {
        self.exposed_tools_allowlist = Some(names.into_iter().collect());
    }

    /// Return all registered tool definitions regardless of model-facing allowlist filtering.
    pub fn all_tool_definitions(&self) -> Vec<rl_protocol::ToolDefinition> {
        self.tools.iter().map(|t| t.definition()).collect()
    }

    pub fn tool_definitions(&self) -> Vec<rl_protocol::ToolDefinition> {
        match &self.exposed_tools_allowlist {
            None => self.tools.iter().map(|t| t.definition()).collect(),
            Some(allowed) => self
                .tools
                .iter()
                .map(|t| t.definition())
                .filter(|d| allowed.contains(&d.name))
                .collect(),
        }
    }

    pub fn assemble_system_prompt(&self, base_prompt: &str, ctx: &ToolContext) -> String {
        let mut parts = Vec::new();
        if !base_prompt.trim().is_empty() {
            parts.push(base_prompt.trim().to_string());
        }
        for sec in &self.prompt_sections {
            if let Some(rendered) = sec.render(ctx)
                && !rendered.trim().is_empty() {
                    parts.push(rendered.trim().to_string());
                }
        }
        parts.join("\n\n")
    }
}

/// Configuration for running one headless RL rollout.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RolloutConfig {
    pub session_id: String,
    pub model: String,
    pub cwd: PathBuf,
    pub scratch_dir: PathBuf,
    pub system_prompt: String,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub max_tokens: Option<u32>,
    pub seed: Option<u64>,
    pub reasoning_effort: Option<String>,
    pub stream: bool,
    pub logprobs: bool,
    #[serde(default)]
    pub top_logprobs: Option<u32>,
    pub return_token_ids: bool,
    /// Model context window limit in tokens (used by `compaction` and `economic_compact`).
    #[serde(default = "default_context_window")]
    pub context_window: u64,
    /// Clear earlier-turn `reasoning_content` when a new user message starts a fresh turn.
    #[serde(default = "default_true")]
    pub clear_thinking_on_new_turn: bool,
    pub budget: RolloutBudget,
    /// Optional path to persist DSH Session v4 log (`.jsonl` or `.jsonl.zstd`).
    pub session_log_path: Option<PathBuf>,
    pub delegation_depth: u32,
    pub max_delegation_depth: u32,
    #[serde(default)]
    pub env: HashMap<String, String>,
    #[serde(default)]
    pub extra_body: serde_json::Map<String, Value>,
    #[serde(default)]
    pub metadata: Value,
}

impl Default for RolloutConfig {
    fn default() -> Self {
        Self {
            session_id: format!("session-{}", uuid::Uuid::new_v4()),
            model: "default".to_string(),
            cwd: PathBuf::from("."),
            scratch_dir: std::env::temp_dir().join("dsh-rl-scratch"),
            system_prompt: "You are an expert autonomous software engineering agent. Use the provided tools carefully, verify your changes, and give a concise final answer.".to_string(),
            temperature: Some(0.0),
            top_p: None,
            max_tokens: None,
            seed: None,
            reasoning_effort: None,
            stream: true,
            logprobs: true,
            top_logprobs: None,
            return_token_ids: true,
            context_window: default_context_window(),
            clear_thinking_on_new_turn: true,
            budget: RolloutBudget::default(),
            session_log_path: None,
            delegation_depth: 0,
            max_delegation_depth: 2,
            env: HashMap::new(),
            extra_body: serde_json::Map::new(),
            metadata: Value::Null,
        }
    }
}

/// Stateful, ultra-lightweight headless AgentLoop runner.
pub struct AgentRunner {
    pub llm: Arc<dyn LlmClient>,
    pub backend: Arc<dyn ExecutionBackend>,
    pub registry: Arc<PluginRegistry>,
}

impl AgentRunner {
    pub fn new(
        llm: Arc<dyn LlmClient>,
        backend: Arc<dyn ExecutionBackend>,
        registry: Arc<PluginRegistry>,
    ) -> Self {
        Self {
            llm,
            backend,
            registry,
        }
    }

    /// Execute a fresh headless RL rollout from a user prompt.
    pub async fn run(&self, config: RolloutConfig, user_prompt: &str) -> Result<VerlTrajectoryRecord> {
        let (_tx, rx) = tokio::sync::watch::channel(false);
        self.run_cancellable(config, user_prompt, rx).await
    }

    /// Execute a fresh headless RL rollout that cleanly stops and flushes when `cancel` becomes `true`.
    pub async fn run_cancellable(
        &self,
        config: RolloutConfig,
        user_prompt: &str,
        cancel: tokio::sync::watch::Receiver<bool>,
    ) -> Result<VerlTrajectoryRecord> {
        let header = SessionHeader::new(&config.session_id, config.cwd.to_string_lossy());
        self.run_with_initial_state(
            config,
            header,
            Vec::new(),
            None,
            None,
            Some(user_prompt),
            cancel,
        )
        .await
    }

    /// Deterministically fork from an existing DSH `session.v4.jsonl(.zstd)` log at `fork_seq`
    /// (inclusive) and continue rollout — ideal for GRPO / tree-search branching!
    pub async fn fork_and_run(
        &self,
        parent_log_path: impl AsRef<Path>,
        fork_seq: u64,
        config: RolloutConfig,
        continuation_prompt: Option<&str>,
    ) -> Result<VerlTrajectoryRecord> {
        let (_tx, rx) = tokio::sync::watch::channel(false);
        self.fork_and_run_cancellable(parent_log_path, fork_seq, config, continuation_prompt, rx)
            .await
    }

    /// Fork and run with cooperative cancellation (`SIGTERM` / `SIGINT` graceful flush).
    pub async fn fork_and_run_cancellable(
        &self,
        parent_log_path: impl AsRef<Path>,
        fork_seq: u64,
        config: RolloutConfig,
        continuation_prompt: Option<&str>,
        cancel: tokio::sync::watch::Receiver<bool>,
    ) -> Result<VerlTrajectoryRecord> {
        let parent = read_session_log(parent_log_path)?;
        let prefix: Vec<SessionEvent> = parent
            .events
            .into_iter()
            .filter(|e| e.seq <= fork_seq)
            .collect();
        let mut header = SessionHeader::new(&config.session_id, config.cwd.to_string_lossy());
        header.parent_session = Some(parent.header.id.clone());
        header.is_seeded = Some(true);
        header.inherited_event_count = Some(prefix.len() as u64);

        let initial_messages = reconstruct_messages_from_events(&prefix);
        self.run_with_initial_state(
            config,
            header,
            prefix,
            Some(parent.header.id),
            Some(fork_seq),
            continuation_prompt,
            cancel,
        )
        .await
        .map(|mut rec| {
            // Preserve reconstructed history if empty prompt
            if rec.messages.is_empty() {
                rec.messages = initial_messages;
            }
            rec
        })
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_with_initial_state(
        &self,
        mut config: RolloutConfig,
        header: SessionHeader,
        prefix_events: Vec<SessionEvent>,
        parent_id: Option<String>,
        fork_seq: Option<u64>,
        user_prompt: Option<&str>,
        mut cancel: tokio::sync::watch::Receiver<bool>,
    ) -> Result<VerlTrajectoryRecord> {
        let mut started = Instant::now();
        std::fs::create_dir_all(&config.scratch_dir)?;

        let mut log_writer = match &config.session_log_path {
            Some(p) => Some(SessionLogWriter::create_fork(p, &header, &prefix_events)?),
            None => None,
        };
        let mut next_seq: u64 = prefix_events.len() as u64;

        let mut emit = |ev_type: &str, data: Value, ignorable: bool| -> Result<()> {
            let ev = if ignorable {
                SessionEvent::ignorable(next_seq, ev_type, data)
            } else {
                SessionEvent::new(next_seq, ev_type, data)
            };
            next_seq += 1;
            if let Some(w) = log_writer.as_mut() {
                w.append_event(&ev)?;
            }
            Ok(())
        };

        let mut ctx = ToolContext {
            session_id: config.session_id.clone(),
            cwd: config.cwd.clone(),
            scratch_dir: config.scratch_dir.clone(),
            step: 0,
            delegation_depth: config.delegation_depth,
            max_delegation_depth: config.max_delegation_depth,
            backend: self.backend.clone(),
            llm: self.llm.clone(),
            model: config.model.clone(),
            env: config.env.clone(),
        };

        let mut messages = reconstruct_messages_from_events(&prefix_events);
        let assembled_system = self
            .registry
            .assemble_system_prompt(&config.system_prompt, &ctx);
        if messages.first().is_none_or(|m| m.role != MessageRole::System) {
            messages.insert(0, ChatMessage::system(assembled_system.clone()));
        } else {
            messages[0] = ChatMessage::system(assembled_system.clone());
        }

        let sys_hash = format!("{:x}", Sha256::digest(assembled_system.as_bytes()));

        let turn_num = 1u32;
        emit("turn/start", json!({ "turn": turn_num }), false)?;
        if let Some(prompt) = user_prompt {
            if config.clear_thinking_on_new_turn {
                clear_prior_reasoning(&mut messages);
            }
            let msg_id = format!("msg-{}", uuid::Uuid::new_v4());
            messages.push(ChatMessage::user(prompt));
            emit(
                "user/message",
                json!({
                    "id": msg_id,
                    "content": [{ "type": "text", "text": prompt }],
                    "source": { "kind": "user" },
                }),
                false,
            )?;
        }

        let tool_defs = self.registry.tool_definitions();
        let mut cumulative_usage = TokenUsage::default();
        let mut last_step_usage: Option<TokenUsage> = None;
        let mut upstream_retry_wait_ms: u64 = 0;
        let mut snapshot_wait_ms: u64 = 0;
        let mut step_traces: Vec<StepTokenTrace> = Vec::new();
        let mut steps_taken: u32 = 0;
        let mut tool_calls_count: u32 = 0;
        let mut final_answer: Option<String> = None;
        let stop_reason;

        loop {
            if *cancel.borrow() {
                stop_reason = RolloutStopReason::Cancelled;
                break;
            }
            // Hard wall-clock (excluding upstream retry and snapshot waits), step, and token budget checks.
            // A value of 0 disables that specific cap (unlimited).
            if config.budget.max_steps > 0 && steps_taken >= config.budget.max_steps {
                stop_reason = RolloutStopReason::MaxSteps;
                break;
            }
            let active_wall_ms = (started.elapsed().as_millis() as u64)
                .saturating_sub(upstream_retry_wait_ms)
                .saturating_sub(snapshot_wait_ms);
            if config.budget.max_wall_ms > 0 && active_wall_ms >= config.budget.max_wall_ms {
                stop_reason = RolloutStopReason::Timeout;
                break;
            }
            if config.budget.max_total_tokens > 0
                && cumulative_usage.total_tokens() >= config.budget.max_total_tokens
            {
                stop_reason = RolloutStopReason::MaxTokens;
                break;
            }

            steps_taken += 1;
            ctx.step = steps_taken;

            let usage_ctx = StepUsageContext {
                cumulative_usage: cumulative_usage.clone(),
                last_step_usage: last_step_usage.clone(),
                context_window: config.context_window,
                steps_taken,
                max_steps: config.budget.max_steps,
                max_total_tokens: config.budget.max_total_tokens,
                active_tools: tool_defs.clone(),
            };

            // Pre-step hooks (observation-pack, micro-compact, economic compaction, thrash-guard, etc.)
            let mut early_stop: Option<RolloutStopReason> = None;
            for hook in &self.registry.pre_step_hooks {
                let hook_t0 = Instant::now();
                let decision = hook
                    .before_step(&ctx, &mut messages, &usage_ctx)
                    .await?;
                if hook.id() == "turn_snapshot" {
                    snapshot_wait_ms =
                        snapshot_wait_ms.saturating_add(hook_t0.elapsed().as_millis() as u64);
                }
                match decision {
                    PreStepDecision::Continue => {}
                    PreStepDecision::InjectUserMessage(text) => {
                        if config.clear_thinking_on_new_turn {
                            clear_prior_reasoning(&mut messages);
                        }
                        messages.push(ChatMessage::user(text.clone()));
                        emit(
                            "user/message",
                            json!({
                                "id": format!("msg-{}", uuid::Uuid::new_v4()),
                                "content": [{ "type": "text", "text": text }],
                                "source": { "kind": "system_nudge", "hook": hook.id() },
                            }),
                            false,
                        )?;
                    }
                    PreStepDecision::Reconfigure {
                        seed,
                        inject_user_message,
                        reset_wall_clock,
                    } => {
                        if reset_wall_clock {
                            started = Instant::now();
                            upstream_retry_wait_ms = 0;
                            snapshot_wait_ms = 0;
                            emit(
                                "plugin:rl/wall-clock-reset",
                                json!({ "hook": hook.id(), "step": steps_taken }),
                                true,
                            )?;
                        }
                        if let Some(new_seed) = seed {
                            config.seed = Some(new_seed);
                            emit(
                                "plugin:rl/seed-reconfigured",
                                json!({ "hook": hook.id(), "step": steps_taken, "seed": new_seed }),
                                true,
                            )?;
                        }
                        if let Some(text) = inject_user_message {
                            if config.clear_thinking_on_new_turn {
                                clear_prior_reasoning(&mut messages);
                            }
                            messages.push(ChatMessage::user(text.clone()));
                            emit(
                                "user/message",
                                json!({
                                    "id": format!("msg-{}", uuid::Uuid::new_v4()),
                                    "content": [{ "type": "text", "text": text }],
                                    "source": { "kind": "system_nudge", "hook": hook.id() },
                                }),
                                false,
                            )?;
                        }
                    }
                    PreStepDecision::Stop { reason, stop_kind } => {
                        emit(
                            "plugin:rl/early-stop",
                            json!({ "hook": hook.id(), "reason": reason }),
                            true,
                        )?;
                        steps_taken = steps_taken.saturating_sub(1);
                        early_stop = Some(stop_kind);
                        break;
                    }
                }
            }
            if let Some(sr) = early_stop {
                stop_reason = sr;
                break;
            }

            emit(
                "request/header",
                json!({
                    "step": steps_taken,
                    "provider": "openai-compat",
                    "model": config.model,
                    "systemPromptHash": sys_hash,
                }),
                false,
            )?;

            let req = CompletionRequest {
                model: config.model.clone(),
                messages: messages.clone(),
                tools: tool_defs.clone(),
                temperature: config.temperature,
                top_p: config.top_p,
                max_tokens: config.max_tokens,
                seed: config.seed,
                reasoning_effort: config.reasoning_effort.clone(),
                stream: config.stream,
                logprobs: config.logprobs,
                top_logprobs: config.top_logprobs,
                return_token_ids: config.return_token_ids,
                prompt_token_ids: None,
                extra_body: config.extra_body.clone(),
            };

            let resp = tokio::select! {
                biased;
                _ = wait_for_cancel(&mut cancel) => {
                    stop_reason = RolloutStopReason::Cancelled;
                    break;
                }
                res = self.llm.complete(&req) => match res {
                    Ok(r) => r,
                    Err(e) => {
                        emit(
                            "plugin:rl/llm-error",
                            json!({ "step": steps_taken, "error": e.to_string() }),
                            true,
                        )?;
                        stop_reason = RolloutStopReason::Error;
                        break;
                    }
                }
            };

            upstream_retry_wait_ms =
                upstream_retry_wait_ms.saturating_add(resp.upstream_retry_wait_ms);
            cumulative_usage.add_assign(&resp.usage);
            last_step_usage = Some(resp.usage.clone());

            if (config.logprobs || config.return_token_ids)
                && (!resp.prompt_token_ids.is_empty()
                    || !resp.response_token_ids.is_empty()
                    || !resp.response_logprobs.is_empty()
                    || !resp.response_top_logprobs.is_empty())
            {
                let trace = StepTokenTrace {
                    step: steps_taken,
                    prompt_token_ids: if config.return_token_ids {
                        resp.prompt_token_ids.clone()
                    } else {
                        Vec::new()
                    },
                    response_token_ids: if config.return_token_ids {
                        resp.response_token_ids.clone()
                    } else {
                        Vec::new()
                    },
                    response_logprobs: if config.logprobs {
                        resp.response_logprobs.clone()
                    } else {
                        Vec::new()
                    },
                    response_top_logprobs: if config.logprobs {
                        resp.response_top_logprobs.clone()
                    } else {
                        Vec::new()
                    },
                    finish_reason: resp.finish_reason.clone(),
                };
                if !trace.prompt_token_ids.is_empty()
                    || !trace.response_token_ids.is_empty()
                    || !trace.response_logprobs.is_empty()
                    || !trace.response_top_logprobs.is_empty()
                {
                    emit("plugin:rl/tokens", serde_json::to_value(&trace)?, true)?;
                    step_traces.push(trace);
                }
            }

            let assistant_msg = ChatMessage::assistant(
                resp.content.clone(),
                resp.reasoning_content.clone(),
                resp.tool_calls.clone(),
            );
            messages.push(assistant_msg);

            let mut content_blocks = Vec::new();
            if let Some(rc) = &resp.reasoning_content
                && !rc.is_empty() {
                    content_blocks.push(json!({ "type": "thinking", "thinking": rc }));
                }
            if let Some(txt) = &resp.content
                && !txt.is_empty() {
                    content_blocks.push(json!({ "type": "text", "text": txt }));
                }
            for tc in &resp.tool_calls {
                content_blocks.push(json!({
                    "type": "toolCall",
                    "id": tc.id,
                    "name": tc.name,
                    "arguments": tc.arguments,
                }));
            }

            emit(
                "assistant/message",
                json!({
                    "id": resp.id.clone().unwrap_or_else(|| format!("msg-{}", uuid::Uuid::new_v4())),
                    "content": content_blocks,
                    "stopReason": resp.finish_reason.clone().unwrap_or_else(|| {
                        if resp.tool_calls.is_empty() { "end_turn".into() } else { "tool_use".into() }
                    }),
                    "usage": resp.usage,
                }),
                false,
            )?;

            if resp.tool_calls.is_empty() {
                // Consult turn guards (e.g. pending subagent turn-guard, goal round driver)
                let mut guard_continue: Option<String> = None;
                for guard in &self.registry.turn_guards {
                    match guard
                        .on_turn_end(&ctx, &messages, resp.content.as_deref())
                        .await?
                    {
                        TurnGuardDecision::AllowFinish => {}
                        TurnGuardDecision::ContinueWithMessage(nudge) => {
                            guard_continue = Some(nudge);
                            break;
                        }
                    }
                }
                if let Some(nudge) = guard_continue {
                    if config.clear_thinking_on_new_turn {
                        clear_prior_reasoning(&mut messages);
                    }
                    messages.push(ChatMessage::user(nudge.clone()));
                    emit(
                        "user/message",
                        json!({
                            "id": format!("msg-{}", uuid::Uuid::new_v4()),
                            "content": [{ "type": "text", "text": nudge }],
                            "source": { "kind": "turn_guard" },
                        }),
                        false,
                    )?;
                    emit("step/end", json!({ "step": steps_taken, "usage": resp.usage }), false)?;
                    continue;
                }

                final_answer = resp.content.clone();
                emit("step/end", json!({ "step": steps_taken, "usage": resp.usage }), false)?;
                stop_reason = RolloutStopReason::Completed;
                break;
            }

            // Emit tool/call events and execute tool calls in bounded parallel
            for tc in &resp.tool_calls {
                emit(
                    "tool/call",
                    json!({ "id": tc.id, "name": tc.name, "arguments": tc.arguments }),
                    false,
                )?;
            }
            tool_calls_count = tool_calls_count.saturating_add(resp.tool_calls.len() as u32);

            let sem = Arc::new(Semaphore::new(config.budget.max_parallel_tool_calls.max(1)));
            let mut handles = Vec::with_capacity(resp.tool_calls.len());
            for tc in resp.tool_calls {
                let permit = sem.clone().acquire_owned().await?;
                let reg = self.registry.clone();
                let tctx = ctx.clone();
                handles.push(tokio::spawn(async move {
                    let _permit = permit;
                    execute_single_tool(&reg, &tctx, tc).await
                }));
            }

            let mut cancelled_in_tools = false;
            let mut handle_iter = handles.into_iter();
            while let Some(mut h) = handle_iter.next() {
                let res = tokio::select! {
                    biased;
                    _ = wait_for_cancel(&mut cancel) => {
                        h.abort();
                        for remaining in handle_iter {
                            remaining.abort();
                        }
                        cancelled_in_tools = true;
                        break;
                    }
                    joined = &mut h => joined??,
                };
                emit(
                    "tool/result",
                    json!({
                        "callId": res.call_id,
                        "name": res.name,
                        "content": res.content,
                        "isError": res.is_error,
                    }),
                    false,
                )?;
                messages.push(ChatMessage::tool(res.call_id, res.name, res.content));
            }
            if cancelled_in_tools {
                stop_reason = RolloutStopReason::Cancelled;
                break;
            }

            emit("step/end", json!({ "step": steps_taken, "usage": resp.usage }), false)?;
        }

        emit(
            "turn/end",
            json!({ "turn": turn_num, "stopReason": stop_reason }),
            false,
        )?;

        let (token_ids, logprobs, loss_mask) =
            VerlTrajectoryRecord::stitch_token_traces(&step_traces);

        Ok(VerlTrajectoryRecord {
            trajectory_id: config.session_id,
            parent_trajectory_id: parent_id,
            fork_seq,
            model: config.model,
            cwd: config.cwd.to_string_lossy().to_string(),
            stop_reason,
            steps: steps_taken,
            tool_calls_count,
            wall_ms: started.elapsed().as_millis() as u64,
            usage: cumulative_usage,
            token_ids,
            logprobs,
            loss_mask,
            step_traces,
            messages,
            final_answer,
            reward: None,
            metadata: config.metadata,
        })
    }
}

fn default_context_window() -> u64 {
    200_000
}

fn default_true() -> bool {
    true
}

fn clear_prior_reasoning(messages: &mut [ChatMessage]) {
    for msg in messages.iter_mut() {
        if msg.role == MessageRole::Assistant {
            msg.reasoning_content = None;
        }
    }
}

async fn wait_for_cancel(rx: &mut tokio::sync::watch::Receiver<bool>) {
    loop {
        if *rx.borrow() {
            return;
        }
        if rx.changed().await.is_err() {
            // Sender dropped without cancelling -> stay pending forever.
            std::future::pending::<()>().await;
        }
    }
}

async fn execute_single_tool(
    registry: &PluginRegistry,
    ctx: &ToolContext,
    mut call: ToolCall,
) -> Result<ToolResult> {
    if let Some(mut denied) = registry.run_pre_tool_hooks(ctx, &mut call).await? {
        for post in &registry.post_tool_hooks {
            post.after_tool(ctx, &call, &mut denied).await?;
        }
        return Ok(denied);
    }

    let mut result = match registry.get_tool(&call.name) {
        Some(tool) => match tool.execute(ctx, call.arguments.clone()).await {
            Ok(mut r) => {
                r.call_id = call.id.clone();
                if r.name.is_empty() {
                    r.name = call.name.clone();
                }
                r
            }
            Err(e) => ToolResult {
                call_id: call.id.clone(),
                name: call.name.clone(),
                content: format!("Tool execution error: {e}"),
                is_error: true,
                metadata: None,
            },
        },
        None => ToolResult {
            call_id: call.id.clone(),
            name: call.name.clone(),
            content: format!("Unknown tool: {}", call.name),
            is_error: true,
            metadata: None,
        },
    };

    for post in &registry.post_tool_hooks {
        post.after_tool(ctx, &call, &mut result).await?;
    }
    Ok(result)
}

/// Reconstruct normalized `ChatMessage` transcript from persisted DSH Session v4 events.
pub fn reconstruct_messages_from_events(events: &[SessionEvent]) -> Vec<ChatMessage> {
    let mut out = Vec::new();
    for ev in events {
        match ev.event_type.as_str() {
            "user/message" => {
                let text = ev
                    .data
                    .get("content")
                    .and_then(|c| c.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|b| b.get("text").and_then(|t| t.as_str()))
                            .collect::<Vec<_>>()
                            .join("\n")
                    })
                    .or_else(|| ev.data.get("text").and_then(|t| t.as_str()).map(str::to_string))
                    .unwrap_or_default();
                if !text.is_empty() {
                    out.push(ChatMessage::user(text));
                }
            }
            "assistant/message" => {
                let mut texts = Vec::new();
                let mut thinkings = Vec::new();
                let mut calls = Vec::new();
                if let Some(arr) = ev.data.get("content").and_then(|c| c.as_array()) {
                    for b in arr {
                        match b.get("type").and_then(|t| t.as_str()) {
                            Some("text") => {
                                if let Some(t) = b.get("text").and_then(|x| x.as_str()) {
                                    texts.push(t.to_string());
                                }
                            }
                            Some("thinking") => {
                                if let Some(t) = b.get("thinking").and_then(|x| x.as_str()) {
                                    thinkings.push(t.to_string());
                                }
                            }
                            Some("toolCall") => {
                                let id = b.get("id").and_then(|x| x.as_str()).unwrap_or("").to_string();
                                let name = b.get("name").and_then(|x| x.as_str()).unwrap_or("").to_string();
                                let arguments = b.get("arguments").cloned().unwrap_or(Value::Object(Default::default()));
                                calls.push(ToolCall { id, name, arguments });
                            }
                            _ => {}
                        }
                    }
                }
                let content = if texts.is_empty() { None } else { Some(texts.join("\n")) };
                let reasoning = if thinkings.is_empty() { None } else { Some(thinkings.join("\n")) };
                out.push(ChatMessage::assistant(content, reasoning, calls));
            }
            "tool/result" => {
                let call_id = ev.data.get("callId").and_then(|x| x.as_str()).unwrap_or("").to_string();
                let name = ev.data.get("name").and_then(|x| x.as_str()).unwrap_or("").to_string();
                let content = ev.data.get("content").and_then(|x| x.as_str()).unwrap_or("").to_string();
                out.push(ChatMessage::tool(call_id, name, content));
            }
            _ => {}
        }
    }
    out
}

/// Ensure any unexpected bail doesn't hide unused import warning.
#[allow(dead_code)]
fn _assert_bail() -> Result<()> {
    if false {
        bail!("unreachable");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use rl_llm::CompletionResponse;
    use rl_protocol::ToolDefinition;
    use rl_sandbox::LocalBackend;
    use std::sync::Mutex;
    use tempfile::tempdir;

    struct ScriptedLlm {
        responses: Mutex<Vec<CompletionResponse>>,
    }

    #[async_trait]
    impl LlmClient for ScriptedLlm {
        async fn complete(&self, _req: &CompletionRequest) -> Result<CompletionResponse> {
            let mut g = self.responses.lock().unwrap();
            if g.is_empty() {
                bail!("no scripted responses left");
            }
            Ok(g.remove(0))
        }
    }

    struct EchoTool;
    #[async_trait]
    impl Tool for EchoTool {
        fn definition(&self) -> ToolDefinition {
            ToolDefinition {
                name: "echo".into(),
                description: "echo input".into(),
                parameters: json!({"type": "object", "properties": {"msg": {"type": "string"}}}),
            }
        }
        async fn execute(&self, _ctx: &ToolContext, args: Value) -> Result<ToolResult> {
            Ok(ToolResult {
                call_id: String::new(),
                name: "echo".into(),
                content: args.get("msg").and_then(|x| x.as_str()).unwrap_or("").into(),
                is_error: false,
                metadata: None,
            })
        }
    }

    #[tokio::test]
    async fn runs_multi_turn_tool_loop_persists_v4_and_forks() {
        let dir = tempdir().unwrap();
        let log_path = dir.path().join("parent.v4.jsonl.zstd");
        let llm = Arc::new(ScriptedLlm {
            responses: Mutex::new(vec![
                CompletionResponse {
                    id: Some("r1".into()),
                    content: None,
                    reasoning_content: Some("call echo".into()),
                    tool_calls: vec![ToolCall {
                        id: "c1".into(),
                        name: "echo".into(),
                        arguments: json!({"msg": "pong"}),
                    }],
                    finish_reason: Some("tool_calls".into()),
                    usage: TokenUsage { input_tokens: 10, output_tokens: 5, ..Default::default() },
                    prompt_token_ids: vec![1, 2, 3],
                    response_token_ids: vec![4, 5],
                    response_logprobs: vec![-0.1, -0.2],
                    ..Default::default()
                },
                CompletionResponse {
                    id: Some("r2".into()),
                    content: Some("Final: pong".into()),
                    reasoning_content: None,
                    tool_calls: vec![],
                    finish_reason: Some("stop".into()),
                    usage: TokenUsage { input_tokens: 15, output_tokens: 6, ..Default::default() },
                    prompt_token_ids: vec![1, 2, 3, 4, 5, 6, 7],
                    response_token_ids: vec![8, 9],
                    response_logprobs: vec![-0.05, -0.04],
                    ..Default::default()
                },
            ]),
        });

        let mut reg = PluginRegistry::new();
        reg.register_tool(Arc::new(EchoTool));
        let runner = AgentRunner::new(llm, Arc::new(LocalBackend), Arc::new(reg));

        let cfg = RolloutConfig {
            cwd: dir.path().to_path_buf(),
            scratch_dir: dir.path().join("scratch"),
            session_log_path: Some(log_path.clone()),
            ..Default::default()
        };

        let traj = runner.run(cfg, "say pong").await.unwrap();
        assert_eq!(traj.stop_reason, RolloutStopReason::Completed);
        assert_eq!(traj.steps, 2);
        assert_eq!(traj.tool_calls_count, 1);
        assert_eq!(traj.final_answer.as_deref(), Some("Final: pong"));
        assert_eq!(traj.token_ids, vec![1, 2, 3, 4, 5, 6, 7, 8, 9]);
        assert_eq!(traj.loss_mask, vec![0, 0, 0, 1, 1, 0, 0, 1, 1]);

        let stored = read_session_log(&log_path).unwrap();
        assert_eq!(stored.header.version, 4);
        assert!(stored.events.len() >= 6);

        // Now deterministically fork right after tool/result (GRPO branch)
        let fork_llm = Arc::new(ScriptedLlm {
            responses: Mutex::new(vec![CompletionResponse {
                id: Some("rf1".into()),
                content: Some("Branch B: pong".into()),
                finish_reason: Some("stop".into()),
                ..Default::default()
            }]),
        });
        let fork_runner = AgentRunner::new(fork_llm, Arc::new(LocalBackend), Arc::new(PluginRegistry::new()));
        let fcfg = RolloutConfig {
            cwd: dir.path().to_path_buf(),
            scratch_dir: dir.path().join("scratch-fork"),
            ..Default::default()
        };
        let fork_traj = fork_runner.fork_and_run(&log_path, 5, fcfg, None).await.unwrap();
        assert_eq!(fork_traj.final_answer.as_deref(), Some("Branch B: pong"));
        assert_eq!(fork_traj.parent_trajectory_id.as_deref(), Some(traj.trajectory_id.as_str()));
    }

    #[tokio::test]
    async fn cancels_cleanly_and_flushes_v4_log_on_signal() {
        struct SlowLlm;
        #[async_trait]
        impl LlmClient for SlowLlm {
            async fn complete(&self, _req: &CompletionRequest) -> Result<CompletionResponse> {
                tokio::time::sleep(std::time::Duration::from_secs(30)).await;
                Ok(CompletionResponse::default())
            }
        }

        let dir = tempdir().unwrap();
        let log_path = dir.path().join("cancelled.v4.jsonl.zstd");
        let runner = AgentRunner::new(
            Arc::new(SlowLlm),
            Arc::new(LocalBackend),
            Arc::new(PluginRegistry::new()),
        );
        let cfg = RolloutConfig {
            cwd: dir.path().to_path_buf(),
            scratch_dir: dir.path().join("scratch"),
            session_log_path: Some(log_path.clone()),
            ..Default::default()
        };
        let (tx, rx) = tokio::sync::watch::channel(false);
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            let _ = tx.send(true);
        });
        let traj = runner.run_cancellable(cfg, "long task", rx).await.unwrap();
        assert_eq!(traj.stop_reason, RolloutStopReason::Cancelled);
        let stored = read_session_log(&log_path).unwrap();
        assert!(stored.events.iter().any(|e| e.event_type == "turn/end"));
    }

    #[tokio::test]
    async fn skips_proxy_injected_tokens_when_logprobs_and_return_token_ids_disabled() {
        let dir = tempdir().unwrap();
        let log_path = dir.path().join("no_bloat.v4.jsonl.zstd");
        // Simulate transparent ModelProxy injecting token IDs & logprobs into response
        // even when caller passed `--no-logprobs --no-return-token-ids`.
        let llm = Arc::new(ScriptedLlm {
            responses: Mutex::new(vec![CompletionResponse {
                id: Some("r1".into()),
                content: Some("done".into()),
                finish_reason: Some("stop".into()),
                prompt_token_ids: vec![10, 11, 12, 13],
                response_token_ids: vec![20, 21],
                response_logprobs: vec![-0.1, -0.2],
                ..Default::default()
            }]),
        });
        let runner = AgentRunner::new(
            llm,
            Arc::new(LocalBackend),
            Arc::new(PluginRegistry::new()),
        );
        let cfg = RolloutConfig {
            cwd: dir.path().to_path_buf(),
            scratch_dir: dir.path().join("scratch"),
            session_log_path: Some(log_path.clone()),
            logprobs: false,
            return_token_ids: false,
            ..Default::default()
        };
        let traj = runner.run(cfg, "hi").await.unwrap();
        assert_eq!(traj.stop_reason, RolloutStopReason::Completed);
        assert!(traj.step_traces.is_empty());
        assert!(traj.token_ids.is_empty());
        assert!(traj.logprobs.is_empty());
        let stored = read_session_log(&log_path).unwrap();
        assert!(
            stored.events.iter().all(|e| e.event_type != "plugin:rl/tokens"),
            "proxy-injected token arrays must not bloat session.v4 when --no-logprobs --no-return-token-ids"
        );
    }
}
