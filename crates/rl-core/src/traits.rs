//! Static trait-based plugin seam replacing Cordis dynamic graph for ultra-low-overhead RL rollouts.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;
use async_trait::async_trait;
use rl_llm::LlmClient;
use rl_protocol::{ChatMessage, TokenUsage, ToolCall, ToolDefinition, ToolResult};
use rl_sandbox::ExecutionBackend;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Runtime context shared with tools and plugins during a rollout.
#[derive(Clone)]
pub struct ToolContext {
    pub session_id: String,
    pub cwd: PathBuf,
    pub scratch_dir: PathBuf,
    pub step: u32,
    pub delegation_depth: u32,
    pub max_delegation_depth: u32,
    pub backend: Arc<dyn ExecutionBackend>,
    pub llm: Arc<dyn LlmClient>,
    pub model: String,
    pub env: HashMap<String, String>,
}

/// Model-facing tool trait (stateless or internally synchronized).
#[async_trait]
pub trait Tool: Send + Sync {
    fn definition(&self) -> ToolDefinition;
    async fn execute(&self, ctx: &ToolContext, args: Value) -> Result<ToolResult>;
}

/// Ordered system-prompt section contributed by a plugin.
pub trait PromptSection: Send + Sync {
    fn id(&self) -> &str;
    fn order(&self) -> i32 {
        100
    }
    fn render(&self, ctx: &ToolContext) -> Option<String>;
}

/// Decision returned by a `PreToolHook` (e.g. `admission` / `shell_policy`).
#[derive(Debug, Clone, PartialEq)]
pub enum PreToolDecision {
    Allow,
    ModifyArgs(Value),
    Deny { reason: String },
}

/// Decision returned by a `PreStepHook` (e.g. `thrash_guard`, `compaction`, `goal`, `turn_snapshot`).
#[derive(Debug, Clone, PartialEq)]
pub enum PreStepDecision {
    Continue,
    InjectUserMessage(String),
    /// Hot-rebind runtime sampling seed (e.g. after E2B MicroVM snapshot fork resume),
    /// optionally inject a continuation user message, and optionally reset wall-clock budget.
    Reconfigure {
        seed: Option<u64>,
        inject_user_message: Option<String>,
        reset_wall_clock: bool,
    },
    Stop { reason: String, stop_kind: rl_protocol::RolloutStopReason },
}

/// Decision returned by a `TurnGuard` when the assistant produces a turn with no tool calls.
#[derive(Debug, Clone, PartialEq)]
pub enum TurnGuardDecision {
    AllowFinish,
    ContinueWithMessage(String),
}

/// Per-step token & context window signals passed to every [`PreStepHook`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StepUsageContext {
    /// Cumulative token usage across all completed steps in this rollout.
    pub cumulative_usage: TokenUsage,
    /// Actual token usage reported by the most recent completed LLM step (`None` on step 1).
    pub last_step_usage: Option<TokenUsage>,
    /// Configured model context window limit in tokens (e.g. `200_000` or `500_000`).
    pub context_window: u64,
    /// 1-based step index about to execute.
    pub steps_taken: u32,
    /// Hard maximum step budget for this rollout.
    pub max_steps: u32,
    /// Hard maximum cumulative token budget for this rollout (`0` if unbounded).
    pub max_total_tokens: u64,
    /// Active tool schemas sent to the model on this step (enables KV-cache-warm handoff replay).
    #[serde(default)]
    pub active_tools: Vec<ToolDefinition>,
}

/// Hook invoked before each LLM step (can compact/prune messages, inject nudges, or early-stop).
#[async_trait]
pub trait PreStepHook: Send + Sync {
    fn id(&self) -> &str;
    async fn before_step(
        &self,
        ctx: &ToolContext,
        messages: &mut Vec<ChatMessage>,
        usage: &StepUsageContext,
    ) -> Result<PreStepDecision>;
}

/// Hook invoked before each tool execution (admission / shell policy / deadline exemption).
#[async_trait]
pub trait PreToolHook: Send + Sync {
    fn id(&self) -> &str;
    async fn before_tool(&self, ctx: &ToolContext, call: &ToolCall) -> Result<PreToolDecision>;
}

/// Hook invoked after each tool execution (spill-to-file, micro-compact, thrash tracking).
#[async_trait]
pub trait PostToolHook: Send + Sync {
    fn id(&self) -> &str;
    async fn after_tool(
        &self,
        ctx: &ToolContext,
        call: &ToolCall,
        result: &mut ToolResult,
    ) -> Result<()>;
}

/// Hook invoked when the assistant attempts to finish a turn with no tool calls.
#[async_trait]
pub trait TurnGuard: Send + Sync {
    fn id(&self) -> &str;
    async fn on_turn_end(
        &self,
        ctx: &ToolContext,
        messages: &[ChatMessage],
        final_text: Option<&str>,
    ) -> Result<TurnGuardDecision>;
}

/// Rollout hard budgets for deterministic RL episode termination.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RolloutBudget {
    pub max_steps: u32,
    pub max_total_tokens: u64,
    pub max_wall_ms: u64,
    pub max_parallel_tool_calls: usize,
}

impl Default for RolloutBudget {
    fn default() -> Self {
        Self {
            max_steps: 64,
            max_total_tokens: 0,
            max_wall_ms: 600_000,
            max_parallel_tool_calls: 16,
        }
    }
}
