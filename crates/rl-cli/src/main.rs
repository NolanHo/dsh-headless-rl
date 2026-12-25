//! `dsh-rl`: Ultra-lightweight Rust headless DeepSeek Harness runtime for Agentic RL.
//!
//! Subcommands:
//! - `run`: single headless rollout with full Tier A + Tier B plugins and DSH v4 / Verl output
//! - `batch`: concurrent multi-rollout runner reading JSONL prompts
//! - `fork`: deterministic seq-level GRPO tree-branching from an existing `session.v4.jsonl(.zstd)`
//! - `serve-rpc`: long-lived NDJSON RPC daemon (stdin/stdout or Unix socket) for Verl / Mint / Ray
//! - `inspect`: inspect a persisted DSH `session.v4.jsonl(.zstd)` file
//! - `export-verl`: export a persisted DSH `session.v4.jsonl(.zstd)` file to Verl trajectory JSON

use std::collections::{BTreeMap, HashMap};
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand};
use rl_core::{
    AgentRunner, PluginRegistry, RegistryHandle, RolloutBudget, RolloutConfig,
    reconstruct_messages_from_events,
};
use rl_llm::{LlmClient, OpenAiCompatClient};
use rl_plugins::tier_b::McpServerConfig;
use rl_plugins::{
    PLUGIN_CATALOG, PluginSwitchSet, TierAConfig, TierBConfig, TierBHandles,
    parse_plugins_config_json, register_tier_a, register_tier_b,
};
use rl_protocol::{
    RolloutStopReason, StepTokenTrace, TokenUsage, VerlTrajectoryRecord, read_session_log,
};
use rl_sandbox::{DockerBackend, ExecAgentBackend, ExecutionBackend, LocalBackend};
use rl_tools::{
    BuiltinToolsConfig, BuiltinToolsHandles, register_builtin_tools_with_config,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader as TokioBufReader};
use tokio::sync::Semaphore;

const DEFAULT_SYSTEM_PROMPT: &str = "You are an autonomous software engineering agent running in a headless Rust harness. Use the provided tools carefully, inspect files before editing, verify your changes, and provide a concise final answer.";

#[derive(Parser, Debug)]
#[command(
    name = "dsh-rl",
    version,
    about = "Ultra-lightweight Rust headless DeepSeek Harness runtime for Agentic RL (vLLM / SGLang / Verl / Mint)"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Args, Debug, Clone)]
struct SharedEndpointArgs {
    /// OpenAI-compatible inference base URL (vLLM / SGLang / DeepSeek API).
    #[arg(long, env = "DSH_RL_BASE_URL", default_value = "http://127.0.0.1:8000")]
    base_url: String,

    /// Bearer API key for the inference endpoint.
    #[arg(long, env = "DSH_RL_API_KEY", default_value = "")]
    api_key: String,

    /// Model identifier passed to `/v1/chat/completions`.
    #[arg(long, env = "DSH_RL_MODEL", default_value = "default")]
    model: String,

    /// Execution backend: `local`, `docker:<container>`, or `exec-agent:<uds-path>`.
    #[arg(long, env = "DSH_RL_BACKEND", default_value = "local")]
    backend: String,

    /// Optional JSON file containing an array of `McpServerConfig` objects.
    #[arg(long)]
    mcp_config: Option<PathBuf>,

    /// Skill directory roots scanned for `SKILL.md` (repeatable).
    #[arg(long = "skill-root")]
    skill_roots: Vec<PathBuf>,

    /// Disable Tier A plugins (admission, thrash_guard, spill/micro-compact, compaction, code_structure, subagent).
    #[arg(long, default_value_t = false)]
    disable_tier_a: bool,

    /// Disable Tier B plugins (PTC run_code, skills, MCP, goal).
    #[arg(long, default_value_t = false)]
    disable_tier_b: bool,

    /// Disable Hybrid PTC (`run_code`) while keeping other Tier B plugins (skills, MCP, goal) enabled.
    #[arg(long, default_value_t = false)]
    no_hybrid_ptc: bool,

    /// Individually disable one or more plugins/tool groups (repeatable or comma-separated; run `dsh-rl plugins` to list IDs).
    #[arg(long = "disable-plugin", value_delimiter = ',')]
    disable_plugins: Vec<String>,

    /// Individually enable one or more plugins/tool groups (overrides `--disable-tier-a`/`--disable-tier-b` for additive ablations).
    #[arg(long = "enable-plugin", value_delimiter = ',')]
    enable_plugins: Vec<String>,

    /// Optional JSON file specifying per-plugin booleans (`{"subagent": false, "ptc": true}` or `{"plugins": {...}}`).
    #[arg(long)]
    plugins_config: Option<PathBuf>,

    /// Disable streaming SSE (use non-streaming completions).
    #[arg(long, default_value_t = false)]
    no_stream: bool,

    /// Disable `logprobs: true` in completion requests.
    #[arg(long, default_value_t = false)]
    no_logprobs: bool,

    /// Disable `return_token_ids: true` in completion requests.
    #[arg(long, default_value_t = false)]
    no_return_token_ids: bool,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Execute a single headless RL rollout.
    Run {
        #[command(flatten)]
        endpoint: SharedEndpointArgs,

        /// User task prompt (or pass `--prompt-file`).
        #[arg(long)]
        prompt: Option<String>,

        /// Read user task prompt from a UTF-8 file.
        #[arg(long)]
        prompt_file: Option<PathBuf>,

        /// Working directory for workspace tools and commands.
        #[arg(long, default_value = ".")]
        cwd: PathBuf,

        /// Scratch directory for spill files and background job logs.
        #[arg(long)]
        scratch_dir: Option<PathBuf>,

        /// Custom system prompt override.
        #[arg(long)]
        system_prompt: Option<String>,

        /// Sampling temperature.
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,

        /// Optional nucleus sampling `top_p`.
        #[arg(long)]
        top_p: Option<f32>,

        /// Max output tokens per step.
        #[arg(long, default_value_t = 8192)]
        max_tokens: u32,

        /// Optional RNG seed.
        #[arg(long)]
        seed: Option<u64>,

        /// Optional reasoning effort (`low`, `medium`, `high`).
        #[arg(long)]
        reasoning_effort: Option<String>,

        /// Maximum assistant steps per rollout.
        #[arg(long, default_value_t = 64)]
        max_steps: u32,

        /// Maximum wall-clock duration in milliseconds.
        #[arg(long, default_value_t = 600_000)]
        max_wall_ms: u64,

        /// Maximum cumulative tokens per rollout.
        #[arg(long, default_value_t = 1_000_000)]
        max_total_tokens: u64,

        /// Optional goal statement activating the headless GoalTurnGuard driver.
        #[arg(long)]
        goal: Option<String>,

        /// Maximum goal continuation rounds.
        #[arg(long, default_value_t = 8)]
        goal_max_rounds: u32,

        /// Persist DSH Session v4 log (`.jsonl` or `.jsonl.zstd`).
        #[arg(long)]
        session_log: Option<PathBuf>,

        /// Write Verl/Mint JSON trajectory record to this file (stdout if omitted).
        #[arg(long)]
        verl_out: Option<PathBuf>,
    },

    /// Execute a batch of rollouts concurrently from an input JSONL file.
    Batch {
        #[command(flatten)]
        endpoint: SharedEndpointArgs,

        /// Input JSONL file (each line: `{"prompt": "...", "cwd"?: "...", "id"?: "...", "metadata"?: ...}`).
        #[arg(long)]
        input: PathBuf,

        /// Output JSONL file receiving one `VerlTrajectoryRecord` per line.
        #[arg(long)]
        output: PathBuf,

        /// Default working directory when an input line omits `cwd`.
        #[arg(long, default_value = ".")]
        cwd: PathBuf,

        /// Optional directory where per-episode `session.v4.jsonl.zstd` logs are written.
        #[arg(long)]
        session_dir: Option<PathBuf>,

        /// Maximum number of concurrent rollouts in this process.
        #[arg(long, default_value_t = 16)]
        concurrency: usize,

        /// Sampling temperature.
        #[arg(long, default_value_t = 0.7)]
        temperature: f32,

        /// Maximum assistant steps per rollout.
        #[arg(long, default_value_t = 64)]
        max_steps: u32,
    },

    /// Deterministically fork K parallel GRPO branches from a parent `session.v4.jsonl(.zstd)` at `at_seq`.
    Fork {
        #[command(flatten)]
        endpoint: SharedEndpointArgs,

        /// Parent DSH v4 session log path (`.jsonl` or `.jsonl.zstd`).
        #[arg(long)]
        parent: PathBuf,

        /// Inclusive event sequence number at which to branch.
        #[arg(long)]
        at_seq: u64,

        /// Number of parallel forked branches to execute.
        #[arg(long, default_value_t = 4)]
        branches: usize,

        /// Working directory for forked episodes.
        #[arg(long, default_value = ".")]
        cwd: PathBuf,

        /// Optional continuation user message injected after the forked prefix.
        #[arg(long)]
        continuation_prompt: Option<String>,

        /// Output JSONL file receiving all forked `VerlTrajectoryRecord`s.
        #[arg(long)]
        output: PathBuf,

        /// Optional directory to save each branch's `session.v4.jsonl.zstd`.
        #[arg(long)]
        session_dir: Option<PathBuf>,

        /// Sampling temperature for branching diversity.
        #[arg(long, default_value_t = 0.7)]
        temperature: f32,

        /// Maximum assistant steps per branch.
        #[arg(long, default_value_t = 64)]
        max_steps: u32,
    },

    /// Run a long-lived NDJSON RPC daemon multiplexing concurrent rollouts for Verl / Mint / Ray.
    ServeRpc {
        #[command(flatten)]
        endpoint: SharedEndpointArgs,

        /// Maximum concurrent rollouts multiplexed inside this daemon.
        #[arg(long, default_value_t = 64)]
        max_concurrent: usize,

        /// Optional Unix domain socket path instead of stdin/stdout.
        #[arg(long)]
        socket: Option<PathBuf>,
    },

    /// Inspect a DSH Session v4 log (`.jsonl` or `.jsonl.zstd`).
    Inspect {
        /// Path to `session.v4.jsonl` or `session.v4.jsonl.zstd`.
        path: PathBuf,
    },

    /// Export a persisted DSH Session v4 log to Verl/Mint trajectory JSON.
    ExportVerl {
        /// Path to `session.v4.jsonl` or `session.v4.jsonl.zstd`.
        path: PathBuf,

        /// Optional output path (prints to stdout when omitted).
        #[arg(long)]
        output: Option<PathBuf>,
    },

    /// List all individually toggleable built-in tool groups, Tier A, and Tier B plugins (for RL ablations).
    Plugins {
        /// Emit machine-readable JSON catalog.
        #[arg(long, default_value_t = false)]
        json: bool,
    },
}

struct RuntimeBundle {
    runner: AgentRunner,
    _builtin: BuiltinToolsHandles,
    tier_b: Option<TierBHandles>,
    scratch_dir: PathBuf,
    cleanup_scratch: bool,
}

impl RuntimeBundle {
    async fn shutdown(self) {
        if let Some(tb) = self.tier_b {
            tb.shutdown().await;
        }
        drop(self._builtin);
        if self.cleanup_scratch {
            let _ = tokio::fs::remove_dir_all(&self.scratch_dir).await;
        }
    }
}

fn build_backend(spec: &str) -> Result<Arc<dyn ExecutionBackend>> {
    if spec == "local" || spec.is_empty() {
        return Ok(Arc::new(LocalBackend));
    }
    if let Some(container) = spec.strip_prefix("docker:") {
        if container.is_empty() {
            bail!("docker backend requires container name (`docker:<container>`)");
        }
        return Ok(Arc::new(DockerBackend {
            container: container.to_string(),
            workdir_override: None,
        }));
    }
    if let Some(sock) = spec.strip_prefix("exec-agent:") {
        if sock.is_empty() {
            bail!("exec-agent backend requires socket path (`exec-agent:<path>`)");
        }
        return Ok(Arc::new(ExecAgentBackend {
            socket_path: PathBuf::from(sock),
        }));
    }
    bail!("unsupported backend spec {spec:?}; expected `local`, `docker:<name>`, or `exec-agent:<uds>`")
}

fn load_mcp_servers(path: Option<&Path>) -> Result<Vec<McpServerConfig>> {
    let Some(p) = path else {
        return Ok(Vec::new());
    };
    let text = std::fs::read_to_string(p)
        .with_context(|| format!("failed to read MCP config {:?}", p))?;
    let servers: Vec<McpServerConfig> = serde_json::from_str(&text)
        .with_context(|| format!("invalid MCP server config JSON in {:?}", p))?;
    Ok(servers)
}

type LlmClientMap = Arc<Mutex<HashMap<(String, String), Arc<dyn LlmClient>>>>;

#[derive(Clone)]
struct LlmPool {
    clients: LlmClientMap,
}

impl LlmPool {
    fn new() -> Self {
        Self {
            clients: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    fn get_or_create(&self, base_url: &str, api_key: &str) -> Result<Arc<dyn LlmClient>> {
        let key = (base_url.to_string(), api_key.to_string());
        {
            let guard = self.clients.lock().unwrap();
            if let Some(c) = guard.get(&key) {
                return Ok(c.clone());
            }
        }
        let client: Arc<dyn LlmClient> = Arc::new(OpenAiCompatClient::new(base_url, api_key)?);
        let mut guard = self.clients.lock().unwrap();
        Ok(guard.entry(key).or_insert_with(|| client.clone()).clone())
    }
}

fn load_plugins_config(path: Option<&Path>) -> Result<BTreeMap<String, bool>> {
    let Some(p) = path else {
        return Ok(BTreeMap::new());
    };
    let text = std::fs::read_to_string(p)
        .with_context(|| format!("failed to read plugins config {:?}", p))?;
    parse_plugins_config_json(&text)
        .with_context(|| format!("invalid plugins config JSON in {:?}", p))
}

#[allow(clippy::too_many_arguments)]
fn resolve_plugin_switches(
    defaults: &SharedEndpointArgs,
    enable_tier_a: Option<bool>,
    enable_tier_b: Option<bool>,
    hybrid_ptc: Option<bool>,
    rpc_plugins: &BTreeMap<String, bool>,
    rpc_disable: &[String],
    rpc_enable: &[String],
) -> Result<PluginSwitchSet> {
    let mut switches = PluginSwitchSet::default();
    switches.apply_tier_flags(
        enable_tier_a.unwrap_or(!defaults.disable_tier_a),
        enable_tier_b.unwrap_or(!defaults.disable_tier_b),
        Some(hybrid_ptc.unwrap_or(!defaults.no_hybrid_ptc)),
    );
    let file_map = load_plugins_config(defaults.plugins_config.as_deref())?;
    switches.apply_overrides(&file_map, &defaults.disable_plugins, &defaults.enable_plugins)?;
    switches.apply_overrides(rpc_plugins, rpc_disable, rpc_enable)?;
    Ok(switches)
}

fn attach_ablation_metadata(metadata: Value, switches: &PluginSwitchSet) -> Value {
    let ablation = json!({
        "active_plugins": switches.active_plugins(),
        "disabled_plugins": switches.disabled_plugins(),
    });
    match metadata {
        Value::Null => json!({ "ablation": ablation }),
        Value::Object(mut map) => {
            map.insert("ablation".to_string(), ablation);
            Value::Object(map)
        }
        other => json!({ "user_metadata": other, "ablation": ablation }),
    }
}

#[allow(clippy::too_many_arguments)]
async fn build_episode_runtime(
    llm: Arc<dyn LlmClient>,
    backend: Arc<dyn ExecutionBackend>,
    switches: &PluginSwitchSet,
    skill_roots: Vec<PathBuf>,
    mcp_servers: Vec<McpServerConfig>,
    goal: Option<String>,
    goal_max_rounds: u32,
    scratch_dir: PathBuf,
    cleanup_scratch: bool,
) -> Result<RuntimeBundle> {
    let mut registry = PluginRegistry::new();
    let registry_handle = RegistryHandle::new();

    let builtin_cfg = BuiltinToolsConfig {
        enable_bash: switches.bash,
        enable_jobs: switches.jobs,
        enable_fs: switches.fs,
        enable_apply_patch: switches.apply_patch,
        enable_search: switches.search,
        enable_todo: switches.todo,
    };
    let builtin = register_builtin_tools_with_config(&mut registry, &builtin_cfg);

    let mut ta_cfg = TierAConfig::default();
    switches.apply_to_tier_a(&mut ta_cfg);
    let todos = builtin.todos.clone();
    let todo_provider = Arc::new(move || todos.snapshot_lines());
    register_tier_a(
        &mut registry,
        registry_handle.clone(),
        ta_cfg,
        Some(todo_provider),
    );

    let mut tb_cfg = TierBConfig {
        mcp_servers,
        ..Default::default()
    };
    tb_cfg.skills.roots = skill_roots;
    tb_cfg.goal.initial_goal = goal;
    tb_cfg.goal.max_rounds = goal_max_rounds;
    switches.apply_to_tier_b(&mut tb_cfg);
    let tier_b = Some(register_tier_b(&mut registry, registry_handle.clone(), tb_cfg).await?);

    let registry = Arc::new(registry);
    registry_handle.bind(&registry);
    let runner = AgentRunner::new(llm, backend, registry);

    Ok(RuntimeBundle {
        runner,
        _builtin: builtin,
        tier_b,
        scratch_dir,
        cleanup_scratch,
    })
}

fn default_ephemeral_scratch(session_id: &str) -> PathBuf {
    std::env::temp_dir()
        .join("dsh-headless-rl")
        .join(session_id)
}

#[derive(Debug, Deserialize)]
struct BatchInputLine {
    prompt: String,
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    cwd: Option<PathBuf>,
    #[serde(default)]
    system_prompt: Option<String>,
    #[serde(default)]
    goal: Option<String>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    plugins: BTreeMap<String, bool>,
    #[serde(default)]
    disable_plugins: Vec<String>,
    #[serde(default)]
    enable_plugins: Vec<String>,
    #[serde(default)]
    metadata: Value,
}

#[derive(Debug, Deserialize)]
struct RpcRequest {
    id: String,
    method: String,
    #[serde(default)]
    params: Value,
}

#[derive(Debug, Serialize)]
struct RpcResponse {
    id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RpcRolloutParams {
    #[serde(default)]
    prompt: String,
    #[serde(default)]
    cwd: Option<PathBuf>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    base_url: Option<String>,
    #[serde(default)]
    api_key: Option<String>,
    #[serde(default)]
    session_id: Option<String>,
    #[serde(default)]
    session_log_path: Option<PathBuf>,
    #[serde(default)]
    system_prompt: Option<String>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    max_tokens: Option<u32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    max_steps: Option<u32>,
    #[serde(default)]
    max_wall_ms: Option<u64>,
    #[serde(default)]
    max_total_tokens: Option<u64>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    logprobs: Option<bool>,
    #[serde(default)]
    return_token_ids: Option<bool>,
    #[serde(default)]
    enable_tier_a: Option<bool>,
    #[serde(default)]
    enable_tier_b: Option<bool>,
    #[serde(default)]
    hybrid_ptc: Option<bool>,
    #[serde(default)]
    plugins: BTreeMap<String, bool>,
    #[serde(default)]
    disable_plugins: Vec<String>,
    #[serde(default)]
    enable_plugins: Vec<String>,
    #[serde(default)]
    goal: Option<String>,
    #[serde(default)]
    goal_max_rounds: Option<u32>,
    #[serde(default)]
    skill_roots: Vec<PathBuf>,
    #[serde(default)]
    extra_body: serde_json::Map<String, Value>,
    #[serde(default)]
    env: HashMap<String, String>,
    #[serde(default)]
    metadata: Value,
    // Fork-specific fields
    #[serde(default)]
    parent_log_path: Option<PathBuf>,
    #[serde(default)]
    fork_seq: Option<u64>,
    #[serde(default)]
    continuation_prompt: Option<String>,
}

async fn handle_rpc_request(
    req: RpcRequest,
    defaults: &SharedEndpointArgs,
    pool: &LlmPool,
    backend: Arc<dyn ExecutionBackend>,
    default_mcp: Vec<McpServerConfig>,
    max_concurrent: usize,
) -> RpcResponse {
    let id = req.id.clone();
    let res: Result<Value> = async {
        match req.method.as_str() {
            "health" => Ok(json!({
                "ok": true,
                "version": env!("CARGO_PKG_VERSION"),
                "backend": backend.name(),
                "max_concurrent": max_concurrent,
                "plugins_count": PLUGIN_CATALOG.len(),
            })),
            "plugins.list" => Ok(serde_json::to_value(PLUGIN_CATALOG)?),
            "rollout.run" | "rollout.fork" => {
                let is_fork = req.method == "rollout.fork";
                let params: RpcRolloutParams = serde_json::from_value(req.params)
                    .context("invalid rollout RPC params")?;
                let base_url = params
                    .base_url
                    .as_deref()
                    .unwrap_or(&defaults.base_url);
                let api_key = params
                    .api_key
                    .as_deref()
                    .unwrap_or(&defaults.api_key);
                let model = params
                    .model
                    .clone()
                    .unwrap_or_else(|| defaults.model.clone());
                let llm = pool.get_or_create(base_url, api_key)?;

                let session_id = params
                    .session_id
                    .unwrap_or_else(|| format!("session-{}", uuid::Uuid::new_v4()));
                let scratch_dir = default_ephemeral_scratch(&session_id);
                let skill_roots = if params.skill_roots.is_empty() {
                    defaults.skill_roots.clone()
                } else {
                    params.skill_roots
                };

                let switches = resolve_plugin_switches(
                    defaults,
                    params.enable_tier_a,
                    params.enable_tier_b,
                    params.hybrid_ptc,
                    &params.plugins,
                    &params.disable_plugins,
                    &params.enable_plugins,
                )?;
                let bundle = build_episode_runtime(
                    llm,
                    backend,
                    &switches,
                    skill_roots,
                    default_mcp,
                    params.goal,
                    params.goal_max_rounds.unwrap_or(8),
                    scratch_dir.clone(),
                    true,
                )
                .await?;

                let cfg = RolloutConfig {
                    session_id,
                    model,
                    cwd: params.cwd.unwrap_or_else(|| PathBuf::from(".")),
                    scratch_dir,
                    system_prompt: params
                        .system_prompt
                        .unwrap_or_else(|| DEFAULT_SYSTEM_PROMPT.to_string()),
                    temperature: params.temperature.or(Some(0.0)),
                    top_p: params.top_p,
                    max_tokens: params.max_tokens.or(Some(8192)),
                    seed: params.seed,
                    reasoning_effort: params.reasoning_effort,
                    stream: params.stream.unwrap_or(!defaults.no_stream),
                    logprobs: params.logprobs.unwrap_or(!defaults.no_logprobs),
                    return_token_ids: params
                        .return_token_ids
                        .unwrap_or(!defaults.no_return_token_ids),
                    budget: RolloutBudget {
                        max_steps: params.max_steps.unwrap_or(64),
                        max_total_tokens: params.max_total_tokens.unwrap_or(1_000_000),
                        max_wall_ms: params.max_wall_ms.unwrap_or(600_000),
                        max_parallel_tool_calls: 16,
                    },
                    session_log_path: params.session_log_path,
                    delegation_depth: 0,
                    max_delegation_depth: 2,
                    env: params.env,
                    extra_body: params.extra_body,
                    metadata: attach_ablation_metadata(params.metadata, &switches),
                };

                let traj_res = if is_fork {
                    let parent_path = params
                        .parent_log_path
                        .context("rollout.fork requires `parent_log_path`")?;
                    let fork_seq = params
                        .fork_seq
                        .context("rollout.fork requires `fork_seq`")?;
                    bundle
                        .runner
                        .fork_and_run(
                            parent_path,
                            fork_seq,
                            cfg,
                            params.continuation_prompt.as_deref(),
                        )
                        .await
                } else {
                    bundle.runner.run(cfg, &params.prompt).await
                };

                bundle.shutdown().await;
                let traj = traj_res?;
                Ok(serde_json::to_value(traj)?)
            }
            other => bail!("unknown RPC method: {other}"),
        }
    }
    .await;

    match res {
        Ok(val) => RpcResponse {
            id,
            result: Some(val),
            error: None,
        },
        Err(err) => RpcResponse {
            id,
            result: None,
            error: Some(format!("{err:#}")),
        },
    }
}

async fn run_rpc_stream<R, W>(
    reader: R,
    writer: W,
    defaults: Arc<SharedEndpointArgs>,
    pool: LlmPool,
    backend: Arc<dyn ExecutionBackend>,
    default_mcp: Vec<McpServerConfig>,
    max_concurrent: usize,
) -> Result<()>
where
    R: tokio::io::AsyncRead + Unpin,
    W: tokio::io::AsyncWrite + Unpin + Send + 'static,
{
    let writer = Arc::new(tokio::sync::Mutex::new(writer));
    let sem = Arc::new(Semaphore::new(max_concurrent.max(1)));
    let mut lines = TokioBufReader::new(reader).lines();
    let mut in_flight = Vec::new();

    while let Some(line) = lines.next_line().await? {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: RpcRequest = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(e) => {
                let err_resp = RpcResponse {
                    id: String::new(),
                    result: None,
                    error: Some(format!("malformed JSON-RPC line: {e}")),
                };
                let mut out = serde_json::to_string(&err_resp)?;
                out.push('\n');
                let mut w = writer.lock().await;
                w.write_all(out.as_bytes()).await?;
                w.flush().await?;
                continue;
            }
        };

        let permit = sem.clone().acquire_owned().await?;
        let d = defaults.clone();
        let p = pool.clone();
        let b = backend.clone();
        let m = default_mcp.clone();
        let w = writer.clone();
        let handle = tokio::spawn(async move {
            let _permit = permit;
            let resp = handle_rpc_request(req, &d, &p, b, m, max_concurrent).await;
            if let Ok(mut out) = serde_json::to_string(&resp) {
                out.push('\n');
                let mut guard = w.lock().await;
                let _ = guard.write_all(out.as_bytes()).await;
                let _ = guard.flush().await;
            }
        });
        in_flight.push(handle);
    }

    for h in in_flight {
        let _ = h.await;
    }
    Ok(())
}

fn export_log_to_verl(path: &Path) -> Result<VerlTrajectoryRecord> {
    let stored = read_session_log(path)?;
    let messages = reconstruct_messages_from_events(&stored.events);

    let mut step_traces = Vec::new();
    let mut usage = TokenUsage::default();
    let mut model = String::from("unknown");
    let mut steps = 0u32;
    let mut tool_calls_count = 0u32;
    let mut stop_reason = RolloutStopReason::Completed;
    let mut final_answer = None;

    for ev in &stored.events {
        match ev.event_type.as_str() {
            "request/header" => {
                if let Some(m) = ev.data.get("model").and_then(|x| x.as_str()) {
                    model = m.to_string();
                }
            }
            "plugin:rl/tokens" => {
                if let Ok(trace) = serde_json::from_value::<StepTokenTrace>(ev.data.clone()) {
                    step_traces.push(trace);
                }
            }
            "tool/call" => {
                tool_calls_count += 1;
            }
            "assistant/message" => {
                steps += 1;
                if let Some(u) = ev.data.get("usage")
                    && let Ok(parsed) = serde_json::from_value::<TokenUsage>(u.clone()) {
                        usage.add_assign(&parsed);
                    }
                if let Some(arr) = ev.data.get("content").and_then(|c| c.as_array()) {
                    let has_tool = arr
                        .iter()
                        .any(|b| b.get("type").and_then(|x| x.as_str()) == Some("toolCall"));
                    if !has_tool {
                        let txt: Vec<&str> = arr
                            .iter()
                            .filter(|b| b.get("type").and_then(|x| x.as_str()) == Some("text"))
                            .filter_map(|b| b.get("text").and_then(|t| t.as_str()))
                            .collect();
                        if !txt.is_empty() {
                            final_answer = Some(txt.join("\n"));
                        }
                    }
                }
            }
            "turn/end" => {
                if let Some(sr) = ev.data.get("stopReason")
                    && let Ok(parsed) = serde_json::from_value::<RolloutStopReason>(sr.clone()) {
                        stop_reason = parsed;
                    }
            }
            _ => {}
        }
    }

    let (token_ids, logprobs, loss_mask) = VerlTrajectoryRecord::stitch_token_traces(&step_traces);

    Ok(VerlTrajectoryRecord {
        trajectory_id: stored.header.id,
        parent_trajectory_id: stored.header.parent_session,
        fork_seq: stored.header.inherited_event_count.map(|n| n.saturating_sub(1)),
        model,
        cwd: stored.header.cwd,
        stop_reason,
        steps,
        tool_calls_count,
        wall_ms: 0,
        usage,
        token_ids,
        logprobs,
        loss_mask,
        step_traces,
        messages,
        final_answer,
        reward: None,
        metadata: Value::Null,
    })
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .with_writer(std::io::stderr)
        .init();

    let cli = Cli::parse();

    match cli.command {
        Commands::Run {
            endpoint,
            prompt,
            prompt_file,
            cwd,
            scratch_dir,
            system_prompt,
            temperature,
            top_p,
            max_tokens,
            seed,
            reasoning_effort,
            max_steps,
            max_wall_ms,
            max_total_tokens,
            goal,
            goal_max_rounds,
            session_log,
            verl_out,
        } => {
            let prompt_text = match (prompt, prompt_file) {
                (Some(p), _) => p,
                (None, Some(pf)) => std::fs::read_to_string(&pf)
                    .with_context(|| format!("failed to read prompt file {:?}", pf))?,
                (None, None) => bail!("must specify either --prompt or --prompt-file"),
            };

            let backend = build_backend(&endpoint.backend)?;
            let mcp_servers = load_mcp_servers(endpoint.mcp_config.as_deref())?;
            let llm: Arc<dyn LlmClient> =
                Arc::new(OpenAiCompatClient::new(&endpoint.base_url, &endpoint.api_key)?);

            let session_id = format!("session-{}", uuid::Uuid::new_v4());
            let (scratch, cleanup_scratch) = match scratch_dir {
                Some(d) => (d, false),
                None => (default_ephemeral_scratch(&session_id), true),
            };

            let switches = resolve_plugin_switches(
                &endpoint,
                None,
                None,
                None,
                &BTreeMap::new(),
                &[],
                &[],
            )?;
            let bundle = build_episode_runtime(
                llm,
                backend,
                &switches,
                endpoint.skill_roots,
                mcp_servers,
                goal,
                goal_max_rounds,
                scratch.clone(),
                cleanup_scratch,
            )
            .await?;

            let cfg = RolloutConfig {
                session_id,
                model: endpoint.model,
                cwd,
                scratch_dir: scratch,
                system_prompt: system_prompt.unwrap_or_else(|| DEFAULT_SYSTEM_PROMPT.to_string()),
                temperature: Some(temperature),
                top_p,
                max_tokens: Some(max_tokens),
                seed,
                reasoning_effort,
                stream: !endpoint.no_stream,
                logprobs: !endpoint.no_logprobs,
                return_token_ids: !endpoint.no_return_token_ids,
                budget: RolloutBudget {
                    max_steps,
                    max_total_tokens,
                    max_wall_ms,
                    max_parallel_tool_calls: 16,
                },
                session_log_path: session_log,
                delegation_depth: 0,
                max_delegation_depth: 2,
                env: HashMap::new(),
                extra_body: serde_json::Map::new(),
                metadata: attach_ablation_metadata(Value::Null, &switches),
            };

            let traj_res = bundle.runner.run(cfg, &prompt_text).await;
            bundle.shutdown().await;
            let traj = traj_res?;

            let serialized = serde_json::to_string_pretty(&traj)?;
            if let Some(out_path) = verl_out {
                if let Some(parent) = out_path.parent()
                    && !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent)?;
                    }
                std::fs::write(&out_path, format!("{serialized}\n"))?;
            } else {
                println!("{serialized}");
            }
        }

        Commands::Batch {
            endpoint,
            input,
            output,
            cwd,
            session_dir,
            concurrency,
            temperature,
            max_steps,
        } => {
            let file = File::open(&input)
                .with_context(|| format!("failed to open batch input {:?}", input))?;
            let mut jobs = Vec::new();
            for (idx, line) in BufReader::new(file).lines().enumerate() {
                let line = line?;
                if line.trim().is_empty() {
                    continue;
                }
                let item: BatchInputLine = serde_json::from_str(&line)
                    .with_context(|| format!("invalid JSONL at line {}", idx + 1))?;
                jobs.push(item);
            }

            if let Some(parent) = output.parent()
                && !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            if let Some(ref sd) = session_dir {
                std::fs::create_dir_all(sd)?;
            }

            let out_file = Arc::new(Mutex::new(
                OpenOptions::new()
                    .create(true)
                    .write(true)
                    .truncate(true)
                    .open(&output)?,
            ));

            let backend = build_backend(&endpoint.backend)?;
            let mcp_servers = load_mcp_servers(endpoint.mcp_config.as_deref())?;
            let llm: Arc<dyn LlmClient> =
                Arc::new(OpenAiCompatClient::new(&endpoint.base_url, &endpoint.api_key)?);
            let sem = Arc::new(Semaphore::new(concurrency.max(1)));
            let ep = Arc::new(endpoint);

            let mut handles = Vec::with_capacity(jobs.len());
            for item in jobs {
                let permit = sem.clone().acquire_owned().await?;
                let llm = llm.clone();
                let backend = backend.clone();
                let mcp = mcp_servers.clone();
                let ep = ep.clone();
                let default_cwd = cwd.clone();
                let sdir = session_dir.clone();
                let out_f = out_file.clone();

                handles.push(tokio::spawn(async move {
                    let _permit = permit;
                    let session_id = item
                        .id
                        .unwrap_or_else(|| format!("session-{}", uuid::Uuid::new_v4()));
                    let scratch = default_ephemeral_scratch(&session_id);
                    let session_log_path = sdir
                        .as_ref()
                        .map(|d| d.join(format!("{session_id}.v4.jsonl.zstd")));

                    let switches = resolve_plugin_switches(
                        &ep,
                        None,
                        None,
                        None,
                        &item.plugins,
                        &item.disable_plugins,
                        &item.enable_plugins,
                    )?;
                    let bundle = build_episode_runtime(
                        llm,
                        backend,
                        &switches,
                        ep.skill_roots.clone(),
                        mcp,
                        item.goal,
                        8,
                        scratch.clone(),
                        true,
                    )
                    .await?;

                    let cfg = RolloutConfig {
                        session_id,
                        model: ep.model.clone(),
                        cwd: item.cwd.unwrap_or(default_cwd),
                        scratch_dir: scratch,
                        system_prompt: item
                            .system_prompt
                            .unwrap_or_else(|| DEFAULT_SYSTEM_PROMPT.to_string()),
                        temperature: Some(temperature),
                        top_p: None,
                        max_tokens: Some(8192),
                        seed: item.seed,
                        reasoning_effort: None,
                        stream: !ep.no_stream,
                        logprobs: !ep.no_logprobs,
                        return_token_ids: !ep.no_return_token_ids,
                        budget: RolloutBudget {
                            max_steps,
                            ..Default::default()
                        },
                        session_log_path,
                        delegation_depth: 0,
                        max_delegation_depth: 2,
                        env: HashMap::new(),
                        extra_body: serde_json::Map::new(),
                        metadata: attach_ablation_metadata(item.metadata, &switches),
                    };

                    let res = bundle.runner.run(cfg, &item.prompt).await;
                    bundle.shutdown().await;
                    let traj = res?;
                    let line = serde_json::to_string(&traj)?;
                    let mut f = out_f.lock().unwrap();
                    writeln!(f, "{line}")?;
                    Ok::<(), anyhow::Error>(())
                }));
            }

            let mut completed = 0usize;
            for h in handles {
                h.await??;
                completed += 1;
            }
            eprintln!("dsh-rl batch completed: {completed} trajectories -> {:?}", output);
        }

        Commands::Fork {
            endpoint,
            parent,
            at_seq,
            branches,
            cwd,
            continuation_prompt,
            output,
            session_dir,
            temperature,
            max_steps,
        } => {
            if let Some(p) = output.parent()
                && !p.as_os_str().is_empty() {
                    std::fs::create_dir_all(p)?;
                }
            if let Some(ref sd) = session_dir {
                std::fs::create_dir_all(sd)?;
            }
            let out_file = Arc::new(Mutex::new(
                OpenOptions::new()
                    .create(true)
                    .write(true)
                    .truncate(true)
                    .open(&output)?,
            ));

            let backend = build_backend(&endpoint.backend)?;
            let mcp_servers = load_mcp_servers(endpoint.mcp_config.as_deref())?;
            let llm: Arc<dyn LlmClient> =
                Arc::new(OpenAiCompatClient::new(&endpoint.base_url, &endpoint.api_key)?);
            let ep = Arc::new(endpoint);

            let mut handles = Vec::with_capacity(branches);
            for branch_idx in 0..branches {
                let llm = llm.clone();
                let backend = backend.clone();
                let mcp = mcp_servers.clone();
                let ep = ep.clone();
                let parent_path = parent.clone();
                let branch_cwd = cwd.clone();
                let cont = continuation_prompt.clone();
                let sdir = session_dir.clone();
                let out_f = out_file.clone();

                handles.push(tokio::spawn(async move {
                    let session_id =
                        format!("fork-{branch_idx}-{}", uuid::Uuid::new_v4());
                    let scratch = default_ephemeral_scratch(&session_id);
                    let session_log_path = sdir
                        .as_ref()
                        .map(|d| d.join(format!("{session_id}.v4.jsonl.zstd")));

                    let switches = resolve_plugin_switches(
                        &ep,
                        None,
                        None,
                        None,
                        &BTreeMap::new(),
                        &[],
                        &[],
                    )?;
                    let bundle = build_episode_runtime(
                        llm,
                        backend,
                        &switches,
                        ep.skill_roots.clone(),
                        mcp,
                        None,
                        8,
                        scratch.clone(),
                        true,
                    )
                    .await?;

                    let cfg = RolloutConfig {
                        session_id,
                        model: ep.model.clone(),
                        cwd: branch_cwd,
                        scratch_dir: scratch,
                        system_prompt: DEFAULT_SYSTEM_PROMPT.to_string(),
                        temperature: Some(temperature),
                        top_p: None,
                        max_tokens: Some(8192),
                        seed: None,
                        reasoning_effort: None,
                        stream: !ep.no_stream,
                        logprobs: !ep.no_logprobs,
                        return_token_ids: !ep.no_return_token_ids,
                        budget: RolloutBudget {
                            max_steps,
                            ..Default::default()
                        },
                        session_log_path,
                        delegation_depth: 0,
                        max_delegation_depth: 2,
                        env: HashMap::new(),
                        extra_body: serde_json::Map::new(),
                        metadata: attach_ablation_metadata(
                            json!({ "branch_index": branch_idx, "fork_seq": at_seq }),
                            &switches,
                        ),
                    };

                    let res = bundle
                        .runner
                        .fork_and_run(&parent_path, at_seq, cfg, cont.as_deref())
                        .await;
                    bundle.shutdown().await;
                    let traj = res?;
                    let line = serde_json::to_string(&traj)?;
                    let mut f = out_f.lock().unwrap();
                    writeln!(f, "{line}")?;
                    Ok::<(), anyhow::Error>(())
                }));
            }

            for h in handles {
                h.await??;
            }
            eprintln!("dsh-rl fork completed: {branches} branches from seq {at_seq} -> {:?}", output);
        }

        Commands::ServeRpc {
            endpoint,
            max_concurrent,
            socket,
        } => {
            let backend = build_backend(&endpoint.backend)?;
            let mcp_servers = load_mcp_servers(endpoint.mcp_config.as_deref())?;
            let defaults = Arc::new(endpoint);
            let pool = LlmPool::new();

            if let Some(sock_path) = socket {
                #[cfg(unix)]
                {
                    if sock_path.exists() {
                        let _ = std::fs::remove_file(&sock_path);
                    }
                    if let Some(parent) = sock_path.parent()
                        && !parent.as_os_str().is_empty() {
                            std::fs::create_dir_all(parent)?;
                        }
                    let listener = tokio::net::UnixListener::bind(&sock_path)?;
                    eprintln!("dsh-rl serve-rpc listening on unix://{:?}", sock_path);
                    loop {
                        let (stream, _) = listener.accept().await?;
                        let (r, w) = stream.into_split();
                        let d = defaults.clone();
                        let p = pool.clone();
                        let b = backend.clone();
                        let m = mcp_servers.clone();
                        tokio::spawn(async move {
                            let _ = run_rpc_stream(r, w, d, p, b, m, max_concurrent).await;
                        });
                    }
                }
                #[cfg(not(unix))]
                {
                    let _ = sock_path;
                    bail!("--socket requires Unix");
                }
            } else {
                let stdin = tokio::io::stdin();
                let stdout = tokio::io::stdout();
                run_rpc_stream(
                    stdin,
                    stdout,
                    defaults,
                    pool,
                    backend,
                    mcp_servers,
                    max_concurrent,
                )
                .await?;
            }
        }

        Commands::Inspect { path } => {
            let stored = read_session_log(&path)?;
            let mut counts: BTreeMap<String, usize> = BTreeMap::new();
            let mut token_steps = 0usize;
            for ev in &stored.events {
                *counts.entry(ev.event_type.clone()).or_default() += 1;
                if ev.event_type == "plugin:rl/tokens" {
                    token_steps += 1;
                }
            }
            let summary = json!({
                "header": stored.header,
                "event_count": stored.events.len(),
                "token_trace_steps": token_steps,
                "event_types": counts,
            });
            println!("{}", serde_json::to_string_pretty(&summary)?);
        }

        Commands::ExportVerl { path, output } => {
            let traj = export_log_to_verl(&path)?;
            let serialized = serde_json::to_string_pretty(&traj)?;
            if let Some(out) = output {
                if let Some(parent) = out.parent()
                    && !parent.as_os_str().is_empty()
                {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::write(&out, format!("{serialized}\n"))?;
            } else {
                println!("{serialized}");
            }
        }

        Commands::Plugins { json: as_json } => {
            if as_json {
                println!("{}", serde_json::to_string_pretty(PLUGIN_CATALOG)?);
            } else {
                println!(
                    "{:<16} {:<8} {:<7} {:<30} DESCRIPTION",
                    "PLUGIN ID", "TIER", "DEFAULT", "TOOLS / HOOKS"
                );
                for desc in PLUGIN_CATALOG {
                    let mut surface: Vec<String> =
                        desc.tools.iter().map(|t| (*t).to_string()).collect();
                    for h in desc.hooks {
                        surface.push(format!("hook:{h}"));
                    }
                    println!(
                        "{:<16} {:<8} {:<7} {:<30} {}",
                        desc.id,
                        desc.tier,
                        if desc.default_enabled { "on" } else { "off" },
                        surface.join(","),
                        desc.description
                    );
                }
            }
        }
    }

    Ok(())
}
