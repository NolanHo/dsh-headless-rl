//! `dsh-rl`: Ultra-lightweight Rust headless DeepSeek Harness runtime for Agentic RL.
//!
//! Subcommands:
//! - `run`: single headless rollout with full Tier A + Tier B + SoL-Pi plugins and DSH v4 / Verl output
//! - `batch`: concurrent multi-rollout runner reading JSONL prompts
//! - `fork`: deterministic seq-level GRPO tree-branching from an existing `session.v4.jsonl(.zstd)`
//! - `serve-rpc`: long-lived NDJSON RPC daemon (stdin/stdout or Unix socket) for Verl / Mint / Ray
//! - `inspect`: inspect a persisted DSH `session.v4.jsonl(.zstd)` file
//! - `export-verl`: export a persisted DSH `session.v4.jsonl(.zstd)` file to Verl trajectory JSON
//! - `plugins`: list all 23 individually toggleable plugins/tool groups for RL ablation

use std::collections::{BTreeMap, HashMap};
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand};
use rl_core::{
    AgentRunner, PluginRegistry, RegistryHandle, RolloutBudget, RolloutConfig,
    reconstruct_messages_from_events,
};
use rl_llm::{LlmClient, OpenAiCompatClient, OpenAiCompatClientOptions, UpstreamRetryConfig};
use rl_plugins::tier_b::{ForkInspectorMode, McpServerConfig, PtcLang, PtcMode};
use rl_plugins::{
    ConstitutionConfig, ConstitutionProfile, EfficiencyLedger, HandoffMode, PLUGIN_CATALOG,
    PluginSwitchSet, SolPiConfig, TierAConfig, TierBConfig, TierBHandles,
    parse_plugins_config_json, register_sol_pi_with_jobs, register_tier_a_with_economic_gate,
    register_tier_b,
};
use rl_protocol::{
    RolloutStopReason, StepTokenTrace, TokenUsage, VerlTrajectoryRecord, read_session_log,
};
use rl_sandbox::{DockerBackend, ExecAgentBackend, ExecutionBackend, LocalBackend};
use rl_tools::{
    BuiltinToolsConfig, BuiltinToolsHandles, JobStatus, register_builtin_tools_with_config,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader as TokioBufReader};
use tokio::sync::{Semaphore, watch};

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
    /// OpenAI-compatible inference base URL (vLLM / SGLang / DeepSeek API / ModelProxy).
    #[arg(long, env = "DSH_RL_BASE_URL", default_value = "http://127.0.0.1:8000")]
    base_url: String,

    /// Bearer API key for the inference endpoint.
    #[arg(long, env = "DSH_RL_API_KEY", default_value = "")]
    api_key: String,

    /// Model identifier passed to `/v1/chat/completions`.
    #[arg(long, env = "DSH_RL_MODEL", default_value = "default")]
    model: String,

    /// Execution backend: `local` (recommended inside containers), `docker:<container>`, or `exec-agent:<uds-path>`.
    #[arg(long, env = "DSH_RL_BACKEND", default_value = "local")]
    backend: String,

    /// Acknowledge host-FS tool limitations if pairing `--backend docker:<container>` with local-FS tools.
    #[arg(long, default_value_t = false)]
    allow_unsafe_host_fs_tools: bool,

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

    /// Disable all SoL-Pi & Kagari RL modules (action_fusion, observation_pack, evidence_reducer, economic_compact, kagari_constitution, verify_edits).
    #[arg(long, default_value_t = false)]
    disable_sol_pi: bool,

    /// Disable Hybrid PTC (`run_code`) while keeping other Tier B plugins (skills, MCP, goal) enabled.
    #[arg(long, default_value_t = false)]
    no_hybrid_ptc: bool,

    /// Individually disable one or more plugins/tool groups (repeatable or comma-separated; run `dsh-rl plugins` to list IDs).
    #[arg(long = "disable-plugin", value_delimiter = ',')]
    disable_plugins: Vec<String>,

    /// Individually enable one or more plugins/tool groups (overrides coarse disable flags for additive ablations).
    #[arg(long = "enable-plugin", value_delimiter = ',')]
    enable_plugins: Vec<String>,

    /// Optional JSON file specifying per-plugin booleans (`{"subagent": false}` or `{"plugins": {...}}`).
    #[arg(long)]
    plugins_config: Option<PathBuf>,

    /// Disable streaming SSE (use non-streaming completions).
    #[arg(long, default_value_t = false)]
    no_stream: bool,

    /// Disable `logprobs: true` in completion requests.
    #[arg(long, default_value_t = false)]
    no_logprobs: bool,

    /// Request top-k alternative logprobs per token (e.g. `20` for MinT/OPD/TIS pipelines).
    #[arg(long, env = "DSH_RL_TOP_LOGPROBS")]
    top_logprobs: Option<u32>,

    /// Disable `return_token_ids: true` in completion requests.
    #[arg(long, default_value_t = false)]
    no_return_token_ids: bool,

    /// Optional reasoning effort string forwarded verbatim (e.g. `low`, `medium`, `high`, `max`).
    #[arg(long, env = "DSH_RL_REASONING_EFFORT")]
    reasoning_effort: Option<String>,

    /// Extra JSON object merged into every `/chat/completions` body (inline JSON or `@path/to/file.json`).
    #[arg(long, env = "DSH_RL_EXTRA_BODY")]
    extra_body: Option<String>,

    /// Model context window limit in tokens (used by `compaction` and `economic_compact`).
    #[arg(long, env = "DSH_RL_CONTEXT_WINDOW", default_value_t = 750_000)]
    context_window: u64,

    /// Token threshold triggering Agent Handoff rollover (default: 600000; alias `--compaction-trigger-tokens`).
    #[arg(
        long = "handoff-trigger-tokens",
        alias = "compaction-trigger-tokens",
        env = "DSH_RL_HANDOFF_TRIGGER_TOKENS",
        default_value_t = 600_000
    )]
    handoff_trigger_tokens: u64,

    /// Agent Handoff prompt strategy: `structured` (7-section anti-failure-mode brief), `no-dead-ends`, or `legacy-compact`.
    #[arg(long, env = "DSH_RL_HANDOFF_MODE", default_value = "structured")]
    handoff_mode: String,

    /// Token budget of verbatim recent conversation tail retained across each Agent Handoff
    /// (default: 160000, matching `dsh/ptc-v0.3`'s 16% tail on a 1M context window; `0` = legacy
    /// message-count only). Automatically clamped to `<= min(active_ctx, trigger) / 2`.
    #[arg(long, env = "DSH_RL_HANDOFF_RETAIN_TOKENS", default_value_t = 160_000)]
    handoff_retain_tokens: u64,

    /// Optional context-window fraction for retained recent tail when `--handoff-retain-tokens` is unset.
    #[arg(long, env = "DSH_RL_HANDOFF_RETAIN_RATIO")]
    handoff_retain_ratio: Option<f64>,

    /// Disable warm KV-cache prefix replay during the handoff summary call (use standalone flattened transcript instead).
    #[arg(long, env = "DSH_RL_NO_HANDOFF_CACHE_PRIORITY", default_value_t = false)]
    no_handoff_cache_priority: bool,

    /// Optional cumulative token-budget milestone ratio triggering adaptive O(N^2)-preventing
    /// handoffs (e.g. `0.25` triggers at 25%/50%/75% of `max_total_tokens` when active context
    /// exceeds `--handoff-adaptive-min-ctx-tokens`).
    #[arg(long, env = "DSH_RL_HANDOFF_ADAPTIVE_BUDGET_RATIO")]
    handoff_adaptive_budget_ratio: Option<f64>,

    /// Minimum active single-turn context tokens required before adaptive budget-slope handoff
    /// may fire (default: 55000).
    #[arg(long, env = "DSH_RL_HANDOFF_ADAPTIVE_MIN_CTX_TOKENS", default_value_t = 55_000)]
    handoff_adaptive_min_ctx_tokens: u64,

    /// Keep earlier-turn `reasoning_content` across new user turns instead of clearing it.
    #[arg(long, default_value_t = false)]
    no_clear_thinking_on_new_turn: bool,

    /// Total retry wait budget in seconds for transient upstream 408/429/5xx/network errors (excluded from active wall timeout).
    #[arg(long, env = "DSH_RL_UPSTREAM_WAIT_BUDGET_SEC", default_value_t = 3600)]
    upstream_wait_budget_sec: u64,

    /// Force direct connections bypassing HTTP_PROXY/HTTPS_PROXY (loopback & RFC1918 private endpoints bypass automatically).
    #[arg(long, env = "DSH_RL_NO_PROXY", default_value_t = false)]
    no_proxy: bool,

    /// Enable closed-book benchmark anti-cheat rules in `admission` (`git reflog/fsck/log --all`, `/tmp/setup_patch.diff`, `/app/.oracle`).
    #[arg(long, env = "DSH_RL_CLOSED_BOOK_MODE", default_value_t = false)]
    closed_book_mode: bool,

    /// Enable strict RL resource hygiene rules in `admission` (`xargs -P 0/16+`, unquoted `pip/uv install >=`).
    #[arg(long, env = "DSH_RL_STRICT_RL_HYGIENE", default_value_t = false)]
    strict_rl_hygiene: bool,

    /// Optional append-only JSONL path for SoL-Pi `EfficiencyLedger` telemetry.
    #[arg(long)]
    ledger_path: Option<PathBuf>,

    /// Constitution profile when `kagari_constitution` is enabled: `auto` (`kagari` for standard; disabled by default in pure PTC per Waves 5-8 `-6.82%` Non-D5 `p=0.0134` evidence), `kagari`, `kagari-ptc`, `rl`, `ptc`, or `minimal`.
    #[arg(long, env = "DSH_RL_CONSTITUTION_PROFILE", default_value = "auto")]
    constitution_profile: String,

    /// Opt-in: append mode-aware self-directed goal guidance to the constitution and ensure `goal` is enabled.
    #[arg(long, env = "DSH_RL_SELF_GOAL", default_value_t = false)]
    self_goal: bool,

    /// Constitution section IDs to omit (repeatable or comma-separated) for leave-one-section-out ablations.
    #[arg(long = "disable-constitution-section", value_delimiter = ',')]
    disable_constitution_sections: Vec<String>,

    /// Optional byte threshold above which `observation_pack` archives tool outputs (default: 24576 standard, 49152 pure PTC).
    #[arg(long, env = "DSH_RL_OBS_PACK_THRESHOLD_BYTES")]
    obs_pack_threshold_bytes: Option<usize>,

    /// Optional full-send count before `observation_pack` replaces archived outputs with placeholders (default: 6 standard, 8 pure PTC).
    #[arg(long, env = "DSH_RL_OBS_PACK_FULL_SENDS")]
    obs_pack_full_sends: Option<u32>,

    /// Optional character ceiling above which `spill_policy` truncates extreme tool outputs on write (default: 65536).
    #[arg(long, env = "DSH_RL_SPILL_THRESHOLD_CHARS")]
    spill_threshold_chars: Option<usize>,

    /// Opt-in: block local detached processes (`nohup`/`disown`/`setsid`) in `admission` (default: false).
    #[arg(long, env = "DSH_RL_BLOCK_DETACHED_PROCESS", default_value_t = false)]
    block_detached_process: bool,

    /// Programmatic Tool Calling mode: `off` (standard tools), `hybrid` (`run_code` + direct tools), or `pure` (`run_code`-only surface wrapping host tools).
    #[arg(long, env = "DSH_RL_PTC_MODE", default_value = "off")]
    ptc_mode: String,

    /// Programmatic Tool Calling runtime language: `ts` (official DSH 0.4.0 TypeScript via embedded V8 / Node) or `python` (container python3).
    #[arg(long, env = "DSH_RL_PTC_LANG", default_value = "ts")]
    ptc_lang: String,

    /// Enable prefix-shared read-only `ForkInspectorPlugin` on turn end (default ON in `--ptc-mode pure`, opt-in in standard mode).
    #[arg(long, env = "DSH_RL_FORK_INSPECTOR", default_value_t = false)]
    fork_inspector: bool,

    /// Disable `ForkInspectorPlugin` even when `--ptc-mode pure` is active.
    #[arg(long, env = "DSH_RL_NO_FORK_INSPECTOR", default_value_t = false)]
    no_fork_inspector: bool,

    /// Critic strictness mode for `ForkInspectorPlugin`: `blind` (clean-slate zero-parent-history adversarial verifier, default), `strict` (prefix-shared adversarial audit), or `fast` (0-tool fast-path).
    #[arg(long, env = "DSH_RL_FORK_INSPECTOR_MODE", default_value = "blind")]
    fork_inspector_mode: String,

    /// Optional separate model ID for heterogeneous `ForkInspectorPlugin` critic calls.
    #[arg(long, env = "DSH_RL_FORK_INSPECTOR_MODEL")]
    fork_inspector_model: Option<String>,

    /// Sampling temperature for `ForkInspectorPlugin` critic calls (default: 0.0).
    #[arg(long, env = "DSH_RL_FORK_INSPECTOR_TEMPERATURE", default_value_t = 0.0)]
    fork_inspector_temperature: f32,

    /// Maximum `REJECT` continuation rounds for `ForkInspectorPlugin` (default: 2).
    #[arg(long, env = "DSH_RL_FORK_INSPECTOR_MAX_REVIEWS", default_value_t = 2)]
    fork_inspector_max_reviews: u32,

    /// Minimum rollout steps before `ForkInspectorPlugin` triggers (default: 2 for blind deliverable/diff checks).
    #[arg(long, env = "DSH_RL_FORK_INSPECTOR_MIN_STEPS", default_value_t = 2)]
    fork_inspector_min_steps: u32,

    /// Maximum read-only tool rounds per `ForkInspectorPlugin` audit before mandatory final verdict turn (default: 10).
    #[arg(long, env = "DSH_RL_FORK_INSPECTOR_MAX_STEPS", default_value_t = 10)]
    fork_inspector_max_steps: u32,

    /// Opt-in: trigger `ForkInspectorPlugin` ONLY when exiting an active goal (`goal(complete)` or goal max-rounds); plain non-goal turns skip the verifier, and `REJECT` re-opens the goal.
    #[arg(long, env = "DSH_RL_FORK_INSPECTOR_GOAL_GATED", default_value_t = false)]
    fork_inspector_goal_gated: bool,

    /// Opt-in (Wave 15): enable safe 3-tier fuzzy fallback (line-trimmed + indent-normalized, unique match only) in `edit`.
    #[arg(long, env = "DSH_RL_EDIT_FUZZY", default_value_t = false)]
    edit_fuzzy: bool,

    /// Opt-in (Wave 15): append instant zero-LSP tree-sitter/JSON syntax diagnostics to `edit`/`write`/`apply_patch` on syntax errors.
    #[arg(long, env = "DSH_RL_EDIT_SYNTAX_CHECK", default_value_t = false)]
    edit_syntax_check: bool,

    /// Opt-in (Wave 15): file editing mode: `standard` (default) or `hashline` (OMP-style `LINE:HASH|` anchors in `read` + anchor range edits in `edit`).
    #[arg(long, env = "DSH_RL_EDIT_MODE", default_value = "standard")]
    edit_mode: String,

    /// Opt-in (Wave 15): enable clean-slate `StuckEscalationPlugin` root-cause diagnoser after repeated consecutive failures.
    #[arg(long, env = "DSH_RL_STUCK_ESCALATION", default_value_t = false)]
    stuck_escalation: bool,

    /// Consecutive failure threshold for `StuckEscalationPlugin` (default: 4).
    #[arg(long, env = "DSH_RL_STUCK_ESCALATION_THRESHOLD", default_value_t = 4)]
    stuck_escalation_threshold: u32,

    /// Maximum clean-slate diagnoses per rollout for `StuckEscalationPlugin` (default: 2).
    #[arg(long, env = "DSH_RL_STUCK_ESCALATION_MAX", default_value_t = 2)]
    stuck_escalation_max: u32,

    /// Optional separate model ID for `StuckEscalationPlugin` diagnoser calls.
    #[arg(long, env = "DSH_RL_STUCK_ESCALATION_MODEL")]
    stuck_escalation_model: Option<String>,

    /// Optional per-call Python execution timeout in milliseconds for `run_code` (default: 180000; paused during host tool calls).
    #[arg(long, env = "DSH_RL_PTC_TIMEOUT_MS")]
    ptc_timeout_ms: Option<u64>,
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

        /// Scratch directory for spill files, observation pack objects, and background job logs.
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

        /// Optional max output tokens per step (omitted by default so the endpoint uses its full output limit without artificial truncation).
        #[arg(long)]
        max_tokens: Option<u32>,

        /// Optional RNG seed.
        #[arg(long)]
        seed: Option<u64>,

        /// Maximum assistant steps per rollout.
        #[arg(long, default_value_t = 64)]
        max_steps: u32,

        /// Maximum active wall-clock duration in milliseconds (excludes upstream retry waits).
        #[arg(long, default_value_t = 600_000)]
        max_wall_ms: u64,

        /// Maximum cumulative tokens per rollout (0 = unlimited).
        #[arg(long, default_value_t = 0)]
        max_total_tokens: u64,

        /// Optional goal statement activating the headless GoalTurnGuard driver.
        #[arg(long)]
        goal: Option<String>,

        /// Maximum goal continuation rounds.
        #[arg(long, default_value_t = 3)]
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

        /// Optional max output tokens per step (omitted by default so the endpoint uses its full output limit without artificial truncation).
        #[arg(long)]
        max_tokens: Option<u32>,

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

        /// Optional max output tokens per step (omitted by default so the endpoint uses its full output limit without artificial truncation).
        #[arg(long)]
        max_tokens: Option<u32>,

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

    /// List all individually toggleable built-in tool groups, Tier A, Tier B, and SoL-Pi plugins (for RL ablations).
    Plugins {
        /// Emit machine-readable JSON catalog.
        #[arg(long, default_value_t = false)]
        json: bool,
    },
}

struct RuntimeBundle {
    runner: AgentRunner,
    builtin: BuiltinToolsHandles,
    tier_b: Option<TierBHandles>,
    ledger: EfficiencyLedger,
    scratch_dir: PathBuf,
    cleanup_scratch: bool,
}

impl RuntimeBundle {
    async fn shutdown(self) {
        if let Some(tb) = self.tier_b {
            tb.shutdown().await;
        }
        self.builtin.jobs.kill_all_sync();
        drop(self.builtin);
        if self.cleanup_scratch {
            let _ = tokio::fs::remove_dir_all(&self.scratch_dir).await;
        }
    }
}

fn spawn_signal_watcher() -> watch::Receiver<bool> {
    let (tx, rx) = watch::channel(false);
    tokio::spawn(async move {
        #[cfg(unix)]
        {
            use tokio::signal::unix::{SignalKind, signal};
            let mut sigterm = signal(SignalKind::terminate()).ok();
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {}
                _ = async {
                    if let Some(ref mut s) = sigterm {
                        s.recv().await;
                    } else {
                        std::future::pending::<()>().await;
                    }
                } => {}
            }
        }
        #[cfg(not(unix))]
        {
            let _ = tokio::signal::ctrl_c().await;
        }
        let _ = tx.send(true);
    });
    rx
}

fn parse_extra_body(spec: Option<&str>) -> Result<serde_json::Map<String, Value>> {
    let Some(raw) = spec.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(serde_json::Map::new());
    };
    let text = if let Some(path) = raw.strip_prefix('@') {
        std::fs::read_to_string(path)
            .with_context(|| format!("failed to read --extra-body file {:?}", path))?
    } else {
        raw.to_string()
    };
    let val: Value = serde_json::from_str(&text)
        .with_context(|| "invalid JSON object for --extra-body")?;
    let Some(map) = val.as_object() else {
        bail!("--extra-body must be a JSON object, got {val}");
    };
    Ok(map.clone())
}

fn build_client_options(endpoint: &SharedEndpointArgs) -> OpenAiCompatClientOptions {
    OpenAiCompatClientOptions {
        no_proxy: endpoint.no_proxy,
        retry: UpstreamRetryConfig {
            wait_budget: Duration::from_secs(endpoint.upstream_wait_budget_sec),
            ..UpstreamRetryConfig::default()
        },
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

/// Guard against running host-local filesystem tools (`search`, `code_structure`, `ptc`, `skills`,
/// `jobs`, `apply_patch`, `fs`) when `--backend docker:<container>` is selected from the host.
fn validate_backend_isolation(
    backend: &dyn ExecutionBackend,
    switches: &PluginSwitchSet,
    allow_unsafe: bool,
) -> Result<()> {
    if !backend.is_remote_isolated() || allow_unsafe {
        return Ok(());
    }
    let mut host_fs_plugins = Vec::new();
    if switches.fs {
        host_fs_plugins.push("fs");
    }
    if switches.apply_patch {
        host_fs_plugins.push("apply_patch");
    }
    if switches.search {
        host_fs_plugins.push("search");
    }
    if switches.jobs {
        host_fs_plugins.push("jobs");
    }
    if switches.code_structure {
        host_fs_plugins.push("code_structure");
    }
    if switches.ptc {
        host_fs_plugins.push("ptc");
    }
    if switches.skills {
        host_fs_plugins.push("skills");
    }
    if switches.action_fusion {
        host_fs_plugins.push("action_fusion");
    }
    if !host_fs_plugins.is_empty() {
        bail!(
            "refusing to run host-local tools [{}] with remote backend `{}` to prevent host filesystem breakout. \
             Recommended: mount the static musl `dsh-rl` binary inside the container and run with `--backend local` \
             (or disable those plugins / pass `--allow-unsafe-host-fs-tools` if intentional).",
            host_fs_plugins.join(", "),
            backend.name()
        );
    }
    Ok(())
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
    options: OpenAiCompatClientOptions,
}

impl LlmPool {
    fn new(options: OpenAiCompatClientOptions) -> Self {
        Self {
            clients: Arc::new(Mutex::new(HashMap::new())),
            options,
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
        let client: Arc<dyn LlmClient> = Arc::new(OpenAiCompatClient::new_with_options(
            base_url,
            api_key,
            self.options.clone(),
        )?);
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

fn is_auto_constitution(raw: &str) -> bool {
    let trimmed = raw.trim();
    trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto")
}

fn resolve_constitution_profile(raw: &str, ptc_mode: PtcMode) -> Result<ConstitutionProfile> {
    if is_auto_constitution(raw) {
        return Ok(if ptc_mode == PtcMode::Pure {
            ConstitutionProfile::KagariPtc
        } else {
            ConstitutionProfile::Kagari
        });
    }
    ConstitutionProfile::parse(raw)
}

fn resolve_fork_inspector(defaults: &SharedEndpointArgs, ptc_mode: PtcMode) -> bool {
    if defaults.no_fork_inspector {
        return false;
    }
    defaults.fork_inspector || ptc_mode == PtcMode::Pure
}

fn default_obs_pack_params(_ptc_mode: PtcMode) -> (usize, u32) {
    // 24 KiB / 6 full sends: captures 24-44 KiB exploration dumps while avoiding
    // over-folding active code edits (Waves 2-11: W2a +8.93% Non-D5 p=0.014).
    (24_576, 6)
}

fn resolve_adaptive_handoff_ratio(explicit: Option<f64>, ptc_mode: PtcMode) -> Option<f64> {
    match explicit {
        Some(v) if v <= 0.0 => None,
        Some(v) => Some(v),
        None if ptc_mode == PtcMode::Pure => Some(0.25),
        None => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_plugin_switches(
    defaults: &SharedEndpointArgs,
    enable_tier_a: Option<bool>,
    enable_tier_b: Option<bool>,
    enable_sol_pi: Option<bool>,
    hybrid_ptc: Option<bool>,
    rpc_plugins: &BTreeMap<String, bool>,
    rpc_disable: &[String],
    rpc_enable: &[String],
) -> Result<PluginSwitchSet> {
    let mut switches = PluginSwitchSet::default();
    let parsed_ptc_mode = PtcMode::parse(&defaults.ptc_mode)?;
    switches.apply_tier_flags(
        enable_tier_a.unwrap_or(!defaults.disable_tier_a),
        enable_tier_b.unwrap_or(!defaults.disable_tier_b),
        enable_sol_pi.unwrap_or(!defaults.disable_sol_pi),
        hybrid_ptc.or(defaults.no_hybrid_ptc.then_some(false)),
    );
    if parsed_ptc_mode != PtcMode::Off {
        switches.ptc = true;
    }
    // Empirically (Waves 5-10, N=2,298 Pure-PTC trials), static constitutions hurt
    // Pure-PTC Non-D5 pass rate by -6.50% (p=0.0063), while zero-LLM deterministic
    // DirtyEditGuard lifts Non-D5 to 60.71% (W11b) with 0 regressions.
    if parsed_ptc_mode == PtcMode::Pure {
        if !defaults.disable_tier_a && enable_tier_a.unwrap_or(true) {
            switches.dirty_edit_guard = true;
        }
        if is_auto_constitution(&defaults.constitution_profile) {
            switches.kagari_constitution = false;
        }
    }
    if defaults.self_goal || defaults.fork_inspector_goal_gated {
        switches.goal = true;
    }
    let file_map = load_plugins_config(defaults.plugins_config.as_deref())?;
    switches.apply_overrides(&file_map, &defaults.disable_plugins, &defaults.enable_plugins)?;
    switches.apply_overrides(rpc_plugins, rpc_disable, rpc_enable)?;
    Ok(switches)
}

fn attach_episode_metadata(
    metadata: Value,
    switches: &PluginSwitchSet,
    ledger: &EfficiencyLedger,
) -> Value {
    let ablation = json!({
        "active_plugins": switches.active_plugins(),
        "disabled_plugins": switches.disabled_plugins(),
    });
    let efficiency = ledger.summary_json();
    match metadata {
        Value::Null => json!({
            "ablation": ablation,
            "efficiency_ledger": efficiency,
        }),
        Value::Object(mut map) => {
            map.insert("ablation".to_string(), ablation);
            map.insert("efficiency_ledger".to_string(), efficiency);
            Value::Object(map)
        }
        other => json!({
            "user_metadata": other,
            "ablation": ablation,
            "efficiency_ledger": efficiency,
        }),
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
    handoff_trigger_tokens: Option<u64>,
    handoff_mode: HandoffMode,
    handoff_retain_tokens: Option<u64>,
    handoff_retain_ratio: Option<f64>,
    handoff_cache_priority: bool,
    handoff_adaptive_budget_ratio: Option<f64>,
    handoff_adaptive_min_ctx_tokens: u64,
    closed_book_mode: bool,
    strict_rl_hygiene: bool,
    block_detached_process: bool,
    obs_pack_threshold_bytes: Option<usize>,
    obs_pack_full_sends: Option<u32>,
    spill_threshold_chars: Option<usize>,
    ptc_mode: PtcMode,
    ptc_lang: PtcLang,
    ptc_timeout_ms: Option<u64>,
    enable_fork_inspector: bool,
    fork_inspector_mode: ForkInspectorMode,
    fork_inspector_model: Option<String>,
    fork_inspector_temperature: f32,
    fork_inspector_max_reviews: u32,
    fork_inspector_min_steps: u32,
    fork_inspector_max_steps: u32,
    fork_inspector_goal_gated: bool,
    edit_fuzzy: bool,
    edit_syntax_check: bool,
    edit_hashline: bool,
    enable_stuck_escalation: bool,
    stuck_escalation_threshold: u32,
    stuck_escalation_max: u32,
    stuck_escalation_model: Option<String>,
    constitution: ConstitutionConfig,
    ledger_path: Option<PathBuf>,
    scratch_dir: PathBuf,
    cleanup_scratch: bool,
    snapshot_base_url: Option<String>,
    snapshot_api_key: Option<String>,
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
        edit_fuzzy,
        edit_syntax_check,
        edit_hashline,
    };
    let builtin = register_builtin_tools_with_config(&mut registry, &builtin_cfg);

    // Register SoL-Pi modules first so `evidence_reducer` precedes `observation_pack`
    // and `economic_compact` provides its controller to `CompactionPlugin`.
    let mut sol_pi_cfg = SolPiConfig::default();
    sol_pi_cfg.ledger.path = ledger_path;
    let self_goal_enabled = constitution.enable_self_goal;
    let mut effective_constitution = constitution;
    effective_constitution.ptc_mode = ptc_mode == PtcMode::Pure;
    // When `goal` plugin is enabled, `GoalPromptSection` renders mode-accurate `<self_goal_protocol>`
    // independently of `kagari_constitution` (so self-goal works even when constitution is OFF).
    if switches.goal && self_goal_enabled {
        effective_constitution.enable_self_goal = false;
    }
    if effective_constitution.profile.is_ptc_syntax() && ptc_mode == PtcMode::Off {
        tracing::warn!(
            "PTC constitution requested with ptc_mode=off; falling back to `rl` constitution profile"
        );
        effective_constitution.profile = ConstitutionProfile::Rl;
    }
    sol_pi_cfg.constitution = effective_constitution;
    sol_pi_cfg.observation_pack.recall_hint_ptc = ptc_mode == PtcMode::Pure;
    let (default_obs_bytes, default_obs_sends) = default_obs_pack_params(ptc_mode);
    sol_pi_cfg.observation_pack.threshold_bytes =
        obs_pack_threshold_bytes.unwrap_or(default_obs_bytes);
    sol_pi_cfg.observation_pack.full_sends = obs_pack_full_sends.unwrap_or(default_obs_sends);
    switches.apply_to_sol_pi(&mut sol_pi_cfg);
    let jobs_handle = builtin.jobs.clone();
    let running_jobs = Arc::new(move || {
        jobs_handle
            .list()
            .into_iter()
            .filter(|j| j.status == JobStatus::Running)
            .map(|j| format!("{}: {}", j.job_id, j.command_preview))
            .collect::<Vec<_>>()
    });
    let sol_pi_handles = register_sol_pi_with_jobs(
        &mut registry,
        registry_handle.clone(),
        sol_pi_cfg,
        Some(running_jobs),
    );

    let mut ta_cfg = TierAConfig::default();
    ta_cfg.admission.closed_book_mode = closed_book_mode;
    ta_cfg.admission.strict_rl_hygiene = strict_rl_hygiene;
    ta_cfg.admission.block_detached_process = block_detached_process;
    if let Some(n) = spill_threshold_chars {
        ta_cfg.spill_policy.max_inline_chars = n;
    }
    ta_cfg.compaction.trigger_tokens = handoff_trigger_tokens;
    ta_cfg.compaction.mode = handoff_mode;
    ta_cfg.compaction.retain_recent_tokens = handoff_retain_tokens;
    ta_cfg.compaction.retain_ratio = handoff_retain_ratio;
    ta_cfg.compaction.cache_priority = handoff_cache_priority;
    ta_cfg.compaction.adaptive_budget_ratio =
        resolve_adaptive_handoff_ratio(handoff_adaptive_budget_ratio, ptc_mode);
    ta_cfg.compaction.adaptive_min_context_tokens = handoff_adaptive_min_ctx_tokens;
    switches.apply_to_tier_a(&mut ta_cfg);
    let turn_snapshot_cfg = if ta_cfg.enable_turn_snapshot {
        ta_cfg.enable_turn_snapshot = false;
        Some(ta_cfg.turn_snapshot.clone())
    } else {
        None
    };
    let todos = builtin.todos.clone();
    let todo_provider = Arc::new(move || todos.snapshot_lines());
    register_tier_a_with_economic_gate(
        &mut registry,
        registry_handle.clone(),
        ta_cfg,
        Some(todo_provider),
        sol_pi_handles.economic_controller,
    );

    let mut tb_cfg = TierBConfig {
        mcp_servers,
        ptc_mode,
        ptc_lang,
        ..Default::default()
    };
    if let Some(ms) = ptc_timeout_ms {
        tb_cfg.ptc.timeout_ms = ms;
    }
    tb_cfg.skills.roots = skill_roots;
    tb_cfg.goal.initial_goal = goal;
    tb_cfg.goal.max_rounds = goal_max_rounds;
    tb_cfg.goal.ptc_mode = ptc_mode == PtcMode::Pure;
    tb_cfg.goal.ptc_ts_syntax = ptc_mode == PtcMode::Pure && ptc_lang == PtcLang::Ts;
    tb_cfg.goal.self_goal_prompt = self_goal_enabled;
    tb_cfg.goal.goal_gated_audit = enable_fork_inspector && fork_inspector_goal_gated;
    tb_cfg.enable_fork_inspector = enable_fork_inspector;
    tb_cfg.fork_inspector.mode = fork_inspector_mode;
    tb_cfg.fork_inspector.inspector_model = fork_inspector_model;
    tb_cfg.fork_inspector.temperature = fork_inspector_temperature;
    tb_cfg.fork_inspector.max_reviews = fork_inspector_max_reviews;
    tb_cfg.fork_inspector.min_steps = fork_inspector_min_steps;
    tb_cfg.fork_inspector.max_inspector_steps = fork_inspector_max_steps;
    tb_cfg.fork_inspector.goal_gated = fork_inspector_goal_gated;
    tb_cfg.enable_stuck_escalation = enable_stuck_escalation;
    tb_cfg.stuck_escalation.failure_threshold = stuck_escalation_threshold;
    tb_cfg.stuck_escalation.max_escalations = stuck_escalation_max;
    tb_cfg.stuck_escalation.diagnoser_model = stuck_escalation_model;
    switches.apply_to_tier_b(&mut tb_cfg);
    let tier_b = Some(register_tier_b(&mut registry, registry_handle.clone(), tb_cfg).await?);

    // Register turn_snapshot strictly AFTER all Tier A & Tier B pre_step hooks (including
    // StuckEscalationPlugin) so snapshots capture final pre-LLM state and never fire on early stop.
    // Endpoint credentials stay isolated inside TurnSnapshotConfig (never exposed to ToolContext.env).
    if let Some(mut ts_cfg) = turn_snapshot_cfg {
        if ts_cfg.base_url.as_deref().map(str::trim).unwrap_or("").is_empty() {
            ts_cfg.base_url = snapshot_base_url.filter(|s| !s.trim().is_empty());
        }
        if ts_cfg.api_key.as_deref().map(str::trim).unwrap_or("").is_empty() {
            ts_cfg.api_key = snapshot_api_key.filter(|s| !s.trim().is_empty());
        }
        registry.register_pre_step(Arc::new(rl_plugins::TurnSnapshotPlugin::new(ts_cfg)));
    }

    let registry = Arc::new(registry);
    registry_handle.bind(&registry);
    let runner = AgentRunner::new(llm, backend, registry);

    Ok(RuntimeBundle {
        runner,
        builtin,
        tier_b,
        ledger: sol_pi_handles.ledger,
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
    reasoning_effort: Option<String>,
    #[serde(default)]
    extra_body: serde_json::Map<String, Value>,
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
    top_logprobs: Option<u32>,
    #[serde(default)]
    return_token_ids: Option<bool>,
    #[serde(default)]
    context_window: Option<u64>,
    #[serde(default)]
    compaction_trigger_tokens: Option<u64>,
    #[serde(default)]
    clear_thinking_on_new_turn: Option<bool>,
    #[serde(default)]
    enable_tier_a: Option<bool>,
    #[serde(default)]
    enable_tier_b: Option<bool>,
    #[serde(default)]
    enable_sol_pi: Option<bool>,
    #[serde(default)]
    hybrid_ptc: Option<bool>,
    #[serde(default)]
    closed_book_mode: Option<bool>,
    #[serde(default)]
    strict_rl_hygiene: Option<bool>,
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
                let base_url = params.base_url.as_deref().unwrap_or(&defaults.base_url);
                let api_key = params.api_key.as_deref().unwrap_or(&defaults.api_key);
                let model = params.model.clone().unwrap_or_else(|| defaults.model.clone());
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
                    params.enable_sol_pi,
                    params.hybrid_ptc,
                    &params.plugins,
                    &params.disable_plugins,
                    &params.enable_plugins,
                )?;
                validate_backend_isolation(
                    backend.as_ref(),
                    &switches,
                    defaults.allow_unsafe_host_fs_tools,
                )?;

                let mut extra_body = parse_extra_body(defaults.extra_body.as_deref())?;
                for (k, v) in params.extra_body {
                    extra_body.insert(k, v);
                }

                let parsed_ptc_mode = PtcMode::parse(&defaults.ptc_mode)?;
                let parsed_ptc_lang = PtcLang::parse(&defaults.ptc_lang)?;
                let parsed_handoff_mode = HandoffMode::parse(&defaults.handoff_mode)?;
                let parsed_fi_mode = ForkInspectorMode::parse(&defaults.fork_inspector_mode)?;
                let bundle = build_episode_runtime(
                    llm,
                    backend,
                    &switches,
                    skill_roots,
                    default_mcp,
                    params.goal,
                    params.goal_max_rounds.unwrap_or(3),
                    Some(
                        params
                            .compaction_trigger_tokens
                            .unwrap_or(defaults.handoff_trigger_tokens),
                    ),
                    parsed_handoff_mode,
                    if defaults.handoff_retain_ratio.is_some()
                        && defaults.handoff_retain_tokens == 160_000
                    {
                        None
                    } else {
                        Some(defaults.handoff_retain_tokens)
                    },
                    defaults.handoff_retain_ratio,
                    !defaults.no_handoff_cache_priority,
                    defaults.handoff_adaptive_budget_ratio,
                    defaults.handoff_adaptive_min_ctx_tokens,
                    params.closed_book_mode.unwrap_or(defaults.closed_book_mode),
                    params.strict_rl_hygiene.unwrap_or(defaults.strict_rl_hygiene),
                    defaults.block_detached_process,
                    defaults.obs_pack_threshold_bytes,
                    defaults.obs_pack_full_sends,
                    defaults.spill_threshold_chars,
                    parsed_ptc_mode,
                    parsed_ptc_lang,
                    defaults.ptc_timeout_ms,
                    resolve_fork_inspector(defaults, parsed_ptc_mode),
                    parsed_fi_mode,
                    defaults.fork_inspector_model.clone(),
                    defaults.fork_inspector_temperature,
                    defaults.fork_inspector_max_reviews,
                    defaults.fork_inspector_min_steps,
                    defaults.fork_inspector_max_steps,
                    defaults.fork_inspector_goal_gated,
                    defaults.edit_fuzzy,
                    defaults.edit_syntax_check,
                    defaults.edit_mode.eq_ignore_ascii_case("hashline"),
                    defaults.stuck_escalation,
                    defaults.stuck_escalation_threshold,
                    defaults.stuck_escalation_max,
                    defaults.stuck_escalation_model.clone(),
                    ConstitutionConfig {
                        profile: resolve_constitution_profile(
                            &defaults.constitution_profile,
                            parsed_ptc_mode,
                        )?,
                        disabled_sections: defaults.disable_constitution_sections.clone(),
                        enable_self_goal: defaults.self_goal,
                        ptc_mode: parsed_ptc_mode == PtcMode::Pure,
                    },
                    defaults.ledger_path.clone(),
                    scratch_dir.clone(),
                    true,
                    Some(base_url.to_string()),
                    Some(api_key.to_string()),
                )
                .await?;

                let user_meta = params.metadata;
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
                    max_tokens: params.max_tokens,
                    seed: params.seed,
                    reasoning_effort: params
                        .reasoning_effort
                        .or_else(|| defaults.reasoning_effort.clone()),
                    stream: params.stream.unwrap_or(!defaults.no_stream),
                    logprobs: params.logprobs.unwrap_or(!defaults.no_logprobs),
                    top_logprobs: params.top_logprobs.or(defaults.top_logprobs),
                    return_token_ids: params
                        .return_token_ids
                        .unwrap_or(!defaults.no_return_token_ids),
                    context_window: params.context_window.unwrap_or(defaults.context_window),
                    clear_thinking_on_new_turn: params
                        .clear_thinking_on_new_turn
                        .unwrap_or(!defaults.no_clear_thinking_on_new_turn),
                    budget: RolloutBudget {
                        max_steps: params.max_steps.unwrap_or(64),
                        max_total_tokens: params.max_total_tokens.unwrap_or(0),
                        max_wall_ms: params.max_wall_ms.unwrap_or(600_000),
                        max_parallel_tool_calls: 16,
                    },
                    session_log_path: params.session_log_path,
                    delegation_depth: 0,
                    max_delegation_depth: 2,
                    env: params.env,
                    extra_body,
                    metadata: Value::Null,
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

                let ledger = bundle.ledger.clone();
                bundle.shutdown().await;
                let mut traj = traj_res?;
                traj.metadata = attach_episode_metadata(user_meta, &switches, &ledger);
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
                    && let Ok(parsed) = serde_json::from_value::<TokenUsage>(u.clone())
                {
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
                    && let Ok(parsed) = serde_json::from_value::<RolloutStopReason>(sr.clone())
                {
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
            let llm: Arc<dyn LlmClient> = Arc::new(OpenAiCompatClient::new_with_options(
                &endpoint.base_url,
                &endpoint.api_key,
                build_client_options(&endpoint),
            )?);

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
                None,
                &BTreeMap::new(),
                &[],
                &[],
            )?;
            validate_backend_isolation(
                backend.as_ref(),
                &switches,
                endpoint.allow_unsafe_host_fs_tools,
            )?;
            let extra_body = parse_extra_body(endpoint.extra_body.as_deref())?;
            let cancel_rx = spawn_signal_watcher();

            let parsed_ptc_mode = PtcMode::parse(&endpoint.ptc_mode)?;
            let parsed_ptc_lang = PtcLang::parse(&endpoint.ptc_lang)?;
            let parsed_handoff_mode = HandoffMode::parse(&endpoint.handoff_mode)?;
            let parsed_fi_mode = ForkInspectorMode::parse(&endpoint.fork_inspector_mode)?;
            let enable_fork_inspector = resolve_fork_inspector(&endpoint, parsed_ptc_mode);
            let bundle = build_episode_runtime(
                llm,
                backend,
                &switches,
                endpoint.skill_roots,
                mcp_servers,
                goal,
                goal_max_rounds,
                Some(endpoint.handoff_trigger_tokens),
                parsed_handoff_mode,
                if endpoint.handoff_retain_ratio.is_some()
                    && endpoint.handoff_retain_tokens == 160_000
                {
                    None
                } else {
                    Some(endpoint.handoff_retain_tokens)
                },
                endpoint.handoff_retain_ratio,
                !endpoint.no_handoff_cache_priority,
                endpoint.handoff_adaptive_budget_ratio,
                endpoint.handoff_adaptive_min_ctx_tokens,
                endpoint.closed_book_mode,
                endpoint.strict_rl_hygiene,
                endpoint.block_detached_process,
                endpoint.obs_pack_threshold_bytes,
                endpoint.obs_pack_full_sends,
                endpoint.spill_threshold_chars,
                parsed_ptc_mode,
                parsed_ptc_lang,
                endpoint.ptc_timeout_ms,
                enable_fork_inspector,
                parsed_fi_mode,
                endpoint.fork_inspector_model,
                endpoint.fork_inspector_temperature,
                endpoint.fork_inspector_max_reviews,
                endpoint.fork_inspector_min_steps,
                endpoint.fork_inspector_max_steps,
                endpoint.fork_inspector_goal_gated,
                endpoint.edit_fuzzy,
                endpoint.edit_syntax_check,
                endpoint.edit_mode.eq_ignore_ascii_case("hashline"),
                endpoint.stuck_escalation,
                endpoint.stuck_escalation_threshold,
                endpoint.stuck_escalation_max,
                endpoint.stuck_escalation_model,
                ConstitutionConfig {
                    profile: resolve_constitution_profile(
                        &endpoint.constitution_profile,
                        parsed_ptc_mode,
                    )?,
                    disabled_sections: endpoint.disable_constitution_sections.clone(),
                    enable_self_goal: endpoint.self_goal,
                    ptc_mode: parsed_ptc_mode == PtcMode::Pure,
                },
                endpoint.ledger_path,
                scratch.clone(),
                cleanup_scratch,
                Some(endpoint.base_url.clone()),
                Some(endpoint.api_key.clone()),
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
                max_tokens,
                seed,
                reasoning_effort: endpoint.reasoning_effort,
                stream: !endpoint.no_stream,
                logprobs: !endpoint.no_logprobs,
                top_logprobs: endpoint.top_logprobs,
                return_token_ids: !endpoint.no_return_token_ids,
                context_window: endpoint.context_window,
                clear_thinking_on_new_turn: !endpoint.no_clear_thinking_on_new_turn,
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
                extra_body,
                metadata: Value::Null,
            };

            let traj_res = bundle
                .runner
                .run_cancellable(cfg, &prompt_text, cancel_rx)
                .await;
            let ledger = bundle.ledger.clone();
            bundle.shutdown().await;
            let mut traj = traj_res?;
            traj.metadata = attach_episode_metadata(Value::Null, &switches, &ledger);

            let serialized = serde_json::to_string_pretty(&traj)?;
            if let Some(out_path) = verl_out {
                if let Some(parent) = out_path.parent()
                    && !parent.as_os_str().is_empty()
                {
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
            max_tokens,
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
                && !parent.as_os_str().is_empty()
            {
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
            let base_extra_body = parse_extra_body(endpoint.extra_body.as_deref())?;
            let llm: Arc<dyn LlmClient> = Arc::new(OpenAiCompatClient::new_with_options(
                &endpoint.base_url,
                &endpoint.api_key,
                build_client_options(&endpoint),
            )?);
            let sem = Arc::new(Semaphore::new(concurrency.max(1)));
            let ep = Arc::new(endpoint);
            let cancel_rx = spawn_signal_watcher();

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
                let mut extra_body = base_extra_body.clone();
                for (k, v) in item.extra_body {
                    extra_body.insert(k, v);
                }
                let cancel = cancel_rx.clone();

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
                        None,
                        &item.plugins,
                        &item.disable_plugins,
                        &item.enable_plugins,
                    )?;
                    validate_backend_isolation(
                        backend.as_ref(),
                        &switches,
                        ep.allow_unsafe_host_fs_tools,
                    )?;
                    let parsed_ptc_mode = PtcMode::parse(&ep.ptc_mode)?;
                    let parsed_ptc_lang = PtcLang::parse(&ep.ptc_lang)?;
                    let parsed_handoff_mode = HandoffMode::parse(&ep.handoff_mode)?;
                    let parsed_fi_mode = ForkInspectorMode::parse(&ep.fork_inspector_mode)?;
                    let bundle = build_episode_runtime(
                        llm,
                        backend,
                        &switches,
                        ep.skill_roots.clone(),
                        mcp,
                        item.goal,
                        8,
                        Some(ep.handoff_trigger_tokens),
                        parsed_handoff_mode,
                        if ep.handoff_retain_ratio.is_some() && ep.handoff_retain_tokens == 160_000 {
                            None
                        } else {
                            Some(ep.handoff_retain_tokens)
                        },
                        ep.handoff_retain_ratio,
                        !ep.no_handoff_cache_priority,
                        ep.handoff_adaptive_budget_ratio,
                        ep.handoff_adaptive_min_ctx_tokens,
                        ep.closed_book_mode,
                        ep.strict_rl_hygiene,
                        ep.block_detached_process,
                        ep.obs_pack_threshold_bytes,
                        ep.obs_pack_full_sends,
                        ep.spill_threshold_chars,
                        parsed_ptc_mode,
                        parsed_ptc_lang,
                        ep.ptc_timeout_ms,
                        resolve_fork_inspector(&ep, parsed_ptc_mode),
                        parsed_fi_mode,
                        ep.fork_inspector_model.clone(),
                        ep.fork_inspector_temperature,
                        ep.fork_inspector_max_reviews,
                        ep.fork_inspector_min_steps,
                        ep.fork_inspector_max_steps,
                        ep.fork_inspector_goal_gated,
                        ep.edit_fuzzy,
                        ep.edit_syntax_check,
                        ep.edit_mode.eq_ignore_ascii_case("hashline"),
                        ep.stuck_escalation,
                        ep.stuck_escalation_threshold,
                        ep.stuck_escalation_max,
                        ep.stuck_escalation_model.clone(),
                        ConstitutionConfig {
                            profile: resolve_constitution_profile(
                                &ep.constitution_profile,
                                parsed_ptc_mode,
                            )?,
                            disabled_sections: ep.disable_constitution_sections.clone(),
                            enable_self_goal: ep.self_goal,
                            ptc_mode: parsed_ptc_mode == PtcMode::Pure,
                        },
                        ep.ledger_path.clone(),
                        scratch.clone(),
                        true,
                        Some(ep.base_url.clone()),
                        Some(ep.api_key.clone()),
                    )
                    .await?;

                    let user_meta = item.metadata;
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
                        max_tokens,
                        seed: item.seed,
                        reasoning_effort: item
                            .reasoning_effort
                            .or_else(|| ep.reasoning_effort.clone()),
                        stream: !ep.no_stream,
                        logprobs: !ep.no_logprobs,
                        top_logprobs: ep.top_logprobs,
                        return_token_ids: !ep.no_return_token_ids,
                        context_window: ep.context_window,
                        clear_thinking_on_new_turn: !ep.no_clear_thinking_on_new_turn,
                        budget: RolloutBudget {
                            max_steps,
                            ..Default::default()
                        },
                        session_log_path,
                        delegation_depth: 0,
                        max_delegation_depth: 2,
                        env: HashMap::new(),
                        extra_body,
                        metadata: Value::Null,
                    };

                    let res = bundle.runner.run_cancellable(cfg, &item.prompt, cancel).await;
                    let ledger = bundle.ledger.clone();
                    bundle.shutdown().await;
                    let mut traj = res?;
                    traj.metadata = attach_episode_metadata(user_meta, &switches, &ledger);
                    let line = serde_json::to_string(&traj)?;
                    let mut f = out_f.lock().unwrap();
                    writeln!(f, "{line}")?;
                    f.flush()?;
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
            max_tokens,
            max_steps,
        } => {
            if let Some(p) = output.parent()
                && !p.as_os_str().is_empty()
            {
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
            let extra_body = parse_extra_body(endpoint.extra_body.as_deref())?;
            let llm: Arc<dyn LlmClient> = Arc::new(OpenAiCompatClient::new_with_options(
                &endpoint.base_url,
                &endpoint.api_key,
                build_client_options(&endpoint),
            )?);
            let ep = Arc::new(endpoint);
            let cancel_rx = spawn_signal_watcher();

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
                let extra = extra_body.clone();
                let cancel = cancel_rx.clone();

                handles.push(tokio::spawn(async move {
                    let session_id = format!("fork-{branch_idx}-{}", uuid::Uuid::new_v4());
                    let scratch = default_ephemeral_scratch(&session_id);
                    let session_log_path = sdir
                        .as_ref()
                        .map(|d| d.join(format!("{session_id}.v4.jsonl.zstd")));

                    let switches = resolve_plugin_switches(
                        &ep,
                        None,
                        None,
                        None,
                        None,
                        &BTreeMap::new(),
                        &[],
                        &[],
                    )?;
                    validate_backend_isolation(
                        backend.as_ref(),
                        &switches,
                        ep.allow_unsafe_host_fs_tools,
                    )?;
                    let parsed_ptc_mode = PtcMode::parse(&ep.ptc_mode)?;
                    let parsed_ptc_lang = PtcLang::parse(&ep.ptc_lang)?;
                    let parsed_handoff_mode = HandoffMode::parse(&ep.handoff_mode)?;
                    let parsed_fi_mode = ForkInspectorMode::parse(&ep.fork_inspector_mode)?;
                    let bundle = build_episode_runtime(
                        llm,
                        backend,
                        &switches,
                        ep.skill_roots.clone(),
                        mcp,
                        None,
                        8,
                        Some(ep.handoff_trigger_tokens),
                        parsed_handoff_mode,
                        if ep.handoff_retain_ratio.is_some() && ep.handoff_retain_tokens == 160_000 {
                            None
                        } else {
                            Some(ep.handoff_retain_tokens)
                        },
                        ep.handoff_retain_ratio,
                        !ep.no_handoff_cache_priority,
                        ep.handoff_adaptive_budget_ratio,
                        ep.handoff_adaptive_min_ctx_tokens,
                        ep.closed_book_mode,
                        ep.strict_rl_hygiene,
                        ep.block_detached_process,
                        ep.obs_pack_threshold_bytes,
                        ep.obs_pack_full_sends,
                        ep.spill_threshold_chars,
                        parsed_ptc_mode,
                        parsed_ptc_lang,
                        ep.ptc_timeout_ms,
                        resolve_fork_inspector(&ep, parsed_ptc_mode),
                        parsed_fi_mode,
                        ep.fork_inspector_model.clone(),
                        ep.fork_inspector_temperature,
                        ep.fork_inspector_max_reviews,
                        ep.fork_inspector_min_steps,
                        ep.fork_inspector_max_steps,
                        ep.fork_inspector_goal_gated,
                        ep.edit_fuzzy,
                        ep.edit_syntax_check,
                        ep.edit_mode.eq_ignore_ascii_case("hashline"),
                        ep.stuck_escalation,
                        ep.stuck_escalation_threshold,
                        ep.stuck_escalation_max,
                        ep.stuck_escalation_model.clone(),
                        ConstitutionConfig {
                            profile: resolve_constitution_profile(
                                &ep.constitution_profile,
                                parsed_ptc_mode,
                            )?,
                            disabled_sections: ep.disable_constitution_sections.clone(),
                            enable_self_goal: ep.self_goal,
                            ptc_mode: parsed_ptc_mode == PtcMode::Pure,
                        },
                        ep.ledger_path.clone(),
                        scratch.clone(),
                        true,
                        Some(ep.base_url.clone()),
                        Some(ep.api_key.clone()),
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
                        max_tokens,
                        seed: None,
                        reasoning_effort: ep.reasoning_effort.clone(),
                        stream: !ep.no_stream,
                        logprobs: !ep.no_logprobs,
                        top_logprobs: ep.top_logprobs,
                        return_token_ids: !ep.no_return_token_ids,
                        context_window: ep.context_window,
                        clear_thinking_on_new_turn: !ep.no_clear_thinking_on_new_turn,
                        budget: RolloutBudget {
                            max_steps,
                            ..Default::default()
                        },
                        session_log_path,
                        delegation_depth: 0,
                        max_delegation_depth: 2,
                        env: HashMap::new(),
                        extra_body: extra,
                        metadata: Value::Null,
                    };

                    let res = bundle
                        .runner
                        .fork_and_run_cancellable(&parent_path, at_seq, cfg, cont.as_deref(), cancel)
                        .await;
                    let ledger = bundle.ledger.clone();
                    bundle.shutdown().await;
                    let mut traj = res?;
                    traj.metadata = attach_episode_metadata(
                        json!({ "branch_index": branch_idx, "fork_seq": at_seq }),
                        &switches,
                        &ledger,
                    );
                    let line = serde_json::to_string(&traj)?;
                    let mut f = out_f.lock().unwrap();
                    writeln!(f, "{line}")?;
                    f.flush()?;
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
            let pool = LlmPool::new(build_client_options(&endpoint));
            let defaults = Arc::new(endpoint);

            if let Some(sock_path) = socket {
                #[cfg(unix)]
                {
                    if sock_path.exists() {
                        let _ = std::fs::remove_file(&sock_path);
                    }
                    if let Some(parent) = sock_path.parent()
                        && !parent.as_os_str().is_empty()
                    {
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
                    "{:<20} {:<8} {:<7} {:<36} DESCRIPTION",
                    "PLUGIN ID", "TIER", "DEFAULT", "TOOLS / HOOKS"
                );
                for desc in PLUGIN_CATALOG {
                    let mut surface: Vec<String> =
                        desc.tools.iter().map(|t| (*t).to_string()).collect();
                    for h in desc.hooks {
                        surface.push(format!("hook:{h}"));
                    }
                    println!(
                        "{:<20} {:<8} {:<7} {:<36} {}",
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

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_cli_args(extra: &[&str]) -> SharedEndpointArgs {
        let mut argv = vec!["dsh-rl", "run", "--prompt", "hi"];
        argv.extend_from_slice(extra);
        let cli = Cli::try_parse_from(argv).expect("cli should parse");
        match cli.command {
            Commands::Run { endpoint, .. } => endpoint,
            _ => unreachable!(),
        }
    }

    #[test]
    fn pure_ptc_defaults_match_wave11_structural_champion() {
        let ep = sample_cli_args(&["--ptc-mode", "pure"]);
        let mode = PtcMode::parse(&ep.ptc_mode).unwrap();
        assert_eq!(mode, PtcMode::Pure);
        assert_eq!(PtcLang::parse(&ep.ptc_lang).unwrap(), PtcLang::Ts);
        assert_eq!(
            ForkInspectorMode::parse(&ep.fork_inspector_mode).unwrap(),
            ForkInspectorMode::Blind
        );
        assert_eq!(ep.handoff_trigger_tokens, 600_000);
        assert_eq!(
            resolve_adaptive_handoff_ratio(ep.handoff_adaptive_budget_ratio, mode),
            Some(0.25)
        );
        let switches = resolve_plugin_switches(
            &ep,
            None,
            None,
            None,
            None,
            &BTreeMap::new(),
            &[],
            &[],
        )
        .unwrap();
        assert!(switches.ptc);
        assert!(switches.dirty_edit_guard);
        assert!(
            !switches.kagari_constitution,
            "pure PTC auto profile must disable static constitution by default"
        );
        assert!(resolve_fork_inspector(&ep, mode));
        assert_eq!(default_obs_pack_params(mode), (24_576, 6));
    }

    #[test]
    fn pure_ptc_explicit_overrides_work() {
        let ep = sample_cli_args(&[
            "--ptc-mode",
            "pure",
            "--constitution-profile",
            "kagari-ptc",
            "--no-fork-inspector",
        ]);
        let mode = PtcMode::parse(&ep.ptc_mode).unwrap();
        let switches = resolve_plugin_switches(
            &ep,
            None,
            None,
            None,
            None,
            &BTreeMap::new(),
            &[],
            &[],
        )
        .unwrap();
        assert!(switches.kagari_constitution);
        assert!(!resolve_fork_inspector(&ep, mode));
    }

    #[test]
    fn standard_mode_defaults_preserve_w5d_champion() {
        let ep = sample_cli_args(&[]);
        let mode = PtcMode::parse(&ep.ptc_mode).unwrap();
        assert_eq!(mode, PtcMode::Off);
        let switches = resolve_plugin_switches(
            &ep,
            None,
            None,
            None,
            None,
            &BTreeMap::new(),
            &[],
            &[],
        )
        .unwrap();
        assert!(switches.kagari_constitution);
        assert!(!resolve_fork_inspector(&ep, mode));
        assert_eq!(default_obs_pack_params(mode), (24_576, 6));
    }
}
