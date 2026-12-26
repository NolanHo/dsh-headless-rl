//! Built-in Kagari engineering constitutions (`PromptSection`), `verify_edits`
//! verification-first turn guard (`PostToolHook` + `TurnGuard`), and `exit_guard`
//! running-job exit guard (`TurnGuard`).

use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, Mutex};

use anyhow::{Result, bail};
use async_trait::async_trait;
use rl_core::{PostToolHook, PromptSection, ToolContext, TurnGuard, TurnGuardDecision};
use rl_protocol::{ChatMessage, ToolCall, ToolResult};
use serde::{Deserialize, Serialize};

use super::action_fusion::THEN_RUN_SUCCEEDED;

/// Selectable built-in constitution profile for systematic prompt ablations.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConstitutionProfile {
    /// Compact (< 4 KiB) headless RL engineering constitution (`rl`).
    #[default]
    Rl,
    /// Pure-PTC-native engineering constitution aligned with `run_code` / `tools.<name>(...)` (`ptc`).
    Ptc,
    /// Production `dsh-kagari` single-layer operating constitution (`kagari`).
    Kagari,
    /// Mode-agnostic 7-section `kagari` persistence & evidence-honesty core adapted for Pure-PTC (`kagari-ptc`).
    KagariPtc,
    /// Failure-driven domain-agnostic abstract engineering principles mined from empirical rollout failures (`failure-abstract`, ~1 KiB).
    FailureAbstract,
    /// Ultra-concise 5-bullet core engineering discipline (`minimal`, ~500 B).
    Minimal,
}

impl ConstitutionProfile {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "rl" | "kagari_rl" | "kagari-rl" => Ok(Self::Rl),
            "ptc" | "pure_ptc" | "pure-ptc" => Ok(Self::Ptc),
            "kagari" | "prod" | "production" | "full" => Ok(Self::Kagari),
            "kagari_ptc" | "kagari-ptc" => Ok(Self::KagariPtc),
            "failure_abstract" | "failure-abstract" | "abstract" => Ok(Self::FailureAbstract),
            "minimal" | "min" | "short" => Ok(Self::Minimal),
            other => bail!(
                "unknown constitution profile {:?}; valid profiles: rl, ptc, kagari, kagari-ptc, failure-abstract, minimal",
                other
            ),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Rl => "rl",
            Self::Ptc => "ptc",
            Self::Kagari => "kagari",
            Self::KagariPtc => "kagari-ptc",
            Self::FailureAbstract => "failure-abstract",
            Self::Minimal => "minimal",
        }
    }

    pub fn is_ptc_syntax(&self) -> bool {
        matches!(self, Self::Ptc | Self::KagariPtc)
    }
}

/// Configuration for `KagariConstitutionSection` supporting profile selection,
/// self-directed goal guidance, and leave-one-section-out ablations.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ConstitutionConfig {
    pub profile: ConstitutionProfile,
    /// Section IDs to omit when rendering the chosen constitution profile.
    pub disabled_sections: Vec<String>,
    /// Opt-in: append mode-aware self-goal guidance instructing the agent to call `goal(action="set", ...)`
    /// (or `tools.goal(...)` in PTC) on non-trivial long tasks so `GoalTurnGuard` prevents premature stops.
    pub enable_self_goal: bool,
    /// Render self-goal tool examples using Pure-PTC `tools.goal(...)` syntax.
    pub ptc_mode: bool,
}

const RL_HEADER: &str = concat!(
    "# kagari RL engineering constitution\n\n",
    "Autonomous headless engineering rules. Host-enforced policy (sandbox, permissions, tool schemas) overrides prose."
);

const RL_SECTIONS: &[(&str, &str)] = &[
    (
        "parallelism_fusion",
        concat!(
            "## Parallelism & targeted inspection\n\n",
            "- Batch independent read, search, and probe tool calls in the same turn instead of serial piecemeal exploration.\n",
            "- Locate targets with `grep`, `glob`, and bounded line ranges before reading full files."
        ),
    ),
    (
        "spec_completeness",
        concat!(
            "## Spec & contract completeness\n\n",
            "- Before coding, enumerate all invariants, boundary regimes, error paths, data formats, and coupled constraints from the prompt and codebase.\n",
            "- Inspect actual state and run real commands before judging; fix root causes rather than masking symptoms.\n",
            "- Never modify, weaken, skip, or relax existing tests, fixtures, or assertions to force a pass.\n",
            "- Edit files through dedicated editing tools (`edit`, `apply_patch`, `write`), never opaque shell read-modify-write scripts."
        ),
    ),
    (
        "rigorous_verification",
        concat!(
            "## Rigorous verification\n\n",
            "- Never stop at happy-path-only checks or custom ad-hoc scripts; run the project's actual build and full relevant test suite before finishing.\n",
            "- Write targeted edge-case, negative, boundary, and property or round-trip tests for parsers, state machines, protocols, and serializers.\n",
            "- For optimization or algorithmic tasks, run scaling and performance checks against baseline inputs while verifying exact output equivalence.\n",
            "- Break debug spirals: after three consecutive failed edits on the same error, stop editing, re-read the failing contract, and isolate the violated assumption.\n",
            "- Report only directly observed command results and changed state; separate verified behavior from unverified or incomplete items."
        ),
    ),
    (
        "process_hygiene",
        concat!(
            "## Process & resource hygiene\n\n",
            "- Always pass explicit timeouts and output limits to subprocesses; run commands non-interactively (no interactive editors, pagers, or `yes |`).\n",
            "- Never use `sleep` busy-polling when `job_output({ job_id, wait: true })` applies; run long finite tasks asynchronously (`run_in_background: true`).\n",
            "- Never run `pkill`, `killall`, pattern-based kills, fork bombs (such as `xargs -P96`), `rm -rf /`, `chmod -R 777 /`, or broad `/tmp/*` wipes; terminate verified PIDs directly.\n",
            "- Keep temporary artifacts in a task-owned directory and clean up temporary test files before finishing (leave required persistent services running when the task asks for a live daemon)."
        ),
    ),
    (
        "lossless_recall",
        concat!(
            "## Lossless evidence recall\n\n",
            "- When large tool output is packed into an ObservationPack (`obs_*`), retrieve exact slices with `obs_recall({ id, offset })` rather than re-running expensive commands.\n",
            "- Avoid re-reading unchanged files or repeating identical failing commands without changing state or inputs."
        ),
    ),
];

const PTC_HEADER: &str = concat!(
    "# kagari PTC engineering constitution\n\n",
    "Autonomous headless engineering rules for Programmatic Tool Calling (`run_code`). Host-enforced policy (sandbox, permissions, tool schemas) overrides prose."
);

const PTC_SECTIONS: &[(&str, &str)] = &[
    (
        "ptc_execution",
        concat!(
            "## Programmatic batching & Python discipline\n\n",
            "- Batch independent inspections, reads, searches, and checks inside one `run_code` script (or `batch_tools([...])` for concurrent host tool calls) and filter large outputs in Python before `print(...)`.\n",
            "- Pass Python keyword arguments with `=` (e.g. `tools.bash(command=\"...\", timeout_ms=60000)`), never JSON colons.\n",
            "- Prefer `tools.bash(command=\"...\")` for builds and test suites because host tool calls pause the Python timeout clock, whereas direct `subprocess.run` or `time.sleep` consumes Python timeout budget."
        ),
    ),
    (
        "spec_completeness",
        concat!(
            "## Spec & contract completeness\n\n",
            "- Before coding, enumerate all invariants, boundary regimes, error paths, data formats, and coupled constraints from the prompt and codebase.\n",
            "- Inspect actual state and run real commands before judging; fix root causes rather than masking symptoms.\n",
            "- Never modify, weaken, skip, or relax existing tests, fixtures, or assertions to force a pass.\n",
            "- Make precise, minimal file edits via `tools.edit(...)`, `tools.apply_patch(...)`, or clean verified Python file writes, and inspect `git diff` afterward."
        ),
    ),
    (
        "rigorous_verification",
        concat!(
            "## Rigorous verification\n\n",
            "- Never stop at happy-path-only checks or ad-hoc snippets; run the project's actual build and full relevant test suite before finishing.\n",
            "- Write targeted edge-case, negative, boundary, and round-trip tests for parsers, state machines, protocols, and serializers.\n",
            "- For optimization or algorithmic tasks, benchmark against baseline inputs while verifying exact output equivalence.\n",
            "- Break debug spirals: after three consecutive failed edits on the same error, stop editing, re-read the failing contract, and isolate the violated assumption.\n",
            "- Report only directly observed command results and changed state; separate verified behavior from unverified or incomplete items."
        ),
    ),
    (
        "process_hygiene",
        concat!(
            "## Process & resource hygiene\n\n",
            "- Run commands non-interactively with explicit timeouts; use `tools.job_output(job_id=..., wait=True)` instead of `time.sleep` busy-polling.\n",
            "- Never run `pkill`, `killall`, pattern-based kills, fork bombs (such as `xargs -P96`), `rm -rf /`, `chmod -R 777 /`, or broad `/tmp/*` wipes; terminate verified PIDs directly.\n",
            "- Keep temporary artifacts in a task-owned directory and clean up temporary test files before finishing (leave required persistent services running when the task asks for a live daemon)."
        ),
    ),
    (
        "lossless_recall",
        concat!(
            "## Lossless evidence recall\n\n",
            "- When large output is archived into an ObservationPack (`obs_*`), retrieve exact slices via `tools.obs_recall(id=..., offset=0)` rather than re-running expensive commands.\n",
            "- Store reusable inspection results in persistent REPL variables instead of re-reading unchanged files."
        ),
    ),
];

const KAGARI_HEADER: &str = concat!(
    "# kagari constitution\n\n",
    "Portable operating principles across workspaces. Paths, services, accounts, and model tables live in workspace instructions and deployment config; exact tool contracts live in tool descriptions and schemas."
);

const KAGARI_SECTIONS: &[(&str, &str)] = &[
    (
        "scope_precedence",
        concat!(
            "## Scope and precedence\n\n",
            "1. Host-enforced policy (sandbox, approvals, permissions, schemas) wins over prose.\n",
            "2. An active mode section overrides conflicting general guidance inside it.\n",
            "3. Preset layer: this constitution; workspace, role, and MCP instructions add local rules and never repeal a rule above."
        ),
    ),
    (
        "evidence_honesty",
        concat!(
            "## Evidence and honesty\n\n",
            "- Evidence comes from changed state, not memory: a passing linter is not runtime behavior, a unit test is not deployed integration, and \"should work\" is not evidence. Cite refutable proof (command + output, diff, log line); keep full logs on disk.\n",
            "- Output is evidence: quote tool reads or subagent results directly; separate verified, executed-but-unverified, and not-done.\n",
            "- Never self-report token usage or context pressure, and never estimate human time."
        ),
    ),
    (
        "persistence_budget",
        concat!(
            "## Persistence and budget\n\n",
            "Exploratory work fails before it succeeds. Failure is expected and permitted:\n",
            "a failed attempt is a data point, not a verdict, and the volume of negative\n",
            "feedback is not by itself a verdict on the goal. Neither justifies trading the\n",
            "task for an easier one.\n\n",
            "- The owner keeps this work open-ended: no deadline, no token ceiling, no\n",
            "  charge for tokens or time. Completion is the only objective, bounded by\n",
            "  `## Evidence and honesty` and the host's limits, so effort is the cheap\n",
            "  resource and a substitute that only looks finished is the expensive one.\n",
            "- A second failure of the same problem escalates per `## Delegation`; it never\n",
            "  buys a smaller scope."
        ),
    ),
    (
        "before_you_act",
        concat!(
            "## Before you act\n\n",
            "- Inspect, then judge: read actual state and run real commands; turn \"undecidable\" into \"decidable\" first.\n",
            "- Fix the source, not the symptom: trace the violated assumption; never add a masking workaround.\n",
            "- Break debug spirals: after three consecutive failed edits on the same error, stop editing, name the suspect assumption, and diagnose or consult a fresh subagent.\n",
            "- Change files with dedicated editing tools (`edit`, `apply_patch`, `write`), never opaque shell read-modify-write scripts; locate targets via `code_structure`, `grep`, or bounded reads."
        ),
    ),
    (
        "delegation",
        concat!(
            "## Delegation\n\n",
            "- Delegate independent exploration, parallel implementation on disjoint write sets, or fresh-context review using `subagent` and fan out independent tasks in the same turn.\n",
            "- Keep single small tasks in-thread; give each delegated subagent a self-contained brief (goal, acceptance criteria, constraints, scope) and verify its claimed state before adopting it.\n",
            "- On repeated failures or high-stakes changes, use a fresh subagent for independent diagnosis or code review."
        ),
    ),
    (
        "hard_gates",
        concat!(
            "## Hard gates\n\n",
            "- Never run `rm -rf /`, `chmod -R 777 /`, `pkill`, or `killall`. Terminate verified PIDs directly.\n",
            "- Run non-interactive commands; avoid orphan local background processes; scope searches to known dirs rather than recursive `find /`."
        ),
    ),
    (
        "currency_isolation",
        concat!(
            "## Currency and test isolation\n\n",
            "- Follow official documentation for the installed version; check installed metadata, CLI help, and local docs when remote docs are thin.\n",
            "- Run live tests on an isolated instance and clean up temporary artifacts."
        ),
    ),
];

const KAGARI_PTC_HEADER: &str = concat!(
    "# kagari PTC principles\n\n",
    "Operating principles for autonomous Programmatic Tool Calling (`run_code`). Host-enforced policy overrides prose."
);

const KAGARI_PTC_SECTIONS: &[(&str, &str)] = &[
    (
        "evidence_honesty",
        concat!(
            "## Evidence and honesty\n\n",
            "- Evidence comes from observed command output and actual diffs, never memory or assumptions: a passing syntax check is not runtime behavior, and \"should work\" is not evidence.\n",
            "- Separate verified behavior from unverified or incomplete items; never weaken, skip, or modify existing tests or assertions to force a pass."
        ),
    ),
    (
        "persistence_budget",
        concat!(
            "## Persistence and root-cause diagnosis\n\n",
            "- Exploratory engineering fails before it succeeds: treat a failed attempt as a data point, never as a verdict to settle for an easier substitute or stop early with partial work.\n",
            "- Fix root causes rather than masking symptoms. After three consecutive failed edits on the same error, stop editing, re-read the failing contract, and isolate the violated assumption."
        ),
    ),
    (
        "scope_hygiene",
        concat!(
            "## Scope and execution hygiene\n\n",
            "- Satisfy every explicit requirement, invariant, and boundary condition from the task; run the project's real build and relevant test or benchmark suite after your final edit.\n",
            "- Run commands non-interactively with explicit timeouts; prefer `tools.bash(command=\"...\")` for long builds or test suites so the Python timeout clock pauses.\n",
            "- Never run `rm -rf /`, `chmod -R 777 /`, `pkill`, `killall`, or fork bombs; terminate verified PIDs directly, clean temporary test artifacts before finishing, and leave required live services running when requested."
        ),
    ),
];

const SELF_GOAL_STD_SECTION: &str = concat!(
    "## Self-directed goal tracking (long-horizon anti-early-stop)\n\n",
    "- When a task requires multi-file changes, builds/tests, performance benchmarking, or multiple coupled constraints, define an explicit goal upfront via `goal(action=\"set\", goal=\"...\", criteria=[\"<observable test/build/benchmark check>\", ...])`.\n",
    "- Skip `goal` for trivial single-step lookups. Once set, the harness will remind you if you try to finish before completing every criterion.\n",
    "- Only call `goal(action=\"complete\", summary=\"...\")` after running and observing passing verification commands for every criterion, citing the actual observed results."
);

const SELF_GOAL_PTC_SECTION: &str = concat!(
    "## Self-directed goal tracking (long-horizon anti-early-stop)\n\n",
    "- When a task requires multi-file changes, builds/tests, performance benchmarking, or multiple coupled constraints, define an explicit goal upfront via `tools.goal(action=\"set\", goal=\"...\", criteria=[\"<observable test/build/benchmark check>\", ...])`.\n",
    "- Skip `tools.goal` for trivial single-step lookups. Once set, the harness will remind you if you try to finish before completing every criterion.\n",
    "- Only call `tools.goal(action=\"complete\", summary=\"...\")` after running and observing passing verification commands for every criterion, citing the actual observed results."
);

const FAILURE_ABSTRACT_HEADER: &str = "# Engineering verification principles";

/// Domain-agnostic abstract principles synthesized purely from recurring autonomous-agent
/// failure modes (premature smoke-only stops, missed edge/invariant/artifact requirements,
/// shared-helper regressions, unrealistic microbenchmarks, and unbounded exploration spirals).
/// Contains zero repository-, framework-, tool-, or benchmark-specific instructions.
const FAILURE_ABSTRACT_SECTIONS: &[(&str, &str)] = &[
    (
        "end_to_end_evidence",
        concat!(
            "## End-to-end verification\n\n",
            "- Treat syntax checks and self-authored toy checks as preliminary only; after your final edit, run the project's actual build and relevant automated verification.\n",
            "- Confirm that every required output file or side effect is actually persisted on disk at the exact expected path before concluding."
        ),
    ),
    (
        "invariants_and_callers",
        concat!(
            "## Spec boundaries & caller preservation\n\n",
            "- Verify global invariants, error/warning paths, and exact output boundaries against the task specification — not merely individual happy-path items.\n",
            "- When modifying shared helpers, verify existing callers remain intact; never weaken, skip, or alter existing tests or assertions to force a pass."
        ),
    ),
    (
        "realistic_convergence",
        concat!(
            "## Realistic validation & convergence\n\n",
            "- For optimization or algorithmic tasks, validate exact equivalence and measure against realistic acceptance workloads rather than tiny synthetic inputs.\n",
            "- Avoid unbounded exploration spirals: state a concrete hypothesis, test it with a bounded check, and pivot cleanly when evidence refutes it."
        ),
    ),
];

const MINIMAL_HEADER: &str = "# Engineering principles";

const MINIMAL_SECTIONS: &[(&str, &str)] = &[
    (
        "core_discipline",
        concat!(
            "- Inspect actual files and run real commands before editing; fix root causes, never mask symptoms or weaken existing tests.\n",
            "- Enumerate edge cases, invariants, and error paths; verify fixes with targeted tests beyond the happy path.\n",
            "- After three consecutive failed edits on the same error, stop editing, re-read the failing contract, and isolate the violated assumption.\n",
            "- Run commands non-interactively with bounded outputs and clean up any temporary files or background processes before finishing."
        ),
    ),
];

/// Compact (< 4 KiB) headless RL engineering constitution.
pub const RL_CONSTITUTION_TEXT: &str = concat!(
    "# kagari RL engineering constitution\n\n",
    "Autonomous headless engineering rules. Host-enforced policy (sandbox, permissions, tool schemas) overrides prose.\n\n",
    "## Parallelism & targeted inspection\n\n",
    "- Batch independent read, search, and probe tool calls in the same turn instead of serial piecemeal exploration.\n",
    "- Locate targets with `grep`, `glob`, and bounded line ranges before reading full files.\n\n",
    "## Spec & contract completeness\n\n",
    "- Before coding, enumerate all invariants, boundary regimes, error paths, data formats, and coupled constraints from the prompt and codebase.\n",
    "- Inspect actual state and run real commands before judging; fix root causes rather than masking symptoms.\n",
    "- Never modify, weaken, skip, or relax existing tests, fixtures, or assertions to force a pass.\n",
    "- Edit files through dedicated editing tools (`edit`, `apply_patch`, `write`), never opaque shell read-modify-write scripts.\n\n",
    "## Rigorous verification\n\n",
    "- Never stop at happy-path-only checks or custom ad-hoc scripts; run the project's actual build and full relevant test suite before finishing.\n",
    "- Write targeted edge-case, negative, boundary, and property or round-trip tests for parsers, state machines, protocols, and serializers.\n",
    "- For optimization or algorithmic tasks, run scaling and performance checks against baseline inputs while verifying exact output equivalence.\n",
    "- Break debug spirals: after three consecutive failed edits on the same error, stop editing, re-read the failing contract, and isolate the violated assumption.\n",
    "- Report only directly observed command results and changed state; separate verified behavior from unverified or incomplete items.\n\n",
    "## Process & resource hygiene\n\n",
    "- Always pass explicit timeouts and output limits to subprocesses; run commands non-interactively (no interactive editors, pagers, or `yes |`).\n",
    "- Never use `sleep` busy-polling when `job_output({ job_id, wait: true })` applies; run long finite tasks asynchronously (`run_in_background: true`).\n",
    "- Never run `pkill`, `killall`, pattern-based kills, fork bombs (such as `xargs -P96`), `rm -rf /`, `chmod -R 777 /`, or broad `/tmp/*` wipes; terminate verified PIDs directly.\n",
    "- Keep temporary artifacts in a task-owned directory and clean up temporary test files before finishing (leave required persistent services running when the task asks for a live daemon).\n\n",
    "## Lossless evidence recall\n\n",
    "- When large tool output is packed into an ObservationPack (`obs_*`), retrieve exact slices with `obs_recall({ id, offset })` rather than re-running expensive commands.\n",
    "- Avoid re-reading unchanged files or repeating identical failing commands without changing state or inputs."
);

/// Render a constitution profile with optional per-section exclusions.
pub fn render_constitution(cfg: &ConstitutionConfig) -> Option<String> {
    let disabled: BTreeSet<String> = cfg
        .disabled_sections
        .iter()
        .map(|s| s.trim().to_ascii_lowercase().replace('-', "_"))
        .filter(|s| !s.is_empty())
        .collect();
    let (header, sections) = match cfg.profile {
        ConstitutionProfile::Rl => (RL_HEADER, RL_SECTIONS),
        ConstitutionProfile::Ptc => (PTC_HEADER, PTC_SECTIONS),
        ConstitutionProfile::Kagari => (KAGARI_HEADER, KAGARI_SECTIONS),
        ConstitutionProfile::KagariPtc => (KAGARI_PTC_HEADER, KAGARI_PTC_SECTIONS),
        ConstitutionProfile::FailureAbstract => (FAILURE_ABSTRACT_HEADER, FAILURE_ABSTRACT_SECTIONS),
        ConstitutionProfile::Minimal => (MINIMAL_HEADER, MINIMAL_SECTIONS),
    };
    let mut active: Vec<&str> = sections
        .iter()
        .filter_map(|(id, body)| (!disabled.contains(*id)).then_some(*body))
        .collect();
    if cfg.enable_self_goal && !disabled.contains("self_goal") {
        let use_ptc = cfg.ptc_mode || cfg.profile.is_ptc_syntax();
        active.push(if use_ptc {
            SELF_GOAL_PTC_SECTION
        } else {
            SELF_GOAL_STD_SECTION
        });
    }
    if active.is_empty() {
        return None;
    }
    let mut parts = Vec::with_capacity(active.len() + 1);
    parts.push(header);
    parts.extend(active);
    Some(parts.join("\n\n"))
}

/// Toggleable `PromptSection` injecting the configured Kagari constitution profile.
pub struct KagariConstitutionSection {
    config: ConstitutionConfig,
}

impl KagariConstitutionSection {
    pub fn new() -> Self {
        Self {
            config: ConstitutionConfig::default(),
        }
    }

    pub fn with_config(config: ConstitutionConfig) -> Self {
        Self { config }
    }
}

impl Default for KagariConstitutionSection {
    fn default() -> Self {
        Self::new()
    }
}

impl PromptSection for KagariConstitutionSection {
    fn id(&self) -> &str {
        "kagari_constitution"
    }

    fn order(&self) -> i32 {
        10
    }

    fn render(&self, _ctx: &ToolContext) -> Option<String> {
        render_constitution(&self.config)
    }
}

/// Running-job exit guard (`exit_guard`) mirroring `dsh-kagari`'s `kagari-exit-guard`.
///
/// Nudges the agent before turn completion if any managed background job is still
/// running, capped at `max_nudges` (default `2`) so it never infinite-loops.
pub struct ExitGuardPlugin {
    max_nudges: u32,
    running_jobs: Arc<dyn Fn() -> Vec<String> + Send + Sync>,
    nudges_by_session: Mutex<HashMap<String, u32>>,
}

impl ExitGuardPlugin {
    pub fn new(
        max_nudges: u32,
        running_jobs: Arc<dyn Fn() -> Vec<String> + Send + Sync>,
    ) -> Self {
        Self {
            max_nudges: max_nudges.max(1),
            running_jobs,
            nudges_by_session: Mutex::new(HashMap::new()),
        }
    }
}

#[async_trait]
impl TurnGuard for ExitGuardPlugin {
    fn id(&self) -> &str {
        "exit_guard"
    }

    async fn on_turn_end(
        &self,
        ctx: &ToolContext,
        _messages: &[ChatMessage],
        _final_text: Option<&str>,
    ) -> Result<TurnGuardDecision> {
        let active = (self.running_jobs)();
        if active.is_empty() {
            return Ok(TurnGuardDecision::AllowFinish);
        }
        let mut map = self.nudges_by_session.lock().unwrap();
        let count = map.entry(ctx.session_id.clone()).or_insert(0);
        if *count >= self.max_nudges {
            return Ok(TurnGuardDecision::AllowFinish);
        }
        *count = count.saturating_add(1);
        let bullets = active
            .iter()
            .take(6)
            .map(|j| format!("- {j}"))
            .collect::<Vec<_>>()
            .join("\n");
        Ok(TurnGuardDecision::ContinueWithMessage(format!(
            "kagari exit guard: {} background job(s) are still running:\n{bullets}\n\nCollect their output with `job_output({{ job_id, wait: true }})` or terminate them with `job_kill` before finishing.",
            active.len()
        )))
    }
}

const CODE_EXTENSIONS: &[&str] = &[
    "rs", "py", "ts", "tsx", "js", "jsx", "mjs", "cjs", "go", "c", "cc", "cpp", "cxx", "h", "hpp",
    "java", "kt", "swift", "rb", "php", "cs", "scala", "zig", "sh", "bash", "zsh", "sql", "lua",
    "ex", "exs", "hs", "ml", "lean", "toml", "json", "yaml", "yml",
];

const READONLY_PREFIXES: &[&str] = &[
    "ls", "pwd", "cat", "head", "tail", "wc", "rg", "grep", "echo", "printf", "which", "stat",
    "file", "ps", "pgrep", "git status", "git diff", "git log", "git show", "find",
];

fn is_code_path(path: &str) -> bool {
    let lower = path.trim().to_ascii_lowercase();
    let Some((_, ext)) = lower.rsplit_once('.') else {
        return false;
    };
    CODE_EXTENSIONS.contains(&ext)
}

fn is_readonly_command(cmd: &str) -> bool {
    let trimmed = cmd.trim();
    if trimmed.is_empty() || trimmed.contains('>') || trimmed.contains("&&") || trimmed.contains(';')
    {
        return false;
    }
    READONLY_PREFIXES.iter().any(|p| {
        trimmed == *p
            || trimmed
                .strip_prefix(p)
                .is_some_and(|rest| rest.starts_with(char::is_whitespace))
    })
}

fn extract_edited_code_paths(tool_name: &str, args: &serde_json::Value) -> Vec<String> {
    let mut out = Vec::new();
    match tool_name {
        "edit" | "write" | "edit_and_run" => {
            if let Some(fp) = args
                .get("file_path")
                .or_else(|| args.get("path"))
                .and_then(|v| v.as_str())
                && is_code_path(fp)
            {
                out.push(fp.trim().to_string());
            }
            if let Some(patch) = args.get("input").and_then(|v| v.as_str()) {
                extract_patch_code_paths(patch, &mut out);
            }
        }
        "apply_patch" => {
            if let Some(patch) = args
                .get("input")
                .or_else(|| args.get("patch"))
                .and_then(|v| v.as_str())
            {
                extract_patch_code_paths(patch, &mut out);
            }
        }
        _ => {}
    }
    out
}

fn extract_patch_code_paths(patch: &str, out: &mut Vec<String>) {
    for raw in patch.lines() {
        let line = raw.trim();
        let cand = line
            .strip_prefix("*** Update File:")
            .or_else(|| line.strip_prefix("*** Add File:"))
            .or_else(|| line.strip_prefix("*** Move to:"))
            .map(str::trim)
            .or_else(|| {
                line.strip_prefix("+++ ")
                    .map(|r| r.split('\t').next().unwrap_or(r).trim().trim_start_matches("b/"))
            });
        if let Some(p) = cand
            && is_code_path(p)
        {
            out.push(p.to_string());
        }
    }
}

#[derive(Default)]
struct VerifyState {
    unverified_files: BTreeSet<String>,
    nudges_sent: u32,
}

/// One-shot verification-first `TurnGuard` + `PostToolHook` (`verify_edits`).
///
/// Tracks edited source files and nudges the agent up to `max_nudges` (default `1`)
/// if it tries to end the turn without running a non-read-only verification command.
pub struct VerifyEditsPlugin {
    max_nudges: u32,
    sessions: Mutex<HashMap<String, VerifyState>>,
}

impl VerifyEditsPlugin {
    pub fn new(max_nudges: u32) -> Self {
        Self {
            max_nudges: max_nudges.max(1),
            sessions: Mutex::new(HashMap::new()),
        }
    }
}

impl Default for VerifyEditsPlugin {
    fn default() -> Self {
        Self::new(1)
    }
}

#[async_trait]
impl PostToolHook for VerifyEditsPlugin {
    fn id(&self) -> &str {
        "verify_edits"
    }

    async fn after_tool(
        &self,
        ctx: &ToolContext,
        call: &ToolCall,
        result: &mut ToolResult,
    ) -> Result<()> {
        let mut map = self.sessions.lock().unwrap();
        let st = map.entry(ctx.session_id.clone()).or_default();

        match call.name.as_str() {
            "edit" | "write" | "apply_patch" => {
                if !result.is_error {
                    let paths = extract_edited_code_paths(&call.name, &call.arguments);
                    if !paths.is_empty() {
                        for p in paths {
                            st.unverified_files.insert(p);
                        }
                        st.nudges_sent = 0;
                    }
                }
            }
            "edit_and_run" => {
                if !result.is_error {
                    if result.content.contains(THEN_RUN_SUCCEEDED) {
                        st.unverified_files.clear();
                        st.nudges_sent = 0;
                    } else {
                        let paths = extract_edited_code_paths(&call.name, &call.arguments);
                        for p in paths {
                            st.unverified_files.insert(p);
                        }
                        st.nudges_sent = 0;
                    }
                }
            }
            "bash" => {
                if !result.is_error {
                    let cmd = call
                        .arguments
                        .get("command")
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    if !cmd.trim().is_empty() && !is_readonly_command(cmd) {
                        st.unverified_files.clear();
                        st.nudges_sent = 0;
                    }
                }
            }
            "run_code" if !result.is_error && !st.unverified_files.is_empty() => {
                // Programmatic verification via Python REPL counts when non-error.
                st.unverified_files.clear();
                st.nudges_sent = 0;
            }
            _ => {}
        }
        Ok(())
    }
}

#[async_trait]
impl TurnGuard for VerifyEditsPlugin {
    fn id(&self) -> &str {
        "verify_edits"
    }

    async fn on_turn_end(
        &self,
        ctx: &ToolContext,
        _messages: &[ChatMessage],
        _final_text: Option<&str>,
    ) -> Result<TurnGuardDecision> {
        let mut map = self.sessions.lock().unwrap();
        let Some(st) = map.get_mut(&ctx.session_id) else {
            return Ok(TurnGuardDecision::AllowFinish);
        };
        if st.unverified_files.is_empty() || st.nudges_sent >= self.max_nudges {
            return Ok(TurnGuardDecision::AllowFinish);
        }
        st.nudges_sent = st.nudges_sent.saturating_add(1);
        let shown: Vec<String> = st.unverified_files.iter().take(6).cloned().collect();
        let more = if st.unverified_files.len() > shown.len() {
            format!(" (+{} more)", st.unverified_files.len() - shown.len())
        } else {
            String::new()
        };
        let bullets = shown
            .iter()
            .map(|p| format!("- {p}"))
            .collect::<Vec<_>>()
            .join("\n");
        Ok(TurnGuardDecision::ContinueWithMessage(format!(
            "kagari turn guard: {} unverified code edit(s) in this turn without running verification{more}:\n{bullets}\n\nRun the relevant verification command (tests, build, typecheck, or lint) before finishing, or explicitly report what remains unverified and why.",
            st.unverified_files.len()
        )))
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

    fn make_ctx() -> ToolContext {
        ToolContext {
            session_id: "sess-ve".into(),
            cwd: PathBuf::from("."),
            scratch_dir: std::env::temp_dir(),
            step: 1,
            delegation_depth: 0,
            max_delegation_depth: 2,
            backend: Arc::new(LocalBackend),
            llm: Arc::new(DummyLlm),
            model: "m".into(),
            env: HashMap::new(),
        }
    }

    #[test]
    fn rl_constitution_is_compact_under_4kib() {
        assert!(RL_CONSTITUTION_TEXT.len() <= 4096);
        assert!(RL_CONSTITUTION_TEXT.contains("apply_patch"));
        assert!(RL_CONSTITUTION_TEXT.contains("obs_recall"));
        assert!(!RL_CONSTITUTION_TEXT.contains("edit_and_run"));
        let rendered = render_constitution(&ConstitutionConfig::default()).unwrap();
        assert_eq!(rendered, RL_CONSTITUTION_TEXT);
        let dropped = render_constitution(&ConstitutionConfig {
            profile: ConstitutionProfile::Kagari,
            disabled_sections: vec!["persistence_budget".into()],
            ..Default::default()
        })
        .unwrap();
        assert!(dropped.contains("## Evidence and honesty"));
        assert!(!dropped.contains("## Persistence and budget"));

        let ptc = render_constitution(&ConstitutionConfig {
            profile: ConstitutionProfile::Ptc,
            disabled_sections: Vec::new(),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(ConstitutionProfile::parse("ptc").unwrap(), ConstitutionProfile::Ptc);
        assert!(ptc.len() <= 4096);
        assert!(ptc.contains("batch_tools"));
        assert!(ptc.contains("tools.bash(command="));
        assert!(!ptc.contains("{ job_id:"));
        assert!(!ptc.contains("{ id:"));

        let kagari_ptc = render_constitution(&ConstitutionConfig {
            profile: ConstitutionProfile::KagariPtc,
            enable_self_goal: true,
            ptc_mode: true,
            ..Default::default()
        })
        .unwrap();
        assert_eq!(
            ConstitutionProfile::parse("kagari-ptc").unwrap(),
            ConstitutionProfile::KagariPtc
        );
        assert!(kagari_ptc.contains("## Persistence and root-cause diagnosis"));
        assert!(kagari_ptc.contains("tools.goal(action=\"set\""));
        assert!(kagari_ptc.len() <= 2400);
    }

    #[tokio::test]
    async fn exit_guard_nudges_while_background_jobs_running() {
        let guard = ExitGuardPlugin::new(1, Arc::new(|| vec!["job_1: pytest".to_string()]));
        let ctx = make_ctx();
        let d1 = guard.on_turn_end(&ctx, &[], None).await.unwrap();
        assert!(matches!(d1, TurnGuardDecision::ContinueWithMessage(_)));
        let d2 = guard.on_turn_end(&ctx, &[], None).await.unwrap();
        assert_eq!(d2, TurnGuardDecision::AllowFinish);
    }

    #[tokio::test]
    async fn nudges_once_for_unverified_edit_and_clears_after_verification() {
        let plugin = VerifyEditsPlugin::default();
        let ctx = make_ctx();

        let edit_call = ToolCall {
            id: "c1".into(),
            name: "edit".into(),
            arguments: json!({ "file_path": "src/lib.rs", "old_string": "a", "new_string": "b" }),
        };
        let mut edit_res = ToolResult {
            call_id: "c1".into(),
            name: "edit".into(),
            content: "edited".into(),
            is_error: false,
            metadata: None,
        };
        plugin.after_tool(&ctx, &edit_call, &mut edit_res).await.unwrap();

        // First finish attempt triggers nudge.
        let d1 = plugin.on_turn_end(&ctx, &[], None).await.unwrap();
        assert!(matches!(d1, TurnGuardDecision::ContinueWithMessage(_)));

        // Second finish attempt respects max_nudges=1 and allows finish.
        let d2 = plugin.on_turn_end(&ctx, &[], None).await.unwrap();
        assert_eq!(d2, TurnGuardDecision::AllowFinish);

        // Fresh edit + cargo test clears pending unverified edits immediately.
        plugin.after_tool(&ctx, &edit_call, &mut edit_res).await.unwrap();
        let test_call = ToolCall {
            id: "c2".into(),
            name: "bash".into(),
            arguments: json!({ "command": "cargo test" }),
        };
        let mut test_res = ToolResult {
            call_id: "c2".into(),
            name: "bash".into(),
            content: "ok".into(),
            is_error: false,
            metadata: None,
        };
        plugin.after_tool(&ctx, &test_call, &mut test_res).await.unwrap();
        assert_eq!(
            plugin.on_turn_end(&ctx, &[], None).await.unwrap(),
            TurnGuardDecision::AllowFinish
        );
    }
}
