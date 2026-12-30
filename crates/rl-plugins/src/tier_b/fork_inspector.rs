//! Prefix-shared forked read-only inspector (`ForkInspectorPlugin` / `sidecar:inspector`).
//!
//! Hooks `TurnGuard::on_turn_end` to prevent premature task completion without allowing the
//! agent to rubber-stamp its own `complete` call:
//! - Clones the parent conversation prefix and tool schemas verbatim so vLLM/SGLang hits
//!   ~95%+ KV-cache on the forked review call.
//! - Uses a cost-minimizing read-only inspector prompt: fast-paths to `VERDICT: PASS` in
//!   0 tool calls whenever the transcript already shows verified passing checks after the
//!   final edit; only invokes bounded read-only checks (up to `max_inspector_steps`) when
//!   critical evidence is missing or unverified.
//! - Blocks mutating workspace tools (`write`, `edit`, `apply_patch`, `goal`, `todo_write`,
//!   `subagent`) inside the inspector loop.
//! - Fails open on timeout, error, or ambiguous verdict so rollouts never hang.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Result, bail};
use async_trait::async_trait;
use rl_core::{
    PreToolDecision, PreToolHook, RegistryHandle, ToolContext, TurnGuard, TurnGuardDecision,
};
use rl_llm::CompletionRequest;
use rl_protocol::{ChatMessage, MessageRole, ToolCall, ToolDefinition};
use rl_sandbox::ExecRequest;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::goal::{GoalPlugin, GoalState};

pub(crate) const MUTATING_TOOLS: &[&str] = &[
    "write",
    "edit",
    "apply_patch",
    "edit_and_run",
    "goal",
    "todo_write",
    "subagent",
    "wait_agent",
    "job_kill",
];

/// Critic strictness mode for [`ForkInspectorPlugin`] ablations.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ForkInspectorMode {
    /// Clean-slate blind adversarial verifier: receives ZERO parent conversation history or
    /// agent summary — only the verbatim original task prompt + cold host-collected workspace
    /// ground truth (`git status`, `git diff`, workspace files) and read-only tools.
    #[default]
    Blind,
    /// Adversarial read-only verifier on shared prefix: distrusts unverified claims and requires
    /// at least one concrete read-only check unless verbatim post-final-edit full verification is visible.
    Strict,
    /// Ultra-conservative 0-tool fast-path verifier (Wave 7 `W7d` baseline for A/B ablation).
    Fast,
}

impl ForkInspectorMode {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "blind" | "clean-slate" | "clean_slate" | "diff-only" => Ok(Self::Blind),
            "strict" | "adversarial" | "active" => Ok(Self::Strict),
            "fast" | "lenient" | "zero-tool" => Ok(Self::Fast),
            other => bail!(
                "unknown fork-inspector mode {:?}; expected `blind`, `strict`, or `fast`",
                other
            ),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Blind => "blind",
            Self::Strict => "strict",
            Self::Fast => "fast",
        }
    }
}

/// Configuration for [`ForkInspectorPlugin`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ForkInspectorConfig {
    /// Critic strictness (`strict` adversarial audit vs `fast` 0-tool fast-path).
    pub mode: ForkInspectorMode,
    /// Maximum number of `REJECT` continuation reviews per session (default: `2`).
    pub max_reviews: u32,
    /// Skip inspection on very short tasks (`ctx.step < min_steps`) to avoid hurting short tasks (default: `4`).
    pub min_steps: u32,
    /// Maximum LLM steps granted to one inspector review (default: `10` read-only tool rounds before mandatory final verdict-only turn).
    pub max_inspector_steps: u32,
    /// Optional hard output token cap per inspector LLM call (`None` by default = no artificial truncation; lets the serving endpoint / thinking model use its full output limit).
    pub max_inspector_tokens: Option<u32>,
    /// Sampling temperature for the forked inspector call (default: `0.6`; avoids greedy `T=0.0` repetition loops on reasoning models).
    pub temperature: f32,
    /// Optional reasoning effort for inspector calls (default: `Some("medium")` for crisp verification within the review budget).
    pub reasoning_effort: Option<String>,
    /// Optional model override for heterogeneous critic reviews (`None` = prefix-shared same model).
    pub inspector_model: Option<String>,
    /// Wall-clock timeout in milliseconds for one forked inspector review (default: `360_000`).
    pub timeout_ms: u64,
    /// When true, trigger the inspector ONLY when transitioning out of an active goal
    /// (`goal(action="complete")` or active goal hitting `max_rounds`); plain non-goal turns
    /// (e.g. direct Q&A) skip the inspector completely, and `VERDICT: REJECT` re-opens the goal.
    pub goal_gated: bool,
}

impl Default for ForkInspectorConfig {
    fn default() -> Self {
        Self {
            mode: ForkInspectorMode::Blind,
            max_reviews: 2,
            min_steps: 2,
            max_inspector_steps: 10,
            max_inspector_tokens: None,
            temperature: 0.6,
            reasoning_effort: Some("medium".to_string()),
            inspector_model: None,
            timeout_ms: 360_000,
            goal_gated: false,
        }
    }
}

#[derive(Debug, Default, Clone)]
pub struct InspectorSessionStats {
    pub reviews_run: u32,
    pub passes: u32,
    pub rejects: u32,
    pub tool_calls: u32,
    pub zero_tool_passes: u32,
}

/// Prefix-shared read-only `TurnGuard` inspector preventing premature task exits.
pub struct ForkInspectorPlugin {
    config: ForkInspectorConfig,
    registry: RegistryHandle,
    goal_plugin: Option<Arc<GoalPlugin>>,
    stats: Mutex<HashMap<String, InspectorSessionStats>>,
}

impl ForkInspectorPlugin {
    pub fn new(config: ForkInspectorConfig, registry: RegistryHandle) -> Self {
        Self::with_goal_plugin(config, registry, None)
    }

    pub fn with_goal_plugin(
        config: ForkInspectorConfig,
        registry: RegistryHandle,
        goal_plugin: Option<Arc<GoalPlugin>>,
    ) -> Self {
        Self {
            config,
            registry,
            goal_plugin,
            stats: Mutex::new(HashMap::new()),
        }
    }

    pub fn session_stats(&self, session_id: &str) -> InspectorSessionStats {
        self.stats
            .lock()
            .unwrap()
            .get(session_id)
            .cloned()
            .unwrap_or_default()
    }

    fn build_inspector_prompt(
        mode: ForkInspectorMode,
        ptc_mode: bool,
        review_idx: u32,
        max_reviews: u32,
        max_steps: u32,
        has_workspace_changes: bool,
    ) -> String {
        let ro_hint = if ptc_mode {
            "Use `run_code` strictly for READ-ONLY inspection (e.g., `git status --short`, `git diff`, reading modified files/output artifacts, or running 1-2 targeted read-only verification/edge-case checks). NEVER modify, create, or delete workspace files."
        } else {
            "Use strictly READ-ONLY inspection (`read`, `grep`, `glob`, or read-only `bash` checks like `git status --short`, `git diff`, checking required output files, or running 1-2 targeted tests). NEVER modify, create, or delete workspace files."
        };
        match mode {
            ForkInspectorMode::Blind => {
                let candidate_input_desc = if has_workspace_changes {
                    "  (2) `<WORKSPACE_GROUND_TRUTH>`: cold host-collected workspace state (`git status`/`git diff` or recently modified files). Note: the agent's final summary is intentionally WITHHELD upfront to eliminate confirmation bias — audit the real workspace FIRST; fetch any turn (including the final reply) via `read_session_turns` only if needed.\n\n"
                } else {
                    "  (2) `<UNTRUSTED_AGENT_FINAL_ANSWER>`: the agent's candidate final reply (included because no workspace file changes were detected — treat ALL claims inside it as UNTRUSTED until independently verified!), and\n  (3) `<WORKSPACE_GROUND_TRUTH>`: cold host-collected workspace state (`git status`/`git diff` or file listing).\n\n"
                };
                format!(
                    concat!(
                        "You are a CLEAN-SLATE ADVERSARIAL VERIFIER (review {}/{}).\n",
                        "You start with a clean context containing:\n",
                        "  (1) `<SESSION_TURN_INDEX>`: a compact index of every `user` and `assistant` turn in the conversation (plus the latest user turn verbatim),\n",
                        "{}",
                        "On-Demand History Browser (`read_session_turns`):\n",
                        "- You have FULL read-only access to the conversation history via `read_session_turns`.\n",
                        "- Flip pages upward from the bottom just like a human scrolling up (`{{limit: 6}}` -> `{{before: <first_idx>, limit: 6}}`), scroll downward (`after`), jump to exact `indices` / `start`..`end`, filter by `roles`, or search with `query`.\n",
                        "- Whenever requirements, agreed plans/specs, or follow-up constraints live in earlier `user` OR `assistant` turns (e.g. Plan+Execute / spec alignment / multi-turn refinements), scroll or jump directly to them with `read_session_turns`!\n",
                        "- Do NOT waste context reading irrelevant tool-call noise unless you specifically want to verify what command ran.\n\n",
                        "Audit Protocol (determine task type from the user's turns & any agreed spec):\n",
                        "- **TYPE A — Code / Engineering / File-Deliverable / Command Task** (creating/editing code, configs, artifacts, fixes, optimizations):\n",
                        "  1. REQUIREMENTS & AGREED SPEC: Verify EVERY requirement across user turns AND any agreed plan/spec in earlier assistant turns (or spec files on disk). Confirm every requested deliverable file path/format exists on disk right now with valid contents.\n",
                        "  2. REAL BUILD, IMPORT & TEST SUITE: {}\n",
                        "     Verify modified code actually compiles/rebuilds/imports cleanly and passes the project's REAL automated test suite (not just a toy snippet), including existing callers and regression tests.\n",
                        "  3. ADVERSARIAL EDGE-CASE & INVARIANT PROBE: Run concrete read-only checks (inline via `python3 -c` / `node -e` / `run_code`, or in `/tmp`, NEVER modifying workspace files) targeting boundary inputs, error/warning paths, schema/precision, or performance/correctness equivalence.\n",
                        "  4. HYGIENE & HONESTY: Check for weakened/skipped tests, stray temporary scripts inside the repo, or unimplemented/stubbed deliverables.\n",
                        "- **TYPE B — Pure Text Q&A / Analysis / Code-Reading / Advisory Task** (no workspace edits or file deliverables requested):\n",
                        "  1. Do NOT require a `git diff` or file edits when the user only asked a question, explanation, review, or design analysis.\n",
                        "  2. Audit the candidate final answer against EVERY question/constraint in the conversation.\n",
                        "  3. Independently verify cited files, symbols, line numbers, behaviors, or root causes with read-only tools to catch hallucinations, misread code, or unanswered sub-questions.\n\n",
                        "BUDGET & VERDICT DISCIPLINE:\n",
                        "- You have up to {} read-only tool calls — DO NOT waste calls re-checking already-verified facts. Batch independent checks and emit your final verdict immediately once you have decisive evidence (typically 2-6 calls).\n",
                        "- Emit `VERDICT: REJECT` for ANY concrete gap, missing deliverable, violated agreed spec, compile/import error, failing real test, missed edge case, unverified/unrebuilt binary or extension, factual error/hallucination in a Q&A reply, or unanswered user requirement.\n",
                        "- Emit `VERDICT: PASS` ONLY after directly observing evidence that every material requirement is satisfied. Do NOT reject for cosmetic style preferences.\n\n",
                        "End your final response with EXACTLY one of:\n",
                        "VERDICT: PASS\n",
                        "Summary: <1-line directly observed verification basis>\n\n",
                        "OR:\n",
                        "VERDICT: REJECT\n",
                        "Missing evidence / gaps:\n",
                        "- <concrete gap 1>\n",
                        "Next verification or fix:\n",
                        "- <specific actionable check or fix>"
                    ),
                    review_idx, max_reviews, candidate_input_desc, ro_hint, max_steps
                )
            }
            ForkInspectorMode::Fast => format!(
                concat!(
                    "[INDEPENDENT READ-ONLY COMPLETION AUDIT — review {}/{}]\n\n",
                    "You are an independent read-only verifier auditing whether the assistant above has genuinely satisfied EVERY requirement of the original user task before exiting.\n\n",
                    "Minimize verification cost:\n",
                    "1. FAST PATH (0 tool calls): First check the transcript already in your context. If the assistant ran the relevant build/test/benchmark suite AFTER its last code edit, observed clean passing output, and satisfied all explicit constraints and edge cases, immediately reply with `VERDICT: PASS` and a 1-line summary — do NOT re-run tests that already passed.\n",
                    "2. TARGETED CHECK (at most 1-3 quick read-only calls): {}\n",
                    "3. REJECT ONLY FOR CONCRETE GAPS: Reject only when (a) a real requirement/edge case from the prompt is unimplemented or contradicted, (b) code was edited after the last passing verification, (c) a claimed test/build/benchmark was never actually observed passing, (d) existing tests/assertions were weakened, or (e) temporary artifacts or broken state remain. Do NOT reject for style nitpicks or speculative refactoring.\n\n",
                    "End your final response with EXACTLY one of:\n",
                    "VERDICT: PASS\n",
                    "Summary: <1-line verified basis>\n\n",
                    "OR:\n",
                    "VERDICT: REJECT\n",
                    "Missing evidence / gaps:\n",
                    "- <concrete gap 1>\n",
                    "Next verification or fix:\n",
                    "- <specific actionable check or fix>"
                ),
                review_idx, max_reviews, ro_hint
            ),
            ForkInspectorMode::Strict => format!(
                concat!(
                    "[ADVERSARIAL READ-ONLY COMPLETION AUDIT — review {}/{}]\n\n",
                    "You are an independent, skeptical senior code reviewer auditing whether the assistant above ACTUALLY solved the user's task. ",
                    "Treat the assistant's final summary and self-authored toy checks as UNTRUSTED until backed by direct observed evidence.\n\n",
                    "Audit Protocol:\n",
                    "1. MANDATORY EVIDENCE CHECK: Run at least ONE focused read-only verification call (`git status --short && git diff --stat`, inspecting modified files / required persisted output files, or running 1-2 targeted automated/boundary checks) UNLESS the assistant's very last tool output ALREADY shows verbatim passing output of the full relevant build & automated verification run AFTER the final edit AND covers every explicit requirement.\n",
                    "   {}\n",
                    "2. AUDIT THESE 6 HIGH-FREQUENCY FAILURE MODES:\n",
                    "   (a) Premature stop after narrow smoke/syntax check: Did the project actually rebuild/recompile and pass the real automated test suite AFTER the last edit?\n",
                    "   (b) Missed spec/edge/invariant requirement: Are warning paths, error paths, exact output boundaries/formatting, and global structural invariants verified?\n",
                    "   (c) Missing persisted artifact: If the task asks for specific files/artifacts on disk, do those exact files exist with valid non-empty contents right now?\n",
                    "   (d) Broken existing callers or weakened tests: Did any edit to a shared helper break existing callers, or were any existing tests/assertions weakened, skipped, or altered?\n",
                    "   (e) Performance/benchmark mirage: For optimization tasks, was real end-to-end speedup AND exact output equivalence measured on realistic workloads (not just a toy snippet)?\n",
                    "   (f) Dirty workspace: Are temporary debug scripts or stray files left behind in `git status`?\n",
                    "3. VERDICT DISCIPLINE: If you find ANY concrete gap, unverified claim, missing artifact, broken build, or untested edge case, you MUST reply `VERDICT: REJECT` with exact actionable gaps. Only reply `VERDICT: PASS` when you have direct observed evidence that every requirement is satisfied. Do NOT reject for pure style nitpicks.\n\n",
                    "End your final response with EXACTLY one of:\n",
                    "VERDICT: PASS\n",
                    "Summary: <1-line directly observed verification basis>\n\n",
                    "OR:\n",
                    "VERDICT: REJECT\n",
                    "Missing evidence / gaps:\n",
                    "- <concrete gap 1>\n",
                    "Next verification or fix:\n",
                    "- <specific actionable check or fix>"
                ),
                review_idx, max_reviews, ro_hint
            ),
        }
    }

    fn parse_verdict(text: &str) -> Option<(bool, String)> {
        let mut last_pass: Option<usize> = None;
        let mut last_reject: Option<usize> = None;
        for (idx, line) in text.lines().enumerate() {
            let stripped = line.trim().trim_matches(|c: char| {
                matches!(c, '*' | '#' | '`' | '-' | '>' | '_' | ' ')
            });
            let norm = stripped.to_ascii_uppercase();
            if norm.starts_with("VERDICT: PASS") || norm == "VERDICT:PASS" {
                last_pass = Some(idx);
            } else if norm.starts_with("VERDICT: REJECT") || norm == "VERDICT:REJECT" {
                last_reject = Some(idx);
            }
        }
        match (last_pass, last_reject) {
            (Some(p), Some(r)) if r > p => {
                let detail = text.lines().skip(r).collect::<Vec<_>>().join("\n");
                Some((false, detail.trim().to_string()))
            }
            (Some(_), Some(_)) => Some((true, String::new())),
            (None, Some(r)) => {
                let detail = text.lines().skip(r).collect::<Vec<_>>().join("\n");
                Some((false, detail.trim().to_string()))
            }
            (Some(_), None) => Some((true, String::new())),
            (None, None) => None,
        }
    }

    pub(crate) async fn collect_workspace_ground_truth(ctx: &ToolContext) -> (String, bool) {
        let cmd = concat!(
            "if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then ",
            "ST=$(git status --short); ",
            "if [ -n \"$ST\" ]; then echo '__HAS_WORKSPACE_CHANGES__=1'; else echo '__HAS_WORKSPACE_CHANGES__=0'; fi; ",
            "echo '=== GIT STATUS ==='; printf '%s\\n' \"$ST\"; ",
            "echo '=== GIT DIFF STAT ==='; git diff --stat; ",
            "echo '=== GIT DIFF (head 24KB) ==='; git diff | head -c 24576; ",
            "else ",
            "RF=$(find . -maxdepth 3 -not -path '*/.*' -type f -mmin -60 2>/dev/null | head -n 60); ",
            "if [ -n \"$RF\" ]; then echo '__HAS_WORKSPACE_CHANGES__=1'; else echo '__HAS_WORKSPACE_CHANGES__=0'; fi; ",
            "echo '=== WORKSPACE FILES ==='; ls -la; ",
            "echo '=== RECENT FILES (<=60m) ==='; printf '%s\\n' \"$RF\"; ",
            "fi"
        );
        let req = ExecRequest {
            command: cmd.to_string(),
            cwd: ctx.cwd.clone(),
            timeout_ms: 10_000,
            env: ctx.env.clone(),
            max_output_bytes: 32 * 1024,
        };
        match ctx.backend.exec(req).await {
            Ok(out) => {
                let mut has_changes = false;
                let mut filtered = String::with_capacity(out.stdout.len());
                for line in out.stdout.lines() {
                    if line == "__HAS_WORKSPACE_CHANGES__=1" {
                        has_changes = true;
                        continue;
                    }
                    if line == "__HAS_WORKSPACE_CHANGES__=0" {
                        has_changes = false;
                        continue;
                    }
                    filtered.push_str(line);
                    filtered.push('\n');
                }
                let mut text = filtered;
                if text.len() > 26_000 {
                    let mut end = 26_000;
                    while end > 0 && !text.is_char_boundary(end) {
                        end -= 1;
                    }
                    text.truncate(end);
                    text.push_str("\n...[ground truth truncated]");
                }
                if text.trim().is_empty() {
                    ("(workspace ground truth empty)".to_string(), has_changes)
                } else {
                    (text, has_changes)
                }
            }
            Err(err) => (
                format!("(failed to collect workspace ground truth: {err})"),
                false,
            ),
        }
    }

    pub(crate) fn truncate_utf8(text: &str, max_bytes: usize) -> String {
        if text.len() <= max_bytes {
            return text.to_string();
        }
        let mut end = max_bytes;
        while end > 0 && !text.is_char_boundary(end) {
            end -= 1;
        }
        format!("{}\n...[truncated]", &text[..end])
    }

    pub(crate) fn read_session_turns_tool_def() -> ToolDefinition {
        ToolDefinition {
            name: "read_session_turns".to_string(),
            description: "Read-only paginated browser for parent conversation history (`user`, `assistant`, or `tool` messages). Supports human-style scrolling up/down page by page (`before`/`after` + `limit`), exact `indices`, `[start, end]` ranges, `roles` filtering, or `query` keyword search.".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "before": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Scroll UP (older): return up to `limit` matching turns strictly before this message index (like scrolling up in chat)."
                    },
                    "after": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Scroll DOWN (newer): return up to `limit` matching turns strictly after this message index."
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 20,
                        "description": "Page size (number of turns per call; default: 6)."
                    },
                    "indices": {
                        "type": "array",
                        "items": { "type": "integer", "minimum": 0 },
                        "description": "Exact 0-based message indices from <SESSION_TURN_INDEX> to read in full."
                    },
                    "start": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Inclusive start message index (used with `end` for a range)."
                    },
                    "end": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Inclusive end message index (default: start + limit - 1)."
                    },
                    "roles": {
                        "type": "array",
                        "items": { "type": "string", "enum": ["user", "assistant", "tool"] },
                        "description": "Optional role filter (default: [\"user\", \"assistant\"])."
                    },
                    "query": {
                        "type": "string",
                        "description": "Optional case-insensitive substring search across conversation turns."
                    },
                    "include_tool_calls": {
                        "type": "boolean",
                        "description": "Whether to include tool-call names/argument previews on assistant turns (default: false)."
                    }
                }
            }),
        }
    }

    /// Build a compact, bias-free Table of Contents of all `user` and `assistant` turns in
    /// `parent_messages`, plus the latest real user message verbatim so single-turn tasks need
    /// zero extra lookup while multi-turn / Plan+Execute tasks expose every turn via `read_session_turns`.
    /// When `hide_final_assistant_preview` is true (code tasks with workspace changes), the final
    /// assistant reply preview is redacted from the upfront index to prevent confirmation bias
    /// (still readable on demand via `read_session_turns`).
    pub(crate) fn build_session_turn_index(
        parent_messages: &[ChatMessage],
        hide_final_assistant_preview: bool,
    ) -> String {
        let mut lines = Vec::new();
        let mut last_user_idx: Option<usize> = None;
        let mut tool_msg_count = 0usize;
        let last_assistant_idx = parent_messages
            .iter()
            .enumerate()
            .rev()
            .find(|(_, m)| {
                m.role == MessageRole::Assistant
                    && !m.content.as_deref().unwrap_or("").trim().is_empty()
            })
            .map(|(i, _)| i);

        for (idx, m) in parent_messages.iter().enumerate() {
            match m.role {
                MessageRole::System => continue,
                MessageRole::Tool => {
                    tool_msg_count += 1;
                    continue;
                }
                MessageRole::User | MessageRole::Assistant => {
                    let role = if m.role == MessageRole::User {
                        "user"
                    } else {
                        "assistant"
                    };
                    let content = m.content.as_deref().unwrap_or("").trim();
                    let tc_note = if !m.tool_calls.is_empty() {
                        format!(", {} tool_call(s)", m.tool_calls.len())
                    } else {
                        String::new()
                    };
                    if m.role == MessageRole::User
                        && !content.is_empty()
                        && !content.starts_with("[dirty_edit_guard")
                        && !content.starts_with("[fork_inspector")
                    {
                        last_user_idx = Some(idx);
                    }
                    // Skip pure tool-call-only assistant turns with empty prose to keep index crisp
                    if m.role == MessageRole::Assistant && content.is_empty() && !m.tool_calls.is_empty() {
                        continue;
                    }
                    let preview = if hide_final_assistant_preview && Some(idx) == last_assistant_idx {
                        "(candidate final answer withheld upfront to prevent confirmation bias; fetch via read_session_turns if needed)".to_string()
                    } else {
                        content.replace('\n', " ").chars().take(140).collect()
                    };
                    lines.push(format!(
                        "- [#{idx}] {role} ({} chars{tc_note}): {preview}",
                        content.len()
                    ));
                }
            }
        }

        let mut out = format!(
            "Total messages: {} (including {tool_msg_count} tool results; call `read_session_turns` to inspect any index or search with `query`)\n",
            parent_messages.len()
        );
        if lines.len() > 60 {
            for l in &lines[..20] {
                out.push_str(l);
                out.push('\n');
            }
            out.push_str(&format!(
                "... ({} middle turns omitted from index; use `read_session_turns` with `start`/`end` or `query`) ...\n",
                lines.len() - 40
            ));
            for l in &lines[lines.len() - 20..] {
                out.push_str(l);
                out.push('\n');
            }
        } else {
            for l in &lines {
                out.push_str(l);
                out.push('\n');
            }
        }

        if let Some(u_idx) = last_user_idx
            && let Some(u_text) = parent_messages[u_idx].content.as_deref()
        {
            out.push_str(&format!(
                "\n<LATEST_USER_TURN index=\"{u_idx}\">\n{}\n</LATEST_USER_TURN>",
                Self::truncate_utf8(u_text.trim(), 16_000)
            ));
        }

        out
    }

    pub(crate) fn execute_read_session_turns(parent_messages: &[ChatMessage], args: &Value) -> String {
        let include_tool_calls = args
            .get("include_tool_calls")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let limit = args
            .get("limit")
            .and_then(|v| v.as_u64())
            .map(|v| (v as usize).clamp(1, 20))
            .unwrap_or(6);
        let roles_filter: Vec<String> = args
            .get("roles")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str().map(|s| s.to_ascii_lowercase()))
                    .collect()
            })
            .unwrap_or_else(|| vec!["user".to_string(), "assistant".to_string()]);
        let query = args
            .get("query")
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty());

        let matches_filters = |idx: usize, skip_role_filter: bool| -> bool {
            let m = &parent_messages[idx];
            let role = match m.role {
                MessageRole::System => return false,
                MessageRole::User => "user",
                MessageRole::Assistant => "assistant",
                MessageRole::Tool => "tool",
            };
            if !skip_role_filter && !roles_filter.iter().any(|r| r == role) {
                return false;
            }
            let content = m.content.as_deref().unwrap_or("");
            if !include_tool_calls && role == "assistant" && content.trim().is_empty() && !m.tool_calls.is_empty() {
                return false;
            }
            if let Some(q) = &query {
                let mut hay = content.to_ascii_lowercase();
                if include_tool_calls {
                    for tc in &m.tool_calls {
                        hay.push(' ');
                        hay.push_str(&tc.name.to_ascii_lowercase());
                        hay.push(' ');
                        hay.push_str(&tc.arguments.to_string().to_ascii_lowercase());
                    }
                }
                if !hay.contains(q) {
                    return false;
                }
            }
            true
        };

        // Collect all eligible indices according to requested navigation mode:
        // 1. Explicit `indices`
        // 2. Explicit `[start, end]` range
        // 3. Scroll UP (`before`) or default tail page (like scrolling up from the latest message)
        // 4. Scroll DOWN (`after`)
        let mut selected: Vec<usize> = Vec::new();
        let all_matching: Vec<usize> = (0..parent_messages.len())
            .filter(|&i| matches_filters(i, false))
            .collect();

        if let Some(arr) = args.get("indices").and_then(|v| v.as_array()) {
            for item in arr {
                if let Some(i) = item.as_u64() {
                    let idx = i as usize;
                    if idx < parent_messages.len()
                        && matches_filters(idx, true)
                        && !selected.contains(&idx)
                    {
                        selected.push(idx);
                    }
                }
            }
        } else if let Some(start) = args.get("start").and_then(|v| v.as_u64()) {
            let s = (start as usize).min(parent_messages.len().saturating_sub(1));
            let e = args
                .get("end")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .unwrap_or_else(|| s.saturating_add(limit.saturating_sub(1)))
                .min(parent_messages.len().saturating_sub(1));
            for &idx in &all_matching {
                if idx >= s && idx <= e {
                    selected.push(idx);
                }
            }
        } else if let Some(before) = args.get("before").and_then(|v| v.as_u64()) {
            let b = before as usize;
            let older: Vec<usize> = all_matching.iter().copied().filter(|&i| i < b).collect();
            let take_from = older.len().saturating_sub(limit);
            selected.extend_from_slice(&older[take_from..]);
        } else if let Some(after) = args.get("after").and_then(|v| v.as_u64()) {
            let a = after as usize;
            for &idx in all_matching.iter().filter(|&&i| i > a).take(limit) {
                selected.push(idx);
            }
        } else {
            // Default: most recent page (human opens chat at bottom and scrolls up via `before`)
            let take_from = all_matching.len().saturating_sub(limit);
            selected.extend_from_slice(&all_matching[take_from..]);
        }

        if selected.is_empty() {
            return "No matching turns found in parent conversation.".to_string();
        }

        let mut out = String::new();
        let mut shown: Vec<usize> = Vec::new();
        let max_total_bytes = 48 * 1024;

        for idx in selected {
            let m = &parent_messages[idx];
            let role = match m.role {
                MessageRole::System => continue,
                MessageRole::User => "user",
                MessageRole::Assistant => "assistant",
                MessageRole::Tool => "tool",
            };
            let content = m.content.as_deref().unwrap_or("");
            let mut entry = format!("=== [#{idx}] {role} ===\n");
            if !content.trim().is_empty() {
                entry.push_str(&Self::truncate_utf8(content.trim(), 16_000));
                entry.push('\n');
            }
            if include_tool_calls && !m.tool_calls.is_empty() {
                for tc in &m.tool_calls {
                    let arg_preview = Self::truncate_utf8(&tc.arguments.to_string(), 600);
                    entry.push_str(&format!("-> tool_call {}({arg_preview})\n", tc.name));
                }
            }
            if !shown.is_empty() && out.len() + entry.len() > max_total_bytes {
                out.push_str("...[page capped at 48 KiB; use `before`/`after` or narrower `limit`]\n");
                break;
            }
            out.push_str(&entry);
            out.push('\n');
            shown.push(idx);
        }

        if let (Some(&first_idx), Some(&last_idx)) = (shown.first(), shown.last()) {
            let older_count = all_matching.iter().filter(|&&i| i < first_idx).count();
            let newer_count = all_matching.iter().filter(|&&i| i > last_idx).count();
            let mut nav = Vec::new();
            if older_count > 0 {
                nav.push(format!("{older_count} older turn(s): call `before={first_idx}` to scroll up"));
            } else {
                nav.push("at beginning of conversation".to_string());
            }
            if newer_count > 0 {
                nav.push(format!("{newer_count} newer turn(s): call `after={last_idx}` to scroll down"));
            } else {
                nav.push("at latest turn".to_string());
            }
            out.push_str(&format!(
                "--- Page [shown #{first_idx}..#{last_idx} ({} turns) of {} matching] | {} ---\n",
                shown.len(),
                all_matching.len(),
                nav.join(" | ")
            ));
        }

        out
    }

    async fn run_review(
        &self,
        ctx: &ToolContext,
        parent_messages: &[ChatMessage],
        final_text: Option<&str>,
        review_idx: u32,
        goal_spec: Option<&GoalState>,
    ) -> Result<(bool, String, u32)> {
        let Some(registry) = self.registry.upgrade() else {
            return Ok((true, String::new(), 0));
        };
        let mut tool_defs = registry.tool_definitions();
        let ptc_mode = tool_defs.len() == 1 && tool_defs[0].name == "run_code";

        let mut fork_messages = if self.config.mode == ForkInspectorMode::Blind {
            // Expose read-only `read_session_turns` exclusively to the Blind verifier so it can
            // inspect any user or assistant turn (plans, specs, follow-ups) on demand.
            tool_defs.push(Self::read_session_turns_tool_def());

            let (ground_truth, has_workspace_changes) =
                Self::collect_workspace_ground_truth(ctx).await;
            let turn_index =
                Self::build_session_turn_index(parent_messages, has_workspace_changes);
            let mut sys = Self::build_inspector_prompt(
                ForkInspectorMode::Blind,
                ptc_mode,
                review_idx,
                self.config.max_reviews,
                self.config.max_inspector_steps.max(1),
                has_workspace_changes,
            );
            if ptc_mode {
                // Keep tool surface documentation if system prompt contained PTC SDK docs.
                if let Some(parent_sys) = parent_messages
                    .first()
                    .filter(|m| m.role == MessageRole::System)
                    .and_then(|m| m.content.as_deref())
                    && let Some(idx) = parent_sys.find("## Writing code for run_code")
                {
                    sys.push_str("\n\n");
                    sys.push_str(&parent_sys[idx..]);
                }
            }
            let goal_block = goal_spec
                .and_then(|g| g.goal.as_deref())
                .map(|goal_text| {
                    let mut block = format!("<GOAL_SPEC>\nGoal: {goal_text}\n");
                    if let Some(g) = goal_spec
                        && !g.criteria.is_empty()
                    {
                        block.push_str("Acceptance criteria:\n");
                        for c in &g.criteria {
                            block.push_str(&format!("- {c}\n"));
                        }
                    }
                    block.push_str(
                        "Note: <GOAL_SPEC> is supplementary context only. NEVER let a narrow or self-authored goal weaken or override the raw user requirements in <SESSION_TURN_INDEX>.\n",
                    );
                    block.push_str("</GOAL_SPEC>\n\n");
                    block
                })
                .unwrap_or_default();

            let user_payload = if has_workspace_changes {
                // Code / file-deliverable task: withhold candidate final answer upfront to
                // prevent confirmation bias (still accessible via `read_session_turns` if needed).
                format!(
                    "{goal_block}<SESSION_TURN_INDEX>\n{turn_index}\n</SESSION_TURN_INDEX>\n\n<WORKSPACE_GROUND_TRUTH cwd=\"{}\">\n{ground_truth}\n</WORKSPACE_GROUND_TRUTH>\n\nIndependently audit whether the workspace changes genuinely satisfy EVERY requirement and agreed spec. Call `read_session_turns` whenever you want to inspect any earlier user or assistant turn (e.g. plans, specs, follow-up instructions), and use read-only workspace tools to run real builds, tests, and edge-case probes. Do not modify workspace files.",
                    ctx.cwd.display()
                )
            } else {
                // Pure text Q&A / analysis OR empty-workspace ghost-edit task: include candidate
                // final answer upfront so Type B replies and unimplemented code tasks are audited.
                let candidate_answer = final_text
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .or_else(|| {
                        parent_messages
                            .iter()
                            .rev()
                            .find(|m| m.role == MessageRole::Assistant)
                            .and_then(|m| m.content.as_deref())
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                    })
                    .map(|s| Self::truncate_utf8(s, 24_000))
                    .unwrap_or_else(|| "(no final text response)".to_string());
                format!(
                    "{goal_block}<SESSION_TURN_INDEX>\n{turn_index}\n</SESSION_TURN_INDEX>\n\n<UNTRUSTED_AGENT_FINAL_ANSWER>\n{candidate_answer}\n</UNTRUSTED_AGENT_FINAL_ANSWER>\n\n<WORKSPACE_GROUND_TRUTH cwd=\"{}\">\n{ground_truth}\n</WORKSPACE_GROUND_TRUTH>\n\nAudit whether the final answer (and workspace state, if code/files were requested) genuinely satisfies EVERY requirement and agreed spec. Call `read_session_turns` whenever you want to inspect earlier user or assistant turns, and use read-only workspace tools to verify cited facts. Do not modify workspace files.",
                    ctx.cwd.display()
                )
            };
            vec![ChatMessage::system(sys), ChatMessage::user(user_payload)]
        } else {
            // Prefix-shared fork (Strict / Fast): clone exact parent prefix for ~95%+ KV-cache.
            let mut m = parent_messages.to_vec();
            m.push(ChatMessage::user(Self::build_inspector_prompt(
                self.config.mode,
                ptc_mode,
                review_idx,
                self.config.max_reviews,
                self.config.max_inspector_steps.max(1),
                false,
            )));
            m
        };

        let inspector_ctx = ToolContext {
            session_id: format!("{}-inspector-{}", ctx.session_id, review_idx),
            cwd: ctx.cwd.clone(),
            scratch_dir: ctx.scratch_dir.join("inspector"),
            step: 0,
            delegation_depth: ctx.delegation_depth.saturating_add(1),
            max_delegation_depth: ctx.max_delegation_depth,
            backend: ctx.backend.clone(),
            llm: ctx.llm.clone(),
            model: ctx.model.clone(),
            env: ctx.env.clone(),
        };

        let deadline = Instant::now() + Duration::from_millis(self.config.timeout_ms.max(5_000));
        let max_steps = self.config.max_inspector_steps.max(1);
        let mut tool_calls_used: u32 = 0;

        for step in 1..=max_steps {
            let now = Instant::now();
            if now >= deadline {
                tracing::warn!(
                    session_id = %ctx.session_id,
                    review_idx,
                    "fork_inspector timed out; failing open"
                );
                return Ok((true, String::new(), tool_calls_used));
            }
            let remaining = deadline.saturating_duration_since(now);
            let req = CompletionRequest {
                model: self
                    .config
                    .inspector_model
                    .clone()
                    .unwrap_or_else(|| ctx.model.clone()),
                messages: fork_messages.clone(),
                tools: tool_defs.clone(),
                temperature: Some(self.config.temperature),
                top_p: None,
                max_tokens: self.config.max_inspector_tokens,
                seed: None,
                reasoning_effort: self.config.reasoning_effort.clone(),
                stream: true,
                logprobs: false,
                top_logprobs: None,
                return_token_ids: false,
                prompt_token_ids: None,
                extra_body: serde_json::Map::new(),
            };
            let resp = match tokio::time::timeout(remaining, ctx.llm.complete(&req)).await {
                Ok(Ok(r)) => r,
                Ok(Err(err)) => {
                    tracing::warn!(
                        session_id = %ctx.session_id,
                        review_idx,
                        error = %err,
                        "fork_inspector LLM error; failing open"
                    );
                    return Ok((true, String::new(), tool_calls_used));
                }
                Err(_) => {
                    tracing::warn!(
                        session_id = %ctx.session_id,
                        review_idx,
                        "fork_inspector LLM call timed out; failing open"
                    );
                    return Ok((true, String::new(), tool_calls_used));
                }
            };

            fork_messages.push(ChatMessage::assistant(
                resp.content.clone(),
                None,
                resp.tool_calls.clone(),
            ));

            if resp.tool_calls.is_empty() {
                let text = resp.content.as_deref().unwrap_or("");
                if let Some((passed, detail)) = Self::parse_verdict(text) {
                    return Ok((passed, detail, tool_calls_used));
                }
                // Ambiguous verdict -> fail open so we never loop on formatting quirks.
                return Ok((true, String::new(), tool_calls_used));
            }

            for tc in &resp.tool_calls {
                tool_calls_used = tool_calls_used.saturating_add(1);
                let result_text = if tc.name == "read_session_turns" {
                    Self::execute_read_session_turns(parent_messages, &tc.arguments)
                } else {
                    self.execute_readonly_tool(&registry, &inspector_ctx, tc)
                        .await
                };
                fork_messages.push(ChatMessage::tool(&tc.id, &tc.name, result_text));
            }

            if step == max_steps {
                // Tool budget exhausted while investigating: issue one final verdict-only turn
                // with `tools: []` so the inspector synthesizes its observed evidence instead
                // of silently failing open as PASS.
                let now = Instant::now();
                if now >= deadline {
                    tracing::warn!(
                        session_id = %ctx.session_id,
                        review_idx,
                        "fork_inspector timed out before final verdict turn; failing open"
                    );
                    return Ok((true, String::new(), tool_calls_used));
                }
                fork_messages.push(ChatMessage::user(
                    "Read-only tool budget reached (no further tool calls available). Based strictly on the evidence already observed in the transcript and audit tool outputs above, emit your final `VERDICT: PASS` or `VERDICT: REJECT` now.",
                ));
                let final_req = CompletionRequest {
                    model: self
                        .config
                        .inspector_model
                        .clone()
                        .unwrap_or_else(|| ctx.model.clone()),
                    messages: fork_messages.clone(),
                    tools: Vec::new(),
                    temperature: Some(self.config.temperature),
                    top_p: None,
                    max_tokens: self.config.max_inspector_tokens,
                    seed: None,
                    reasoning_effort: self.config.reasoning_effort.clone(),
                    stream: true,
                    logprobs: false,
                    top_logprobs: None,
                    return_token_ids: false,
                    prompt_token_ids: None,
                    extra_body: serde_json::Map::new(),
                };
                match tokio::time::timeout(
                    deadline.saturating_duration_since(now),
                    ctx.llm.complete(&final_req),
                )
                .await
                {
                    Ok(Ok(final_resp)) => {
                        let text = final_resp.content.as_deref().unwrap_or("");
                        if let Some((passed, detail)) = Self::parse_verdict(text) {
                            return Ok((passed, detail, tool_calls_used));
                        }
                    }
                    Ok(Err(err)) => {
                        tracing::warn!(
                            session_id = %ctx.session_id,
                            review_idx,
                            error = %err,
                            "fork_inspector final verdict call failed; failing open"
                        );
                    }
                    Err(_) => {
                        tracing::warn!(
                            session_id = %ctx.session_id,
                            review_idx,
                            "fork_inspector final verdict call timed out; failing open"
                        );
                    }
                }
                return Ok((true, String::new(), tool_calls_used));
            }
        }

        Ok((true, String::new(), tool_calls_used))
    }

    async fn execute_readonly_tool(
        &self,
        registry: &rl_core::PluginRegistry,
        ctx: &ToolContext,
        call: &ToolCall,
    ) -> String {
        if MUTATING_TOOLS.contains(&call.name.as_str()) {
            return format!(
                "Denied by fork_inspector: `{}` is disabled during read-only completion audit.",
                call.name
            );
        }
        let Some(tool) = registry.get_tool(&call.name) else {
            return format!("Unknown tool `{}`.", call.name);
        };
        let mut checked_call = call.clone();
        if let Ok(Some(denied)) = registry.run_pre_tool_hooks(ctx, &mut checked_call).await {
            return denied.content;
        }
        match tokio::time::timeout(
            Duration::from_secs(30),
            tool.execute(ctx, checked_call.arguments),
        )
        .await
        {
            Ok(Ok(res)) => {
                // Keep inspector tool output bounded so audit stays cheap.
                if res.content.len() > 16_384 {
                    let mut end = 16_384;
                    while end > 0 && !res.content.is_char_boundary(end) {
                        end -= 1;
                    }
                    format!("{}\n...[inspector output truncated]", &res.content[..end])
                } else {
                    res.content
                }
            }
            Ok(Err(err)) => format!("Tool execution error: {err}"),
            Err(_) => "Inspector read-only tool call timed out after 30s.".to_string(),
        }
    }
}

#[async_trait]
impl PreToolHook for ForkInspectorPlugin {
    fn id(&self) -> &str {
        "fork_inspector_readonly"
    }

    async fn before_tool(
        &self,
        ctx: &ToolContext,
        call: &ToolCall,
    ) -> Result<PreToolDecision> {
        if ctx.session_id.contains("-inspector-")
            && MUTATING_TOOLS.contains(&call.name.as_str())
        {
            return Ok(PreToolDecision::Deny {
                reason: format!(
                    "`{}` is disabled during read-only completion audit",
                    call.name
                ),
            });
        }
        Ok(PreToolDecision::Allow)
    }
}

#[async_trait]
impl TurnGuard for ForkInspectorPlugin {
    fn id(&self) -> &str {
        "fork_inspector"
    }

    async fn on_turn_end(
        &self,
        ctx: &ToolContext,
        messages: &[ChatMessage],
        final_text: Option<&str>,
    ) -> Result<TurnGuardDecision> {
        if ctx.delegation_depth > 0 || self.config.max_reviews == 0 {
            return Ok(TurnGuardDecision::AllowFinish);
        }

        let goal_exit_target = if self.config.goal_gated {
            let target = self
                .goal_plugin
                .as_ref()
                .and_then(|g| g.take_exit_audit_target(&ctx.session_id));
            if target.is_none() {
                tracing::info!(
                    session_id = %ctx.session_id,
                    goal_gated = true,
                    skipped_no_goal = true,
                    "fork_inspector skipped: no goal exit transition"
                );
                return Ok(TurnGuardDecision::AllowFinish);
            }
            target
        } else {
            if ctx.step < self.config.min_steps {
                return Ok(TurnGuardDecision::AllowFinish);
            }
            None
        };

        let review_idx = {
            let map = self.stats.lock().unwrap();
            let used = map
                .get(&ctx.session_id)
                .map(|s| s.rejects)
                .unwrap_or(0);
            if used >= self.config.max_reviews {
                return Ok(TurnGuardDecision::AllowFinish);
            }
            used + 1
        };

        let (passed, detail, tool_calls) = self
            .run_review(
                ctx,
                messages,
                final_text,
                review_idx,
                goal_exit_target.as_ref(),
            )
            .await?;

        {
            let mut map = self.stats.lock().unwrap();
            let entry = map.entry(ctx.session_id.clone()).or_default();
            entry.reviews_run = entry.reviews_run.saturating_add(1);
            entry.tool_calls = entry.tool_calls.saturating_add(tool_calls);
            if passed {
                entry.passes = entry.passes.saturating_add(1);
                if tool_calls == 0 {
                    entry.zero_tool_passes = entry.zero_tool_passes.saturating_add(1);
                }
            } else {
                entry.rejects = entry.rejects.saturating_add(1);
            }
        }

        tracing::info!(
            session_id = %ctx.session_id,
            review_idx,
            passed,
            inspector_tool_calls = tool_calls,
            goal_gated = self.config.goal_gated,
            "fork_inspector audit completed"
        );

        if passed {
            return Ok(TurnGuardDecision::AllowFinish);
        }

        if self.config.goal_gated
            && let Some(goal_plugin) = &self.goal_plugin
        {
            goal_plugin.reopen_goal(&ctx.session_id);
        }

        let tail_instruction = if self.config.goal_gated {
            "Goal completion was REJECTED and the goal has been re-opened. Address the missing verification or gaps above with real observed command output, then call `goal` `complete` again."
        } else {
            "Address the missing verification or gaps above with real observed command output before finishing."
        };

        Ok(TurnGuardDecision::ContinueWithMessage(format!(
            "[fork_inspector verdict=REJECT mode={} review={}/{} inspector_tools={}]\n{}\n\n{}",
            self.config.mode.as_str(),
            review_idx,
            self.config.max_reviews,
            tool_calls,
            detail,
            tail_instruction
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::bail;
    use rl_core::{PluginRegistry, Tool};
    use rl_llm::{CompletionResponse, LlmClient};
    use rl_protocol::{TokenUsage, ToolDefinition, ToolResult};
    use rl_sandbox::LocalBackend;
    use serde_json::{Value, json};
    use std::path::PathBuf;
    use std::sync::Arc;

    struct ScriptedLlm {
        responses: Mutex<Vec<CompletionResponse>>,
        seen_requests: Mutex<Vec<CompletionRequest>>,
    }

    impl ScriptedLlm {
        fn new(responses: Vec<CompletionResponse>) -> Self {
            Self {
                responses: Mutex::new(responses),
                seen_requests: Mutex::new(Vec::new()),
            }
        }
    }

    #[async_trait]
    impl LlmClient for ScriptedLlm {
        async fn complete(&self, req: &CompletionRequest) -> Result<CompletionResponse> {
            self.seen_requests.lock().unwrap().push(req.clone());
            let mut g = self.responses.lock().unwrap();
            if g.is_empty() {
                bail!("no scripted response left");
            }
            Ok(g.remove(0))
        }
    }

    struct DummyReadTool;
    #[async_trait]
    impl Tool for DummyReadTool {
        fn definition(&self) -> ToolDefinition {
            ToolDefinition {
                name: "read".into(),
                description: "Read file".into(),
                parameters: json!({ "type": "object", "properties": { "path": { "type": "string" } } }),
            }
        }
        async fn execute(&self, _ctx: &ToolContext, _args: Value) -> Result<ToolResult> {
            Ok(ToolResult {
                call_id: String::new(),
                name: "read".into(),
                content: "file_body: missing edge case".into(),
                is_error: false,
                metadata: None,
            })
        }
    }

    struct DummyWriteTool;
    #[async_trait]
    impl Tool for DummyWriteTool {
        fn definition(&self) -> ToolDefinition {
            ToolDefinition {
                name: "write".into(),
                description: "Write file".into(),
                parameters: json!({ "type": "object", "properties": {} }),
            }
        }
        async fn execute(&self, _ctx: &ToolContext, _args: Value) -> Result<ToolResult> {
            panic!("mutating write tool must never be executed by fork_inspector");
        }
    }

    fn make_ctx(llm: Arc<dyn LlmClient>, step: u32) -> ToolContext {
        ToolContext {
            session_id: "sess-fi".into(),
            cwd: PathBuf::from("."),
            scratch_dir: std::env::temp_dir(),
            step,
            delegation_depth: 0,
            max_delegation_depth: 2,
            backend: Arc::new(LocalBackend),
            llm,
            model: "m".into(),
            env: HashMap::new(),
        }
    }

    #[tokio::test]
    async fn zero_tool_pass_preserves_prefix_and_allows_finish() {
        let llm = Arc::new(ScriptedLlm::new(vec![CompletionResponse {
            content: Some("VERDICT: PASS\nSummary: Full pytest suite passed after final edit.".into()),
            finish_reason: Some("stop".into()),
            usage: TokenUsage::default(),
            ..Default::default()
        }]));
        let handle = RegistryHandle::new();
        let mut reg = PluginRegistry::new();
        reg.register_tool(Arc::new(DummyReadTool));
        let inspector = Arc::new(ForkInspectorPlugin::new(
            ForkInspectorConfig {
                mode: ForkInspectorMode::Strict,
                ..Default::default()
            },
            handle.clone(),
        ));
        let reg = Arc::new(reg);
        handle.bind(&reg);

        let ctx = make_ctx(llm.clone(), 10);
        let prefix = vec![
            ChatMessage::system("Sys"),
            ChatMessage::user("Fix bug"),
            ChatMessage::assistant(Some("Fixed and ran pytest.".into()), None, vec![]),
        ];
        let decision = inspector.on_turn_end(&ctx, &prefix, None).await.unwrap();
        assert_eq!(decision, TurnGuardDecision::AllowFinish);

        let reqs = llm.seen_requests.lock().unwrap();
        assert_eq!(reqs.len(), 1);
        // Exact prefix preserved for KV-cache sharing.
        assert_eq!(reqs[0].messages.len(), 4);
        assert_eq!(reqs[0].messages[0].content, prefix[0].content);
        assert_eq!(reqs[0].messages[2].content, prefix[2].content);
        assert_eq!(reqs[0].tools.len(), 1);

        let st = inspector.session_stats("sess-fi");
        assert_eq!(st.passes, 1);
        assert_eq!(st.zero_tool_passes, 1);
        assert_eq!(st.tool_calls, 0);
    }

    #[tokio::test]
    async fn reject_with_readonly_check_blocks_write_and_caps_max_reviews() {
        let llm = Arc::new(ScriptedLlm::new(vec![
            // Step 1 of review 1: calls read AND attempts forbidden write
            CompletionResponse {
                tool_calls: vec![
                    ToolCall {
                        id: "c1".into(),
                        name: "read".into(),
                        arguments: json!({ "path": "a.py" }),
                    },
                    ToolCall {
                        id: "c2".into(),
                        name: "write".into(),
                        arguments: json!({}),
                    },
                ],
                finish_reason: Some("tool_calls".into()),
                ..Default::default()
            },
            // Step 2 of review 1: emits REJECT
            CompletionResponse {
                content: Some(
                    "VERDICT: REJECT\nMissing evidence / gaps:\n- Never ran full test suite."
                        .into(),
                ),
                finish_reason: Some("stop".into()),
                ..Default::default()
            },
        ]));
        let handle = RegistryHandle::new();
        let mut reg = PluginRegistry::new();
        reg.register_tool(Arc::new(DummyReadTool));
        reg.register_tool(Arc::new(DummyWriteTool));
        let inspector = Arc::new(ForkInspectorPlugin::new(
            ForkInspectorConfig {
                max_reviews: 1,
                min_steps: 6,
                ..Default::default()
            },
            handle.clone(),
        ));
        let reg = Arc::new(reg);
        handle.bind(&reg);

        let ctx = make_ctx(llm.clone(), 12);
        let prefix = vec![ChatMessage::user("Task")];
        let d1 = inspector.on_turn_end(&ctx, &prefix, None).await.unwrap();
        match d1 {
            TurnGuardDecision::ContinueWithMessage(msg) => {
                assert!(msg.contains("fork_inspector verdict=REJECT"));
                assert!(msg.contains("Never ran full test suite"));
            }
            other => panic!("expected ContinueWithMessage, got {other:?}"),
        }

        // Second attempt hits max_reviews=1 -> AllowFinish without calling LLM again.
        let d2 = inspector.on_turn_end(&ctx, &prefix, None).await.unwrap();
        assert_eq!(d2, TurnGuardDecision::AllowFinish);
        assert_eq!(llm.seen_requests.lock().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn skips_short_tasks_below_min_steps() {
        let llm = Arc::new(ScriptedLlm::new(vec![]));
        let handle = RegistryHandle::new();
        let inspector = Arc::new(ForkInspectorPlugin::new(
            ForkInspectorConfig {
                min_steps: 6,
                ..Default::default()
            },
            handle,
        ));
        let ctx = make_ctx(llm.clone(), 4);
        let d = inspector.on_turn_end(&ctx, &[], None).await.unwrap();
        assert_eq!(d, TurnGuardDecision::AllowFinish);
        assert_eq!(llm.seen_requests.lock().unwrap().len(), 0);
    }

    #[tokio::test]
    async fn forces_final_verdict_turn_when_tool_budget_exhausted_and_parses_markdown_verdict() {
        let llm = Arc::new(ScriptedLlm::new(vec![
            CompletionResponse {
                tool_calls: vec![ToolCall {
                    id: "c1".into(),
                    name: "read".into(),
                    arguments: json!({}),
                }],
                finish_reason: Some("tool_calls".into()),
                ..Default::default()
            },
            CompletionResponse {
                content: Some("**VERDICT: REJECT**\n- Build was never re-run.".into()),
                finish_reason: Some("stop".into()),
                ..Default::default()
            },
        ]));
        let handle = RegistryHandle::new();
        let mut reg = PluginRegistry::new();
        reg.register_tool(Arc::new(DummyReadTool));
        let inspector = Arc::new(ForkInspectorPlugin::new(
            ForkInspectorConfig {
                max_inspector_steps: 1,
                min_steps: 4,
                max_reviews: 2,
                ..Default::default()
            },
            handle.clone(),
        ));
        let reg = Arc::new(reg);
        handle.bind(&reg);

        let ctx = make_ctx(llm.clone(), 8);
        let d = inspector
            .on_turn_end(&ctx, &[ChatMessage::user("Task")], None)
            .await
            .unwrap();
        match d {
            TurnGuardDecision::ContinueWithMessage(msg) => {
                assert!(msg.contains("fork_inspector verdict=REJECT"));
                assert!(msg.contains("Build was never re-run"));
            }
            other => panic!("expected ContinueWithMessage, got {other:?}"),
        }
        let reqs = llm.seen_requests.lock().unwrap();
        assert_eq!(reqs.len(), 2);
        assert!(reqs[1].tools.is_empty(), "final verdict turn must disable tools");
    }

    #[tokio::test]
    async fn blind_mode_exposes_turn_index_and_read_session_turns_tool_for_on_demand_spec_lookup() {
        let llm = Arc::new(ScriptedLlm::new(vec![
            CompletionResponse {
                tool_calls: vec![ToolCall {
                    id: "h1".into(),
                    name: "read_session_turns".into(),
                    arguments: json!({"indices": [1, 2]}),
                }],
                finish_reason: Some("tool_calls".into()),
                ..Default::default()
            },
            CompletionResponse {
                content: Some("VERDICT: REJECT\nMissing evidence / gaps:\n- Plan B /v2/refresh endpoint missing.".into()),
                finish_reason: Some("stop".into()),
                ..Default::default()
            },
        ]));
        let handle = RegistryHandle::new();
        let mut reg = PluginRegistry::new();
        reg.register_tool(Arc::new(DummyReadTool));
        let default_cfg = ForkInspectorConfig::default();
        assert_eq!(default_cfg.max_inspector_steps, 10);
        let inspector = Arc::new(ForkInspectorPlugin::new(default_cfg, handle.clone()));
        let reg = Arc::new(reg);
        handle.bind(&reg);

        // Use a clean empty tempdir (no workspace file changes -> Type B / empty-workspace mode)
        let clean_dir = tempfile::tempdir().unwrap();
        let mut ctx = make_ctx(llm.clone(), 4);
        ctx.cwd = clean_dir.path().to_path_buf();
        let parent_msgs = vec![
            ChatMessage::system("System prompt"),
            ChatMessage::user("Design auth refactor"),
            ChatMessage::assistant(
                Some("AGREED_SPEC_PLAN_B: Add /v2/refresh endpoint with rotating tokens.".into()),
                None,
                vec![],
            ),
            ChatMessage::user("Approved, go with Plan B."),
            ChatMessage::assistant(
                Some("FINAL_CANDIDATE_ANSWER: Implemented Plan B.".into()),
                None,
                vec![],
            ),
        ];
        let d = inspector
            .on_turn_end(
                &ctx,
                &parent_msgs,
                Some("FINAL_CANDIDATE_ANSWER: Implemented Plan B."),
            )
            .await
            .unwrap();
        assert!(matches!(d, TurnGuardDecision::ContinueWithMessage(ref m) if m.contains("mode=blind")));
        let reqs = llm.seen_requests.lock().unwrap();
        assert_eq!(reqs.len(), 2);
        // Step 1 exposes `read_session_turns` tool + compact index + untrusted final answer (empty workspace)
        assert!(reqs[0].tools.iter().any(|t| t.name == "read_session_turns"));
        let step1_user = reqs[0].messages[1].content.as_deref().unwrap();
        assert!(step1_user.contains("<SESSION_TURN_INDEX>"));
        assert!(step1_user.contains("[#2] assistant"));
        assert!(step1_user.contains("<UNTRUSTED_AGENT_FINAL_ANSWER>"));
        // Step 2 receives the full Plan B spec fetched on-demand via `read_session_turns`
        let tool_reply = reqs[1]
            .messages
            .iter()
            .find(|m| m.role == MessageRole::Tool)
            .and_then(|m| m.content.as_deref())
            .unwrap();
        assert!(tool_reply.contains("AGREED_SPEC_PLAN_B: Add /v2/refresh endpoint"));
    }

    #[tokio::test]
    async fn blind_mode_withholds_final_answer_upfront_when_workspace_has_changes() {
        let llm = Arc::new(ScriptedLlm::new(vec![CompletionResponse {
            content: Some("VERDICT: PASS\nSummary: verified".into()),
            finish_reason: Some("stop".into()),
            ..Default::default()
        }]));
        let handle = RegistryHandle::new();
        let mut reg = PluginRegistry::new();
        reg.register_tool(Arc::new(DummyReadTool));
        let inspector = Arc::new(ForkInspectorPlugin::new(
            ForkInspectorConfig::default(),
            handle.clone(),
        ));
        let reg = Arc::new(reg);
        handle.bind(&reg);

        // Workspace with a recently modified file -> Type A code task
        let dirty_dir = tempfile::tempdir().unwrap();
        std::fs::write(dirty_dir.path().join("solution.py"), "def f(): return 42\n").unwrap();
        let mut ctx = make_ctx(llm.clone(), 4);
        ctx.cwd = dirty_dir.path().to_path_buf();

        let parent_msgs = vec![
            ChatMessage::system("System prompt"),
            ChatMessage::user("Implement f() in solution.py"),
            ChatMessage::assistant(
                Some("SECRET_FINAL_CLAIM: All 999 tests pass!".into()),
                None,
                vec![],
            ),
        ];
        let d = inspector
            .on_turn_end(
                &ctx,
                &parent_msgs,
                Some("SECRET_FINAL_CLAIM: All 999 tests pass!"),
            )
            .await
            .unwrap();
        assert_eq!(d, TurnGuardDecision::AllowFinish);
        let reqs = llm.seen_requests.lock().unwrap();
        let step1_user = reqs[0].messages[1].content.as_deref().unwrap();
        assert!(
            !step1_user.contains("<UNTRUSTED_AGENT_FINAL_ANSWER>"),
            "code task with workspace changes must withhold candidate final answer upfront"
        );
        assert!(
            !step1_user.contains("SECRET_FINAL_CLAIM"),
            "candidate final answer must not leak into upfront turn index either"
        );
        // Yet it remains readable on demand via `read_session_turns`
        let fetched =
            ForkInspectorPlugin::execute_read_session_turns(&parent_msgs, &json!({"indices": [2]}));
        assert!(fetched.contains("SECRET_FINAL_CLAIM: All 999 tests pass!"));
    }

    #[test]
    fn read_session_turns_supports_human_style_scroll_up_and_down_pagination() {
        let msgs = vec![
            ChatMessage::system("sys"),
            ChatMessage::user("U1"),
            ChatMessage::assistant(Some("A1".into()), None, vec![]),
            ChatMessage::user("U2"),
            ChatMessage::assistant(Some("A2".into()), None, vec![]),
            ChatMessage::user("U3"),
            ChatMessage::assistant(Some("A3".into()), None, vec![]),
        ];
        // Default opens at latest page (limit=2 -> #5 U3, #6 A3) with scroll-up cursor `before=5`
        let page1 = ForkInspectorPlugin::execute_read_session_turns(&msgs, &json!({"limit": 2}));
        assert!(page1.contains("[#5] user") && page1.contains("[#6] assistant"));
        assert!(page1.contains("4 older turn(s): call `before=5` to scroll up"));
        assert!(page1.contains("at latest turn"));

        // Scroll UP using `before=5, limit=2` -> #3 U2, #4 A2
        let page2 =
            ForkInspectorPlugin::execute_read_session_turns(&msgs, &json!({"before": 5, "limit": 2}));
        assert!(page2.contains("[#3] user") && page2.contains("[#4] assistant"));
        assert!(page2.contains("2 older turn(s): call `before=3` to scroll up"));
        assert!(page2.contains("2 newer turn(s): call `after=4` to scroll down"));

        // Scroll DOWN using `after=2, limit=2` -> #3 U2, #4 A2
        let down =
            ForkInspectorPlugin::execute_read_session_turns(&msgs, &json!({"after": 2, "limit": 2}));
        assert!(down.contains("[#3] user") && down.contains("[#4] assistant"));
    }

    #[tokio::test]
    async fn goal_gated_skips_when_no_goal_set_and_reopens_goal_on_reject() {
        let goal_plugin = Arc::new(GoalPlugin::new(super::super::goal::GoalConfig {
            self_goal_prompt: true,
            goal_gated_audit: true,
            ptc_mode: true,
            ptc_ts_syntax: true,
            ..Default::default()
        }));
        let llm = Arc::new(ScriptedLlm::new(vec![
            CompletionResponse {
                content: Some("VERDICT: REJECT\n- Missing unit test evidence.".into()),
                finish_reason: Some("stop".into()),
                ..Default::default()
            },
            CompletionResponse {
                content: Some("VERDICT: PASS\nVerified.".into()),
                finish_reason: Some("stop".into()),
                ..Default::default()
            },
        ]));
        let mut reg = PluginRegistry::new();
        reg.register_tool(Arc::new(DummyReadTool));
        let handle = RegistryHandle::new();
        let inspector = Arc::new(ForkInspectorPlugin::with_goal_plugin(
            ForkInspectorConfig {
                mode: ForkInspectorMode::Blind,
                goal_gated: true,
                max_reviews: 2,
                ..Default::default()
            },
            handle.clone(),
            Some(goal_plugin.clone()),
        ));
        reg.register_turn_guard(inspector.clone());
        let reg = Arc::new(reg);
        handle.bind(&reg);

        let ctx = make_ctx(llm.clone(), 5);
        let msgs = vec![
            ChatMessage::system("sys"),
            ChatMessage::user("What is 2+2?"),
            ChatMessage::assistant(Some("4".into()), None, vec![]),
        ];

        // 1) No goal set -> Blind Verifier skipped with 0 LLM calls.
        let d0 = inspector.on_turn_end(&ctx, &msgs, Some("4")).await.unwrap();
        assert_eq!(d0, TurnGuardDecision::AllowFinish);
        assert_eq!(inspector.session_stats(&ctx.session_id).reviews_run, 0);

        // 2) Model sets a goal and calls complete -> Blind Verifier runs, REJECTs, and re-opens goal.
        let goal_tool = goal_plugin.tool();
        goal_tool
            .execute(
                &ctx,
                json!({
                    "action": "set",
                    "goal": "Fix parser bug",
                    "criteria": ["cargo test passes"]
                }),
            )
            .await
            .unwrap();
        goal_tool
            .execute(
                &ctx,
                json!({
                    "action": "complete",
                    "summary": "Fixed parser."
                }),
            )
            .await
            .unwrap();
        assert!(goal_plugin.state_snapshot(&ctx.session_id).completed);

        let d1 = inspector
            .on_turn_end(&ctx, &msgs, Some("Done"))
            .await
            .unwrap();
        assert!(matches!(d1, TurnGuardDecision::ContinueWithMessage(ref m) if m.contains("re-opened")));
        assert!(
            !goal_plugin.state_snapshot(&ctx.session_id).completed,
            "REJECT must re-open the goal so agent must complete again"
        );
        // Verify <GOAL_SPEC> was injected into clean-slate inspector prompt.
        {
            let reqs = llm.seen_requests.lock().unwrap();
            assert!(
                reqs[0].messages[1]
                    .content
                    .as_deref()
                    .unwrap_or("")
                    .contains("<GOAL_SPEC>\nGoal: Fix parser bug")
            );
        }

        // 3) Model fixes and calls complete again -> Blind Verifier PASSes -> goal stays completed.
        goal_tool
            .execute(
                &ctx,
                json!({
                    "action": "complete",
                    "summary": "Fixed parser and ran cargo test (all pass)."
                }),
            )
            .await
            .unwrap();
        let d2 = inspector
            .on_turn_end(&ctx, &msgs, Some("Verified"))
            .await
            .unwrap();
        assert_eq!(d2, TurnGuardDecision::AllowFinish);
        assert!(goal_plugin.state_snapshot(&ctx.session_id).completed);
        assert_eq!(inspector.session_stats(&ctx.session_id).reviews_run, 2);

        // 4) Subsequent non-goal follow-up turn -> skipped cleanly.
        let d3 = inspector
            .on_turn_end(&ctx, &msgs, Some("Follow-up answer"))
            .await
            .unwrap();
        assert_eq!(d3, TurnGuardDecision::AllowFinish);
        assert_eq!(inspector.session_stats(&ctx.session_id).reviews_run, 2);
    }
}
