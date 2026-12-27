# dsh-headless-rl

**An ultra-lightweight, pure-Rust headless [DeepSeek Harness (DSH)](https://github.com/deepseek-ai/deepseek-harness) runtime built for high-concurrency Agentic RL (GRPO / PPO / Verl / Mint / SGLang / vLLM).**

> [中文文档 (README_ZH.md)](./README_ZH.md)

---

## Why `dsh-headless-rl`?

Standard Node.js / Cordis agent harnesses carry a heavy V8 + module-graph baseline (~500–2,000 MiB RSS per process) that quickly bottlenecks 64–512× concurrent RL rollout workers. `dsh-headless-rl` re-implements the headless DSH `AgentLoop`, DSH **Session Format v4** persistence, built-in workspace tools, and **all Tier A + Tier B production plugins** in native Rust using static trait dispatch — while preserving **zero train-inference mismatch** via direct token-ID & logprob passthrough.

### Measured Benchmarks (Release Binary, Linux x86_64)

| Metric | Node.js DSH (`0.4.0-alpha.1`) | `dsh-headless-rl` (`dsh-rl`) |
| --- | --- | --- |
| Distribution | Node.js + `node_modules` | **18 MiB** single static-linked binary |
| Idle Daemon RSS | ~638 MiB (optimized) – 2,075 MiB | **5.39 MiB** |
| 32 Concurrent Multi-Turn Rollouts Peak RSS | Multi-GB across worker pool | **52.72 MiB total** (**1.65 MiB / rollout**) |
| Cold CLI Startup | ~800–1,500 ms | **24.9 ms** min / **32.1 ms** median |
| Session Replay Compatibility | Native DSH v4 | **100% DSH v4** (`session.v4.jsonl.zstd`, multi-frame checksummed Zstd) |

---

## Key Capabilities

### 1. Zero Train-Inference Mismatch (vLLM / SGLang + Verl / Mint)
- Sends `return_token_ids: true`, `logprobs: true`, and optional `prompt_token_ids` to OpenAI-compatible serving engines (`vLLM`, `SGLang`, `Ferrite`, `DeepSeek API`).
- Captures per-step `StepTokenTrace` (`prompt_token_ids`, `response_token_ids`, `response_logprobs`, `finish_reason`) in `ignorable: true` `plugin:rl/tokens` session events.
- Deterministically stitches multi-turn episodes into flat `(token_ids, logprobs, loss_mask)` arrays **without retokenization drift**: `loss_mask[i] == 1` on assistant tokens, `loss_mask[i] == 0` on system/user/tool observation deltas.

### 2. Deterministic Seq-Level Trajectory Forking (GRPO / Tree Search)
- Fork `K` parallel rollout branches from **any** `seq` in an existing `session.v4.jsonl(.zstd)` log via `dsh-rl fork` or `AsyncDshRlClient.fork(...)`.
- Preserves exact DSH v4 lineage metadata (`parentSession`, `isSeeded`, `inheritedEventCount`) so every RL branch can be opened and inspected directly in `dsh-web`.

### 3. Official DSH 0.4.0 Tool-Name Parity, Tier A + Tier B & Pure-Rust SoL-Pi Four-Piece Suite

All model-facing tool names and primary parameter schemas match official DSH 0.4.0 1:1 (so models trained on DSH run RL rollouts without renaming tools), and all SoL-Pi efficiency plugins run natively in Rust with **zero Node.js or external runtime dependencies**:

| Layer | Modules & Tool Names |
| --- | --- |
| **Built-in Tools (`rl-tools`)** | `read`, `write`, `edit`, `apply_patch` (DSH/Codex `*** Begin Patch` + unified diff), `glob` (`ignore` + `globset`), `grep` (`grep-regex` + `grep-searcher`), `bash` (foreground + managed background jobs), `job_output`, `job_list`, `job_kill`, `todo_write` |
| **Tier A Plugins (`rl-plugins::tier_a`)** | `admission` (hard shell safety: sleeps, polling loops, `pkill`/`killall`, fork bombs, root wipes; opt-in `--block-detached-process`, `--closed-book-mode`, `--strict-rl-hygiene`), `spill_policy` (64 KiB extreme-output safety spill, tunable via `--spill-threshold-chars`), `compaction` (**7-section Structured Agent Handoff Brief** replacing lossy compaction; default `600K` hard ceiling + unbounded output (`max_tokens: None`, no artificial cap) + Pure-PTC adaptive budget-slope trigger at `25%` milestones when active context `>= 55K`), `dirty_edit_guard` (zero-LLM deterministic host state machine blocking unverified post-edit exits, default ON in Pure-PTC); opt-in research plugins: `micro_compact`, `thrash_guard`, `code_structure` (native `tree-sitter` AST for 7 languages), `subagent` (`subagent`, `wait_agent`, `list_agents` + `SubagentTurnGuard`) |
| **Tier B Plugins (`rl-plugins::tier_b`)** | `skills` (`SKILL.md` scanner + `skill` loader), `mcp` (async JSON-RPC 2.0 Stdio & Streamable-HTTP), `goal` (`goal` tool + `GoalTurnGuard`), `ptc` (`--ptc-mode off\|hybrid\|pure`, `--ptc-lang ts\|python`, default **`ts`**: official DSH 0.4.0-aligned TypeScript via optional compile-time embedded Google V8 `158.1.0` + `oxc` under `--features embedded-v8`, or Node.js / system `python3`), `fork_inspector` (**Clean-Slate Adversarial Verifier v14 with Bias-Isolated Code Mode & Paginated History Browser** `--fork-inspector-mode blind\|strict\|fast`, default **`blind`** in Pure-PTC: withholds candidate final answer upfront on code tasks to eliminate confirmation bias while keeping it for pure text Q&A/empty-workspace tasks, exposes read-only paginated `read_session_turns` (`before`/`after`/`limit`/`indices`/`query`) for Plan+Execute specs and multi-turn history, up to `10` read-only tool rounds with early-stop discipline + mandatory final verdict-only turn, unbounded output `max_tokens: None`, `360s` timeout) |
| **SoL-Pi & Kagari RL (`rl-plugins::sol_pi`)** | Default ON: `observation_pack` (`obs_recall` + `O_NOFOLLOW` content-addressed archive, default `24 KiB / 6`), `kagari_constitution` (`--constitution-profile auto`: 7-section `kagari` in Standard, automatically OFF in Pure-PTC per Waves 5–10 `-6.50%` Non-D5 `p=0.0063` evidence across `N=2,298` trials; opt-in `failure-abstract` / `kagari-ptc` / `rl`); opt-in research plugins: `action_fusion` (`edit_and_run`), `evidence_reducer` (`kagari_evidence_receipt_v1`), `economic_compact`, `verify_edits`, `exit_guard` |
| **Execution Backends (`rl-sandbox`)** | `local` (POSIX process-group kill & bounded capture — recommended inside containers with static musl binary), `docker:<container>` (containerized exec/read/write with host-FS breakout guardrail), `exec-agent:<uds-path>` |

### 4. Per-Plugin Ablation, Platform Resilience & Static Musl Packaging

Every built-in tool group, Tier A plugin, Tier B plugin, and SoL-Pi / Kagari RL module (**25 modules total**) can be unloaded or enabled independently at the CLI, JSON config, batch JSONL, RPC, or Python `RolloutRequest` level — without restarting the daemon or modifying code. Unknown plugin IDs fail loud.

- **Ablation-proven default profiles (56 controlled runs, ~8,000+ trials across Waves 1–13)**:
  - **Recommended Pure-PTC Structural Stack v14 (`--ptc-mode pure`, default `--ptc-lang ts`)**: TypeScript `run_code` (embedded Google V8 `158.1.0` via `--features embedded-v8`) + **Deterministic `DirtyEditGuard v14`** (0 LLM cost, non-git script runner + same-turn edit-after-test invariant) → **Bias-Free Clean-Slate Adversarial Verifier v14** (`--fork-inspector-mode blind`, `10` steps + paginated `read_session_turns`; isolated `W13a` hit **#1 all-time `59.72%` RAW / `57.35%` Clean / `63.39%` Non-D5**, `96.78%` KV) + **Unbounded 7-Section Structured Agent Handoff** (`600K` ceiling, `max_tokens: None`, `0.0%` fallback across `260` real handoffs, adaptive `0.25/55K` trigger) + `observation_pack(24 KiB, 6)` + `spill_policy(64 KiB)` + safe `admission`, with static constitution automatically OFF (**Wave 13 v14 Pool `G=8`, 288t**: **`58.68%` RAW (`+7.40%` `p=0.019`) / `56.62%` Clean (`+7.47%` `p=0.018`) / `62.50%` Non-D5 (`+9.62%` `p=0.017`) vs Standard Null Pool**, and **`+6.99%` Clean `p=0.017` / `+7.59%` Non-D5 `p=0.041` vs Wave 12 v13**).
  - **Standard Mode (`--ptc-mode off`)**: Builtin-6 direct tools + 7-section `kagari` constitution + `observation_pack(24 KiB, 6)` + `spill_policy(64 KiB)` + safe `admission` (`W5d`: `55.56%` RAW / `52.21%` Clean / `56.25%` Non-D5, `96.63%` KV-cache).
  - Experimental or low-adoption modules (`micro_compact`, hybrid `ptc`, `action_fusion`, `code_structure`, `evidence_reducer`, `economic_compact`, `subagent`, `thrash_guard`, `verify_edits`, `exit_guard`) stay 100% wired behind `--enable-plugin`. Full Waves 1–13 ablation ledger & Paired LLM Judge audits: [docs/ABLATION_EVIDENCE.md](./docs/ABLATION_EVIDENCE.md).
- **Pure-static container binary**: `make release-musl` (or `--features rl-cli/embedded-v8` for 69 MiB static-pie musl binary with embedded Google V8) produces a zero-glibc `x86_64-unknown-linux-musl` binary runnable on Ubuntu 18.04–24.04, Debian, and Alpine with zero external runtime dependencies.
- **Production RL platform contract**: `--top-logprobs`, `--reasoning-effort`, `--extra-body <JSON|@file>`, `--context-window`, `--upstream-wait-budget-sec` (default `3600s` with `Retry-After` + 4xx fail-fast, excluded from active `max_wall_ms`), automatic RFC1918/loopback proxy bypass (`--no-proxy`), and `SIGTERM`/`SIGINT` graceful flush + child process-group cleanup.
- Inspect the full 25-plugin catalog: `./target/release/dsh-rl plugins` (or `--json` / `client.list_plugins()`).
- Declarative config template: [ablation.example.json](./ablation.example.json) | Full manifest: [MANIFEST.md](./MANIFEST.md).

```bash
# Leave-one-out ablation: disable action_fusion and subagent only
./target/release/dsh-rl run --disable-plugin action_fusion,subagent --cwd . --prompt "..."

# Additive ablation: disable Tier A + B + SoL-Pi, then enable ONLY admission + ptc + action_fusion
./target/release/dsh-rl run \
  --disable-tier-a --disable-tier-b --disable-sol-pi \
  --enable-plugin admission,ptc,action_fusion \
  --cwd . --prompt "..."

# Declarative JSON config
./target/release/dsh-rl run --plugins-config ./ablation.example.json --cwd . --prompt "..."
```

Every emitted trajectory records both `metadata.ablation` and `metadata.efficiency_ledger` for reproducible experiment tracking.

---

## Workspace Architecture

```text
crates/
├── rl-protocol/   # DSH Session v4 header/events, multi-frame checksummed Zstd, Verl trajectory stitching
├── rl-sandbox/    # ExecutionBackend trait: LocalBackend, DockerBackend, ExecAgentBackend (UDS)
├── rl-llm/        # Async OpenAI/vLLM/SGLang SSE & non-stream client with reasoning + token_ids/logprobs
├── rl-core/       # Static trait plugin registry, AgentRunner loop, deterministic seq-level fork
├── rl-tools/      # 11 native Rust workspace tools (bash/jobs, fs/patch, glob/grep, todo)
├── rl-plugins/    # All 6 Tier A + 4 Tier B native Rust plugins
└── rl-cli/        # `dsh-rl` binary: run, batch, fork, serve-rpc, inspect, export-verl

python/
└── dsh_headless_rl/  # Zero-dependency sync/async NDJSON RPC client & Verl/GRPO adapter
```

---

## Quick Start

### 1. Build `dsh-rl`

```bash
cargo build --release --bin dsh-rl
./target/release/dsh-rl --help
```

### 2. Run a Single Headless Rollout (vLLM / SGLang / OpenAI-Compatible Endpoint)

```bash
export DSH_RL_BASE_URL="http://127.0.0.1:8000"   # your vLLM / SGLang / Ferrite OpenAI endpoint
export DSH_RL_API_KEY="your-api-key"
export DSH_RL_MODEL="your-model-name"

./target/release/dsh-rl run \
  --cwd /path/to/repo \
  --prompt "Find and fix the failing unit test, then verify with cargo test." \
  --session-log ./rollouts/ep0.v4.jsonl.zstd \
  --verl-out ./rollouts/ep0.verl.json

# Pass --no-hybrid-ptc to disable `run_code` while keeping skills / MCP / goal enabled
./target/release/dsh-rl run --no-hybrid-ptc --cwd /path/to/repo --prompt "..."
```

### 3. Batch Rollouts & Deterministic GRPO Forking

```bash
# Run 32 concurrent rollouts from prompts.jsonl
./target/release/dsh-rl batch \
  --input prompts.jsonl \
  --output trajectories.jsonl \
  --session-dir ./rollouts \
  --concurrency 32 \
  --temperature 0.7

# Fork 8 parallel GRPO branches from seq 12 of an existing DSH v4 session log
./target/release/dsh-rl fork \
  --parent ./rollouts/ep0.v4.jsonl.zstd \
  --at-seq 12 \
  --branches 8 \
  --output forked_branches.jsonl \
  --temperature 0.8

# Inspect or convert any DSH v4 session log to Verl JSON
./target/release/dsh-rl inspect ./rollouts/ep0.v4.jsonl.zstd
./target/release/dsh-rl export-verl ./rollouts/ep0.v4.jsonl.zstd
```

### 4. Drive Hundreds of Concurrent Rollouts from Python (Verl / Mint / Ray)

One `dsh-rl serve-rpc` daemon (~5.4 MiB idle) multiplexes all concurrent rollouts over NDJSON stdin/stdout (or `--socket /tmp/dsh-rl.sock`):

```python
import asyncio
from dsh_headless_rl import AsyncDshRlClient, VerlRolloutAdapter

async def main():
    async with AsyncDshRlClient(
        binary="./target/release/dsh-rl",
        base_url="http://127.0.0.1:8000",
        api_key="your-api-key",
        model="your-model-name",
        max_concurrent=64,
    ) as client:
        adapter = VerlRolloutAdapter(client)
        samples = await adapter.run_grpo_group(
            prompts=["Fix bug A", "Fix bug B"],
            n_samples=8,
            cwd="/path/to/repo",
            reward_fn=lambda r: 1.0 if r.stop_reason == "completed" else 0.0,
        )
        # Each sample contains exact aligned:
        # input_ids, attention_mask, loss_mask, rollout_log_probs, reward, messages
        print(f"Collected {len(samples)} trajectories")

asyncio.run(main())
```

---

## Testing

```bash
# Rust workspace unit & integration tests + strict clippy
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings

# Python Verl/Mint/GRPO E2E tests (runs offline against an in-process mock vLLM SSE server)
DSH_RL_BIN=./target/release/dsh-rl \
PYTHONPATH=./python/dsh_headless_rl/src \
python3 -m unittest discover -s python/dsh_headless_rl/tests -v
```

## License

Apache-2.0 — see [LICENSE](./LICENSE).
