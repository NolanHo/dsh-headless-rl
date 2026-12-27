# dsh-headless-rl

**Ultra-lightweight, pure-Rust headless [DeepSeek Harness (DSH)](https://github.com/deepseek-ai/deepseek-harness) runtime built for high-concurrency Agentic RL (GRPO / PPO / Verl / SGLang / vLLM) and ablation-driven harness engineering.**

> [中文文档 (README_ZH.md)](./README_ZH.md) · [Usage Guide (docs/USAGE.md)](./docs/USAGE.md) · [Ablation Evidence (docs/ABLATION_EVIDENCE.md)](./docs/ABLATION_EVIDENCE.md) · [Plugin Manifest (MANIFEST.md)](./MANIFEST.md)

---

## Why `dsh-headless-rl`?

1. **50×–100× lower memory footprint for RL rollouts**: Standard Node.js / Cordis harnesses carry ~600–2,000 MiB RSS per process. `dsh-headless-rl` re-implements the headless `AgentLoop`, DSH **Session Format v4**, built-in workspace tools, and **25 toggleable plugins** in native Rust (~5.4 MiB idle, ~1.65 MiB/rollout at 32× concurrency).
2. **Zero train-inference mismatch**: Passes `return_token_ids: true`, `logprobs: true`, and optional `prompt_token_ids` straight to vLLM / SGLang and stitches multi-turn `(token_ids, logprobs, loss_mask)` arrays deterministically without retokenization drift.
3. **Empirically verified harness defaults (56 runs, ~8,000+ trials)**: Every default-ON component is backed by controlled multi-seed ablations and cross-model Paired LLM Judge audits — no guesswork, no hidden prompt bloat.
4. **Drop-in container deployment**: Ships as a single zero-glibc static Linux musl binary (18 MiB standard, or ~69 MiB with compile-time embedded Google V8 `158.1.0` for TypeScript Programmatic Tool Calling) — runs inside Ubuntu, Debian, or Alpine containers with zero Node.js or Python dependencies.

---

## Benchmarks

### Runtime Efficiency (Release Binary, Linux x86_64)

| Metric | Node.js DSH (`0.4.0`) | `dsh-headless-rl` (`dsh-rl`) |
| --- | --- | --- |
| Distribution | Node.js + `node_modules` | **18 MiB** static binary (**69 MiB** w/ embedded V8) |
| Idle Daemon RSS | ~638 MiB (optimized) – 2,075 MiB | **5.39 MiB** |
| 32 Concurrent Multi-Turn Rollouts Peak RSS | Multi-GB across worker pool | **52.72 MiB total** (**1.65 MiB / rollout**) |
| Cold CLI Startup | ~800–1,500 ms | **24.9 ms** min / **32.1 ms** median |
| Session Format Compatibility | Native DSH v4 | **100% DSH v4** (`session.v4.jsonl.zstd`, replayable in `dsh-web`) |

### Controlled Harness Ablation Summary (Waves 1–13, 56 Runs)

Evaluated on an 18-task / 5-domain containerized coding & systems benchmark (`G=4–8`, paired bootstrap + cross-model LLM Judge; full ledger in [docs/ABLATION_EVIDENCE.md](./docs/ABLATION_EVIDENCE.md)):

| Configuration | RAW Pass | Clean Pass (Anti-Hack) | Non-D5 Pass | KV-Cache | Key Finding |
| --- | --- | --- | --- | --- | --- |
| Standard Null Baseline Pool (`1,176` trials) | 51.28% | 49.15% | 52.88% | 96.5% | Direct tools, no structural guardrails |
| Standard Default (`W5d`, `144` trials) | 55.56% | 52.21% | 56.25% | 96.6% | 7-section constitution + `obs_pack 24K/6` |
| **Pure-PTC TS/V8 + Blind Verifier v14 (`W13a`, `144`t)** | **59.72%** | **57.35%** | **63.39%** | **96.8%** | **#1 all-time**; bias-free 10-step verifier + `read_session_turns` |
| **Pure-PTC Structural Stack v14 Default (`W13b`, `144`t)** | **57.64%** | **55.88%** | **61.61%** | **93.5%** | `DirtyEditGuard v14` + Unbounded 600K Handoff (`0/260` fallback) + `obs_pack` + Blind v14 (`D4` **58.3%**) |
| **Wave 13 v14 Pool (`288`t) vs Standard Null (`1,176`t)** | **+7.40%** (`p=0.019`) | **+7.47%** (`p=0.018`) | **+9.62%** (`p=0.017`) | **95.1%** | Statistically significant gain across every metric |

---

## Harness Architecture (25 Independently Toggleable Modules)

All model-facing tool names match official DSH `0.4.0` 1:1. Every module can be enabled or unloaded via CLI flags, JSON config, batch JSONL, RPC, or Python `RolloutRequest`. Run `dsh-rl plugins` to inspect all 25 modules.

| Layer | Default-ON Modules | Opt-In Research / Legacy Modules |
| --- | --- | --- |
| **Built-in Tools (`rl-tools`)** | `read`, `write`, `edit`, `apply_patch`, `glob`, `grep`, `bash`, `job_output`, `job_list`, `job_kill`, `todo_write` | — |
| **Execution Surface (`rl-plugins::tier_b`)** | `ptc` (`--ptc-mode pure` recommended: official DSH TypeScript `run_code` via embedded V8 / Node; also supports `--ptc-lang python` and `--ptc-mode hybrid\|off`), `skills`, `mcp`, `goal` | — |
| **Verification & Anti-Early-Stop** | `dirty_edit_guard` (zero-LLM host state machine, default ON in Pure-PTC), `fork_inspector` (**Bias-Free Blind Verifier v14**: clean-slate audit, withheld final answer on code tasks, paginated `read_session_turns`, `10` read-only steps, optional `--fork-inspector-goal-gated` mode) | `verify_edits`, `exit_guard` |
| **Context & Handoff** | `compaction` (**Unbounded 7-Section Agent Handoff**: `600K` ceiling, `max_tokens: None`, adaptive `0.25/55K` slope trigger in Pure-PTC), `observation_pack` (`24 KiB / 6` delayed content-addressed archive + `O_NOFOLLOW` `obs_recall`), `spill_policy` (`64 KiB` ceiling) | `micro_compact`, `economic_compact`, `evidence_reducer` |
| **Policy & Ergonomics** | `admission` (hard shell safety; opt-in `--block-detached-process`, `--closed-book-mode`, `--strict-rl-hygiene`), `kagari_constitution` (`auto`: ON in Standard, automatically OFF in Pure-PTC per `-6.50%` `p=0.0063` evidence) | `action_fusion` (`edit_and_run`), `code_structure` (7-lang `tree-sitter`), `thrash_guard`, `subagent` |

---

## Quick Start

> For full installation options, static musl container builds, vLLM/SGLang configuration, Verl/GRPO recipes, ablation workflows, and troubleshooting, see **[docs/USAGE.md](./docs/USAGE.md)**.

### 1. Build `dsh-rl`

```bash
# Standard build (uses system Node.js for TypeScript PTC or Python 3 for Python PTC)
cargo build --release --bin dsh-rl

# Recommended: build with compile-time embedded Google V8 (zero Node.js required at runtime)
cargo build --release --features rl-cli/embedded-v8 --bin dsh-rl
```

### 2. Run a Rollout (vLLM / SGLang / DeepSeek / OpenAI-Compatible Endpoint)

```bash
export DSH_RL_BASE_URL="http://127.0.0.1:8000/v1"
export DSH_RL_API_KEY="your-api-key"
export DSH_RL_MODEL="your-model-name"

# Recommended: Pure-PTC TypeScript/V8 with v14 Structural Stack
./target/release/dsh-rl run \
  --ptc-mode pure \
  --cwd /path/to/repo \
  --prompt "Find and fix the failing unit test, then verify with cargo test." \
  --session-log ./rollouts/ep0.v4.jsonl.zstd \
  --verl-out ./rollouts/ep0.verl.json

# Standard Direct-Tools Mode
./target/release/dsh-rl run \
  --ptc-mode off \
  --cwd /path/to/repo \
  --prompt "Find and fix the failing unit test, then verify with cargo test."
```

### 3. Batch Rollouts & Deterministic GRPO Forking

```bash
# 32 concurrent rollouts from prompts.jsonl
./target/release/dsh-rl batch \
  --ptc-mode pure \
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
```

### 4. High-Concurrency Python Bridge (Verl / Ray / GRPO)

One `dsh-rl serve-rpc` daemon (~5.4 MiB idle) multiplexes hundreds of concurrent rollouts over NDJSON stdin/stdout or a Unix socket:

```python
import asyncio
from dsh_headless_rl import AsyncDshRlClient, VerlRolloutAdapter

async def main():
    async with AsyncDshRlClient(
        binary="./target/release/dsh-rl",
        base_url="http://127.0.0.1:8000/v1",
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
        # Each sample has exact aligned:
        # input_ids, attention_mask, loss_mask, rollout_log_probs, reward, messages
        print(f"Collected {len(samples)} Verl trajectories")

asyncio.run(main())
```

---

## Workspace Layout

```text
crates/
├── rl-protocol/   # DSH Session v4 events, multi-frame checksummed Zstd, Verl trajectory stitching
├── rl-sandbox/    # ExecutionBackend trait: LocalBackend, DockerBackend, ExecAgentBackend (UDS)
├── rl-llm/        # Async OpenAI/vLLM/SGLang SSE & non-stream client with reasoning + token_ids/logprobs
├── rl-core/       # Static trait plugin registry, AgentRunner loop, deterministic seq-level fork
├── rl-tools/      # 11 native Rust workspace tools (bash/jobs, fs/patch, glob/grep, todo)
├── rl-plugins/    # All Tier A, Tier B (PTC TS/V8 + Python, Blind Verifier, Goal, MCP, Skills) & SoL-Pi plugins
└── rl-cli/        # `dsh-rl` CLI: run, batch, fork, serve-rpc, inspect, export-verl, plugins

python/
└── dsh_headless_rl/  # Zero-dependency sync/async NDJSON RPC client & Verl/GRPO adapter

docs/
├── USAGE.md              # End-to-end installation, configuration, container & ablation guide
└── ABLATION_EVIDENCE.md  # Full Waves 1–13 controlled ablation ledger & Paired LLM Judge audits
```

---

## Testing

```bash
# Rust workspace tests (default + embedded V8) and strict clippy
cargo test --workspace
cargo test --workspace --features rl-cli/embedded-v8
cargo clippy --workspace --all-targets -- -D warnings

# Python Verl/GRPO end-to-end tests (offline mock vLLM SSE server)
make test-python
```

## License

Apache-2.0 — see [LICENSE](./LICENSE).
