# `dsh-headless-rl` Usage Guide

This guide covers building `dsh-rl`, configuring inference endpoints, choosing an execution profile, running batch/GRPO rollouts, integrating with Python RL trainers (Verl / Ray), running per-plugin ablations, and deploying static musl binaries inside sandbox containers.

---

## 1. Building `dsh-rl`

### Prerequisites
- Rust toolchain (`1.85+`, Edition 2024).
- Optional for static Linux musl builds: `zig` (recommended) or `musl-tools` (`musl-gcc`), plus `rustup target add x86_64-unknown-linux-musl`.
- Optional for Python tests / SDK: Python `3.10+` (zero third-party dependencies).

### Build Variants

| Build Variant | Command | Binary Size | Runtime Dependencies |
| --- | --- | --- | --- |
| **Standard Release** | `cargo build --release --bin dsh-rl` | ~18 MiB | System `node` (for `--ptc-lang ts`) or `python3` (for `--ptc-lang python`) |
| **Embedded V8 Release** *(Recommended)* | `cargo build --release --features rl-cli/embedded-v8 --bin dsh-rl` | ~69 MiB | **None** for TypeScript PTC (Google V8 `158.1.0` + `oxc` compiled in) |
| **Pure-Static Linux Musl** | `make release-musl` | ~18 MiB | Zero `libc.so`; runs on Ubuntu 18.04–24.04, Debian, Alpine |
| **Pure-Static Linux Musl + Embedded V8** | `CC_x86_64_unknown_linux_musl=... RUSTFLAGS="-C target-feature=+crt-static" cargo build --release --target x86_64-unknown-linux-musl --features rl-cli/embedded-v8 --bin dsh-rl` | ~69 MiB | **Zero runtime dependencies** (no glibc, no Node.js, no Python) |

Verify a static musl binary has zero dynamic library dependencies:

```bash
file target/x86_64-unknown-linux-musl/release/dsh-rl
ldd target/x86_64-unknown-linux-musl/release/dsh-rl || true
```

---

## 2. Inference Endpoint Configuration

`dsh-rl` speaks standard OpenAI Chat Completions (`/v1/chat/completions`) with streaming SSE, reasoning-content extraction, and vLLM/SGLang `token_ids` + `logprobs` passthrough.

### Environment Variables

| Env Var | CLI Flag | Description |
| --- | --- | --- |
| `DSH_RL_BASE_URL` | `--base-url` | OpenAI-compatible server base URL (e.g. `http://127.0.0.1:8000/v1`) |
| `DSH_RL_API_KEY` | `--api-key` | Bearer API key (or dummy string for local unauthenticated vLLM/SGLang) |
| `DSH_RL_MODEL` | `--model` | Served model name |
| `DSH_RL_PTC_MODE` | `--ptc-mode` | `off` (default CLI), `hybrid`, or `pure` (recommended) |
| `DSH_RL_PTC_LANG` | `--ptc-lang` | `ts` (default, DSH-aligned TypeScript) or `python` |
| `DSH_RL_CONTEXT_WINDOW` | `--context-window` | Model context window in tokens (optional; defaults to endpoint/handoff ceiling) |
| `DSH_RL_REASONING_EFFORT` | `--reasoning-effort` | Optional reasoning effort forwarded in request body (`low` / `medium` / `high`) |
| `DSH_RL_UPSTREAM_WAIT_BUDGET_SEC` | `--upstream-wait-budget-sec` | Max seconds to retry `429`/`5xx`/network errors (default `3600s`; excluded from active `max_wall_ms`) |

### Common Endpoint Tips

- **Local / Private Network vLLM or SGLang**: Pass `--no-proxy` so corporate `HTTP_PROXY` variables never intercept `127.0.0.1` or RFC1918 endpoints.
- **Custom Inference Body Fields**: Use `--extra-body '{"chat_template_kwargs":{"thinking":true}}'` or `--extra-body @extra.json`.
- **Disable Token/Logprob Storage When Using an External Proxy**: If an external ModelProxy already records `token_ids` and `logprobs`, pass `--no-logprobs --no-return-token-ids` to keep `verl.json` compact.
- **No Artificial Output Truncation**: Leave `--max-tokens` unset unless your serving engine requires an explicit cap; `dsh-rl` defaults to unbounded output (`None`) for both main turns and handoff/verifier calls.

---

## 3. Choosing an Execution Profile

### Profile A: Pure-PTC TypeScript/V8 Structural Stack *(Recommended for Coding & Systems RL)*

```bash
dsh-rl run \
  --ptc-mode pure \
  --ptc-lang ts \
  --cwd /workspace \
  --prompt "Fix the concurrency bug and verify with the full test suite."
```

Automatically activates the ablation-proven v14 stack:
- **`run_code` (TypeScript / V8)**: Exposes all workspace tools inside a persistent sandboxed JS/TS runtime (`await tools.read(...)`, `Promise.all([...])`), slashing step count ~2×.
- **`dirty_edit_guard` (v14)**: Zero-LLM host state machine blocking exits when files were edited without a passing post-edit verification command.
- **`fork_inspector` (Bias-Free Blind Verifier v14)**: Clean-slate adversarial audit with withheld final answer on code tasks, paginated `read_session_turns` (`before`/`after`/`limit`/`indices`/`query`), and up to `10` read-only tool rounds.
- **`compaction` (Unbounded 7-Section Handoff)**: `600K` hard ceiling + `0.25` adaptive slope trigger (`>= 55K` active context) + unbounded output (`max_tokens: None`).
- **`observation_pack` (`24 KiB / 6`)** & **`spill_policy` (`64 KiB`)** & **`admission`**.
- **`kagari_constitution` automatically OFF** (empirically hurts Pure-PTC by `-6.50%` Non-D5, `p=0.0063`).

### Profile B: Goal-Gated Blind Verifier (Zero Audit Overhead on Simple Q&A)

If your workload mixes short conversational Q&A with multi-step coding tasks, enable self-directed goals + goal-gated verification so Blind Verifier runs **only when exiting an active goal** (`goal(action="complete")`):

```bash
dsh-rl run \
  --ptc-mode pure \
  --self-goal \
  --fork-inspector-goal-gated \
  --cwd /workspace \
  --prompt "..."
```

- Trivial single-step lookups / Q&A: model skips `goal(set)` → Blind Verifier does not fire (0 extra LLM calls).
- Complex multi-step tasks: model calls `goal(set)` upfront → `goal(complete)` triggers Blind Verifier v14 → `VERDICT: REJECT` automatically re-opens the goal until verified.

### Profile C: Standard Direct-Tools Mode

```bash
dsh-rl run \
  --ptc-mode off \
  --cwd /workspace \
  --prompt "..."
```

Uses direct DSH tools (`read`, `write`, `edit`, `apply_patch`, `glob`, `grep`, `bash`, `job_*`, `todo_write`) + 7-section `kagari` constitution + `observation_pack(24 KiB, 6)` + `spill_policy(64 KiB)` + `admission`. Pass `--fork-inspector` to opt into Blind Verifier v14 in Standard mode as well.

---

## 4. CLI Subcommands

### `run` — Single Episode

```bash
dsh-rl run \
  --ptc-mode pure \
  --cwd /workspace \
  --prompt-file ./task.txt \
  --max-steps 80 \
  --max-wall-ms 600000 \
  --seed 42 \
  --session-log ./out/ep.v4.jsonl.zstd \
  --verl-out ./out/ep.verl.json \
  --ledger-path ./out/ledger.jsonl
```

### `batch` — Parallel Multi-Episode Runner

Create `prompts.jsonl`:

```json
{"session_id": "task-1", "cwd": "/work/repo1", "prompt": "Fix test A"}
{"session_id": "task-2", "cwd": "/work/repo2", "prompt": "Fix test B", "disable_plugins": ["fork_inspector"]}
```

Run concurrently:

```bash
dsh-rl batch \
  --ptc-mode pure \
  --input prompts.jsonl \
  --output trajectories.jsonl \
  --session-dir ./sessions \
  --concurrency 32 \
  --temperature 0.7
```

### `fork` — Deterministic Seq-Level GRPO Branching

Fork `K` parallel continuations from any `seq` in an existing `session.v4.jsonl(.zstd)` log:

```bash
dsh-rl fork \
  --parent ./sessions/task-1.v4.jsonl.zstd \
  --at-seq 12 \
  --branches 8 \
  --output branches.jsonl \
  --temperature 0.8
```

### `inspect`, `export-verl`, and `plugins`

```bash
# Summarize a DSH v4 session log (events, steps, token totals, stop reason)
dsh-rl inspect ./out/ep.v4.jsonl.zstd

# Convert a DSH v4 session log to flat Verl JSON (token_ids, logprobs, loss_mask)
dsh-rl export-verl ./out/ep.v4.jsonl.zstd --out ./out/ep.verl.json

# List all 25 toggleable plugins (human table or machine-readable JSON)
dsh-rl plugins
dsh-rl plugins --json
```

---

## 5. Python Integration (Verl / Mint / Ray)

Add `./python/dsh_headless_rl/src` to `PYTHONPATH` (or install editable with `pip install -e ./python/dsh_headless_rl`):

```python
import asyncio
from dsh_headless_rl import AsyncDshRlClient, RolloutRequest, VerlRolloutAdapter

async def main():
    async with AsyncDshRlClient(
        binary="./target/release/dsh-rl",
        base_url="http://127.0.0.1:8000/v1",
        api_key="EMPTY",
        model="your-model",
        extra_args=["--ptc-mode", "pure", "--no-proxy"],
        max_concurrent=64,
    ) as client:
        # 1. Single rollout with per-request plugin overrides
        res = await client.rollout(
            RolloutRequest(
                prompt="Run tests and fix failures.",
                cwd="/workspace",
                temperature=0.6,
                disable_plugins=["fork_inspector"],
            )
        )
        print(res.stop_reason, len(res.token_ids))

        # 2. GRPO group rollout with aligned Verl tensors
        adapter = VerlRolloutAdapter(client)
        samples = await adapter.run_grpo_group(
            prompts=["Task 1", "Task 2"],
            n_samples=8,
            cwd="/workspace",
            reward_fn=lambda r: 1.0 if r.stop_reason == "completed" else 0.0,
        )
        for s in samples:
            assert len(s["input_ids"]) == len(s["loss_mask"]) == len(s["rollout_log_probs"])

asyncio.run(main())
```

### Daemon Mode Over Unix Socket

For multi-process Ray workers sharing one daemon:

```bash
dsh-rl serve-rpc \
  --socket /tmp/dsh-rl.sock \
  --ptc-mode pure \
  --base-url http://127.0.0.1:8000/v1 \
  --model your-model
```

---

## 6. Running Controlled Plugin Ablations

Every module can be toggled independently without recompiling. Unknown plugin IDs immediately exit non-zero so typos never silently run a no-op ablation.

```bash
# Leave-one-out: disable Blind Verifier only
dsh-rl run --ptc-mode pure --no-fork-inspector --cwd . --prompt "..."

# Leave-one-out: disable DirtyEditGuard and ObservationPack
dsh-rl run --ptc-mode pure --disable-plugin dirty_edit_guard,observation_pack --cwd . --prompt "..."

# Pure additive: disable all plugin tiers, then opt in to specific modules
dsh-rl run \
  --disable-tier-a --disable-tier-b --disable-sol-pi \
  --enable-plugin admission,observation_pack,dirty_edit_guard \
  --cwd . --prompt "..."

# Declarative JSON config (see ablation.example.json)
dsh-rl run --plugins-config ./ablation.example.json --cwd . --prompt "..."

# Independent critic model for Blind Verifier
dsh-rl run --ptc-mode pure --fork-inspector-model strong-critic-model --cwd . --prompt "..."
```

Every trajectory writes `metadata.ablation` (`active_plugins`, `disabled_plugins`) and `metadata.efficiency_ledger` into the output JSON so post-hoc analysis is 100% reproducible.

---

## 7. Execution Backends & Container Deployment

| Backend Flag | When to Use |
| --- | --- |
| `--backend local` *(Recommended inside containers)* | Mount the static musl `dsh-rl` binary into your task container and run directly inside the sandbox. Full POSIX process-group cleanup on exit/timeout. |
| `--backend docker:<container>` | Drive an already-running container from the host. Enforces a guardrail preventing host-FS tools from escaping the container unless `--allow-unsafe-host-fs-tools` is set. |
| `--backend exec-agent:<uds-path>` | Delegate shell/file execution over a local Unix Domain Socket to an external `dsh-exec-agent` daemon. |

### Recommended Container Pattern
1. Build once: static musl binary with `--features rl-cli/embedded-v8`.
2. Mount read-only into each task container at `/usr/local/bin/dsh-rl`.
3. Run `dsh-rl run --backend local --no-proxy --ptc-mode pure --cwd "$WORKDIR" ...`.
4. Pass `--closed-book-mode` and/or `--strict-rl-hygiene` if your benchmark requires blocking network tools or test-harness tampering inside the container.

---

## 8. Troubleshooting

- **`Pure-PTC TypeScript runtime failed to start`**: Either build with `--features rl-cli/embedded-v8` (zero runtime deps) or ensure `node >= 20` is on `PATH`.
- **Requests routed through corporate proxy / HTTP 404 on local vLLM**: Pass `--no-proxy` (or set `NO_PROXY=127.0.0.1,localhost`).
- **Transient `429` / `503` under 128× concurrency**: Controlled automatically by `--upstream-wait-budget-sec` (default `3600s`, honors `Retry-After`, does not burn active `max_wall_ms`).
- **Comparing token alignment in Verl**: Run `dsh-rl export-verl <session.v4.jsonl.zstd>` and verify `len(token_ids) == len(loss_mask) == len(logprobs)`.
