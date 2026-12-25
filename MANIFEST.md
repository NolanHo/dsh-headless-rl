# `dsh-headless-rl` Self-Contained Packaging & Ablation Manifest

This repository is a **self-contained, zero-external-runtime** Rust + Python workspace for high-concurrency Agentic RL rollouts, trajectory forking, and per-plugin ablation benchmarks. Any experiment or packaging agent can build a single static musl Linux binary (`x86_64-unknown-linux-musl`), package it, and run everything from this repository alone.

---

## 1. Repository Layout

```text
dsh-headless-rl/
├── Cargo.toml                 # Workspace root (7 Rust crates, release binary: `dsh-rl`)
├── Cargo.lock                 # Reproducible Rust dependency lockfile
├── Makefile                   # `make test`, `make release`, `make release-musl`, `make test-python`
├── ablation.example.json      # Declarative 23-plugin toggle template
├── MANIFEST.md                # This self-contained packaging & ablation index
├── README.md / README_ZH.md   # Quick start, benchmarks, CLI & Python examples
├── crates/
│   ├── rl-protocol/           # DSH Session v4 (.v4.jsonl.zstd), VerlTrajectoryRecord, TopLogprobEntry
│   ├── rl-sandbox/            # ExecutionBackend: local (PG kill), docker:<container>, exec-agent:<uds>
│   ├── rl-llm/                # OpenAI/vLLM/SGLang SSE client: token_ids, top_logprobs, retry budget, RFC1918 no-proxy
│   ├── rl-core/               # AgentRunner loop, StepUsageContext, SIGTERM cancellation, clear-thinking-on-new-turn
│   ├── rl-tools/              # 6 built-in workspace tool groups (11 official DSH 0.4.0 tools)
│   ├── rl-plugins/            # 7 Tier A + 4 Tier B + 6 SoL-Pi/Kagari RL native Rust plugins + 23-plugin catalog
│   └── rl-cli/                # Single binary `dsh-rl` (run, batch, fork, serve-rpc, plugins, inspect, export-verl)
└── python/
    └── dsh_headless_rl/       # Pure-Python (stdlib-only) Verl/Mint/GRPO RPC client + fault-injection E2E tests
```

---

## 2. Building & Packaging a Portable Pure-Static Container Binary

### Pure-Static Linux Musl Binary (Recommended for Docker / E2B / Harbor / Alpine / Ubuntu 18.04+)

```bash
make release-musl
# Output: ./target/x86_64-unknown-linux-musl/release/dsh-rl (pure static, zero libc.so deps)
```

Mount `dsh-rl` directly inside the task container and execute with `--backend local` (zero host-FS breakout risk, zero glibc mismatch across Ubuntu 18.04–24.04 / Debian / Alpine).

### Package a Portable Tarball

```bash
mkdir -p dist/dsh-headless-rl-bundle
cp target/x86_64-unknown-linux-musl/release/dsh-rl dist/dsh-headless-rl-bundle/
cp ablation.example.json MANIFEST.md README.md dist/dsh-headless-rl-bundle/
cp -R python/dsh_headless_rl dist/dsh-headless-rl-bundle/python-dsh-headless-rl
tar -czf dist/dsh-headless-rl-bundle.tar.gz -C dist dsh-headless-rl-bundle
```

---

## 3. Complete 23-Plugin Ablation Catalog

Run `dsh-rl plugins` (or `--json` / RPC `plugins.list`) at any time to inspect the authoritative catalog compiled into the binary.

| Plugin ID | Aliases | Tier | Tools Exposed | Hooks | Purpose |
| --- | --- | --- | --- | --- | --- |
| `bash` | — | `builtin` | `bash` | — | Foreground & background shell execution |
| `jobs` | `background_jobs` | `builtin` | `job_output`, `job_list`, `job_kill` | — | Background job polling, listing, termination |
| `fs` | `filesystem` | `builtin` | `read`, `write`, `edit` | — | File read, write, exact string replacement |
| `apply_patch` | `patch` | `builtin` | `apply_patch` | — | DSH/Codex `*** Begin Patch` + unified diff patching |
| `search` | `fs_search` | `builtin` | `glob`, `grep` | — | Gitignore-aware file discovery & regex search |
| `todo` | `todo_write` | `builtin` | `todo_write` | — | Structured task list preserved across compaction |
| `admission` | `shell_policy` | `tier_a` | — | `pre_tool` | Blocks sleeps, polling loops, detached processes, pattern kills, fork bombs, root wipes, closed-book/RL hygiene rules |
| `thrash_guard` | `loop_guard` | `tier_a` | — | `pre_step`, `post_tool` | Repetitive-call & consecutive-error loop breaker |
| `spill_policy` | `spill` | `tier_a` | — | `post_tool` | Spills oversized tool outputs to scratch files with head+tail preview |
| `micro_compact` | `pruner` | `tier_a` | — | `pre_step` | Sliding-window compaction of old large tool outputs |
| `compaction` | `context_compact` | `tier_a` | — | `pre_step` | LLM context summarization (`context_window` ratio or explicit trigger) with deterministic fallback |
| `code_structure` | `ast` | `tier_a` | `code_structure` | — | Native `tree-sitter` AST outline & symbol search (7 languages) |
| `subagent` | `delegation` | `tier_a` | `subagent`, `wait_agent`, `list_agents` | `turn_guard` | In-process async child agent delegation with depth cap |
| `ptc` | `run_code`, `hybrid_ptc` | `tier_b` | `run_code` | — | Persistent Python REPL calling Rust tools with deadline exemption |
| `skills` | `skill` | `tier_b` | `skill` | `prompt_section` | `SKILL.md` discovery, `<available_skills>` catalog, on-demand loader |
| `mcp` | — | `tier_b` | `<server>__<tool>` | — | Async MCP JSON-RPC 2.0 Stdio & Streamable-HTTP tool bridge |
| `goal` | — | `tier_b` | `goal` | `prompt_section`, `turn_guard` | Headless multi-round goal state machine & turn guard |
| `action_fusion` | `edit_and_run` | `sol_pi` | `edit_and_run` | — | Fuses `edit`/`write`/`apply_patch` + `then_run` with per-file serialization, SHA-256 interference guard & admission checks |
| `observation_pack` | `obs_recall`, `obs_pack` | `sol_pi` | `obs_recall` | `post_tool`, `pre_step` | Content-addressed `O_NOFOLLOW` archive, cross-call dedup, delayed KV-cache-safe packing, UTF-8 paged recall |
| `evidence_reducer` | `evidence` | `sol_pi` | — | `post_tool` | Fail-open verbatim-quote diagnostic log reduction (`kagari_evidence_receipt_v1`) |
| `economic_compact` | `econ_compact` | `sol_pi` | — | `pre_step` | KV-cache economics compaction gate balancing prefix-rewrite debt vs remaining horizon with window override |
| `kagari_constitution` | `constitution`, `rl_constitution` | `sol_pi` | — | `prompt_section` | Compact (<4 KiB) headless Kagari RL engineering constitution |
| `verify_edits` | `kagari_turn_guard` | `sol_pi` | — | `post_tool`, `turn_guard` | One-shot verification-first turn guard nudging unverified code edits |

---

## 4. Precedence & Platform Flags

Switches resolve deterministically in the following order (later wins), and **fail loud** on any unknown plugin ID:

1. Built-in defaults (all 23 enabled)
2. Coarse tier flags (`--disable-tier-a`, `--disable-tier-b`, `--disable-sol-pi`, `--no-hybrid-ptc`)
3. `--plugins-config <path.json>`
4. CLI `--disable-plugin <id,...>`
5. CLI `--enable-plugin <id,...>`
6. Per-request RPC / batch JSON `plugins` -> `disable_plugins` -> `enable_plugins`

### Production Platform Flags (`run`, `batch`, `fork`, `serve-rpc`)

- `--top-logprobs <N>` (e.g. `20` for MinT/OPD/TIS pipelines)
- `--reasoning-effort <val>` (forwarded verbatim, e.g. `low`, `medium`, `high`, `max`)
- `--extra-body <JSON|@file.json>` (merged into `/v1/chat/completions` body)
- `--context-window <N>` (default `200000`) & `--compaction-trigger-tokens <N>`
- `--upstream-wait-budget-sec <SECS>` (default `3600`; retry waits excluded from `max_wall_ms`)
- `--no-proxy` (RFC1918 private networks & loopback bypass proxies automatically)
- `--closed-book-mode` & `--strict-rl-hygiene` (benchmark anti-cheat & RL sandbox hygiene)
- `--ledger-path <PATH>` (optional append-only `0o600` JSONL telemetry ledger)
- `SIGTERM` / `SIGINT` graceful flush: cleanly writes `turn/end`, flushes `--session-log` & `--verl-out`, kills child process groups.

---

## 5. Trajectory Metadata Contract

Every trajectory emitted by `run`, `batch`, `fork`, and `serve-rpc` attaches:

```json
{
  "metadata": {
    "ablation": {
      "active_plugins": ["bash", "jobs", "fs", "..."],
      "disabled_plugins": ["subagent", "ptc"]
    },
    "efficiency_ledger": {
      "total_entries": 4,
      "action_fusion": { "total": 1, "succeeded": 1, "failed": 0, "skipped": 0, "saved_turns": 1, "total_duration_ms": 120 },
      "observation_pack": { "archived": 1, "deduped": 0, "packed": 1, "recalled": 1, "saved_bytes": 14320 },
      "evidence_reducer": { "accepted": 1, "skipped": 0, "fallback": 0, "saved_bytes": 28400, "total_quotes": 5 },
      "economic_compact": { "compact": 0, "defer": 1, "window_override": 0, "total_saving_tokens": 0 }
    }
  }
}
```
