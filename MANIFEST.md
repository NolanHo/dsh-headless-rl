# `dsh-headless-rl` Self-Contained Packaging & Ablation Manifest

This repository is a **self-contained, zero-external-repo** Rust + Python workspace for high-concurrency Agentic RL rollouts, trajectory forking, and per-plugin ablation benchmarks. Any experiment or packaging agent can build, package, and run everything from this repository alone.

---

## 1. Repository Layout

```text
dsh-headless-rl/
├── Cargo.toml                 # Workspace root (7 Rust crates, release binary: `dsh-rl`)
├── Cargo.lock                 # Reproducible Rust dependency lockfile
├── ablation.example.json      # Declarative 17-plugin toggle template
├── MANIFEST.md                # This self-contained packaging & ablation index
├── README.md / README_ZH.md   # Quick start, benchmarks, CLI & Python examples
├── crates/
│   ├── rl-protocol/           # DSH Session v4 (.v4.jsonl.zstd), VerlTrajectoryRecord, token stitching
│   ├── rl-sandbox/            # ExecutionBackend: local, docker:<container>, exec-agent:<uds>
│   ├── rl-llm/                # OpenAI/vLLM/SGLang SSE client with token_ids + logprobs passthrough
│   ├── rl-core/               # AgentRunner loop, static Plugin/Tool registry, seq-level fork
│   ├── rl-tools/              # 6 built-in workspace tool groups (11 official DSH 0.4.0 tools)
│   ├── rl-plugins/            # 7 Tier A + 4 Tier B native Rust plugins + `ablation.rs` switch catalog
│   └── rl-cli/                # Single binary `dsh-rl` (run, batch, fork, serve-rpc, plugins, inspect, export-verl)
└── python/
    └── dsh_headless_rl/       # Pure-Python (stdlib-only) Verl/Mint/GRPO RPC client + E2E tests
```

---

## 2. Building & Packaging a Self-Contained Experiment Bundle

### Build the Release Binary

```bash
cargo build --release --bin dsh-rl
# Output: ./target/release/dsh-rl (~18 MiB single binary)
```

### Package a Portable Tarball (Binary + Python Bridge + Ablation Template)

```bash
mkdir -p dist/dsh-headless-rl-bundle
cp target/release/dsh-rl dist/dsh-headless-rl-bundle/
cp ablation.example.json MANIFEST.md README.md dist/dsh-headless-rl-bundle/
cp -R python/dsh_headless_rl dist/dsh-headless-rl-bundle/python-dsh-headless-rl
tar -czf dist/dsh-headless-rl-bundle.tar.gz -C dist dsh-headless-rl-bundle
```

The resulting tarball contains **everything** needed by a training or evaluation worker (no Node.js, no npm, no external Python packages — only Python >= 3.10 stdlib and optional `python3` if the `ptc` plugin is enabled).

---

## 3. Complete 17-Plugin Ablation Catalog

Run `./target/release/dsh-rl plugins` (or `--json` / RPC `plugins.list`) at any time to inspect the authoritative catalog compiled into the binary.

| Plugin ID | Aliases | Tier | Tools Exposed | Hooks | Purpose |
| --- | --- | --- | --- | --- | --- |
| `bash` | — | `builtin` | `bash` | — | Foreground & background shell execution |
| `jobs` | `background_jobs` | `builtin` | `job_output`, `job_list`, `job_kill` | — | Background job polling, listing, termination |
| `fs` | `filesystem` | `builtin` | `read`, `write`, `edit` | — | File read, write, exact string replacement |
| `apply_patch` | `patch` | `builtin` | `apply_patch` | — | DSH/Codex `*** Begin Patch` + unified diff patching |
| `search` | `fs_search` | `builtin` | `glob`, `grep` | — | Gitignore-aware file discovery & regex search |
| `todo` | `todo_write` | `builtin` | `todo_write` | — | Structured task list preserved across compaction |
| `admission` | `shell_policy` | `tier_a` | — | `pre_tool` | Blocks long/infinite sleeps, polling loops, fork bombs, root wipes |
| `thrash_guard` | `loop_guard` | `tier_a` | — | `pre_step`, `post_tool` | Repetitive-call & consecutive-error loop breaker |
| `spill_policy` | `spill` | `tier_a` | — | `post_tool` | Spills oversized tool outputs to scratch files with head+tail preview |
| `micro_compact` | `pruner` | `tier_a` | — | `pre_step` | Sliding-window compaction of old large tool outputs |
| `compaction` | `context_compact` | `tier_a` | — | `pre_step` | LLM context summarization with deterministic fallback |
| `code_structure` | `ast` | `tier_a` | `code_structure` | — | Native `tree-sitter` AST outline & symbol search (7 languages) |
| `subagent` | `delegation` | `tier_a` | `subagent`, `wait_agent`, `list_agents` | `turn_guard` | In-process async child agent delegation with depth cap |
| `ptc` | `run_code`, `hybrid_ptc` | `tier_b` | `run_code` | — | Persistent Python REPL calling Rust tools with deadline exemption |
| `skills` | `skill` | `tier_b` | `skill` | `prompt_section` | `SKILL.md` discovery, `<available_skills>` catalog, on-demand loader |
| `mcp` | — | `tier_b` | `<server>__<tool>` | — | Async MCP JSON-RPC 2.0 Stdio & Streamable-HTTP tool bridge |
| `goal` | — | `tier_b` | `goal` | `prompt_section`, `turn_guard` | Headless multi-round goal state machine & turn guard |

---

## 4. Precedence & Ablation Recipes

Switches resolve deterministically in the following order (later wins), and **fail loud** on any unknown plugin ID:

1. Built-in defaults (all 17 enabled)
2. Coarse tier flags (`--disable-tier-a`, `--disable-tier-b`, `--no-hybrid-ptc`)
3. `--plugins-config <path.json>`
4. CLI `--disable-plugin <id,...>`
5. CLI `--enable-plugin <id,...>`
6. Per-request RPC / batch JSON `plugins: { "<id>": true|false }`
7. Per-request RPC / batch JSON `disable_plugins: [...]`
8. Per-request RPC / batch JSON `enable_plugins: [...]`

### CLI Leave-One-Out & Additive Examples

```bash
# Inspect all 17 plugins as JSON
./target/release/dsh-rl plugins --json

# Leave-one-out: disable subagent and code_structure only
./target/release/dsh-rl run --disable-plugin subagent,code_structure --cwd . --prompt "..."

# Additive: bare workspace tools + ONLY admission + ptc
./target/release/dsh-rl run \
  --disable-tier-a --disable-tier-b \
  --enable-plugin admission,ptc \
  --cwd . --prompt "..."

# Config-file driven matrix run
./target/release/dsh-rl batch \
  --plugins-config ./ablation.example.json \
  --input prompts.jsonl \
  --output trajectories.jsonl
```

### Python / Verl Per-Request Ablation

```python
from dsh_headless_rl import DshRlClient, RolloutRequest

with DshRlClient("./target/release/dsh-rl", base_url="...", api_key="...", model="...") as client:
    catalog = client.list_plugins()  # 17 descriptors

    # Leave-one-out ablation in one daemon without restarting
    res = client.run(
        RolloutRequest(
            prompt="Solve the failing test",
            cwd="/path/to/task",
            disable_plugins=["ptc", "subagent"],
        )
    )
    print(res.metadata["ablation"])
    # {"active_plugins": [...], "disabled_plugins": ["subagent", "ptc"]}
```

---

## 5. Trajectory Metadata Contract

Every trajectory emitted by `run`, `batch`, `fork`, and `serve-rpc` attaches:

```json
{
  "metadata": {
    "ablation": {
      "active_plugins": ["bash", "jobs", "fs", "..."],
      "disabled_plugins": ["subagent", "ptc"]
    }
  }
}
```

Combined with `(token_ids, logprobs, loss_mask)` and optional `--session-log <path>.v4.jsonl.zstd`, every ablation run is self-describing and directly replayable in DSH `0.4.0`.
