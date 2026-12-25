# dsh-headless-rl

**面向高并发 Agentic RL（GRPO / PPO / Verl / Mint / SGLang / vLLM）的超轻量纯 Rust 无头 DeepSeek Harness 运行时。**

> [English Documentation (README.md)](./README.md)

---

## 为什么做 `dsh-headless-rl`？

Node.js / Cordis 版本的 Agent Harness 单个进程即携带约 500–2,000 MiB 的 V8 与模块图底噪，在 64–512 路并发 RL Rollout 时内存与启动开销会迅速成为瓶颈。`dsh-headless-rl` 使用静态 Trait 分发在纯 Rust 中重写了无头 `AgentLoop`、DSH **Session Format v4** 持久化、全部内置工作区工具以及 **全部 Tier A + Tier B 核心插件**，并通过直通 `token_ids` 与 `logprobs` 实现**零训推不一致**。

### 实测性能基准（Release 二进制，Linux x86_64）

| 指标 | Node.js DSH (`0.4.0-alpha.1`) | `dsh-headless-rl` (`dsh-rl`) |
| --- | --- | --- |
| 分发形态 | Node.js + `node_modules` | **18 MiB** 单文件二进制 |
| 常驻守护进程空载 RSS | ~638 MiB（优化后）– 2,075 MiB | **5.39 MiB** |
| 32 路并发多轮 Rollout 峰值 RSS | 多进程数 GB | **总计 52.72 MiB**（**1.65 MiB / 路**） |
| CLI 冷启动耗时 | ~800–1,500 ms | **24.9 ms**（最小）/ **32.1 ms**（中位数） |
| 会话回放兼容性 | 原生 DSH v4 | **100% 兼容 DSH v4**（多帧校验 Zstd，可直接用 `dsh-web` 打开） |

---

## 核心特性

### 1. 零训推不一致（vLLM / SGLang + Verl / Mint）
- 原生向兼容 OpenAI 的推理后端（`vLLM`、`SGLang`、`Ferrite`、`DeepSeek API`）透传 `return_token_ids: true`、`logprobs: true` 与可选 `prompt_token_ids`。
- 每一步捕获 `StepTokenTrace`（`prompt_token_ids`、`response_token_ids`、`response_logprobs`、`finish_reason`），并以 `ignorable: true` 写入 `plugin:rl/tokens` 事件，保证官方 DSH 读取器无损兼容。
- 无需重新 tokenize 即可确定性拼接多轮 `(token_ids, logprobs, loss_mask)`：`loss_mask[i] == 1` 对应模型生成 token，`0` 对应系统/用户/工具观测增量 token。

### 2. 确定性 Seq 级轨迹分叉（GRPO / 树搜索）
- 通过 `dsh-rl fork` 或 `AsyncDshRlClient.fork(...)`，从任意已有 `session.v4.jsonl(.zstd)` 的指定 `seq` 瞬间分叉出 `K` 条并行轨迹。
- 完整保留 DSH v4 血缘字段（`parentSession`、`isSeeded`、`inheritedEventCount`），便于在 `dsh-web` 中可视化对比不同 RL 分支。

### 3. 1:1 对齐官方 DSH 0.4.0 工具名、原生 Tier A/B 与纯 Rust SoL-Pi 四件套

所有面向模型的工具名与主参数 Schema 与官方 DSH 0.4.0 保持 1:1 对齐，同时将 SoL-Pi 效率四件套与 Kagari RL 纪律完整纯 Rust 化（**零 Node.js / 外部运行时依赖**）：

- **内置工具（`rl-tools`）**：`read`、`write`、`edit`、`apply_patch`（DSH/Codex + Unified Diff）、`glob`、`grep`、`bash`、`job_output`、`job_list`、`job_kill`、`todo_write`。
- **Tier A 核心插件（`rl-plugins::tier_a`）**：`admission`（命令位 `nohup`/`disown`/`setsid`、`pkill`/`killall`、长 `sleep`/轮询、Fork 炸弹、高危根路径破坏，以及可选 `--closed-book-mode` 与 `--strict-rl-hygiene`）、`thrash_guard`、`spill_policy`、`micro_compact`、`compaction`（按 `--context-window` 比例或显式阈值触发，支持 `economic_compact` 门控）、`code_structure`（7 语言原生 `tree-sitter` AST）、`subagent`。
- **Tier B 进阶插件（`rl-plugins::tier_b`）**：`ptc`（`run_code` 常驻 Python REPL + 回调工具免超时计时，支持 `--no-hybrid-ptc` 独立开关）、`skills`、`mcp`、`goal`。
- **SoL-Pi 四件套 + Kagari RL（`rl-plugins::sol_pi`）**：
  - `action_fusion`（`edit_and_run`）：文件修改 + 验证命令融合，含 canonical realpath 串行队列、写后 SHA-256 防并发篡改与 `admission` 准入校验。
  - `observation_pack`（`obs_recall`）：内容寻址 `O_NOFOLLOW` 归档、跨调用去重、延迟替换保 KV-Cache 与 UTF-8 安全分页召回。
  - `evidence_reducer`：零 LLM 默认确定性归约，严格 4 门 fail-open 校验生成逐字引用回执 `kagari_evidence_receipt_v1`（命中密钥自动跳过）。
  - `economic_compact`：基于 KV-Cache 写/读成本比与剩余步数 `E[R]` 的动态压缩门控，贴近窗口红线时无条件触发 `window_override`。
  - `kagari_constitution`（<4 KiB 精简 RL 宪法）与 `verify_edits`（未验证代码修改一次性提醒 TurnGuard）。
- **可插拔执行后端（`rl-sandbox`）**：`local`（进程组清理，推荐在容器内直接运行 musl 静态二进制）、`docker:<container>`（含防宿主机越狱校验）、`exec-agent:<uds-path>`。

### 4. 单插件粒度消融开关、平台级容错与纯静态 Musl 打包

全部 **23 个模块**（6 组内置工具 + 7 个 Tier A + 4 个 Tier B + 6 个 SoL-Pi / Kagari RL 模块）均支持通过 CLI、JSON 配置、batch JSONL、RPC 或 Python `RolloutRequest` 独立卸载或开启；传入未知插件名立即显式报错。

- **纯静态 musl 容器通吃二进制**：`make release-musl` 生成零 `libc.so` 依赖的 `x86_64-unknown-linux-musl` 单文件，直接挂载进 Ubuntu 18.04–24.04 / Debian / Alpine 镜像以 `--backend local` 运行。
- **生产分布式沙箱平台能力**：全入口统一支持 `--top-logprobs`、`--reasoning-effort`、`--extra-body <JSON|@file>`、`--context-window`、`--upstream-wait-budget-sec`（默认 `3600s`、4xx fail-fast、5xx/429 指数退避 + `Retry-After` 且重试等待不扣减活跃 `max_wall_ms`）、RFC1918 私网/Docker 网关自动免代理（`--no-proxy`）、`SIGTERM`/`SIGINT` 优雅落盘并清理全部子进程组。
- 查看全部 23 个插件清单：`./target/release/dsh-rl plugins`（或 `--json` / `client.list_plugins()`）。
- 声明式模板：[ablation.example.json](./ablation.example.json) ｜ 完整自包含清单：[MANIFEST.md](./MANIFEST.md)。

```bash
# Leave-one-out 消融：仅卸载 action_fusion 与 subagent
./target/release/dsh-rl run --disable-plugin action_fusion,subagent --cwd . --prompt "..."

# Additive 消融：关闭全部 Tier A + B + SoL-Pi 后仅开启 admission + ptc + action_fusion
./target/release/dsh-rl run \
  --disable-tier-a --disable-tier-b --disable-sol-pi \
  --enable-plugin admission,ptc,action_fusion \
  --cwd . --prompt "..."

# 使用声明式 JSON 配置文件
./target/release/dsh-rl run --plugins-config ./ablation.example.json --cwd . --prompt "..."
```

每条输出的轨迹都会自动写入 `metadata.ablation` 与 `metadata.efficiency_ledger`，便于消融归因与效率统计。

---

## 快速上手

### 1. 编译发布版

```bash
cargo build --release --bin dsh-rl
```

### 2. 单条 Rollout（对接 vLLM / SGLang / Ferrite OpenAI 接口）

```bash
export DSH_RL_BASE_URL="http://127.0.0.1:8000"
export DSH_RL_API_KEY="your-api-key"
export DSH_RL_MODEL="your-model-name"

./target/release/dsh-rl run \
  --cwd /path/to/repo \
  --prompt "定位并修复失败的单元测试，并用 cargo test 验证。" \
  --session-log ./rollouts/ep0.v4.jsonl.zstd \
  --verl-out ./rollouts/ep0.verl.json

# 传 --no-hybrid-ptc 可单独关闭 `run_code`（保留 skills / MCP / goal）
./target/release/dsh-rl run --no-hybrid-ptc --cwd /path/to/repo --prompt "..."
```

### 3. 批量并发与 GRPO 分叉

```bash
# 单进程 32 路并发执行 prompts.jsonl
./target/release/dsh-rl batch \
  --input prompts.jsonl \
  --output trajectories.jsonl \
  --session-dir ./rollouts \
  --concurrency 32 \
  --temperature 0.7

# 从已有会话日志的 seq=12 确定性分叉 8 路 GRPO 分支
./target/release/dsh-rl fork \
  --parent ./rollouts/ep0.v4.jsonl.zstd \
  --at-seq 12 \
  --branches 8 \
  --output forked_branches.jsonl \
  --temperature 0.8
```

### 4. Python（Verl / Mint / Ray）高并发桥接

仅需一个常驻 `dsh-rl serve-rpc` 进程（空载 5.39 MiB）即可通过 NDJSON stdin/stdout 或 Unix Socket 多路复用数十至数百路并发 Rollout：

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
            prompts=["修复模块 A 的边界问题", "修复模块 B 的并发问题"],
            n_samples=8,
            cwd="/path/to/repo",
            reward_fn=lambda r: 1.0 if r.stop_reason == "completed" else 0.0,
        )
        print(f"已采集 {len(samples)} 条 Verl 轨迹")

asyncio.run(main())
```

---

## 运行测试

```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings

DSH_RL_BIN=./target/release/dsh-rl \
PYTHONPATH=./python/dsh_headless_rl/src \
python3 -m unittest discover -s python/dsh_headless_rl/tests -v
```

## 开源协议

Apache-2.0 — 详见 [LICENSE](./LICENSE)。
