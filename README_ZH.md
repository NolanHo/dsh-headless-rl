# dsh-headless-rl

**面向高并发 Agentic RL（GRPO / PPO / Verl / SGLang / vLLM）与消融驱动 Harness 工程的超轻量纯 Rust 无头 [DeepSeek Harness (DSH)](https://github.com/deepseek-ai/deepseek-harness) 运行时。**

> [English README](./README.md) · [完整使用指南 (docs/USAGE.md)](./docs/USAGE.md) · [消融实验证据 (docs/ABLATION_EVIDENCE.md)](./docs/ABLATION_EVIDENCE.md) · [插件清单 (MANIFEST.md)](./MANIFEST.md)

---

## 为什么选择 `dsh-headless-rl`？

1. **50×–100× 内存开销压缩**：Node.js / Cordis 版本的 Agent Harness 单进程即占 ~600–2,000 MiB RSS。`dsh-headless-rl` 以纯 Rust 静态 Trait 分发重写了无头 `AgentLoop`、DSH **Session Format v4**、全部内置工具与 **25 个可独立卸载的插件**（守护进程空载 **5.39 MiB**，32 路并发平均 **1.65 MiB / 路**）。
2. **零训推不一致**：向 vLLM / SGLang 等推理后端直通 `return_token_ids: true`、`logprobs: true` 与可选 `prompt_token_ids`，无需二次 tokenize 即可确定性拼接多轮 `(token_ids, logprobs, loss_mask)`。
3. **56 轮消融实证的默认配置（~8,000+ 条轨迹）**：每个默认开启的插件和参数均经过多随机种子对照消融与跨模型 Paired LLM Judge 审计，拒绝拍脑袋加提示词或启发式补丁。
4. **单文件静态容器通吃**：支持编译为零 glibc 依赖的纯静态 Linux musl 二进制（基础版 **18 MiB**；开启 `--features rl-cli/embedded-v8` 内嵌 Google V8 `158.1.0` 后 **~69 MiB**），直接挂载进任意 Ubuntu / Debian / Alpine 容器即可运行 TypeScript PTC，无需安装 Node.js 或 Python。

---

## 性能与消融基准

### 运行时性能（Release 二进制，Linux x86_64）

| 指标 | Node.js DSH (`0.4.0`) | `dsh-headless-rl` (`dsh-rl`) |
| --- | --- | --- |
| 分发形态 | Node.js + `node_modules` | **18 MiB** 单文件（内嵌 V8 版 **69 MiB**） |
| 常驻守护进程空载 RSS | ~638 MiB（优化后）– 2,075 MiB | **5.39 MiB** |
| 32 路并发多轮 Rollout 峰值 RSS | 多进程数 GB | **总计 52.72 MiB**（**1.65 MiB / 路**） |
| CLI 冷启动耗时 | ~800–1,500 ms | **24.9 ms**（最小）/ **32.1 ms**（中位数） |
| 会话格式兼容性 | 原生 DSH v4 | **100% 兼容 DSH v4**（`session.v4.jsonl.zstd`，可直接用 `dsh-web` 回放） |

### 消融实验核心结论（Waves 1–13，56 轮对照实验）

在 18 题 / 5 领域容器化编程与系统工程基准上的对照结果（完整账本与跨模型 Paired LLM Judge 审计见 [docs/ABLATION_EVIDENCE.md](./docs/ABLATION_EVIDENCE.md)）：

| 配置 | RAW 通过率 | Clean 通过率（去黑盒漏洞） | Non-D5 通过率 | KV-Cache 命中 | 关键发现 |
| --- | --- | --- | --- | --- | --- |
| Standard 空基线池（`1,176` 条轨迹） | 51.28% | 49.15% | 52.88% | 96.5% | 直接工具调用，无结构化护栏 |
| Standard 默认配置（`W5d`，`144` 条） | 55.56% | 52.21% | 56.25% | 96.6% | 7 段式宪法 + `obs_pack 24K/6` |
| **Pure-PTC TS/V8 + 无偏盲审 v14（`W13a`，`144` 条）** | **59.72%** | **57.35%** | **63.39%** | **96.8%** | **历史最高**；代码任务隐去候选答案消除确认偏差 + 分页 `read_session_turns` |
| **Pure-PTC 结构化全栈默认 v14（`W13b`，`144` 条）** | **57.64%** | **55.88%** | **61.61%** | **93.5%** | `DirtyEditGuard v14` + 无截断 600K 交接（`0/260` 回退）+ `obs_pack` + 盲审 v14（`D4` **58.3%**） |
| **Wave 13 v14 合并池（`288`t）vs Standard 基线（`1,176`t）** | **+7.40%** (`p=0.019`) | **+7.47%** (`p=0.018`) | **+9.62%** (`p=0.017`) | **95.1%** | 全维度统计显著提点 |

---

## 模块架构（25 个可独立开关插件）

所有面向模型的工具名与官方 DSH `0.4.0` 保持 1:1 对齐。运行 `dsh-rl plugins` 查看完整 25 个模块 ID 与默认状态。

| 层级 | 默认开启模块 | 按需开启（研究 / 实验性）模块 |
| --- | --- | --- |
| **内置工具（`rl-tools`）** | `read`、`write`、`edit`、`apply_patch`、`glob`、`grep`、`bash`、`job_output`、`job_list`、`job_kill`、`todo_write` | — |
| **执行面（`rl-plugins::tier_b`）** | `ptc`（推荐 `--ptc-mode pure`：对齐官方 DSH 的 TypeScript `run_code`，支持内嵌 V8 / Node，亦支持 `--ptc-lang python` 与 `hybrid\|off`）、`skills`、`mcp`、`goal` | — |
| **验证与防早停** | `dirty_edit_guard`（零 LLM 确定性宿主状态机，Pure-PTC 默认开启）、`fork_inspector`（**无偏盲审裁判 v14**：零主对话历史独立审计、代码任务隐去候选终答、分页 `read_session_turns` 历史翻阅、`10` 轮只读工具调用、可选 `--fork-inspector-goal-gated` 目标退出门控） | `verify_edits`、`exit_guard` |
| **上下文与交接** | `compaction`（**无截断 7 段式交接简报 Handoff**：`600K` 上限、`max_tokens: None`、Pure-PTC 自适应 `0.25/55K` 斜率触发）、`observation_pack`（`24 KiB / 6` 延迟内容寻址归档 + `O_NOFOLLOW` `obs_recall`）、`spill_policy`（`64 KiB` 极端输出溢出保护） | `micro_compact`、`economic_compact`、`evidence_reducer` |
| **安全策略与工程规范** | `admission`（硬安全拦截；可选 `--block-detached-process`、`--closed-book-mode`、`--strict-rl-hygiene`）、`kagari_constitution`（`auto`：Standard 开启，Pure-PTC 自动关闭，依据 `-6.50%` `p=0.0063` 消融证据） | `action_fusion`（`edit_and_run`）、`code_structure`（7 语言 `tree-sitter`）、`thrash_guard`、`subagent` |

---

## 5 分钟快速上手

> 详细的构建选项、纯静态 musl 容器打包、vLLM/SGLang 端点配置、Verl/GRPO 集成、插件消融方法与排障指南请查阅 **[docs/USAGE.md](./docs/USAGE.md)**。

### 1. 编译 `dsh-rl`

```bash
# 基础编译（TypeScript PTC 使用系统 Node.js，Python PTC 使用 python3）
cargo build --release --bin dsh-rl

# 推荐：编译期嵌入 Google V8（运行时零 Node.js 依赖）
cargo build --release --features rl-cli/embedded-v8 --bin dsh-rl
```

### 2. 运行单条 Rollout（对接 vLLM / SGLang / DeepSeek / OpenAI 兼容接口）

```bash
export DSH_RL_BASE_URL="http://127.0.0.1:8000/v1"
export DSH_RL_API_KEY="your-api-key"
export DSH_RL_MODEL="your-model-name"

# 推荐：Pure-PTC TypeScript/V8 + v14 结构化默认全栈
./target/release/dsh-rl run \
  --ptc-mode pure \
  --cwd /path/to/repo \
  --prompt "定位并修复失败的单元测试，并用 cargo test 验证。" \
  --session-log ./rollouts/ep0.v4.jsonl.zstd \
  --verl-out ./rollouts/ep0.verl.json

# 标准直调工具模式（Standard）
./target/release/dsh-rl run \
  --ptc-mode off \
  --cwd /path/to/repo \
  --prompt "定位并修复失败的单元测试，并用 cargo test 验证。"
```

### 3. 批量并发与确定性 GRPO 分叉

```bash
# 单进程 32 路并发执行 prompts.jsonl
./target/release/dsh-rl batch \
  --ptc-mode pure \
  --input prompts.jsonl \
  --output trajectories.jsonl \
  --session-dir ./rollouts \
  --concurrency 32 \
  --temperature 0.7

# 从已有 DSH v4 日志的 seq=12 确定性分叉出 8 条并行 GRPO 轨迹
./target/release/dsh-rl fork \
  --parent ./rollouts/ep0.v4.jsonl.zstd \
  --at-seq 12 \
  --branches 8 \
  --output forked_branches.jsonl \
  --temperature 0.8
```

### 4. Python 高并发桥接（Verl / Ray / GRPO）

单个常驻 `dsh-rl serve-rpc` 进程（空载 5.39 MiB）可通过 NDJSON stdin/stdout 或 Unix Socket 多路复用数百路并发 Rollout：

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
            prompts=["修复模块 A 的边界问题", "修复模块 B 的并发问题"],
            n_samples=8,
            cwd="/path/to/repo",
            reward_fn=lambda r: 1.0 if r.stop_reason == "completed" else 0.0,
        )
        print(f"已采集 {len(samples)} 条 Verl 轨迹")

asyncio.run(main())
```

---

## 测试验证

```bash
cargo test --workspace
cargo test --workspace --features rl-cli/embedded-v8
cargo clippy --workspace --all-targets -- -D warnings
make test-python
```

## 开源协议

Apache-2.0 — 详见 [LICENSE](./LICENSE)。
