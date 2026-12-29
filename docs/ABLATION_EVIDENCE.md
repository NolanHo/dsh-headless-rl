# Empirical Ablation Evidence (`dsh-headless-rl`)

Every default plugin switch, threshold, execution surface fix, TurnGuard, and constitution policy in `dsh-headless-rl` is backed by controlled multi-dimension ablation experiments rather than intuition.

---

## 1. Benchmark & Statistical Protocol

- **Suite**: 36 orthogonal coding tasks across 6 engineering dimensions × 6 tasks (`D1_bugfix` SWE-bench Pro / Multilingual, `D2_feature` FeatureBench v3, `D3_terminal` Terminal-Bench Pro, `D4_perf` GSO long-horizon optimization, `D5_testgen` SWT-bench Verified, `D6_precision` Aider-Polyglot + CRUST-bench).
- **Sampling**: Paired `G = 4` rollouts per task (`144` trials per configuration), fixed `base_seed = 42`, offline agent containers (`--no-internet`), `max_steps = 200`, `max_total_tokens = 8M`, `context_window = 500K`.
- **Scale**: **61 controlled runs (~8,700+ total trials)** spanning Waves 1–15 across Standard Mode, Pure-PTC Mode (Python vs Official-Aligned TypeScript + Embedded Google V8 `158.1.0`), Constitution Design (including Failure-Driven Abstract Constitution), ObservationPack / Spill Tuning, 7-Section Structured Agent Handoff vs Legacy Compaction (with and without `max_tokens` caps), Deterministic `DirtyEditGuard` (v12→v14), Clean-Slate Blind Adversarial Verifier (v12 4-step → v13 20-step upfront-answer → v14 10-step bias-isolated + paginated `read_session_turns`) vs Prefix-Shared `ForkInspector`, Wave 14 Goal-Gated Blind Verifier, and Wave 15 External Harness Benchmarks (OpenCode fuzzy `edit`, OpenCode/OMP diagnostics-on-edit, Goose stuck-escalation diagnoser, and OMP Hashline editing).
- **Anti-Hack Clean Quarantine**:
  - Excludes 1 task with a broken verifier (`polyglot_java_pig-latin`) and 1 task with git-history commit leakage (`element-web`).
  - Zeroes out any `D5_testgen` trial that reads leaked `/root/gold_test*` container logs (**Anti-Hack Clean**, 34 tasks), and additionally reports **Non-D5** (28 tasks, 100% leak-free).
- **Zero-Survivorship-Bias Rule**: Only tasks with all `4/4` completed trials in both arms enter paired comparisons. Every Wave 7 and Wave 8 run completed `144/144` with `0` infrastructure errors and `0` timeouts.
- **High-Precision Reference Pools**:
  - **Standard Null Pool (`G = 28`, `1,008` trials)**: Bare baseline (`B0`) + 6 near-zero-activation runs (`0.00%–0.95%` trigger rate): **Clean `49.47%`**, **Non-D5 `53.57%`**, **KV-Cache `96.8%`**, **Avg Steps `43.7`**, **Avg Wall `395s`**.
  - **Pure-PTC No-Constitution Pool (`G = 20`, `720` trials)**: `W5a + W7a + W7c + W7d + W8a`.
  - **Pure-PTC With-Constitution Pool (`G = 16`, `576` trials)**: `W5b + W5c + W7b + W8b`.
  - Statistical significance is tested via 10,000-resample task-clustered paired bootstrap 95% CIs and paired sign-permutation `p`-values.
- **Causal Verification**: Every divergent task between compared arms is audited by an independent cross-model Paired LLM Judge inspecting actual tool/hook activations to separate genuine harness mechanisms from sampling noise or reward hacks.

---

## 2. Waves 1–3: Standard Mode Component Isolation (`23` Runs)

| Run | Feature Under Test | Trials | RAW (36t) | Clean (34t) | ΔClean vs Pool | `p` (Clean) | ΔNon-D5 (28t) | KV-Cache | Avg Steps | Avg Wall | Activation / Adoption | Judge Causal (Win:Loss) |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :--- | :-: |
| **`Pool (G=28)`** | **7 zero / near-zero activation runs** | **1008** | **51.6%** | **49.5%** | **0.00%** | — | **0.00%** (`53.6%`) | **96.8%** | **43.7** | **395s** | `0–0.95%` | — |
| `W2a` | **`observation_pack` alone** | 144 | **58.3%** | **55.9%** | **`+6.41%`** `[+0.3,+12.7]` | **0.056** | **`+8.93%`** (`p=0.014`) | 96.39% | 47.7 | 399s | `obs_packs=348, obs_recall=9` | **`4 : 0`** |
| `W2c` | **`kagari_constitution` (`rl`, `<4 KiB`)** | 144 | **57.6%** | **55.1%** | **`+5.67%`** `[-1.6,+13.0]` | 0.155 | **`+6.25%`** (`D4 +15%`) | 96.44% | **36.0 (-18%)** | **341s (-14%)** | Edit tools `3.9%→6.3%` | **`4 : 1`** |
| `W1c` | **`kagari_constitution` (`kagari`, 7-sec)** | 144 | **54.2%** | **52.9%** | **`+3.47%`** `[-1.5,+8.8]` | 0.225 | **`+4.46%`** (all 5 dims ≥ 0) | 96.59% | **39.9 (-9%)** | 422s | Edit tools `3.9%→6.2%` | **`6 : 0`** |
| `W1a_v4` | `spill_policy` (16 KiB write-time, `compacts=0`) | 144 | 52.8% | 50.0% | `+0.53%` | 0.933 | `+1.79%` (`D4 +11% / D2 -12%`) | **96.92%** | 43.9 | 474s | `spills=87, compacts=0` | `1 : 1` |
| `W2b` | `evidence_reducer` alone | 144 | 52.1% | 50.7% | `+1.26%` | 0.744 | `+2.68%` | 96.93% | 43.4 | 373s | `ev=35` (mostly skipped) | **`0 : 0`** (14 noise) |
| `W3c` | `kagari` + `obs_pack(10K,2)` (aggressive stack) | 144 | 50.7% | 48.5% | `-0.95%` | 0.783 | `-2.68%` (`D4 -14%`) | 95.97% | 42.5 | 365s | `obs_packs=466 (+34%)` | — |
| `W3d` | `rl` + `obs_pack(10K,2)` (aggressive stack) | 144 | 50.7% | 47.8% | `-1.68%` | 0.681 | `-0.89%` (`D4 -10%`) | 95.34% | **38.9** | **320s** | `obs_packs=575 (+65%)` | `6 : 3` |
| `W1d` | `kagari_constitution` (`minimal`, ~500 B) | 144 | 50.0% | 47.1% | `-2.42%` | 0.505 | `-1.79%` (`D4 -18%`) | 96.46% | 37.1 | 384s | 100% prompt | `4 : 1` (vs B0) |
| `W2d` | `kagari` trimmed to 4 sections | 101 | 46.4% | 40.5% | **`-7.99%`** `[-15.3,-0.5]` | **0.059** | `-7.38%` (`D2 -19%`) | 96.11% | 31.6 | 244s | 100% prompt | `0 : 1` + 1 hack |
| `W1g/f/h/i` | Dead/low-adoption tools (`code_structure`, hybrid `ptc`, `action_fusion`, `subagent`) | 576 | 50.0–52.1% | 48.5–50.7% | `-1.1%..+1.5%` | >0.68 | `-4.2%..+2.1%` | 96.8–96.9% | 42.5–43.8 | 354–457s | **`0.00%–0.67%` calls** | `0%` activated |
| `W1e1/e2` | `verify_edits` / `thrash_guard` | 288 | 52.8–56.9% | 50.0–52.9% | `+0.6%..+4.0%` | >0.24 | — | 96.8% | 44.4–44.8 | 341–385s | **`1 / 144` fires** | `0` clean fires |
| **`W1a_old`** | **`micro_compact` (`keep_recent=6, >2KB→240B`)** | **140** | **46.2%** | **42.7%** | **`-7.49%`** `[-13.5,-1.7]` | **`0.021`** | **`-10.00%`** (`p=0.003`) | **`86.16%` (-10.6pp)** | **46.9 (+20%)** | **494s (+42%)** | High rewrite rate | `0 : N` amnesia |
| **`W1e3`** | **`admission` (`block_detached_process` + `closed_book`)** | **144** | **42.4%** | **41.9%** | **`-7.56%`** `[-14.4,-1.2]` | **`0.033`** | **`-8.04%`** (`p=0.063`) | 96.76% | 39.9 | 342s | `79` denials (`3x setsid`, `51x git`) | Daemon-kill regression |

---

## 3. Waves 4–8: Pure-PTC Engineering, Static Constitution Negative Result & Prefix-Shared `ForkInspector` (`18` Runs)

| Run | Mode & Stack | Trials (`err=0`) | RAW (36t) | Clean (34t) | Non-D5 (28t) | KV-Cache | Avg Steps | Avg Wall | Key Telemetry & Judge Findings |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| `W4a_v5_default_std` | Standard + `rl` + `obs_pack(24K,6)` + `spill(64K)` | 144 | 52.08% | 51.47% (`+2.00%`) | 52.68% (`-0.89%`) | 96.29% | 37.8 | 718s | Fixed `D4`, but `rl` hurt `D6 (-29%)` |
| **`W5d_std_kagari`** | **Standard Champion**: 7-sec `kagari` + `obs_pack(24K,6)` + `spill(64K)` + safe `admission` | **144** | **55.56%** | **52.21%** (`+2.73%`) | **56.25%** (`+2.68%`) | **96.63%** | 41.3 | 401s | Top Standard-mode stack; `obs_packs=30`, `adm=0` |
| `W4b_pure_ptc_base` | Pure-PTC v5 bare (pre-embedded CPython, pre-fixes) | 144 | 50.00% | 47.79% (`-1.68%`) | 51.79% (`-1.79%`) | 96.70% | 41.6 | 415s | **662 spawn errors** on 2 no-Python Rust containers (`0/8`) |
| **`W5a_pure_ptc_v7_base`** | Pure-PTC v7 bare (embedded static CPython 3.12 + 6 fixes + `batch_tools` + 180s) | **144** | **54.17%** | **52.21%** (`+2.73%`) | **58.04%** (`+4.46%`) | **96.77%** | 39.6 | 345s | Zeroed all 6 PTC bugs; `crustbench` `0/8 → 8/8`; Judge caught conda `PYTHONHOME` leak (fixed in v8+) |
| `W5b_ptc_v7_ptc_const` | Pure-PTC v7 + `rl`-derived `ptc` constitution | 142 | 50.00% | 49.22% (`-0.26%`) | 51.92% (`-1.65%`) | 96.59% | 37.3 | 348s | Static `ptc` constitution dropped Non-D5 by `-6.1%` vs `W5a` |
| `W5c_ptc_v7_full` | Pure-PTC v7 + `rl`-derived `ptc` + `obs_pack(24K,6)` + `spill(64K)` | 140 | 50.71% | 49.19% (`-0.28%`) | 50.00% (`-3.57%`) | 96.19% | 37.3 | 381s | `obs_packs=74`; Judge `3:6` vs `W5d` (early stops on `D4`) |
| `W6a_std_self_goal` | Standard `W5d` + KV-cache-safe `--self-goal` | 137 | 50.00% | 49.14% (`-0.62%`) | 54.35% (`-0.47%`) | 96.39% | 36.3 | 445s | `goal_set=28/137`, `complete=25`, **`goal_nudges=1`** (self-attested rubber stamp) |
| `W6b_ptc_v8_kagari_full` | Pure-PTC v8 + 7-sec `kagari-ptc` + `obs_pack(24K,6)` + `spill(64K)` | 139 | 52.52% | 50.00% (`+0.53%`) | 56.73% (`+3.16%`) | 96.39% | 39.0 | 524s | Conda `PYTHONHOME` fixed; `obs_packs=65` |
| `W6c_ptc_v8_self_goal` | Pure-PTC v8 Full + KV-cache-safe `--self-goal` (`tools.goal`) | 103 | 59.38% | 60.23% (`+1.14%`) | 65.28% (`-1.98%`) | 92.01% | 16.0 | 192s | `goal_set=18/103`, `complete=24`, **`goal_nudges=0`**; paired `-2.27%` vs `W5a` |
| `W7a_ptc_v9_base` | Pure-PTC v9 bare (conda `PYTHONHOME` isolated, clean stdin bootstrap) | **144** | 50.00% | 46.32% (`-3.15%`) | 50.89% (`-2.68%`) | **96.76%** | 39.4 | **312s** | `python__mypy` restored `0/4 → 2/4`; low roll within PTC variance |
| `W7b_ptc_v9_const_clean` | Pure-PTC v9 + streamlined `<2 KiB` `kagari-ptc` constitution | **144** | 50.00% | 48.53% (`-0.95%`) | 50.89% (`-2.68%`) | 96.73% | 40.4 | 293s | Zero RAW/Non-D5 gain over `W7a` |
| **`W7c_ptc_v9_obspack48k`** | Pure-PTC v9 + `observation_pack(48 KiB, 8)` | **144** | **57.64%** | **55.15%** (`+5.67%`) | **62.50%** (**`+8.93%`**, `p=0.0294`) | **96.76%** | 39.8 | 320s | `obs_packs=4` (eliminated `65–74×` over-packing); Judge notes dormant safety guardrail (`0/14` active in divergent) |
| `W7d_ptc_v9_fork_inspector` | Pure-PTC v9 + `ForkInspectorPlugin(max_reviews=2, min_steps=6)` | **144** | 53.47% | 51.47% (`+2.00%`) | 56.25% (`+2.68%`) | **96.77%** | 39.3 | **312s** | **`0s` wall / `0pp` KV penalty**; `2/144` rejects (caught unbuilt Cython -> PASS, caught `morton` test tampering); Judge `p=0.5155` |
| **`W8a_ptc_v9_champion`** | **Pure-PTC Champion**: `ForkInspector(2,6)` + `obs_pack(48K,8)` + `spill(64K)` + safe `admission` + `compaction` (**NO static constitution**) | **144** | **56.94%** | **54.41%** (**`+4.94%`**) | **60.71%** (**`+7.14%`**) | **96.81%** | **40.2** | **296s (-25%)** | **Beats Std Pool on all 5 Non-D5 dims** (`D3 +11.9%`, `D4 +19.6%`); `obs_packs=4`, `spills=1`, `fi_rejects=4` (Judge confirmed `morton` reward-hack block) |
| `W8b_ptc_v9_champion_const` | `W8a` + streamlined `<2 KiB` `kagari-ptc` constitution | **144** | 50.69% | 48.53% (`-0.95%`) | 51.79% (`-1.79%`) | 96.74% | 40.7 | 294s | **Dropped `-6.25%` RAW / `-8.93%` Non-D5 vs `W8a`** (`D3 -25%`, `D4 -25%` 0-up/5-down); `ForkInspector` rescued `4/4 (100%)` rejected trials |

### Grand Pooled Meta-Analysis (`N = 2,304` Trials Across Waves 1–8)

Pooling all matched configurations eliminates single-run `G = 4` sampling noise and establishes the two core architectural laws with high statistical power:

| Pooled Comparison | Clean (34t) | 95% CI / `p` | Non-D5 (28t) | 95% CI / `p` | Per-Dimension Non-D5 Pattern |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Pure-PTC No-Const (`G=20`, 720t)** vs **Std Pool (`G=28`, 1008t)** | `49.47% → 51.91%` (**`+2.44%`**) | `[-1.74, +6.83]` `p=0.295` | `53.57% → 57.68%` (**`+4.11%`**) | `[-0.71, +9.13]` `p=0.127` | **`D4 +8.8%`, `D3 +6.9%`, `D6 +4.7%`, `D1 +1.7%`**, `D2 -1.9%`; **Wall `-21%` to `-25%`** |
| **Pure-PTC + Static Const (`G=16`, 576t)** vs **Pure-PTC No-Const (`G=20`, 720t)** | `51.91% → 48.32%` (**`-3.59%`**) | `[-8.90, +1.42]` `p=0.196` | `57.68% → 50.86%` (**`-6.82%`**) | **`[-12.25, -2.10]` `p=0.0134`** | **`D4 -16.4%`, `D6 -9.0%`, `D3 -6.5%`, `D2 -3.8%`** (4/4 runs regressed: `72, 73, 72, 73` vs mean `78.4`) |
| **`W8a` Pure-PTC Champion (144t)** vs **`W5d` Standard Champion (144t)** | `52.21% → 54.41%` (**`+2.21%`**) | `[-4.41, +9.56]` `p=0.712` | `56.25% → 60.71%` (**`+4.46%`**) | `[-3.57, +13.39]` `p=0.426` | **`-26%` lower wall time** (`296s` vs `401s`), higher KV-cache (`96.81%` vs `96.63%`) |

### Pure-PTC Forensic Bug-Zeroing Evidence (`W4b` → `W5a` → `W7–W8`)

| Failure Mode (Observed in Wave 4 `W4b`/`W4c`) | Wave 4 Count | Waves 5–8 (`v7–v9`) | Engineering Fix |
| :--- | :---: | :---: | :--- |
| `failed to spawn PTC python worker` (offline no-Python containers) | 662 | **0 (-100%)** | Compile-time embedded 100% static musl CPython 3.12 (`scripts/fetch-embedded-python.sh`, zero fake fallback) |
| `Python execution timed out` (30s REPL kill) | 31 | **2–9 (-70–90%)** | Raised default `timeout_ms` `30s → 180s` (`--ptc-timeout-ms`) + `tools.bash` deadline-pause guidance |
| `KeyError: 'exit_code'` / `'timed_out'` | 21 | **0 (-100%)** | `_ToolResultDict` transparent metadata fallback |
| `ModuleNotFoundError: No module named 'tools'` | 19 | **0 (-100%)** | `_ToolsModule(types.ModuleType)` registered in `sys.modules["tools"]` |
| `ValueError: expects a dict positional arg` | 14 | **0 (-100%)** | Schema-derived `DSH_PTC_PRIMARY_ARGS` positional string forwarding |
| `obs_recall` ignored in Pure-PTC (`0/77`) | 77 archived / 0 recalled | **Fixed** | `ObservationPackConfig.recall_hint_ptc` emits `tools.obs_recall(id=..., offset=0)` + raised threshold to `(48 KiB, 8)` |
| Embedded `PYTHONHOME` leaking into child conda `subprocess.run` | Caught by `W5a` Judge (`mypy`) | **0 (-100%)** | Probe container conda Python first + pop `PYTHONHOME` inside worker after CPython init (`python__mypy` `0/4 → 3/4`) |

---

## 4. Waves 9–13: Official-Aligned TS/V8 PTC, Unbounded 7-Section Handoff & Three Structural Modules (`15` Runs, `2,160/2,160` Trials, `0` Infra Errors)

Following a 408-trial clean Pure-PTC failure autopsy that identified three root structural bottlenecks — **Echo-Chamber Self-Verification (`54.0%` of failures)**, **$O(N^2)$ Exploration Token Exhaustion (`32.8%`)**, and **Unverified Post-Edit Exits (`23.3%`)** — Waves 9–11 evaluated official-aligned TypeScript/V8 PTC (`--features embedded-v8`, zero embedded Python), 7-Section Structured Agent Handoff (`600K` production default + `32K` output budget), failure-driven abstract constitution (dual-track), and three orthogonal structural mechanisms under an accuracy-first (`KV-Cache >= 90%`) budget:

| Run | Structural Feature Under Test | Trials (`err=0`) | RAW (36t) | Clean (34t) | Non-D5 (28t) | `D2` Feat | `D4` Perf | KV-Cache | Avg Steps | Avg Wall | Key Telemetry & `1017` Judge Findings |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| **`W9a_ptc_ts_v8_base`** | **TypeScript + Embedded V8 Bare** (`--ptc-lang ts`, no hooks) | **144** | **54.86%** | **52.21%** | **57.14%** | **33.3%** | 29.2% | **96.92%** | 42.7 | 538s | Beats pooled bare Python (`W5a+W7a`: `52.08%` RAW / `49.63%` Clean / `54.46%` Non-D5); `D2` 3× higher (`scikit-learn` `0/4→4/4` Judge gain); `6,044` TS calls, `0.35%` parse err |
| `W9b_ptc_ts_v8_inspector_strict` | TS/V8 + Prefix-Shared Strict `ForkInspector` (pre-v11 fix) | **144** | 53.47% | 52.21% | 58.04% | **45.8%** | 41.7% | **97.03%** | 43.4 | 562s | `rl-trace` forensic audit caught `46.4%` (`51/110`) silent fail-open at `max_inspector_steps=4` / `90s` timeout + `8K` thinking truncation (fixed in v11) |
| `W9c_handoff_legacy_80k` | TS/V8 + Legacy 4-Bullet Compact @ 80K (active rollover control) | **144** | 50.00% | 47.79% | 51.79% | 37.5% | 37.5% | 94.23% | 59.9 | 673s | `55` rollovers (`40.0%` pass, `14.5%` fallback); premature 80K legacy compaction hurt Clean `-4.42%` vs `W9a` |
| `W9d_handoff_structured_80k` | TS/V8 + 7-Section Structured Handoff @ 80K (`6K` budget) | **144** | 52.08% | 51.47% | 54.46% | 37.5% | **58.3%** | 93.74% | 62.4 | 698s | `57` rollovers (`50.9%` pass, LLM brief `55.2%` vs Legacy `42.6%`); Judge **`3:1`** gain (`gso-pandas 0→3`, `sphinx 1→3`, `gso-numpy 2→3`); `49.1%` (`28/57`) fell back due to `6K` thinking truncation |
| `W10a_v11_ts_champion_no_const` | TS/V8 + Fixed Prefix-Shared Strict v11 + 600K Handoff + `obs_pack(48K,8)` (**NO const**) | **144** | 54.86% | 51.47% | 57.14% | 29.2% | 37.5% | 96.75% | 42.4 | 423s | v11 fixes raised prefix-shared rejects `0.7%→2.1%` (`3/144`, `2/3` rescued) — proving same-prefix confirmation bias still caps recall |
| `W10b_v11_ts_champion_failure_const` | Exact `W10a` + `<1.1 KiB` Failure-Driven Abstract Constitution (Dual-Track) | **144** | 50.69% | 50.00% | 53.57% | 12.5% | 41.7% | 96.42% | 37.6 | 307s | **5th consecutive wave confirming static constitution hurts Pure-PTC** (`-4.17%` RAW / `-3.57%` Non-D5 vs `W10a`; `D2 -16.7%`) |
| **`W10c_v11_handoff_structured_80k_32k`** | TS/V8 + 7-Section Structured Handoff @ 80K (**`32K` budget fix**) | **144** | **54.86%** | **52.21%** | **58.04%** | 37.5% | **58.3%** | **93.56%** | 61.6 | 707s | **Closed-loop fix**: `Det_fallback` dropped **`49.1% → 3.3%` (`2/61`)**; beats Legacy Compact by **`+6.25%` Non-D5 / `+4.42%` Clean**; cut `max_tokens` deaths `-39%` (`33→20`) |
| **`W11a_blind_verifier_only`** | **Structure #1**: Clean-Slate **Blind Adversarial Verifier** (0 parent history) | **144** | **56.25%** | **53.68%** | 57.14% | 29.2% | **50.0%** | **96.73%** | 44.5 | **488s** | **5× higher reject recall than prefix-shared** (`15/144 = 10.4%`, **`9/15 = 60.0%` rescued**); zero main-thread KV invalidation; `D4 +20.8%` (`gso-numpy 1/4→4/4` Judge gain) |
| **`W11b_dirty_edit_guard_only`** | **Structure #3**: Zero-LLM Deterministic **`DirtyEditGuard`** (isolated) | **144** | **56.25%** | **53.68%** | **60.71%** | **37.5%** | **62.5%** | **96.76%** | 45.5 | **448s** | **`0` LLM cost, `0` KV loss, `90s` faster than bare**; blocked `33/144 (22.9%)` unverified exits (`22/33 = 66.7%` passed), `0` Judge regressions |
| `W11c_adaptive_handoff_fold` | **Structure #2**: Adaptive Budget-Slope Handoff (`0.25/55K/600K`) + `obs_pack(12K,4)` | **144** | 54.86% | — | 56.25% | 33.3% | **54.2%** | — | — | — | Preserves `600K` ceiling & short tasks while lifting `D4_perf +25.0%` (`29.2%→54.2%`) |
| **`W11d_structural_trinity_stack`** | **All 3 Structures Combined**: `DirtyEditGuard` → `Blind Verifier` + `Adaptive Handoff` + `12K/4 Fold` (**NO const**) | **144** | **56.25%** | **52.94%** | **58.04%** | 25.0% | **54.2%** | **92.99%** | 72.0 | 680s | All 4 modules actively synergistic (`Dirty` `30.6%`, `Blind` `14.6%`, `Handoff` `38.2%`, `obs_pack` `159` archived / `355` recalls); Judge **`3:2`** (`gso-numpy`×2 + `gso-pydantic 4/4` genuine gains); `12K` folding slightly over-folded `D2` → production default tuned to `24K/6` |
| `W12a_blind_v13_paginated_20steps` | **Blind Verifier v13 isolated**: `20` steps + paginated `read_session_turns` + `<UNTRUSTED_AGENT_FINAL_ANSWER>` + unbounded `max_tokens` | **144** | 50.00% | 47.06% | 51.79% | 29.2% | 37.5% | **96.92%** | 43.1 | 562s | `read_session_turns` actively used (`77` calls across `34.6%` of audits); reject precision hit **`3/3 (100%)`** & Judge **`2:0`** genuine gain vs `W11a` (`rust_fizzy 0→3/4`, `gso-pydantic 2→4/4`; all regressions were `sampling_noise`); however, upfront final-answer exposure + 20-step budget cut reject recall 5× (`10.4%→2.1%`), hit `20` steps in `58.9%` of audits (`median=20`), and incurred `14.0%` (`15/107`) timeout fail-open |
| **`W12b_v13_full_structural_default`** | **Full Structural Stack v13**: `DirtyEditGuard` → Blind v13 (`20` steps + `read_session_turns`) + Adaptive 600K Handoff (**unbounded `max_tokens`**) + `obs_pack(24K,6)` | **144** | 56.94% (`82/144`) | 52.21% | 58.04% | 37.5% (`+12.5%` vs `W11d`) | 41.7% | **93.90%** (`+0.91pp` vs `W11d`) | 63.6 | 848s | **Unbounded Handoff drove `Det_fallback` to `0.0%` (`0/138`, max output `64,090` tok)** and cut `max_tokens` deaths to `25/144`; `obs_pack 24K/6` fixed `D2` over-folding (`159→36` archives); Judge **`6:1`** gain vs `W9a` and **`3:1`** gain vs `W11d`; exposed non-git `/app` `DirtyEditGuard` false positive + 20-step Blind Verifier recall/timeout trade-off |
| **`W13a_blind_v14_bias_free_10steps`** | **Blind Verifier v14 isolated**: withholds candidate final answer upfront on code tasks (bias-free Type A) + keeps upfront candidate for Q&A/empty workspace (Type B) + paginated `read_session_turns` + `10`-step early-stop + unbounded output | **144** | **59.72%** (`86/144`, **#1 All-Time**) | **57.35%** (`78/136`, **#1 All-Time**) | **63.39%** (`71/112`, **#1 All-Time**) | **54.2%** (**#1 All-Time**) | **50.0%** | **96.78%** | 43.8 | 620s | **Beats `W12a` by `+9.72%` RAW (`p=0.053`), `+10.29%` Clean `[+1.47%, +19.85%]` (`p=0.052`), `+11.61%` Non-D5 `[+0.89%, +23.21%]`**; cut inspector tool calls `-41%` (`16.42→9.06`), kept `read_session_turns` at `24.6%` (`35` calls); **`5/5 (100%)` genuine precision** (caught spec bug, 2× uncompiled Cython, test tampering, Go output diff; `3/5` rescued); Judge **`1:0`** vs `W12a` |
| **`W13b_v14_full_structural_default`** | **Full Structural Stack v14**: `DirtyEditGuard v14` (non-git script runner + same-turn edit-after-test fix) → Blind Verifier v14 (`10`-step bias-free + `read_session_turns`) + Unbounded 600K Adaptive Handoff + `obs_pack(24K,6)` | **144** | **57.64%** (`83/144`, **#2 All-Time**) | **55.88%** (`76/136`, **#2 All-Time**) | **61.61%** (`69/112`, **#2 All-Time**) | **41.7%** (`+16.7%` vs `W11d`) | **58.3%** (`+29.1%` vs `W9a`) | **93.46%** | 57.4 | 925s | **Restored Blind Verifier recall 3–4× (`3–4 → 13` rejects, `6/13` rescued)**, slashed inspector timeout fail-open **`21.2% → 7.4%`** & tools `-44%` (`16.22→9.13`), kept `read_session_turns` `24.8%` (`45` calls); Unbounded Handoff **`0/122 (0.0%)` fallback** (`max=44,469` tok, `50.0%` pass); `DirtyEditGuard v14` fixed `eigenpairs` (`0/4→2/4`, Judge high-conf gain) & `cpp_clock` (`3/4→4/4`); Judge **`5:2`** vs `W9a` (`D4` 4-up/0-down) |

### Grand Pooled Meta-Analysis (`N = 4,000+` Trials Across Waves 1–13)

| Pooled Comparison | Clean (34t) | 95% CI / `p` | Non-D5 (28t) | 95% CI / `p` | Headline Takeaway |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Wave 13 v14 Pool (`W13a+b`, `G=8`, 288t)** vs **Standard Null Pool (`1,176`t)** | `49.15% → 56.62%` (**`+7.47%`**) | **`[+1.73%, +14.10%]` `p=0.0183`** | `52.88% → 62.50%` (**`+9.62%`**) | **`[+2.16%, +16.79%]` `p=0.0169`** | **Statistically decisive `p < 0.02` across RAW (`+7.40%` `p=0.019`), Clean, & Non-D5!** |
| **Wave 13 v14 Pool (`W13a+b`, `G=8`, 288t)** vs **Wave 12 v13 Pool (`W12a+b`, `G=8`, 288t)** | `49.63% → 56.62%` (**`+6.99%`**) | **`[+2.21%, +13.24%]` `p=0.0166`** | `54.91% → 62.50%` (**`+7.59%`**) | **`[+1.34%, +14.29%]` `p=0.0408`** | **Direct paired `p < 0.05` proof** of v14's 3 structural fixes (bias isolation + 10-step cap + DirtyEditGuard fix) |
| **All TS/V8 Structural Pool (`W11a+b+d+W12b+W13a+b`, `G=24`, 864t)** vs **Std Null Pool (`1,176`t)** | `49.15% → 54.41%` (**`+5.26%`**) | **`[+0.62%, +10.26%]` `p=0.0400`** | `52.88% → 59.82%` (**`+6.94%`**) | **`[+1.56%, +12.64%]` `p=0.0230`** | **864-trial `p < 0.04` proof** across RAW (`+5.89%` `p=0.012`), Clean, & Non-D5 (`KV > 95%`) |
| **Wave 13 v14 Pool (`G=8`, 288t)** vs **Python PTC Bare (`G=8`, 288t)** | `49.63% → 56.62%` (**`+6.99%`**) | `[-1.10%, +16.18%]` `p=0.130` | `54.46% → 62.50%` (**`+8.04%`**) | `[-2.23%, +18.30%]` `p=0.177` | TS/V8 + v14 structural modules outperform bare Python PTC by `+7–8%` |
| **All Pure-PTC + Static Const (`G=20`, 714t)** vs **All Pure-PTC No-Const (`G=44`, 1,584t)** | `52.61% → 48.66%` (**`-3.98%`**) | `[-8.55%, +0.31%]` `p=0.0948` | `57.87% → 51.35%` (**`-6.50%`**) | **`[-11.27%, -2.24%]` `p=0.0063`** | Decisive 5-wave proof (`W5/W6/W7/W8/W10`): keep static constitutions OFF in Pure-PTC |

---

## 4.1 Wave 14: Goal-Gated Blind Verifier Ablation (`W14a` & `W14b`, `280` Non-Django Paired Trials)

To test whether restricting the Blind Verifier strictly to active goal exits (`--fork-inspector-goal-gated`, paired with `<self_goal_protocol>`) preserves v14 accuracy while avoiding unnecessary audits on non-goal turns, Wave 14 evaluated both isolated Blind Verifier v14 (`W14a` vs `W13a`) and the full v14 structural stack (`W14b` vs `W13b`) at `G = 4`, `seed = 42`, `--no-internet` (4 `d5_testgen/django__django-14170` trials lacked an E2B image and were excluded from all paired metrics; `120/120` Non-D5 trials in `W14a` and `119/120` in `W14b` at download):

| Run | Configuration | Paired Non-D5 | ΔNon-D5 vs W13 | `D2` Feat | `D4` Perf | Exact KV-Cache | Avg Wall | Blind Verifier Runs (Rejects) | Paired LLM Judge Findings |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| `W14a_goal_gated_blind_v14` | Blind v14 + `--fork-inspector-goal-gated` + `<self_goal_protocol>` | `66/120` (`55.00%`) | **`-7.50%`** (`p=0.204`) | **29.2%** (`-25.0%`) | **54.2%** (`+4.2%`) | **95.68%** | `717s` (vs `715s`) | `65/140 (46.4%)` (`2` rejects) | `1:1` (`+0.75` `gso-numpy` goal focus; `-0.25` `polyglot_go_food-chain` skipped blind verifier) |
| `W14b_v15_full_stack_goal_gated` | Full Stack v14 + `--fork-inspector-goal-gated` + `<self_goal_protocol>` | `65/119` (`54.62%`) | **`-6.72%`** (`p=0.111`) | **25.0%** (`-16.7%`) | **60.9% (#1 All-Time)** | **90.35%** | `1064s` (vs `1017s`) | `70/139 (50.4%)` (`6` rejects) | `1:1` (`+0.50` `gso-tornado`; `-0.50` `seaborn` narrow self-authored `<GOAL_SPEC>` confirmation bias) |
| **Pooled `W14a+b` (`G=8`, `N=239` Non-D5)** | **Goal-Gated vs Unconditional Blind v14 (`W13a+b`)** | **`54.81%` vs `61.92%`** | **`-7.11%`** `[-14.58%, +0.00%]` (**`p=0.0556`**) | **`-20.8%`** | **`+3.4%`** | `+1.1pp` | `+24s` (no latency saved) | Coverage halved (`~48%`) | Pure goal-exit gating loses `-9.4%` on un-goaled edits & re-introduces `<GOAL_SPEC>` bias |

**Design Verdict Locked From Wave 14**:
1. **Do NOT gate Blind Verifier exclusively on self-set goals by default**: `--fork-inspector-goal-gated` remains opt-in (`false` by default in `dsh-headless-rl`), because models omit `goal(set)` on ~50% of coding tasks (losing `-9.4%` on unguarded code edits with `0s` latency saved).
2. **Prevent `<GOAL_SPEC>` confirmation bias**: When `<GOAL_SPEC>` is injected on a goal-exit audit, explicitly instruct the verifier that `<GOAL_SPEC>` is supplementary context only and raw user requirements in `<SESSION_TURN_INDEX>` always take precedence.
3. **Interactive Production Rule (`dsh-kagari`)**: Trigger Blind Verifier on **`goal-exit-or-code-changes`** with `auditTextOnlyTurns: false` — giving `0` extra LLM calls on pure conversational Q&A while preserving full Wave 13 protection on both goal exits and un-goaled workspace edits.

---

## 4.2 Wave 15: External Harness Feature Ablation — OpenCode / OMP / Goose / Pi (`W15a`–`W15c`, `418` Non-Django Paired Trials, `0` Infra Errors)

To test empirically whether signature features from OpenCode, OMP (`oh-my-pi`), and Goose improve upon our v14 Pure-PTC TS/V8 champion (`W13b`), Wave 15 isolated each mechanism on top of `W13b` at `G = 4`, `seed = 42`, `--no-internet` (all 3 arms achieved `0` non-django infra errors):

| Run | External Feature Tested (On Top of `W13b`) | Paired All | Paired Non-D5 (30t) | Clean Non-D5 (28t) | Exact KV-Cache | Avg Wall | Activation Telemetry | `1017` Judge (Win:Loss:Noise) |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :--- | :-: |
| **`W13b` Baseline** | v14 Structural Champion (`DirtyEditGuard` + `Blind v14` + `600K Handoff` + `obs_pack 24K/6`) | `81/140` (`57.86%`) | `73/120` (`60.83%`) | **`69/112` (`61.61%`)** | **`93.46%`** | `1026s` | Baseline | — |
| `W15a_v16_edit_diag_fuzzy` | OpenCode safe 3-tier fuzzy `edit` (`--edit-fuzzy`) + OpenCode/OMP zero-LSP tree-sitter/JSON instant syntax diagnostics (`--edit-syntax-check`) | `76/140` (`54.29%`, `-3.57%`) | `67/120` (`55.83%`, `-5.00%`, `p=0.33`) | `63/112` (`56.25%`, `-5.36%`) | `89.91%` | `893s` | **`fuzzy = 0/140 (0.0%)`**; `syntax_diag` fired `14/140` (**`12/14 = 86%` C/C++ macro false positives** on `STATIC`/`NPY_INLINE`/`PyObject_HEAD`/`AVX2`) | **`0 : 2 : 7`** |
| `W15b_v16_stuck_escalation` | Goose failure-threshold escalation upgraded to clean-slate zero-KV-loss diagnoser (`--stuck-escalation`, threshold=4, max=2) | `80/140` (`57.14%`, `-0.71%`, `p=1.00`) | `71/120` (`59.17%`, `-1.67%`, `p=0.81`) | `67/112` (`59.82%`, `-1.79%`, `p=0.81`) | **`85.65%` (`-7.8pp`)** | `1140s` (`+114s`) | Fired `67/140 (47.9%)` (`24/24` on `d4_perf`); over-triggered re-verification loops on `d3_terminal` (`-16.7%`) | **`1 : 2 : 7`** (+1 unk) |
| `W15c_v16_hashline_edit` | OMP Hashline editing (`--edit-mode hashline`: `LINE:HASH\|` read anchors + verified `start_anchor`/`end_anchor` range edit) | `80/138` (`57.97%`, `-0.72%`, `p=0.84`) | `72/118` (`61.02%`, `-0.85%`, `p=0.84`) | `68/110` (`61.82%`, `-0.91%`, `p=0.84`) | `89.75%` (`-3.7pp`) | `988s` (`-13s`) | Adopted in only **`7/138 (5.1%)`** (`18` `start_anchor` vs `200` `old_string`); **stale-anchor error rate `4/18 (22.2%)`** (6× `old_string`'s `3.6%`); `d2_feature -13.0%` | **`0 : 1 : 7`** (+1 err) |

**Wave 15 Verdict**:
- **None of the three external harness features beat our v14 Pure-PTC TS/V8 champion**, corroborating Pi's minimalist harness principle:
  1. **OpenCode Fuzzy `edit`**: `0.0%` (`0/140`) activation on a frontier model in Pure-PTC — dead weight.
  2. **Tree-sitter / LSP Diagnostics-on-Edit**: `86%` (`12/14`) false-positive rate on real C/C++ macro codebases, `0:2` Judge ratio — keep OFF by default.
  3. **Goose-style Stuck-Escalation Diagnoser**: `47.9%` over-triggering dropped Exact KV-Cache to `85.65%` (violating our `>= 90%` floor), added `+114s` wall time, and scored `1:2` Judge ratio — keep OFF by default.
  4. **OMP Hashline Editing**: Without RL/SFT training on anchor syntax, adoption is `5.1%`, stale-anchor errors (`22.2%`) are 6× higher than exact `old_string` (`3.6%`), and input anchor tax dropped `D2_feature` `-13.0%` — keep strictly opt-in (`--edit-mode hashline`) ONLY for dedicated RL training experiments.

---

## 4.3 Wave 16: Long-Horizon TB4.1-50 Head-to-Head — 160K Token-Budgeted Tail + Warm KV-Cache Prefix Handoff (`300` Paired Trials, `0` Infra Errors)

On the ultra-long-horizon `TB4.1-50` benchmark (`50` tasks × `2` attempts = `100` trials per arm, `DeepSeek-V4.1-Flash`, `reasoning_effort = max`, `seed = 42`, `--no-internet`, `context_window = 1M`, `max_steps = 2000`, unbounded `max_total_tokens = 0`), we benchmarked our pure-static Rust+V8 harness directly against the reference Node `0.4.0-rc.1` PTC harness (`ptc-v0.3`) and isolated a major long-horizon handoff bottleneck:

| Harness Variant | `avg@2` (100 Trials) | `pass@2` (50 Tasks) | Mean / Med Reqs | Total Input / Output Tokens | Mean KV-Cache | 600K-Handoff Subgroup |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| Reference Node `ptc-v0.3` (`0.4.0-rc.1`) | `49/100` (`49.0%`) | `28/50` (`56.0%`) | `139.3` / `74` | `2.89B` / `33.7M` | — | `85.7%` |
| `dsh-headless-rl` v14 (`keep_recent_messages=10`, cold transcript handoff) | `48/100` (`48.0%`) | `30/50` (`60.0%`) | `184.3` / `101` | `3.96B` / `39.2M` | `95.74%` | `57.9%` (`11/19`, `-21.1pp` vs ref) |
| **`dsh-headless-rl` v15 (`--handoff-retain-tokens 160000` + warm KV-cache prefix replay)** | **`52/100` (`52.0%`)** | **`30/50` (`60.0%`)** | **`155.2` / `86`** | **`3.54B` / `32.4M`** | **`95.87%`** | **`85.7%` (`12/14`; `12/12` solvable)** |

**Key Findings**:
1. **Why v14 trailed on `>=600K` tasks (`57.9%` vs `78.9%`)**: Keeping only `keep_recent_messages = 10` collapsed `600K` active context down to `12K–31K` (`~2–5%` retained), and the cold flattened transcript truncated PTC tool arguments at `600` chars. On the 5 heavy trials lost to the reference harness (`freecad-platform-drawing#1`, `interleaved-vigenere#1`, `rs-archive-clone#0`, `shadow-relay#1`, `uefi-bootkit#1`), the agent lost active debugging state and spun for `352–579` requests.
2. **Impact of 160K Token-Budgeted Tail + Warm KV-Cache Prefix Replay (v15)**:
   - Calibrating per-message token estimates against server-reported `input_tokens`, retaining a **`160K`** verbatim tail with balanced `tool_call`/`tool_result` boundary preservation, and replaying `messages[..split_idx]` + active tools verbatim during the unbounded 7-Section Handoff call flipped **all `5/5` (`100%`)** previously lost 600K-handoff trials from `failed` to `passed` while cutting requests `-15.8%` (`184.3 → 155.2`), output tokens `-17.2%` (`39.2M → 32.4M`, lower than reference Node `33.7M`), and input tokens `-10.7%`.
   - Also solved `layout-config-recreation#1` (where both reference Node `ptc-v0.3` and v14 scored `0/2`), bringing final score to **`52.0%` (`+3.0pp` over reference Node `ptc-v0.3`, `+4.0pp` over v14; `pass@2 = 60.0%` vs `56.0%`; `2:0` clean 2-0 task sweeps)**.
   - Enabled by default (`--handoff-retain-tokens 160000`, `cache_priority = true`, `--max-total-tokens 0` unlimited).

---

## 5. Final Three-Category Verdict & Mode-Specific Defaults in `dsh-headless-rl`

Every design element falls cleanly into one of three evidence-backed categories:

### Category 1 — Effective & Enabled by Default
1. **Pure-PTC TypeScript/V8 Execution Surface (`--ptc-mode pure --ptc-lang ts`, optional `--features embedded-v8`)**:
   - Official DSH 0.4.0 TypeScript SDK parity (`await tools.<name>(args)`, `Promise.all`, `inspect`, `ToolCallError`) with embedded Google V8 `158.1.0` + `oxc 0.152.0` (zero Python embedding, 69 MiB static-pie musl binary). Beats pooled bare Python PTC by `+2.57%` Clean / `+2.68%` Non-D5 (`D2` 3×).
2. **Zero-LLM Deterministic `DirtyEditGuardPlugin` (`dirty_edit_guard`) — Default ON in Pure-PTC**:
   - Host state machine + `git diff` fingerprint preventing unverified post-edit exits at `0` LLM cost and `0` KV-cache loss (`W11b`: `56.25%` RAW / `53.68%` Clean / **`60.71%` Non-D5**, `22.9%` block rate, `66.7%` pass, `0` Judge regressions).
3. **Clean-Slate Adversarial Verifier v14 with Bias-Isolated Code Mode & Paginated History Tool (`--fork-inspector-mode blind`, default ON in Pure-PTC)**:
   - Starts clean with a compact `<SESSION_TURN_INDEX>` and cold host-collected `<WORKSPACE_GROUND_TRUTH>`, **withholding the agent's final summary upfront on code tasks (Type A)** to eliminate confirmation bias while **including `<UNTRUSTED_AGENT_FINAL_ANSWER>` upfront for pure text Q&A / empty-workspace tasks (Type B)**, and exposing an inspector-only read-only **`read_session_turns`** tool (`before`/`after` human-style scrolling, `limit`, `indices`, `start`/`end`, `roles`, `query`, `include_tool_calls`) so the verifier pulls any `user` or `assistant` spec/plan turn on demand; up to `10` read-only tool rounds with early-stop discipline (`--fork-inspector-max-steps 10`), mandatory final verdict-only turn (`tools: []`), unbounded output (`max_tokens: None`), and `360s` timeout (`W13a`: **#1 all-time `59.72%` RAW / `57.35%` Clean / `63.39%` Non-D5**, `96.78%` KV, `5/5` genuine reject precision).
4. **7-Section Structured Agent Handoff (`HandoffPlugin`, `600K` hard ceiling + `160K` token-budgeted verbatim tail + warm KV-cache prefix replay + unbounded output `max_tokens: None`)**:
   - Replaces lossy compaction (`W10c`: **`+6.25%` Non-D5 / `+4.42%` Clean / `+20.8%` `D4_perf`** vs Legacy Compact, `Det_fallback` reduced `49.1% → 3.3%`, `-39%` `max_tokens` deaths). Wave 16 (`TB4.1-50`, `300` trials) added calibrated **`160K` recent-tail retention** (with balanced `tool_call`/`tool_result` cuts) and **warm KV-cache prefix replay** (`messages[..split_idx]` + active tools), flipping `5/5` lost 600K-handoff trials, cutting output tokens `-17.2%`, and pushing `TB4.1-50` to **`52.0%` (`+3.0pp` vs reference Node `ptc-v0.3`, `+4.0pp` vs v14; `95.87%` KV cache)**. Default `--max-total-tokens 0` (unlimited) prevents premature mid-task truncation on long-horizon runs.
5. **`observation_pack` (`24 KiB / 6`) + `spill_policy` (`64 KiB`) + Safe `admission` (`block_detached_process = false`, `closed_book_mode = false`)**:
   - Proven standalone Standard winner (`W2a`: `+8.93%` Non-D5, `p = 0.014`, Judge `4:0`) and balanced exploration folding ceiling without over-folding active code edits.
6. **Standard-Mode Static Constitution (`kagari`, 7-section) — Default ON in `--ptc-mode off` ONLY**:
   - Proven in Standard mode (`W1c` Judge `6:0`; `W5d` Champion `55.56%` RAW / `52.21%` Clean `+2.73%`).

### Category 2 — Proven Harmful or Dead (Disabled by Default)
1. **Static Constitution in Pure-PTC (`kagari-ptc` / `ptc` / `rl` / `failure-abstract`)**:
   - **Statistically decisive 5-wave regression (`N = 2,298` trials)**: **`-6.50%` Non-D5 (`p = 0.0063`)**, including `<1.1 KiB` failure-mined domain-agnostic `failure-abstract` (`W10b vs W10a`: `-4.17%` RAW / `-3.57%` Non-D5). Automatically disabled under `--constitution-profile auto` in Pure-PTC (still explicitly selectable via `--constitution-profile ...`).
2. **`micro_compact` (`keep_recent=6, >2KB→240B`)**:
   - `-7.49%` Clean (`p = 0.021`), `-10.00%` Non-D5 (`p = 0.003`), `-10.6pp` KV-cache destruction (`W1a_old`).
3. **Aggressive `admission` (`block_detached_process = true` + `closed_book_mode = true`)**:
   - `-7.56%` Clean (`p = 0.033`, `W1e3`) due to breaking legitimate background test daemons.
4. **Self-Attested `--self-goal` (`goal(set)` + `goal(complete)`)**:
   - Model rubber-stamps `goal(complete)` right before stopping (`goal_nudges = 1/137` Standard `W6a`, `0/103` Pure-PTC `W6c`), yielding `-1.72%` to `-2.50%` paired regression. Opt-in only for user-specified `--goal` workflows.
5. **Near-Zero Adoption / Dormant Research Plugins & External Harness Mechanisms (Waves 1–15)**:
   - `code_structure`, Hybrid `ptc`, `action_fusion`, `evidence_reducer`, `subagent`, `verify_edits`, `thrash_guard`, `economic_compact`, `exit_guard` (`0.00%–0.67%` adoption or `1/144` fires), plus Wave 15 opt-in flags `--edit-fuzzy` (`0/140`), `--edit-syntax-check` (`86%` C/C++ macro FP, Judge `0:2`), `--stuck-escalation` (`85.65%` KV, Judge `1:2`), and `--edit-mode hashline` (`5.1%` adoption, `22.2%` stale-anchor err, Judge `0:1`) — all kept wired as opt-in research flags, OFF by default.
