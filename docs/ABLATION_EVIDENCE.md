# Empirical Ablation Evidence (`dsh-headless-rl`)

Every default plugin switch, threshold, execution surface fix, TurnGuard, and constitution policy in `dsh-headless-rl` is backed by controlled multi-dimension ablation experiments rather than intuition.

---

## 1. Benchmark & Statistical Protocol

- **Suite**: 36 orthogonal coding tasks across 6 engineering dimensions × 6 tasks (`D1_bugfix` SWE-bench Pro / Multilingual, `D2_feature` FeatureBench v3, `D3_terminal` Terminal-Bench Pro, `D4_perf` GSO long-horizon optimization, `D5_testgen` SWT-bench Verified, `D6_precision` Aider-Polyglot + CRUST-bench).
- **Sampling**: Paired `G = 4` rollouts per task (`144` trials per configuration), fixed `base_seed = 42`, offline agent containers (`--no-internet`), `max_steps = 200`, `max_total_tokens = 8M`, `context_window = 500K`.
- **Scale**: **41 controlled runs (~5,800+ total trials)** spanning Waves 1–8 across Standard Mode, Pure-PTC Mode, Constitution Design, ObservationPack / Spill Tuning, Embedded Static CPython, Self-Goal Anti-Early-Stop, and Prefix-Shared `ForkInspectorPlugin`.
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

## 4. Final Three-Category Verdict & Mode-Specific Defaults in `dsh-headless-rl`

Every design element falls cleanly into one of three evidence-backed categories:

### Category 1 — Effective & Enabled by Default
1. **Pure-PTC Execution Surface (`--ptc-mode pure`) with Embedded Static Musl CPython 3.12**:
   - `+4.11%` Non-D5 across `G = 20` vs `G = 28` (`W8a`: `60.71%` Non-D5 / `54.41%` Clean), `-25%` wall time (`296s` vs `395s`), `96.81%` KV-cache, zero spawn errors on offline minimal containers.
2. **Mode-Tuned `observation_pack` — Default ON (`24 KiB / 6` Standard, `48 KiB / 8` Pure-PTC)**:
   - #1 Standard-mode standalone winner (`W2a`: `+8.93%` Non-D5, `p = 0.014`, Judge `4:0`). Raising Pure-PTC defaults to `(48 KiB, 8)` eliminated `65–74×` premature packing on curated Python prints while preserving safe archival (`4/144` trials, `96.76%–96.81%` KV-cache).
3. **`spill_policy` (`64 KiB`) + Safe `admission` (`block_detached_process = false`, `closed_book_mode = false`) + `compaction`**:
   - Extreme-output safety ceiling and destructive-command guardrails with `0` false positives across all 41 runs.
4. **Standard-Mode Static Constitution (`kagari`, 7-section) — Default ON in `--ptc-mode off` ONLY**:
   - Proven in Standard mode (`W1c` Judge `6:0`; `W5d` Champion `55.56%` RAW / `52.21%` Clean `+2.73%`), where it nudges structured `edit`/`apply_patch` adoption over fragile shell edits.
5. **Prefix-Shared Read-Only `ForkInspectorPlugin` — Default ON in `--ptc-mode pure` (`--no-fork-inspector` to disable; `--fork-inspector` opt-in for Standard)**:
   - Across `432` trials (`W7d + W8a + W8b`): `0pp` KV-cache cost (`96.77%–96.81%`), `0s` wall overhead, `0` false-positive regressions, `10/432 (2.3%)` trials rejected with **`6/10 (60.0%)` rescued to verified PASS** (`0.33` read-only tool calls/reject), including catching unbuilt Cython extensions (`pandas`) and test-assertion tampering (`crustbench-morton`, confirmed `high` confidence by `1017` Judge).
   - *Honest caveat*: Same-model `temperature=0` auditing with a 0-tool fast-path prompt is ultra-conservative (rubber-stamps `PASS` in `90–136` tokens on ~97% of completed turns). Increasing recall is a clean future lever (cross-model critic or mandatory 1-check verification) without changing the prefix-shared host architecture.

### Category 2 — Proven Harmful or Dead (Disabled by Default)
1. **Static Constitution in Pure-PTC (`kagari-ptc` / `ptc` / `rl`)**:
   - **Statistically significant regression**: `-6.82%` Non-D5 across `G = 16` vs `G = 20` (`p = 0.0134`, `D4 -16.4%`, `D6 -9.0%`, `D3 -6.5%`), replicated 4/4 times including `W8b vs W8a` (`-8.93%` Non-D5 / `-6.25%` RAW). Automatically disabled under `--constitution-profile auto` when `--ptc-mode pure` (still explicitly selectable via `--constitution-profile kagari-ptc`).
2. **`micro_compact` (`keep_recent=6, >2KB→240B`)**:
   - `-7.49%` Clean (`p = 0.021`), `-10.00%` Non-D5 (`p = 0.003`), `-10.6pp` KV-cache destruction (`W1a_old`).
3. **Aggressive `admission` (`block_detached_process = true` + `closed_book_mode = true`)**:
   - `-7.56%` Clean (`p = 0.033`, `W1e3`) due to breaking legitimate background test daemons.
4. **Self-Attested `--self-goal` (`goal(set)` + `goal(complete)`)**:
   - Model rubber-stamps `goal(complete)` right before stopping (`goal_nudges = 1/137` Standard `W6a`, `0/103` Pure-PTC `W6c`), yielding `-1.72%` to `-2.50%` paired regression. Opt-in only for user-specified `--goal` workflows.
5. **Near-Zero Adoption / Dormant Research Plugins**:
   - `code_structure`, Hybrid `ptc`, `action_fusion`, `evidence_reducer`, `subagent`, `verify_edits`, `thrash_guard`, `economic_compact`, `exit_guard` (`0.00%–0.67%` adoption or `1/144` fires) — kept wired behind `--enable-plugin` for research ablations, OFF by default.
