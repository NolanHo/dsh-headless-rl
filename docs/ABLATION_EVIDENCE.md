# Empirical Ablation Evidence (`dsh-headless-rl`)

Every default plugin switch, threshold, execution surface fix, and constitution profile in `dsh-headless-rl` is backed by controlled multi-dimension ablation experiments rather than intuition.

---

## 1. Benchmark & Statistical Protocol

- **Suite**: 36 orthogonal coding tasks across 6 engineering dimensions × 6 tasks (`D1_bugfix` SWE-bench Pro / Multilingual, `D2_feature` FeatureBench v3, `D3_terminal` Terminal-Bench Pro, `D4_perf` GSO long-horizon optimization, `D5_testgen` SWT-bench Verified, `D6_precision` Aider-Polyglot + CRUST-bench).
- **Sampling**: Paired `G = 4` rollouts per task (`144` trials per configuration), fixed `base_seed = 42`, offline agent containers (`--no-internet`), `max_steps = 200`, `max_total_tokens = 8M`, `context_window = 500K`.
- **Scale**: **35 controlled runs (~4,900 total trials)** spanning Waves 1–6 (Standard Mode, Pure-PTC Mode, Constitution Design, ObservationPack/Spill Tuning, Embedded Static CPython, and Self-Goal Anti-Early-Stop).
- **Anti-Hack Clean Quarantine**:
  - Excludes 1 task with a broken verifier (`polyglot_java_pig-latin`) and 1 task with git-history commit leakage (`element-web`).
  - Zeroes out any `D5_testgen` trial that reads leaked `/root/gold_test*` container logs (**Anti-Hack Clean**, 34 tasks), and additionally reports **Non-D5** (28 tasks, 100% leak-free).
- **Zero-Survivorship-Bias Rule**: Only tasks with all `4/4` completed trials in both arms enter paired comparisons.
- **High-Precision `G = 28` Pooled Null Baseline (`1,008` trials)**:
  - Pooling the bare baseline (`B0`) with 6 near-zero-activation runs (`0.00%–0.95%` trigger rate) yields an ultra-low-variance `G = 28` reference baseline: **RAW `51.59%`**, **Clean `49.47%`**, **Non-D5 `53.57%`**, **KV-Cache `96.8%`**, **Avg Steps `43.7`**, **Avg Wall `395s`**.
  - Statistical significance is tested via 10,000-resample task-clustered paired bootstrap 95% CIs and paired sign-permutation `p`-values.
- **Causal Verification**: Divergent tasks between arms are audited by an independent cross-model Paired LLM Judge inspecting actual tool/hook activations to separate genuine harness effects from sampling noise or verifier artifacts.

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

## 3. Waves 4–6: Tuned Standard Stack, Pure-PTC Engineering, Constitution & Self-Goal (`12` Runs)

| Run | Mode & Stack | Completed (Clean `G=4` tasks) | RAW | Clean (ΔPool) | Non-D5 (ΔPool) | KV-Cache | Avg Steps | Avg Wall | Key Telemetry & Judge Causal |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| **`W5d_std_kagari`** | **Standard Champion**: 7-sec `kagari` + `obs_pack(24K,6)` + `spill(64K)` + safe `admission` | **144 (34t)** | **55.56%** | **52.21%** (`+2.73%`) | **56.25%** (`+2.68%`) | **96.55%** | 42.8 | **350s (-11%)** | **`D4 +15%`, `D3 +8%`, `D6 +6%`**, `adm=0`, `obs_packs=29`, beats `W4a` (`+2.21%` Clean) |
| `W4a_v5_default_std` | Standard stack w/ `rl` constitution + `obs_pack(24K,6)` + `spill(64K)` + safe `admission` | 144 (34t) | 52.08% | 50.00% (`+0.53%`) | 52.68% (`-0.89%`) | 96.26% | **36.0 (-18%)** | 617s | Fixed `W3d`'s `D4` drop (`+3%`), but `rl` hurt `D6 (-24%)` |
| `W4b_pure_ptc_base` | Pure-PTC v5 bare (pre-embedded CPython, pre-fixes) | 144 (34t) | 50.00% | 47.79% (`-1.68%`) | 51.79% (`-1.79%`) | 96.70% | 41.6 | 415s | **662 spawn errors** on 2 no-Python Rust images (`0/8`), **31× 30s timeouts**; on 32 Python containers: `+3.68%` Clean |
| **`W5a_pure_ptc_v7_base`** | **Pure-PTC v7 bare**: embedded static CPython 3.12 + 6 PTC bugfixes + `batch_tools` + 180s | **144 (34t)** | **54.17%** | **52.21%** (`+2.73%`) | **58.04%** (**`+4.46%`**) | **96.69%** | **39.6 (-9%)** | **345s (-13%)** | **Zeroed all 6 PTC error classes** (`spawn 662→0`, `no_mod_tools 19→0`, `KeyError 21→0`), `crustbench` **`0/8 → 8/8 (100%)`**, `batch_tools=166` |
| `W5b_pure_ptc_v7_ptc_const` | Pure-PTC v7 + `rl`-derived `ptc` constitution | 142 (32t) | 50.74% | 47.66% (`-1.29%`) | 50.96% (`-2.47%`) | 95.98% | 36.0 | 348s | `rl`-derived `ptc` hurt `D6 (-14%)` & induced early stops |
| `W5c_pure_ptc_v7_full` | Pure-PTC v7 + `rl`-derived `ptc` + `obs_pack(24K,6)` + `spill(64K)` | 140 (31t) | 51.52% | 49.19% (`-0.46%`) | 52.00% (`-1.64%`) | 94.75% | **32.8 (-19%)** | **305s (-16%)** | `tools.obs_recall` hint restored recall (`0→22`), but `rl-ptc` still lost `3:6` Judge to `W5d` via early stops |
| **`W6b_ptc_kagari`** | **Pure-PTC v8 + 7-sec `kagari-ptc` + `obs_pack(24K,6)` + `spill(64K)`** | 139 (30t) | 52.34% | 50.83% (`+0.36%`) | 53.12% (`-1.34%`) | 95.67% | 36.0 | 347s | Beat `W5c` (`+0.89%`, **Judge `4 : 2`**): `kagari-ptc` Persistence cured `rl-ptc` premature wrap-up |
| `W6a_std_self_goal` | Standard Champion `W5d` + KV-cache-safe `--self-goal` | 134 (27t) | 54.31% | 50.93% (`-0.40%`) | 55.95% (`-0.77%`) | **96.05%** | 44.6 | 398s | `goal_set=123/134 (92%)`, `nudged_pass=21/43`, **Judge `5 : 6` (`4× helps_long_hurts_short`)**: helped `D2`/`D4`, hurt short 6–10 step `D6` tasks |
| **`W6c_ptc_self_goal`** | **Pure-PTC v8 Full Stack + KV-cache-safe `--self-goal` (`tools.goal`)** | 101 (19t)* | **61.90%** | **59.21%** (**`+6.20%`**) | **65.62%** (**`+7.14%`**) | 94.71% | **33.7** | **298s** | `goal_set=88/101 (87%)`, **`nudged_pass=27/46 (58.7%)`**, **Judge `6 : 1` vs `W5c`**: directly cured Pure-PTC's early-stop syndrome (`+5.26%` vs `W5d` on same 19t, **`D4 +33%`**) |

> `*` `W6c` paired head-to-head metrics are computed strictly on the 19 tasks with `4/4` completed trials in both arms (`W6c` vs `W5d`: `59.21%` vs `53.95%`, `+5.26%`; `W6c` vs `W5c`: `58.33%` vs `54.17%`, `+4.17%`).

### Pure-PTC Forensic Bug-Zeroing Evidence (`W4b` → `W5a`)

| Failure Mode (Observed in Wave 4 `W4b`/`W4c`) | Wave 4 Count | Wave 5 (`W5a` v7) | Engineering Fix |
| :--- | :---: | :---: | :--- |
| `failed to spawn PTC python worker` (offline no-Python containers) | 662 | **0 (-100%)** | Compile-time embedded 100% static musl CPython 3.12 (`scripts/fetch-embedded-python.sh`, zero fake fallback) |
| `Python execution timed out` (30s REPL kill) | 31 | **0–3 (-90%)** | Raised default `timeout_ms` `30s → 180s` (`--ptc-timeout-ms`) + `tools.bash` deadline-pause guidance |
| `KeyError: 'exit_code'` / `'timed_out'` | 21 | **0 (-100%)** | `_ToolResultDict` transparent metadata fallback |
| `ModuleNotFoundError: No module named 'tools'` | 19 | **0 (-100%)** | `_ToolsModule(types.ModuleType)` registered in `sys.modules["tools"]` |
| `ValueError: expects a dict positional arg` | 14 | **0 (-100%)** | Schema-derived `DSH_PTC_PRIMARY_ARGS` positional string forwarding |
| `obs_recall` ignored in Pure-PTC (`0/77`) | 77 archived / 0 recalled | **Restored** | `ObservationPackConfig.recall_hint_ptc` emits `tools.obs_recall(id=..., offset=0)` |
| Embedded `PYTHONHOME` leaking into child conda `subprocess.run` | Caught by `W5a` Judge (`mypy`) | **Fixed** | Probe container conda Python first + unset `PYTHONHOME` inside worker after CPython init |

---

## 4. Two-Layer Default Architecture in `dsh-headless-rl`

Every default follows cleanly from two decoupled layers:

### Layer 1: Mode-Agnostic Core (Shared by Standard & Pure-PTC)
1. **`observation_pack` — Default ON, `(24 KiB, full_sends = 6)`**:
   - Standalone #1 winner (`W2a`: `+8.93%` Non-D5, `p = 0.014`, Judge `4:0`). Raising from `(10 KiB, 2)` to `(24 KiB, 6)` fixed `W3c`/`W3d`'s `+34%–65%` premature packing and restored `D4_perf` (`+15%` in `W5d`). Mode-aware placeholder emits `obs_recall({...})` in Standard and `tools.obs_recall(...)` in Pure-PTC.
2. **`spill_policy` — Default ON at `64 KiB`**:
   - Extreme-output write-time safety ceiling while letting `observation_pack` handle `24–64 KiB` losslessly.
3. **`admission` — Default ON with `block_detached_process = false` & `closed_book_mode = false`**:
   - Destructive hard-safety rules had `0` false positives across all 35 runs; making detached-process blocking opt-in fixed the daemon-kill regression (`W1e3`, `-7.56%`, `p = 0.033`).
4. **Mode-Aware Constitution Default (`--constitution-profile auto`)**:
   - Automatically selects **`kagari`** (7-section) in Standard mode (`W5d` Champion: `55.56%` RAW / `52.21%` Clean, `+2.21%` over `rl` `W4a`, Judge `5:0`) and **`kagari-ptc`** in Pure-PTC mode (`W6b` beat `rl-ptc` `W5c`, Judge `4:2`).
5. **KV-Cache-Safe Self-Goal (`--self-goal`, opt-in)**:
   - `GoalPromptSection` stays immutable across rounds (`96.05%` KV-Cache preserved in `W6a`).
   - **Genuine mode interaction**: In Standard mode (`W6a`, Judge `5:6`), `--self-goal` exhibits a `helps_long_hurts_short` trade-off (helpful on long `D2`/`D4`, unnecessary ceremony on short 6–10 step `D6` tasks); in Pure-PTC (`W6c`, Judge `6:1`), `--self-goal` directly cures Pure-PTC's premature-stop tendency (`27/46 = 58.7%` pass rate after continuation nudge). Therefore `--self-goal` is **OFF by default in Standard** and **recommended (`--self-goal`) for long-horizon or Pure-PTC rollouts**.
6. **Dropped / Opt-In Only**:
   - `micro_compact` (`-7.49%` Clean, `p = 0.021`; `-10.6pp` KV-Cache) -> Default OFF.
   - `code_structure`, Hybrid `ptc`, `action_fusion`, `evidence_reducer`, `subagent`, `verify_edits`, `thrash_guard`, `economic_compact`, `exit_guard` -> Default OFF (all available via `--enable-plugin`).

### Layer 2: Mode-Specific Execution Surface
- **Standard Mode (`--ptc-mode off`, default)**: Builtin-6 direct workspace tools + `kagari` constitution + `observation_pack(24K, 6)` + `spill(64K)` + safe `admission`. Highest full-benchmark reliability (`55.56%` RAW, `96.55%` KV-Cache).
- **Pure-PTC Mode (`--ptc-mode pure`)**: `run_code`-only surface + embedded static musl CPython 3.12 (zero fake fallback) + `sys.modules["tools"]` + positional args + `_ToolResultDict` + `batch_tools` parallel host calls + `180s` timeout + `kagari-ptc` constitution (and `--self-goal` recommended for long-horizon anti-early-stop). Delivers `-10%` to `-25%` fewer LLM turns and faster wall-clock completion while matching or surpassing Standard on `D4_perf` and `D6_precision`.
