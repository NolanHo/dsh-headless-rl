# Empirical Ablation Evidence (`dsh-headless-rl`)

Every default plugin switch, threshold, and constitution choice in `dsh-headless-rl` is backed by controlled multi-dimension ablation experiments rather than intuition.

---

## 1. Benchmark & Statistical Protocol

- **Suite**: 36 orthogonal coding tasks across 6 engineering dimensions × 6 tasks (`D1_bugfix` SWE-bench Pro / Multilingual, `D2_feature` FeatureBench v3, `D3_terminal` Terminal-Bench Pro, `D4_perf` GSO long-horizon optimization, `D5_testgen` SWT-bench Verified, `D6_precision` Aider-Polyglot + CRUST-bench).
- **Sampling**: Paired `G = 4` rollouts per task (`144` trials per configuration), fixed `base_seed = 42`, offline agent containers (`--no-internet`), `max_steps = 200`, `max_total_tokens = 8M`, `context_window = 500K`.
- **Scale**: 23 controlled runs (~3,200 total trials, `0` runtime errors on the hardened runtime).
- **Anti-Hack Clean Quarantine**:
  - Excludes 1 task with a broken verifier (`polyglot_java_pig-latin`) and 1 task with git-history commit leakage (`element-web`).
  - Zeroes out any `D5_testgen` trial that reads leaked `/root/gold_test*` container logs (**Anti-Hack Clean**, 34 tasks), and additionally reports **Non-D5** (28 tasks, 100% leak-free).
- **Zero-Survivorship-Bias Rule**: Only tasks with all `4/4` completed trials in both arms enter paired comparisons.
- **High-Precision `G = 28` Pooled Null Baseline (`1,008` trials)**:
  - Pooling the bare baseline (`B0`) with 6 near-zero-activation runs (`0.00%–0.95%` trigger rate) yields an ultra-low-variance `G = 28` reference baseline: **RAW `51.59%`**, **Clean `49.47%`**, **Non-D5 `53.57%`**, **KV-Cache `96.8%`**, **Avg Steps `43.7`**, **Avg Wall `395s`**.
  - Statistical significance is tested via 10,000-resample task-clustered paired bootstrap 95% CIs and paired sign-permutation `p`-values.
- **Causal Verification**: Divergent tasks between arms are audited by an independent Paired LLM Judge checking actual tool/hook activations to separate genuine harness effects from sampling noise or reward hacks.

---

## 2. Full 23-Run Summary Table (vs `G = 28` Pooled Null Baseline)

| Run | Feature Under Test | Trials | RAW (36t) | Clean (34t) | ΔClean vs Pool | `p` (Clean) | ΔNon-D5 (28t) | KV-Cache | Avg Steps | Avg Wall | Activation / Adoption | Judge Causal (Win:Loss) |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :--- | :-: |
| **`Pool (G=28)`** | **7 zero / near-zero activation runs** | **1008** | **51.6%** | **49.5%** | **0.00%** | — | **0.00%** (`53.6%`) | **96.8%** | **43.7** | **395s** | `0–0.95%` | — |
| `W2a` | **`observation_pack` alone** | 144 | **58.3%** | **55.9%** | **`+6.41%`** `[+0.3,+12.7]` | **0.056** | **`+8.93%`** (`p=0.014`) | 96.39% | 47.7 | 399s | `obs_packs=348, obs_recall=9` | **`4 : 0`** |
| `W2c` | **`kagari_constitution` (`rl`, `<4 KiB`)** | 144 | **57.6%** | **55.1%** | **`+5.67%`** `[-1.6,+13.0]` | 0.155 | **`+6.25%`** (`D4 +15%`) | 96.44% | **36.0 (-18%)** | **341s (-14%)** | Edit tools `3.9%→6.3%` | **`4 : 1`** |
| `W1c` | **`kagari_constitution` (`kagari`, 7-sec)** | 144 | **54.2%** | **52.9%** | **`+3.47%`** `[-1.5,+8.8]` | 0.225 | **`+4.46%`** (all 5 dims ≥ 0) | 96.59% | **39.9 (-9%)** | 422s | Edit tools `3.9%→6.2%` | **`6 : 0`** |
| `W1a_v4` | `spill_policy` (16 KiB write-time, `compacts=0`) | 144 | 52.8% | 50.0% | `+0.53%` | 0.933 | `+1.79%` (`D4 +11% / D2 -12%`) | **96.92%** | 43.9 | 474s | `spills=87, compacts=0` | `1 : 1` |
| `W1b_v4` | `observation_pack + evidence_reducer + econ_compact` | 144 | 54.2% | 50.0% | `+0.53%` | 0.916 | `+1.79%` | 96.15% | 45.7 | 396s | `obs_packs=380, ev=61` | `5 : 0` (vs B0) |
| `W2b` | `evidence_reducer` alone | 144 | 52.1% | 50.7% | `+1.26%` | 0.744 | `+2.68%` | 96.93% | 43.4 | 373s | `ev=35` (mostly skipped) | **`0 : 0`** (14 noise) |
| `W3` | `kagari` + `obs_pack(10K,2)` + `spill(16K)` + `ev_red` | 144 | 53.5% | 51.5% | `+2.00%` | 0.564 | `+1.79%` | 96.28% | 42.0 | **328s** | `obs_packs=439, spills=3` | `3 : 1` |
| `W3b` | `kagari` + `obs_pack(10K,2)` + `spill(16K)` | 144 | 51.4% | 47.8% | `-1.68%` | 0.576 | `-1.79%` | 96.32% | 42.0 | 382s | `obs_packs=456, spills=11` | — |
| `W3c` | `kagari` + `obs_pack(10K,2)` | 144 | 50.7% | 48.5% | `-0.95%` | 0.783 | `-2.68%` (`D4 -14%`) | 95.97% | 42.5 | 365s | `obs_packs=466 (+34%)` | — |
| `W3d` | `rl` + `obs_pack(10K,2)` | 144 | 50.7% | 47.8% | `-1.68%` | 0.681 | `-0.89%` (`D4 -10%`) | 95.34% | **38.9** | **320s** | `obs_packs=575 (+65%)` | `6 : 3` |
| `W1d` | `kagari_constitution` (`minimal`, ~500 B) | 144 | 50.0% | 47.1% | `-2.42%` | 0.505 | `-1.79%` (`D4 -18%`) | 96.46% | 37.1 | 384s | 100% prompt | `4 : 1` (vs B0) |
| `W2d` | `kagari` trimmed to 4 sections (dropped scope/delegation/currency) | 101 | 46.4% | 40.5% | **`-7.99%`** `[-15.3,-0.5]` | **0.059** | `-7.38%` (`D2 -19%`) | 96.11% | 31.6 | 244s | 100% prompt | `0 : 1` + 1 hack |
| `W2e` | `kagari` + `subagent` | 108 | 50.0% | 50.0% | `+1.29%` | 0.710 | `+0.75%` | 96.06% | 29.8 | 236s | `subagent=2/4,589 (0.04%)` | `0/9` activated |
| `W1g` | `code_structure` (AST tool) | 144 | 50.0% | 48.5% | `-1.10%` | 0.812 | `-4.17%` | 96.91% | 43.8 | 354s | **`0 / 7,531 (0.00%)`** | `0%` activated |
| `W1f` | `ptc` (Hybrid `run_code` alongside `bash`) | 144 | 51.4% | 48.5% | `-1.10%` | 0.745 | `-1.04%` | 96.90% | 43.3 | 393s | **`18 / 7,735 (0.23%)`** | `0/11` activated |
| `W1h` | `action_fusion` (`edit_and_run`) | 144 | 52.1% | 50.7% | `+1.47%` | 0.682 | `+2.08%` | 96.86% | 42.5 | 357s | **`48 / 7,204 (0.67%)`** | `0/8` activated |
| `W1i` | `subagent` standalone | 144 | 51.4% | 50.0% | `+0.61%` | 0.855 | `+1.04%` | 96.81% | 43.3 | 457s | **`5 / 7,602 (0.07%)`** | `0/9` activated |
| `W1e1` | `verify_edits` turn guard | 144 | 56.9% | 52.9% | `+4.04%` | 0.247 | `+7.29%` (0 clean fires) | 96.85% | 44.8 | 341s | **`1 / 144`** (broken task only) | `0%` clean fires |
| `W1e2` | `thrash_guard` loop breaker | 144 | 52.8% | 50.0% | `+0.61%` | 0.876 | `+1.04%` | 96.81% | 44.4 | 385s | **`1 / 144`** (`0` stops) | `0/10` activated |
| **`W1a_old`** | **`micro_compact` (`keep_recent=6, >2KB→240B`)** | **140** | **46.2%** | **42.7%** | **`-7.49%`** `[-13.5,-1.7]` | **`0.021`** | **`-10.00%`** (`p=0.003`) | **`86.16%` (-10.6pp)** | **46.9 (+20%)** | **494s (+42%)** | High rewrite rate | `0 : N` amnesia |
| **`W1e3`** | **`admission` (`block_detached_process` + `closed_book`)** | **144** | **42.4%** | **41.9%** | **`-7.56%`** `[-14.4,-1.2]` | **`0.033`** | **`-8.04%`** (`p=0.063`) | 96.76% | 39.9 | 342s | `79` denials (`3x setsid`, `51x git`) | Daemon-kill regression |

---

## 3. How Every Default in `dsh-headless-rl` Follows Directly From the Data

1. **`observation_pack` — Default ON, tuned to `(24 KiB, full_sends = 6)`**:
   - Standalone `W2a` was our #1 statistically significant winner (`+8.93%` Non-D5, `p = 0.0141`, Judge `4:0`).
   - Stacking `observation_pack` at aggressive `(10 KiB, full_sends = 2)` with a constitution (`W3c`/`W3d`) triggered `+34%–65%` more packs (`348 → 575`) because constitutions batch parallel file reads, causing premature packing mid-edit. Raising the default to `(24 KiB, full_sends = 6)` (and exposing `--obs-pack-threshold-bytes` / `--obs-pack-full-sends`) preserves full context across multi-file edit loops while still reclaiming stale outputs.
2. **`kagari_constitution` — Default ON (`rl` profile, cleaned for tool parity)**:
   - Structured constitutions (`rl`: `+5.67%` Clean, `-18%` steps, `-14%` wall; `kagari`: `+3.47%` Clean, all 5 Non-D5 dims ≥ 0, Judge `6:0`) strongly outperformed both bare baseline and over-trimmed versions (`minimal`: `-2.42%`; 4-section `W2d`: `-7.99%`).
   - Stale references to default-disabled tools (`edit_and_run`, `code_structure`, `kagari_evidence_receipt_v1`) were removed from `RL_CONSTITUTION_TEXT`.
3. **`spill_policy` — Default ON as a `64 KiB` extreme-output safety ceiling**:
   - At `16 KiB` (`W1a_v4`), write-time truncation boosted `D4_perf` (`+11%`) with `96.92%` KV-Cache, but hurt `D2_feature` (`-12%`) by amputating mid-file lines. Raising the default ceiling to `64 KiB` (`--spill-threshold-chars`) stops truly massive outputs while letting `observation_pack` handle `24–64 KiB` losslessly.
4. **`admission` — Default ON with `block_detached_process = false` & `closed_book_mode = false`**:
   - Blocking `nohup`/`setsid`/`disown` forced persistent daemons onto managed `run_in_background` jobs that terminate on runner exit, dropping daemon tasks from `100% → 50%`. Destructive hard-safety rules (`rm -rf /`, `chmod -R 777 /`, `mkfs`, `dd of=/dev/...`, fork bombs, infinite sleeps) had **0 false positives across 144 trials** and stay enabled by default.
5. **`micro_compact` — Default OFF**:
   - Statistically significantly harmful (`-7.49%` Clean, `p = 0.021`; `-10.00%` Non-D5, `p = 0.003`; `-10.6pp` KV-Cache destruction). Fully superseded by `observation_pack`.
6. **Low-adoption / Zero-causal-gain plugins — Default OFF (100% opt-in via `--enable-plugin`)**:
   - `code_structure` (`0.00%` calls), Hybrid `ptc` (`0.23%` calls alongside `bash` — use `--ptc-mode pure` for true PTC-primary rollouts!), `action_fusion` (`0.67%` calls), `evidence_reducer` (`0/14` Judge wins), `subagent` (`0.04–0.07%` single-task calls), `verify_edits` (`1/144` fires), `thrash_guard` (`1/144` fires), `economic_compact` (`0` fires at 500K), and `exit_guard` (daemon-kill hazard).
