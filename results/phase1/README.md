# Phase 1 Post-Cutoff Universal Benchmark Results

All evaluations in this report use strictly post-cutoff rated Lichess games from `2026-09` and `2026-10` (cutoff `> 2026-08`, which is strictly after the training cutoffs of `Allie 2.1`, `DSC-150M`, `Temporal-79M/23M`, `Maia-3-79M`, `Otter`, and `Matilda`). Accounts rated `>= 2400` were verified against the Lichess `/api/users` API; 131 flagged BOT/TOS accounts (498 games, 11.1% of 2400+ games) were removed. Games with `< 30s` remaining clocks and endgames are preserved intact.

Total Colab GPU budget used for all of Phase 1 (all 8 baseline evaluations, counterfactual clock probes, and 144 live Stockfish 19 gauntlet games): **3.75 CU** (cap: 50 CU).

---

## 1. Full 35,479-Position Multi-Format Leaderboard (6 Fast Baselines)

Dataset: `data/phase1_eval.parquet` (`32,479` move positions + `3,000` terminal resignations across `bullet`, `blitz`, `rapid_10_0`, `rapid_15_10`, `rapid_other`, and `classical`).

| model | top-1 | top-5 | NLL | mHPD-80 (pp) | WDL Brier | WDL AUC | think MAE (s) | resign F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `temporal_79m` | **56.57%** | **91.02%** | **1.3280** | 0.34 | **0.1582** | **0.838** | 6.36 | **0.734** |
| `temporal_23m` | 56.24% | 90.92% | 1.3370 | **0.20** | 0.1586 | 0.837 | **6.35** | 0.732 |
| `maia3_79m_raw` | 55.35% | 90.64% | 1.3726 | 0.99 | 0.1722 | 0.808 | - | - |
| `maia3_79m_calibrated` | 54.98% | 90.50% | 1.7491 | 4.29 | 0.1771 | 0.796 | - | - |
| `otter` (15.3M) | 53.20% | 89.02% | 1.4740 | 2.88 | - | - | - | - |
| `dsc_150m` | 48.97% | 83.50% | 1.6917 | 0.24 | 0.2094 | 0.738 | - | - |

---

## 2. Shared 4,300-Position Stratified Leaderboard (All 7 General Models incl. Allie 2.1)

Dataset: `data/phase1_cal_4k.parquet` (`3,900` move positions stratified evenly across all 6 time controls + `400` terminal resignations).

| model | top-1 | top-5 | NLL | mHPD-80 (pp) | WDL Brier | WDL AUC | think MAE (s) | resign AUC / best F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `allie_2_1_raw` (9.2B MoE) | 57.26% | **91.26%** | **1.3025** | 0.84 | **0.1548** | **0.843** | **7.35** | 0.9148 / 0.560 |
| `temporal_79m` | **57.54%** | 90.77% | 1.3203 | 1.03 | 0.1564 | 0.839 | 7.45 | **0.9708 / 0.753** |
| `temporal_23m` | 56.85% | 91.05% | 1.3253 | 1.03 | 0.1570 | 0.837 | 7.48 | 0.9700 / 0.751 |
| `maia3_79m_raw` | 55.59% | 90.51% | 1.3632 | 0.34 | 0.1669 | 0.817 | - | - |
| `maia3_79m_calibrated` | 54.82% | 90.44% | 1.6626 | 3.07 | 0.1710 | 0.807 | - | - |
| `otter` | 53.26% | 88.79% | 1.4699 | 2.49 | - | - | - | - |
| `dsc_150m` | 49.95% | 83.08% | 1.6756 | **0.14** | 0.2030 | 0.748 | - | - |

### Paired Game-Clustered 95% CIs vs `allie_2_1_raw` (`n = 4,300`)

| model | delta top-1 (pp, 95% CI) | delta NLL (nats, 95% CI) |
|---|---:|---:|
| `temporal_79m` | +0.28 [-0.66, +1.15] | +0.0178 [+0.0063, +0.0281] |
| `temporal_23m` | -0.41 [-1.33, +0.53] | +0.0228 [+0.0106, +0.0332] |
| `maia3_79m_raw` | -1.67 [-2.68, -0.69] | +0.0607 [+0.0467, +0.0762] |
| `maia3_79m_calibrated` | -2.44 [-3.53, -1.37] | +0.3601 [+0.2933, +0.4300] |
| `otter` | -4.00 [-5.27, -3.01] | +0.1674 [+0.1449, +0.1892] |
| `dsc_150m` | -7.31 [-8.56, -6.01] | +0.3731 [+0.3402, +0.4001] |

### The System-1 Scaling Wall on Deep Thinking Moves (`gt_7s`)

| model | 0-1s (Top-1 / NLL) | 1-2s | 2-4s | 4-7s | >7s |
|---|---:|---:|---:|---:|---:|
| `allie_2_1_raw` (9.2B) | **69.10% / 1.007** | **69.83% / 1.024** | 61.03% / 1.194 | 54.72% / 1.336 | 46.51% / **1.576** |
| `temporal_79m` (79M) | 67.24% / 1.051 | 68.86% / 1.069 | **62.13% / 1.188** | **55.23% / 1.328** | **47.81%** / 1.593 |
| `temporal_23m` (23M) | 67.24% / 1.064 | 66.92% / 1.058 | **62.13%** / 1.192 | 54.55% / 1.339 | 46.92% / 1.598 |
| `maia3_79m_raw` (79M) | 63.09% / 1.165 | 66.92% / 1.083 | 60.88% / 1.199 | 54.89% / 1.358 | 45.96% / 1.631 |

Scaling pure System-1 by 400x (`temporal_23m` -> `allie_2_1_raw`) improves `>7s` NLL by only `0.022` nats (`1.598 -> 1.576`) and does not improve `>7s` top-1 at all (`46.92% -> 46.51%`).

---

## 3. Verified `2600+` Elite Slice (All 8 Baselines incl. Matilda)

Full BOT/TOS-filtered `2600+` slice (`n = 1,277`) and shared `Matilda` subset (`n = 300`):

| model | 2600+ full (`n=1,277`) Top-1 / NLL / mHPD-80 | shared (`n=300`) Top-1 / NLL | shared `>7s` Top-1 | shared critical clock Top-1 / NLL |
|---|---:|---:|---:|---:|
| `allie_2_1_raw` | **63.43% / 1.0412 / 0.03** | 64.33% / **0.9292** | 61.11% | **50.00% / 1.381** |
| `matilda` (`maia3-23m` + SF d12) | - | **64.67%** / 1.1520 | **77.78%** | 38.89% / 2.687 |
| `temporal_79m` | 62.18% / 1.1091 / 0.60 | 63.00% / 1.0090 | 50.00% | 38.89% / 1.651 |
| `temporal_23m` | 62.96% / 1.1270 / 0.38 | 63.00% / 1.0338 | 50.00% | **50.00%** / 1.515 |
| `maia3_79m_raw` | 59.51% / 1.2434 / 4.65 | 60.33% / 1.1423 | 55.56% | 44.44% / 2.631 |
| `dsc_150m` | 58.50% / 1.2823 / 5.63 | 60.67% / 1.1678 | 55.56% | 44.44% / 2.689 |
| `maia3_79m_calibrated` | 60.14% / **5.9252 / 36.28** | 59.67% / 4.9888 | 50.00% | 44.44% / 13.725 |
| `otter` | 56.46% / 1.3854 / 3.34 | 58.00% / 1.3613 | 55.56% | 38.89% / 2.640 |

Key signal: even a single-horizon Stockfish depth-12 re-ranker on top of a clock-blind 23M backbone (`matilda`) achieves #1 top-1 on `2600+` (`64.67%`, and `77.78%` on `>7s`), while suffering `+0.223` nats NLL penalty and critical-clock breakdown (`2.687` NLL) because it lacks clock conditioning and multi-horizon calibration.

---

## 4. Stockfish 19 MultiPV Error-Shape Forensics (`n = 3,900`, 40k nodes)

| model | mHPD-80 (pp) | Class L1 (pp) | Severity MAE (cp) | Model Blunder % (Human: 11.28%) | Piece-Drop Share (Human: 20.2%) | 2000-2399 Class L1 (pp) |
|---|---:|---:|---:|---:|---:|---:|
| `allie_2_1_raw` | 0.84 | 2.79 | 5.3 | 12.29% | 21.0% | 8.12 |
| `temporal_23m` | 1.03 | 2.90 | **4.2** | **12.25%** | 21.0% | 8.70 |
| `temporal_79m` | 1.03 | 3.10 | 4.5 | 12.35% | **20.9%** | 8.43 |
| `maia3_79m_raw` | 0.34 | 2.80 | 5.2 | 12.33% | 21.6% | 7.64 |
| `maia3_79m_calibrated` | 3.07 | **2.56** | 8.0 | 12.31% | 23.4% | **3.91** |
| `otter` | 2.49 | 4.69 | 6.6 | 13.24% | 22.4% | 13.02 |
| `dsc_150m` | **0.14** | 9.62 | 33.8 | 15.87% | 34.2% | 5.93 |

Every pure System-1 model from 23M to 9.2B systematically over-blunders by `+1.0 pp` (`12.25%-12.35%` vs `11.28%` human) and exhibits `7.6-8.7 pp` `Class L1` error at `2000-2399` Elo. Flat `(dial, temp)` calibration (`maia3_79m_calibrated`) narrows `2000-2399` `Class L1` only by blowing up `Severity MAE` (`5.2 -> 8.0 cp`), `mHPD-80` (`0.34 -> 3.07 pp`), `2400+` `Class L1` (`5.50 -> 9.61 pp`), and `2600+` NLL (`1.24 -> 5.93`).

---

## 5. Counterfactual Clock Causality (`n = 120`)

| model | orig NLL | clock-permutation NLL penalty | 90% vs 5% clock JS (nats) | 90% vs 5% top-1 flip rate |
|---|---:|---:|---:|---:|
| `allie_2_1_raw` | **1.2165** | +0.18635 | 0.04164 | 20.8% |
| `temporal_79m` | 1.2815 | +0.15175 | 0.03592 | 26.7% |
| `maia3_79m_raw` | 1.3810 | 0.00000 | 0.00000 | 0.0% |

---

## 6. Live Clock-Aware Stockfish 19 Gauntlet (144 Games, 30k Nodes/Move)

Virtual clocks use each model's own think-time predictions (with a human-pace fallback for models without a think-time head) across 6 rated Stockfish 19 rungs (`2` games per rung per TC).

| model | nominal Elo | overall SF19 Elo (95% CI) | score | `blitz_3_2` Elo (flags) | `rapid_10_0` Elo (flags) |
|---|---:|---:|---:|---:|---:|
| `allie_2_1_raw` | 1800 | 1413 [1193, 1599] | 5.0 / 24 | 1588 (0) | 1173 (**5/12**) |
| `allie_2_1_raw` | 2200 | 1669 [1490, 1826] | 6.0 / 24 | 1784 (0) | 1538 (**6/12**) |
| `temporal_79m` | 1800 | 1560 [1340, 1790] | 7.5 / 24 | 1474 (1) | 1642 (0) |
| `temporal_79m` | 2200 | **1812** [1579, 2006] | 8.5 / 24 | 1728 (0) | **1893** (0) |
| `maia3_79m_raw` | 1800 | 1588 [1407, 1746] | 8.0 / 24 | 1532 (0) | 1642 (0) |
| `maia3_79m_calibrated` | 1800 | 1669 [1421, 1887] | 9.5 / 24 | 1642 (0) | 1696 (0) |

Key findings:
1. Raw System-1 models play ~200-400 SF19 Elo below nominal Lichess Elo (and `temporal_79m` scales cleanly with `+252` live Elo from `1800 -> 2200` and `0/24` rapid flag losses).
2. Uncalibrated `allie_2_1_raw` flags **11/24 (45.8%)** of `rapid_10_0` no-increment games because its think-time predictions lack hard remaining-clock budget constraints, proving the necessity of increment-aware clock budgeting for live rapid sparring.

---

## 7. Direct Architectural Mandates for Phase 2 & Phase 3

1. **System-2 multi-horizon candidate re-ranking (`10 / 100 / 1k / 10k` nodes)** is required to break the `>7s` and `2000+` System-1 wall (directly validated by `matilda`'s `77.78%` on `2600+ >7s` moves).
2. **HPD-preserving Information Projection (`IuKQ1zimmX`)** is required to close the live Elo gap and `2000+` `Class L1` gap without the NLL/`mHPD-80` collapse seen in `maia3_79m_calibrated`.
3. **End-to-end temporal + resignation + bounded clock-ratio heads** (`temporal_23m/79m`) massively outperform bolted-on logistic resignation (`0.970` vs `0.915` AUC) and prevent no-increment flagging (`0%` vs `45.8%`).
4. **Full game-history / opening context** is `Allie 2.1`'s largest System-1 advantage (`-0.030` nats in openings, `-0.044` nats on `0-1s` instant moves, `-0.068` nats on `2600+`), motivating Arm B (`20-move history cross-attention`) and `Allie 2.1` soft-logit distillation in Phase 3.
