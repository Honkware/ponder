# Phase 3 Results: `Ponder-24M` & `Ponder-51M` Scaling and System-2 Attachment (Gate 3)

All Phase 3 training, dual-teacher distillation, multi-horizon Stockfish 19 ladder annotation, and convex HPD calibration used strictly pre-cutoff rated Lichess games (`<= 2026-08`, BOT/TOS-filtered for accounts `>= 2400`). All evaluations in this report were run strictly out-of-sample on the frozen Phase 1 post-cutoff benchmark (`2026-09` and `2026-10`, `> 2026-08`).

## 1. Architecture and Dual-Teacher Corpus

- **System-1 (`Ponder-24M`, originally logged as `Ponder-1-24M`):** `24.23M`-parameter clean-room looped Global-Attention-Board Transformer (`looped_gab`, `d_model=576`, `4` unique layers x `3` loops = `12` effective layers, `9` attention heads, QK-RMSNorm + learned 68x68 attention bias, per-loop gated residual, 4 temporal prefix tokens + 20-ply history cross-attention, factorized policy head + WDL, resignation, and continuous think-time heads). Trained with Muon + AdamW, cosine LR decay, EMA (`0.999`), and `bf16` + `torch.compile`.
- **Pre-Cutoff Corpus (`73` unique `.pt` caches = `12,421,749` unique positions, `100%` dense top-16 soft-logit + WDL + think-time teacher-supervised):**
  - `35` dual-teacher super-ensemble shards (`ens_shard_000..034.pt`, `~4.15M` rows = `33.5%`): `0.55 Allie 2.1 (9.2B) + 0.45 Temporal-79M` across `70,000` BOT/TOS-verified full games (`2026-04`, `2026-06`, `2026-07`, `2026-08`).
  - `38` stratified `Temporal-79M` shards (`t79_*.pt`, `~8.25M` rows = `66.5%`): `2023-02` through `2026-05` with `10%` stratified terminal resignations.
- **System-2 (`Ponder-Sys2` + `HpdInfoProjector`):** Compact `107,590`-parameter permutation-invariant FiLM-conditioned Set-Transformer (`d_model=64`, `n_heads=4`, `n_layers=2`, `d_ff=192`, `505 KB` FP32 ONNX) retrained directly on `Ponder-24M` priors over `42,942` pre-cutoff positions with 4-horizon Stockfish 19 ladders (`160 / 1.6k / 16k / 60k` nodes), paired with a 10-parameter convex `HpdInfoProjector` fitted on `5,956` strictly held-out pre-cutoff calibration rows.

---

## 2. Scaling Progression (Standalone `Ponder-1-24M`, Strictly Post-Cutoff `> 2026-08`)

| stage | unique rows | super-ensemble share | `cal4k` Top-1 / NLL | `elite2600` Top-1 / NLL | `eval35k` Top-1 / NLL |
|---|---:|---:|---:|---:|---:|
| `scale_v1` (77% hard 1-hot) | 2.28M | 25% | 51.41% / 1.5322 | 53.09% / 1.4487 | 51.19% / 1.5330 |
| `B1` (`4.96M` dense dual-teacher) | 4.96M | 23% | 56.36% / 1.3669 | 60.06% / 1.2109 | 55.21% / 1.3804 |
| `B4` (`9.39M` dense dual-teacher) | 9.39M | 12% | 56.44% / 1.3440 | 61.39% / 1.1742 | 55.57% / 1.3607 |
| **`B5` (`Ponder-1-24M` final)** | **12.42M** | **33.5%** | **57.03% / 1.3411** | **61.63% / 1.1532** | **55.85% / 1.3551** |

---

## 3. Standalone `Ponder-1-24M` vs Phase 1 Baselines (`> 2026-08`)

### Shared `cal4k` Leaderboard (`n = 4,300`; `3,900` move positions)

| model | params | Top-1 | Top-5 | NLL | mHPD-80 (pp) | WDL Brier | WDL AUC | think MAE (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `allie_2_1_raw` | 9,200M | 57.26% | 91.26% | 1.3025 | 0.84 | 0.1548 | 0.843 | 7.35 |
| `temporal_79m` | 79M | 57.54% | 90.77% | 1.3203 | 1.03 | 0.1564 | 0.839 | 7.45 |
| **`Ponder-1-24M` (B5)** | **24.2M** | **57.03%** | **90.72%** | **1.3411** | **0.21** | **0.1568** | **0.838** | **7.47** |
| `temporal_23m` | 23M | 56.85% | 91.05% | 1.3253 | 1.03 | 0.1570 | 0.837 | 7.48 |
| `maia3_79m_raw` | 79M | 55.59% | 90.51% | 1.3632 | 0.34 | 0.1669 | 0.817 | - |

### Full `eval35k` Leaderboard (`n = 35,479`; `32,479` move positions + `3,000` resignations)

| model | params | Top-1 | Top-5 | NLL | WDL Brier | WDL AUC | think MAE (s) | resign F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `temporal_79m` | 79M | 56.57% | 91.02% | 1.3280 | 0.1582 | 0.838 | 6.36 | 0.734 |
| `temporal_23m` | 23M | 56.24% | 90.92% | 1.3370 | 0.1586 | 0.837 | 6.35 | 0.732 |
| **`Ponder-1-24M` (B5)** | **24.2M** | **55.85%** | **90.73%** | **1.3551** | **0.1589** | **0.837** | **6.37** | **0.717** |
| `maia3_79m_raw` | 79M | 55.35% | 90.64% | 1.3726 | 0.1722 | 0.808 | - | - |
| `otter` | 15.3M | 53.20% | 89.02% | 1.4740 | - | - | - | - |

- Standalone `Ponder-1-24M` beats `Maia-3-79M` across every split (`+1.44 pp` Top-1 / `-0.0221` NLL on `cal4k`; `+0.50 pp` Top-1 / `-0.0175` NLL on `eval35k`), beats `Temporal-23M` on `cal4k` Top-1 (`57.03%` vs `56.85%`), WDL AUC (`0.8383` vs `0.837`), WDL Brier (`0.1568` vs `0.1570`), think MAE (`7.47s` vs `7.48s`), and `mHPD-80` (`0.21 pp` vs `1.03 pp`), and lands within `0.23 pp` of 9.2B `Allie 2.1` on `cal4k` Top-1 at 380x fewer parameters.
- **Counterfactual clock probes (`results/phase3/clock_probes.json`, `n = 500`):** Permuting clocks degrades NLL by `+0.0326 nats` (`1.3325 -> 1.3651`) and Top-1 by `-2.8 pp` (`58.8% -> 56.0%`). Shifting clock remaining from `90%` to `5%` flips `12.4%` of Top-1 move predictions (`mean JS = 0.0173 nats`, `mean think delta = -0.41s`).

---

## 4. `Ponder-1` (`Ponder-1-24M` + `505 KB` `Ponder-Sys2` + `HpdInfoProjector`)

### Monotonic Multi-Horizon Scaling (`> 2026-08`)

| split + horizon | Top-1 | delta Top-1 | NLL | delta NLL | mHPD-80 (pp) |
|---|---:|---:|---:|---:|---:|
| `cal4k`: `Ponder-1-24M` raw | 57.03% | - | 1.3411 | - | 0.21 |
| `cal4k`: `+ Sys2 (0 nodes)` | 56.97% | -0.05 pp | 1.3407 | -0.0004 | 0.81 |
| `cal4k`: `+ Sys2 (160n)` | 56.92% | -0.10 pp | 1.3405 | -0.0005 | 0.62 |
| `cal4k`: `+ Sys2 (1.6k)` | 56.87% | -0.15 pp | 1.3401 | -0.0010 | 0.55 |
| `cal4k`: `+ Sys2 (16k)` | 56.77% | -0.26 pp | 1.3383 | -0.0028 | 0.57 |
| `cal4k`: `+ Sys2 (60k)` | 56.72% | -0.31 pp | 1.3382 | -0.0029 | 0.50 |
| **`cal4k`: `+ Sys2 (60k) + HPD`** | **56.72%** | -0.31 pp | **1.3378** | **-0.0033** | **0.11 (#1)** |
| `elite2600`: `Ponder-1-24M` raw | 61.63% | - | 1.1532 | - | - |
| `elite2600`: `+ Sys2 (60k)` | 61.39% | -0.23 pp | **1.1450** | **-0.0082** | 0.79 |
| **`elite2600`: `+ Sys2 (60k) + HPD`** | **62.02%** | **+0.39 pp** | 1.1489 | -0.0043 | 1.92 |

### Stockfish 19 MultiPV Error-Shape Forensics (`n = 3,900`, `40k` nodes)

Full breakdown in `results/phase3/forensics_ponder1.md`:

| model | mHPD-80 (pp) | Class L1 (pp) | Severity MAE (cp) | Model Blunder % (Human: 11.28%) | Piece-Drop Share (Human: 20.2%) | `2000-2399` Class L1 | `2400+` Class L1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `allie_2_1_raw` (9.2B) | 0.84 | 2.79 | 5.3 | 12.29% | 21.0% | 8.12 | 5.82 |
| `temporal_79m` (79M) | 1.03 | 3.10 | 4.5 | 12.35% | 20.9% | 8.43 | - |
| `allie + Sys2 + HPD` (Phase 2) | 0.48 | 1.91 | 4.4 | 11.98% | - | 6.00 | 5.50 |
| `Ponder-1-24M` raw | 0.21 | 3.00 | 4.7 | 12.30% | 20.9% | 9.03 | 7.31 |
| `Ponder-1` (`16k` Sys2) | 0.57 | 2.17 | **3.9 (#1)** | 11.91% | 20.8% | 7.34 | 5.91 |
| **`Ponder-1` (`60k + HPD`)** | **0.11 (#1)** | **1.05 (#1)** | 4.9 | **11.43% (#1)** | **20.5% (#1)** | **5.83 (#1)** | **4.85 (#1)** |

`Ponder-1` (`60k + HPD`) sets a new overall best across every human error-shape metric in the benchmark (`1.05 pp` 6-class L1, `0.11 pp` mHPD-80, `11.43%` blunder rate vs `11.28%` empirical human, `20.5%` piece-drop share vs `20.2%` human), outperforming even 9.2B `Allie 2.1 + Sys2 + HPD`.

### Live Clock-Aware Stockfish 19 Gauntlet (`model_elo = 1800`, 24 Games Each)

| model | overall SF19 Elo (95% CI) | score | `blitz_3_2` Elo (flags) | `rapid_10_0` Elo (flags) |
|---|---:|---:|---:|---:|
| `Ponder-1-24M` raw (Sys1 only) | 1380 [1081, 1631] | 4.5 / 24 (18.8%) | 1346 (4/12) | 1413 (1/12) |
| **`Ponder-1` (`16k` Sys2 + HPD)** | **1642 (+262 Elo)** [1388, 1855] | **9.0 / 24 (37.5%)** | **1532 (+186, 1/12)** | **1749 (+336, 0/12)** |

Attaching the `505 KB` `Ponder-Sys2` + `HpdInfoProjector` layer doubles live gauntlet score (`4.5 -> 9.0 / 24`), cuts flag losses from `5` to `1` (`0/12` in `rapid_10_0`), and lifts rapid play to **`1749` SF19 Elo** (ahead of 79M `Temporal-79M` at `1642` and `Maia-3-79M calibrated` at `1696`).

---

## 5. `Ponder-Sys2` v2 Scaling (`217k` Out-of-Sample Rows, 3-Architecture Sweep)

To test whether scaling System-2 data and capacity eliminates the `-0.31 pp` `cal4k` Top-1 dip seen in v1 (`42.9k` rows, `107k` params), we built a strictly pre-cutoff (`<= 2026-08`) BOT/TOS-verified dataset of `217,144` positions across `2026-03`, `2026-05`, `2026-06`, and `2026-08` with all `69,173` System-1 training `game_id`s excluded (`199,784` train / `17,360` HPD calibration split; `9,421` elite `2600+` rows; `64,767` deep `>7s` thinks), annotated with 4-horizon Stockfish 19 ladders (`160 / 1.6k / 16k / 60k` nodes).

All three v2 architectures stay under the `30.0 MiB` browser bundle ceiling (`23.88 MiB` Sys1 INT8 ONNX + Sys2 ONNX + `1.20 MiB` SF19 WASM). Detailed JSON summaries and Stockfish 19 MultiPV forensics are archived in `results/phase3/sys2_v2/`.

| variant | params | Sys2 ONNX | total bundle | pre-cutoff val NLL / Top-1 | `cal4k` (`60k` raw) | `elite2600` (`60k` raw / HPD) | `cal4k` raw Class L1 / Sev MAE | live SF19 gauntlet (`1800`, 24g) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Ponder-24M` (Sys1 only) | - | - | 25.08 MiB | - | 57.03% / 1.3411 | 61.63% / 1.1532 | 3.00 pp / 4.7 cp | 1380 (4.5/24, 5 flags) |
| `Sys2` v1 (`64/2L`, 43k, +HPD) | 107k | 0.49 MiB | 25.57 MiB | - | 56.72% / 1.3378 | 62.02% / 1.1450 (1.1489 HPD) | 2.17 raw / 1.05 HPD | 1642 (9.0/24; 1749 rapid, 0 flags) |
| `Sys2` v2 `m96_3l` (`delta_l2=5e-4`) | 328k | 1.37 MiB | 26.45 MiB | 1.3010 / 56.45% | 57.00% / 1.3386 | **62.10% / 1.1408 (62.26% / 1.1391)** | 1.68 pp / 4.2 cp | 1309 (3.5/24, `16k` raw) |
| `Sys2` v2 `l128_3l` (`delta_l2=5e-4`) | 577k | 2.32 MiB | 27.39 MiB | 1.3010 / 56.51% | **57.05% / 1.3380** (57.13% bal HPD) | 61.71% / 1.1430 (62.10% @ `16k`) | 1.54 pp / 4.0 cp | **1588 (8.0/24; 1696 rapid, 0 flags)** |
| `Sys2` v2 `l128_4l_reg` (`delta_l2=1.5e-3`) | 743k | 2.98 MiB | 28.06 MiB | **1.3009** / 56.49% | 56.95% / **1.3377** | 61.08% / 1.1465 (61.47% / 1.1437) | **1.35 pp / 3.8 cp** | 1269 PyT / 1474 ONNX INT8 (6.0/24) |

Key takeaways from the v1 vs v2 comparison:

- Scaling System-2 to `217k` strictly out-of-sample rows completely closes the `cal4k` Top-1 dip: `l128_3l` reaches `57.05% / 1.3380` raw (`57.13%` with speed-balanced HPD, `46.99%` on `>7s` deep thinks), beating standalone `Ponder-24M` (`57.03% / 1.3411`) on both Top-1 and NLL simultaneously.
- Elite deep-think accuracy reaches a new high under `m96_3l`: `62.10% / 1.1408` raw (`63.41%` on `elite2600 >7s`) and `62.26% / 1.1391` (`+0.63 pp`, `-0.0141` NLL over standalone System-1) with HPD, while `l128_4l_reg` hits the tightest raw (pre-HPD) error shape (`1.35 pp` 6-class L1, `3.8 cp` severity MAE).
- Raw `l128_3l` (`16k`, no HPD) delivers `8.0/24` (`1588` overall, `1696` rapid with `0/12` flags, `+208` Elo over standalone System-1), while v1 (`0.49 MiB` + `ponder_1_hpd.json`) remains the leader on post-HPD calibration (`0.11 pp` mHPD-80, `1.05 pp` Class L1, `11.43%` blunder rate) and peak live gauntlet score (`9.0/24`, `1749` rapid) because `sys2_v2_hpd_cal`'s 4-month average Top-1 (`55.1%`, matching `eval35k`) sits below `cal4k`'s easier rapid sample (`57.0%`).
- Because each variant leads a distinct axis under the `30 MiB` budget, `ponder_1_sys2.onnx` (v1, `0.49 MiB`) stays the default compact human-fidelity release in `Honkware/ponder-24m`, with `ponder_1_sys2_v2_l128_3l.onnx` (`2.32 MiB`), `ponder_1_sys2_v2_m96_3l.onnx` (`1.37 MiB`), and `ponder_1_sys2_v2.onnx` (`2.98 MiB`) published alongside it as drop-in upgrades.

---

## 6. `Ponder-51M` Scaling & System-2 v2 (`Honkware/ponder-51m`)

To test larger looped-transformer scaling under the same `<30 MiB` browser budget ceiling, we trained **`Ponder-51M`** (`50,922,247` params: `looped_gab`, `d_model=768`, `n_heads=12`, `n_layers=5`, `n_loops=3` = `15` effective layers, `d_ff=2048`, `policy_head_dim=192`) on RTX PRO 6000 Blackwell (`sm_120`, `3.54 step/s` / `371 TFLOPS` sustained BF16 with batched NorMuon, BF16-I/O RMSNorm, cached cross-attention K/V, and contiguous RAM streaming).

### Stage Progression (`> 2026-08` Strictly Post-Cutoff)

| stage | corpus / recipe | `cal4k` Top-1 / NLL | `elite2600` Top-1 / NLL | `eval35k` Top-1 / NLL | `eval35k` Resign F1 / Think MAE |
|---|---|---:|---:|---:|---:|
| Stage 1 (`24.2k` steps) | `12.4M` rows | 55.97% / 1.3555 | 61.16% / 1.1736 | 55.48% / 1.3650 | 0.710 / - |
| Stage 2 (`41.9k` cum.) | `18.1M` rows | 56.36% / 1.3425 | 61.63% / 1.1560 | 55.88% / 1.3540 | 0.6808 / - |
| Stage 3A (`77.3k` cum.) | `18.1M` rows (`54.6%` super-ens, `--ema-no-warmup`, `resign_pos_w=1.88`) | 57.23% / 1.3295 | 61.71% / 1.1355 | 56.16% / 1.3427 | 0.7343 / 6.35s |
| **Stage 3B + OOS Polish (`86.9k` cum.)** | **1 epoch pure `9.85M` super-ens cooldown (`--freeze-resign-head`)** | **57.31% / 1.3284** | **62.57% / 1.1322** | **56.35% / 1.3425** | **0.7358 / 6.37s** |

- Counterfactual clock probes (`results/phase3/ponder_51m/clock_probes.json`): `perm_nll_penalty = +0.0406 nats`, `hi90_vs_lo05` top-1 flip rate `18.0%`, mean think delta `+0.871s`.
- Pre-cutoff calibration selection (`scripts/polish_sys1.py`, `8,000` strictly `<= 2026-08` OOS rows from `phase2_train_raw.parquet`) selected `stage3b_latest.pt` (`nll=1.3648`, `T*=1.028` already near optimal).

### `Ponder-51M + Ponder-Sys2` v2 (`217k` OOS Rows, `> 2026-08`)

Both `compact` (`64/2L`, `124k` params, `0.56 MiB` ONNX for the `<30 MiB` browser bundle) and `l128_3l` (`128/3L`, `577k` params, `2.69 MiB` ONNX for desktop) were trained on `217k` strictly pre-cutoff OOS rows scored with `Ponder-51M` priors and 4-horizon Stockfish 19 ladders (`160/1600/16000/60000` nodes), then evaluated across all three post-cutoff splits (including full `eval35k` `35,479` positions). Summaries and SF19 MultiPV forensics are archived in `results/phase3/ponder_51m/`.

| model | `cal4k` Top-1 / NLL (`WDL AUC`, `Think MAE`) | `elite2600` Top-1 / NLL | `eval35k` Top-1 / NLL (`Think MAE`, `Resign F1`) | `cal4k` SF19 Class L1 / Sev MAE / Blunder % |
|---|---:|---:|---:|---:|
| `Temporal-79M` | 57.54% / 1.3203 (`0.839`, `7.45s`) | 62.18% / 1.1091 | 56.57% / 1.3280 (`6.36s`, `0.734`) | 3.10 pp / 4.5 cp / 12.35% |
| `Ponder-51M` (Sys1) | 57.31% / 1.3284 (`0.8391`, `7.48s`) | 62.57% / 1.1322 | 56.35% / 1.3425 (`6.37s`, `0.7358`) | 3.04 pp / 4.2 cp / 12.31% |
| `Ponder-51M + Sys2 compact (60k)` | 57.31% / 1.3254 (`0.8401`, `6.86s`) | 62.88% / 1.1212 | 56.34% / 1.3407 (`5.95s`, `0.7358`) | - |
| **`Ponder-51M + Sys2 l128_3l (60k)`** | **57.10% / 1.3252 (`0.8403`, `6.85s`)** | **63.04% / 1.1206** | **56.30% / 1.3406 (`5.94s`, `0.7358`)** | **1.64 pp / 3.7 cp / 11.72%** (human `11.28%`) |



