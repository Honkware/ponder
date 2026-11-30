# Phase 3 System-1 Controlled 3-Arm Architecture Ablation

All three arms were trained on the exact same strictly pre-cutoff corpus (`343,706` positions: `32,803` Allie 2.1 soft-distilled rows from `shard_000` plus `310,903` stratified Lichess positions from `2026-06..2026-08`) with matched hyperparameters (`1,250` steps, effective batch size `512`, `NorMuonAdamW` with `lr_muon=0.025`, `lr_adam=4e-4`, `warmup=75`, `distill_alpha=0.6`, `ema_decay=0.992`, `seed=42`). Every evaluation below is strictly post-cutoff (`> 2026-08`, `2026-09`/`2026-10`).

## Architecture Summary

| Arm | Parameters | Effective Depth | Input Representation |
|---|---:|---:|---|
| `fixed_gab` (Arm A) | `24,256,391` | 8 layers | 64-square board + global clock/Elo/TC token |
| `history_gab` (Arm B) | `23,964,743` | 8 layers | Board + 20-ply move/clock history encoder |
| `looped_gab` (Arm C) | `24,231,751` | 12 layers (weight-tied 2x loop) | Board + 20-ply move/clock history + iterative looped trunk |

## Post-Cutoff Results (`phase1_cal_4k`, `4,300` rows / `3,900` move rows)

| Model | Top-1 | Top-3 | Top-5 | NLL | WDL AUC | WDL Brier | Think MAE (s) | Think Spearman | Resign F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fixed_gab` | 38.56% | 64.82% | 76.62% | 2.0469 | 0.7870 | 0.1778 | 8.62 | 0.7044 | 0.133 |
| `history_gab` | 39.38% | 65.41% | **77.23%** | 2.0191 | 0.7879 | 0.1779 | 8.26 | **0.7267** | 0.192 |
| **`looped_gab`** | **39.92%** | **65.77%** | 77.03% | **2.0149** | **0.7915** | **0.1769** | **8.24** | 0.7246 | **0.199** |

Stratified highlights on `phase1_cal_4k` (Top-1):
- Middlegame: `36.73%` (`fixed_gab`) -> `38.16%` (`history_gab`) -> **`38.95%`** (`looped_gab`, `+2.22 pp`)
- Critical clock pressure: `41.89%` -> `44.59%` -> **`47.30%`** (`+5.41 pp`)
- Rapid 10+0: `41.08%` -> `40.92%` -> **`42.77%`** (`+1.69 pp`)
- Classical: `36.92%` -> `37.38%` -> **`39.23%`** (`+2.31 pp`)

## Post-Cutoff Elite Results (`phase1_elite_2600`, `1,277` rows)

| Model | Top-1 | Top-3 | NLL | WDL AUC | WDL Brier | Think MAE (s) | Middlegame Top-1 | Critical Clock Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fixed_gab` | 37.12% | 63.43% | 2.0706 | 0.7661 | 0.1850 | 1.29 | 34.27% | 28.38% |
| `history_gab` | 38.53% | 63.82% | **2.0382** | 0.7657 | 0.1856 | 1.28 | 36.50% | 32.43% |
| **`looped_gab`** | **38.76%** | **64.06%** | 2.0497 | **0.7711** | **0.1827** | **1.26** | **37.24%** | **36.49%** |

## Counterfactual Clock Probes (`1,000` positions from `phase1_cal_4k`)

| Model | `orig` NLL | `perm` NLL Penalty | `hi90 vs lo05` Top-1 Flip | `hi90 vs lo05` Mean JS (nats) | `hi90 vs lo05` Think Delta (s) |
|---|---:|---:|---:|---:|---:|
| `fixed_gab` | 2.0460 | +0.00737 | 6.8% | 0.00286 | 2.49 |
| `history_gab` | 2.0362 | +0.01840 | 13.4% | 0.00779 | 8.91 |
| **`looped_gab`** | **2.0285** | +0.01134 | **15.4%** | **0.00866** | 8.18 |

## Selection Decision

Selected **`looped_gab` (`24.23M` params, 12 effective layers)** for Phase 3 full-scale training and Allie 2.1 soft-logit distillation. At the same ~24M parameter budget (~24 MB INT8 quantized), weight-tied iterative depth plus 20-ply move/clock history produced the highest overall post-cutoff Top-1 (`39.92%`), lowest NLL (`2.0149`), best WDL calibration (`0.7915` AUC / `0.1769` Brier), best Resign F1 (`0.199`), strongest counterfactual clock responsiveness (`15.4%` flip rate), and largest gains in tactical middlegames (`+2.22 pp` on `cal4k`, `+2.97 pp` on `2600+` elite) while running at `542.5 pos/s` (`755.9 MB` VRAM) on A100.
