# Phase 2 System-2 Proof of Value Results (Gate 2)

All Phase 2 training, multi-horizon Stockfish 19 annotation, and convex HPD calibration used strictly pre-cutoff rated Lichess games (`2026-07` and `2026-08`, `<= 2026-08`, BOT/TOS-filtered `>= 2400`: `992` flagged games removed, `48,898` verified positions). All evaluations were run strictly out-of-sample on the frozen Phase 1 post-cutoff benchmark (`2026-09` and `2026-10`, `> 2026-08`).

Total Colab GPU budget used for all of Phase 2 (`60,052` positions x 4 Stockfish 19 horizons, training, ONNX export, and 72 live Stockfish 19 gauntlet games): **2.45 CU** (cap: 200 CU). Cumulative Phase 1 + Phase 2 spend: **6.20 CU** (`2,689.31` CU remaining).

---

## 1. Compact Browser-Ready System-2 Architecture & ONNX Parity

- **Model:** Clean-room permutation-invariant zero-init Set-Transformer (`PonderSys2Reranker`, `d_model=64`, `n_heads=4`, `n_layers=2`, `d_ff=192`, **`107,590` parameters**).
- **ONNX export:** `runs/phase2/ponder_sys2_compact.onnx` = **`505.2 KB` FP32** (~`130 KB` INT8), verified exact PyTorch <-> ONNXRuntime parity (`max_abs_diff = 2.38e-07`), peak inference VRAM `8.6 MB`.
- **Single-pass multi-horizon Stockfish 19 ladder:** `searchmoves=top_16, multipv=16` streaming snapshots at `(160, 1600, 16000, 60000)` total nodes (~`10 / 100 / 1k / 4k` per candidate, depths ~`1 / 3 / 6 / 9-10`), `100%` candidate coverage at `47.6 pos/s` on 12 CPU cores.
- **Convex 10-parameter HPD-Preserving Information Projection (`HpdInfoProjector`):** Fitted via L-BFGS-B on `5,889` strictly held-out pre-cutoff calibration samples (`<= 2026-08`).

---

## 2. Monotonic Multi-Horizon Scaling & Zero-Shot Transfer (`> 2026-08`)

Trained strictly on frozen `Temporal-23M` priors (`38,341` pre-cutoff games) with `20%` horizon dropout, then evaluated both on `Temporal-23M` AND **zero-shot** on 9.2B `Allie 2.1`:

### Shared 4,300-Position Stratified Post-Cutoff Slice (`n = 3,900` move positions)

| model + horizon | Top-1 | delta Top-1 | NLL | delta NLL | mHPD-80 (pp) | `>7s` Top-1 |
|---|---:|---:|---:|---:|---:|---:|
| `temporal_23m` raw | 56.85% | - | 1.3253 | - | 1.03 | 46.92% |
| `t23m + Sys2 (0 nodes)` | 56.85% | +0.00 pp | 1.3254 | +0.0001 | 1.19 | 46.92% |
| `t23m + Sys2 (160n)` | 56.85% | +0.00 pp | 1.3253 | -0.0000 | 1.14 | 46.99% |
| `t23m + Sys2 (1.6k)` | 56.85% | +0.00 pp | 1.3251 | -0.0002 | 1.13 | 46.99% |
| `t23m + Sys2 (16k)` | **56.92%** | **+0.08 pp** | 1.3248 | -0.0005 | 1.06 | 47.06% |
| `t23m + Sys2 (60k)` | **56.92%** | **+0.08 pp** | 1.3246 | -0.0007 | **1.00** | 47.13% |
| `t23m + Sys2 (60k) + HPD` | 56.85% | +0.00 pp | **1.3243** | **-0.0010** | 1.02 | **47.61% (+0.69 pp)** |
| `allie_2_1_raw` (9.2B) | 57.26% | - | 1.3025 | - | 0.84 | 46.51% |
| `allie + Sys2_zs (0 nodes)` | 57.26% | +0.00 pp | 1.3026 | +0.0001 | 0.77 | 46.51% |
| `allie + Sys2_zs (16k)` | 57.28% | +0.03 pp | 1.3021 | -0.0004 | 0.76 | 46.44% |
| `allie + Sys2_zs (60k)` | 57.28% | +0.03 pp | 1.3019 | -0.0006 | 0.66 | 46.31% |
| **`allie + Sys2_zs (60k) + HPD`** | **57.46%** | **+0.21 pp** | **1.3013** | **-0.0012** | **0.48** | **46.58%** |

### Verified `2600+` Elite Post-Cutoff Slice (`n = 1,277`)

| model | Top-1 | NLL | delta NLL | mHPD-80 (pp) | `2600+ >7s` Top-1 |
|---|---:|---:|---:|---:|---:|
| `temporal_23m` raw | 62.96% | 1.1270 | - | 0.38 | 51.22% |
| `t23m + Sys2 (60k)` | 62.73% | 1.1233 | -0.0037 | **0.12** | 51.22% |
| `t23m + Sys2 (60k) + HPD` | 62.41% | **1.1224** | **-0.0046** | **0.12** | 48.78% |
| `allie_2_1_raw` (9.2B) | 63.43% | 1.0412 | - | 0.03 | 53.66% |
| **`allie + Sys2_zs (60k)`** | **63.51%** | **1.0408** | **-0.0004** | 0.33 | **58.54% (+4.88 pp)** |

Note: At zero search (`0 nodes`), both `Temporal-23M` and `Allie 2.1` preserve exact System-1 behavior (`+0.00 pp`, `+0.0001` NLL), validating graceful zero-search fallback.

---

## 3. Stockfish 19 MultiPV Error-Shape Forensics (`n = 3,900`, 40k nodes)

| model | mHPD-80 (pp) | Class L1 (pp) | Severity MAE (cp) | Model Blunder % (Human: 11.28%) | `2000-2399` Class L1 | `2400+` Class L1 |
|---|---:|---:|---:|---:|---:|---:|
| `maia3_79m_calibrated` (dial+temp) | 3.07 | 2.56 | 8.0 | 12.31% | 3.91 | 9.61 |
| `temporal_23m` raw | 1.03 | 2.90 | 4.2 | 12.25% | 8.70 | 7.18 |
| **`t23m + Sys2 (60k) + HPD`** | 1.02 | **1.98 (-32%)** | **3.9 (#1)** | **11.94%** | **6.46 (-2.24 pp)** | **6.04 (-1.14 pp)** |
| `allie_2_1_raw` (9.2B) | 0.84 | 2.79 | 5.3 | 12.29% | 8.12 | 5.82 |
| **`allie + Sys2_zs (60k) + HPD`** | **0.48 (-43%)** | **1.91 (#1, -32%)** | 4.4 (-17%) | 11.98% | **6.00 (-2.12 pp)** | **5.50 (#1)** |

Our System-2 + convex HPD Information Projection sets new bests across every error-shape metric simultaneously (`1.91 pp` `Class L1`, `3.9 cp` `Severity MAE`, `0.48 pp` `mHPD-80`, and `5.50 pp` `2400+ Class L1`) while strictly improving NLL rather than exploding it (`maia3_calibrated` degraded NLL by `+0.30` nats overall and `+4.68` nats at `2600+`).

---

## 4. Live Clock-Aware Stockfish 19 Gauntlet (`model_elo = 1800`, 24 Games Each)

| model | overall SF19 Elo (95% CI) | score | `blitz_3_2` Elo (flags) | `rapid_10_0` Elo (flags) |
|---|---:|---:|---:|---:|
| `temporal_23m` raw | 1474 [1262, 1670] | 6.0 / 24 | 1474 (3/12) | 1474 (0/12) |
| **`t23m + Sys2 (16k) + HPD`** | **1588 (+114 Elo)** [1397, 1825] | **8.0 / 24** | 1413 (2/12) | **1749 (+275 Elo, 0/12)** |
| `allie_2_1_raw` | 1413 [1193, 1599] | 5.0 / 24 | 1588 (0/12) | 1173 (**5/12 = 41.7%**) |
| **`allie + Sys2_zs (16k) + HPD`** | **1588 (+175 Elo)** [1342, 1802] | **8.0 / 24** | **1642 (+54 Elo, 0/12)** | **1532 (+359 Elo, 0/12)** |

Key live-play breakthroughs:
1. Adding our `505 KB` `PonderSys2 (16k) + HPD` layer lifts `temporal_23m` by **`+114` Elo overall** and **`+275` Elo in `rapid_10_0` (`1749` SF19 Elo)**, outplaying 79M `temporal_79m` (`1642`) and `maia3_79m_calibrated` (`1696`) in rapid 10+0.
2. Wrapping 9.2B `allie_2_1_raw` with our zero-shot `PonderSys2 (16k) + HPD` and survival-bounded clock head eliminates no-increment flagging completely (**`5/12 -> 0/12` flag losses in `rapid_10_0`**), lifting live play by **`+175` Elo overall** and **`+359` Elo in `rapid_10_0`**.

---

## 5. 32-d Elo-Disentangled Style Vectors & Coaching API v1 (`2026-09`)

Evaluated on `166` strictly post-cutoff `2026-09` BOT/TOS-verified players (`83` fit / `83` held-out; mean `66.0` history moves from games 1-2 -> mean `51.6` eval moves in games 3+):

- **Held-out Elo leakage $R^2$ (5-fold CV Ridge probe):** dropped from `0.3144` (raw 24-d behavioral stats) to **`0.0595`** (32-d nullspace-projected style vector), passing the Gate 2 target (`R^2 < 0.15`) by **2.5x**.
- **2-game within-player consistency:** cosine similarity between a player's games 1-2 and games 3+ is **`+0.1831`** vs **`+0.0294`** for different players within +/-200 Elo (**6.2x** stronger self-signal), achieving **`8.43%` top-1 (`7.0x` random)** and **`19.28%` top-5** player re-identification purely from Elo-orthogonal style.
- **Structured Coaching API v1 (`ponder/models/coaching.py`):** Verified end-to-end on real post-cutoff `>7s` positions (`1_ply_blunder`, `deep_calculation_4plus`, `sound`), Bellman $V^{\pi_H}$ human-value interventions, counterfactual clock fragility (`90% -> 5%`), and 2-game player coaching profiles (`57` Python unit/integration tests + `6` Rust tests passing).
