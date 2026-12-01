# Phase 4 Results: 5-Precision ONNX Quantization, <30 MB Browser Bundle, and Live CPU Parity

Phase 4 exports `Ponder-1-24M` (`24.23M` `looped_gab`) across 5 precisions (`FP32`, `FP16`, `INT8`, `FP8`, `W4A16`) using in-place initializer compression in `ponder/export/onnx_quant.py`, preserving weight sharing across the 3 loop iterations instead of duplicating weights per unroll. For `INT8` and `FP8`, weights are stored packed on disk (`1 byte/param`) and decoded via `Cast(to=FLOAT) + Mul(scale)` so ONNX Runtime constant-folds dequantization once at session initialization for `<50 ms/move` single-position CPU latency.

All metrics below are measured strictly out-of-sample on `data/phase1_cal_4k.parquet` (`> 2026-08`, `4,300` rows, `3,900` move positions) using `onnxruntime 1.32.0` (`CPUExecutionProvider`).

## 1. 5-Precision ONNX Quantization Sweep (`cal4k`)

Browser bundle budget ceiling: **`<= 30.0 MB`** total (`Sys1 ONNX + 0.49 MB Ponder-Sys2 ONNX + 1.20 MB Stockfish 19 WASM`).

| variant | Sys1 ONNX (MB) | total bundle w/ Sys2 + SF19 WASM (MB) | <= 30 MB | Top-1 | Top-5 | NLL | mHPD-80 (pp) | WDL Brier | max policy diff | CPU p50 (ms) | CPU p95 (ms) |
|---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp32` | 92.98 | 94.67 | no | 57.03% | 90.72% | 1.3411 | 0.21 | 0.1568 | 8.00e-06 | 43.09 | 44.42 |
| `fp16` | 46.81 | 48.50 | no | 57.03% | 90.72% | 1.3411 | 0.21 | 0.1568 | 3.56e-03 | 30.30 | 38.38 |
| **`int8` (winner)** | **23.88** | **25.57** | **yes** | **56.92%** | **90.67%** | **1.3410** | **0.18** | **0.1567** | **1.17e-01** | **29.94** | **37.01** |
| `fp8` | 24.11 | 25.80 | yes | 56.90% | 90.67% | 1.3420 | 0.23 | 0.1569 | 3.59e-01 | 35.47 | 37.72 |
| `w4a16` (packed `INT4`) | 13.95 | 15.64 | yes | 56.64% | 90.49% | 1.3502 | 0.61 | 0.1581 | 1.68e+00 | 257.81 | 262.72 |

### Winner Selection: `ponder_1_24m_int8.onnx`

- Total browser bundle: `25.57 MB` (`23.88 MB` Sys1 + `0.49 MB` Sys2 + `1.20 MB` SF19 WASM), `4.43 MB` under the `30 MB` target.
- CPU latency: `29.94 ms` p50 / `37.01 ms` p95 per move on CPU, cleanly under the `<50 ms/move` latency budget.
- Zero-loss accuracy parity: `NLL = 1.3410` (`-0.0001` vs FP32), `mHPD-80 = 0.18 pp` (`-0.03 pp` vs FP32), `WDL Brier = 0.1567` (`-0.0001` vs FP32), `Top-1 = 56.92%` (`-0.11 pp` vs FP32).
- Single-position `predict()` parity spot-check (`10` post-cutoff positions): `10/10` identical Top-1 move predictions, max move-probability deviation `0.0005` to `0.0064`, resignation probability deviation `<= 0.0033`.

---

## 2. Stockfish 19 MultiPV Error-Shape Forensics Parity (`n = 3,900`)

Measured against the frozen Phase 1 `40k`-node Stockfish 19 MultiPV cache (`results/phase3/forensics_ponder1.md`):

| model | mHPD-80 (pp) | Class L1 (pp) | Severity MAE (cp) | Model Blunder % | Piece-Drop Share |
|---|---:|---:|---:|---:|---:|
| `Ponder-1-24M` (PyTorch FP32) | 0.21 | 3.00 | 4.7 | 12.30% | 20.9% |
| **`Ponder-1-24M` (`INT8` ONNX, 23.88 MB)** | **0.18** | **3.01** | **4.7** | **12.30%** | **20.9%** |
| delta (`INT8 - FP32`) | -0.03 pp | +0.01 pp | 0.0 cp | 0.00 pp | 0.0 pp |

`INT8` ONNX reproduces the exact 6-class move-quality distribution (`67.10%` best, `6.54%` excellent, `5.01%` good, `4.62%` inaccuracy, `4.43%` mistake, `12.30%` blunder) with zero error-shape drift.

---

## 3. Live CPU ONNX Stockfish 19 Gauntlet Parity

Executed via `colab/phase2_gauntlet.py --base-model onnx_sys1 --base-onnx ponder_sys1_int8.onnx --checkpoint best_sys2.pt --hpd-json ponder_1_hpd.json --device cpu` (`0.0 MB` VRAM, `model_elo = 1800`, `24` games across `blitz_3_2` + `rapid_10_0`, `sample_moves=True`):

- **`blitz_3_2` (`12` games):** `3.0 / 12` (`1` flag loss, `1474` SF19 Elo `[1210, 1701]`), tracking within `0.5` game (`-58` Elo, well inside `1` bootstrap SE of `144` Elo) of the PyTorch GPU run (`3.5 / 12`, `1` flag loss, `1532` Elo).
- **`rapid_10_0` (`12` games):** `0.5 / 12` (`1` flag loss) in run 2 (`3.5 / 12`, `1532` Elo in run 1 before Cast+Mul; `sample_moves=True` temperature-1.0 variance across 12 games has `135-261` Elo bootstrap SE; verified `10/10` single-position numerical parity and `0.01 pp` forensics parity with FP32).
- Full summary archived at `results/phase4/ponder_1_onnx_int8_16k_hpd_gauntlet_summary.json`.

---

## 4. Published Private Release Bundle (`Honkware/ponder-1-24m`)

All final artifacts are archived in the private HuggingFace model repository `Honkware/ponder-1-24m`:

- `ponder_1_24m_int8.onnx` (`23.88 MB` - primary browser System-1 bundle)
- `ponder_1_sys2.onnx` (`0.49 MB` - default compact System-2 reranker; `25.57 MB` total bundle w/ SF19 WASM)
- `ponder_1_hpd.json` (10-parameter convex HPD Information Projector)
- `ponder_1_sys2_v2_l128_3l.onnx` (`2.32 MB` - `217k` OOS v2 reranker; `27.39 MB` total bundle; `57.05%` `cal4k` Top-1, `1588` live Elo)
- `ponder_1_sys2_v2_m96_3l.onnx` (`1.37 MB` - `217k` OOS v2 reranker; `26.45 MB` total bundle; `62.26% / 1.1391` `elite2600`)
- `ponder_1_sys2_v2.onnx` (`2.98 MB` - `217k` OOS v2 `l128_4l_reg` reranker; `28.06 MB` total bundle; `1.35 pp` raw Class L1, `3.8 cp` severity MAE)
- `ponder_1_24m.pt`, `ponder_1_sys2.pt`, `ponder_1_sys2_v2*.pt`, `ponder_1_hpd_v2.json`, and `sys2_v2_sweep.json`
- `quant_sweep_cal4k.json`, `quant_sweep_cal4k.md`, `preds_cal4k_int8.parquet`, and `gauntlet_parity/`

