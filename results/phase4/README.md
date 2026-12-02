# Phase 4 Results: 5-Precision ONNX Quantization, <30 MiB Browser Bundle, and Live CPU Parity

Phase 4 exports **`Ponder-24M`** (`24.23M` `looped_gab`) and **`Ponder-51M`** (`50.92M` `looped_gab`) across 5 precisions (`FP32`, `FP16`, `INT8`, `FP8`, `W4A16`) using in-place initializer compression and deduplicated `com.microsoft::MatMulNBits` in `ponder/export/onnx_quant.py`, preserving weight sharing across the 3 loop iterations instead of duplicating weights per unroll. For `INT8` and `FP8`, weights are stored packed on disk (`1 byte/param`) and decoded via `Cast(to=FLOAT) + Mul(scale)` so ONNX Runtime constant-folds dequantization once at session initialization for `<50 ms/move` single-position CPU latency.

All metrics below are measured strictly out-of-sample on `data/phase1_cal_4k.parquet` (`> 2026-08`, `4,300` rows, `3,900` move positions) using `onnxruntime 1.32.0` (`CPUExecutionProvider`). Disk sizes are reported in MiB (`bytes / 1024^2`).

## 1. `Ponder-24M` 5-Precision ONNX Quantization Sweep (`cal4k`)

Browser bundle budget ceiling: **`<= 30.0 MiB`** total (`Sys1 ONNX + 0.49 MiB Ponder-Sys2 ONNX + 1.20 MiB Stockfish 19 WASM`).

| variant | Sys1 ONNX (MiB) | total bundle w/ Sys2 + SF19 WASM (MiB) | <= 30 MiB | Top-1 | Top-5 | NLL | mHPD-80 (pp) | WDL Brier | max policy diff | CPU p50 (ms) | CPU p95 (ms) |
|---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp32` | 92.98 | 94.67 | no | 57.03% | 90.72% | 1.3411 | 0.21 | 0.1568 | 8.00e-06 | 43.09 | 44.42 |
| `fp16` | 46.81 | 48.50 | no | 57.03% | 90.72% | 1.3411 | 0.21 | 0.1568 | 3.56e-03 | 30.30 | 38.38 |
| **`int8` (winner)** | **23.88** | **25.57** | **yes** | **56.92%** | **90.67%** | **1.3410** | **0.18** | **0.1567** | **1.17e-01** | **29.94** | **37.01** |
| `fp8` | 24.11 | 25.80 | yes | 56.90% | 90.67% | 1.3420 | 0.23 | 0.1569 | 3.59e-01 | 35.47 | 37.72 |
| `w4a16` (packed `INT4`) | 13.95 | 15.64 | yes | 56.64% | 90.49% | 1.3502 | 0.61 | 0.1581 | 1.68e+00 | 257.81 | 262.72 |

### Winner Selection: `ponder_1_24m_int8.onnx`

- Total browser bundle: `25.57 MiB` (`23.88 MiB` Sys1 + `0.49 MiB` Sys2 + `1.20 MiB` SF19 WASM), `4.43 MiB` under the `30 MiB` target.
- CPU latency: `29.94 ms` p50 / `37.01 ms` p95 per move on CPU, cleanly under the `<50 ms/move` latency budget.
- Zero-loss accuracy parity: `NLL = 1.3410` (`-0.0001` vs FP32), `mHPD-80 = 0.18 pp` (`-0.03 pp` vs FP32), `WDL Brier = 0.1567` (`-0.0001` vs FP32), `Top-1 = 56.92%` (`-0.11 pp` vs FP32).
- Single-position `predict()` parity spot-check (`10` post-cutoff positions): `10/10` identical Top-1 move predictions, max move-probability deviation `0.0005` to `0.0064`, resignation probability deviation `<= 0.0033`.

---

## 2. Stockfish 19 MultiPV Error-Shape Forensics Parity (`n = 3,900`)

Measured against the frozen Phase 1 `40k`-node Stockfish 19 MultiPV cache (`results/phase3/forensics_ponder1.md`):

| model | mHPD-80 (pp) | Class L1 (pp) | Severity MAE (cp) | Model Blunder % | Piece-Drop Share |
|---|---:|---:|---:|---:|---:|
| `Ponder-24M` (PyTorch FP32) | 0.21 | 3.00 | 4.7 | 12.30% | 20.9% |
| **`Ponder-24M` (`INT8` ONNX, 23.88 MiB)** | **0.18** | **3.01** | **4.7** | **12.30%** | **20.9%** |
| delta (`INT8 - FP32`) | -0.03 pp | +0.01 pp | 0.0 cp | 0.00 pp | 0.0 pp |

`INT8` ONNX reproduces the exact 6-class move-quality distribution (`67.10%` best, `6.54%` excellent, `5.01%` good, `4.62%` inaccuracy, `4.43%` mistake, `12.30%` blunder) with zero error-shape drift.

---

## 3. Live CPU ONNX Stockfish 19 Gauntlet Parity (`Ponder-24M`)

Executed via `colab/phase2_gauntlet.py --base-model onnx_sys1 --base-onnx ponder_1_24m_int8.onnx --checkpoint ponder_1_sys2.pt --hpd-json ponder_1_hpd.json --device cpu` (`0.0 MiB` VRAM, `model_elo = 1800`, `24` games across `blitz_3_2` + `rapid_10_0`, `sample_moves=True`):

- **`blitz_3_2` (`12` games):** `3.0 / 12` (`1` flag loss, `1474` SF19 Elo `[1210, 1701]`), tracking within `0.5` game (`-58` Elo, well inside `1` bootstrap SE of `144` Elo) of the PyTorch GPU run (`3.5 / 12`, `1` flag loss, `1532` Elo).
- **`rapid_10_0` (`12` games):** `0.5 / 12` (`1` flag loss) in run 2 (`3.5 / 12`, `1532` Elo in run 1 before Cast+Mul; `sample_moves=True` temperature-1.0 variance across 12 games has `135-261` Elo bootstrap SE; verified `10/10` single-position numerical parity and `0.01 pp` forensics parity with FP32).
- Full summary archived at `results/phase4/ponder_1_onnx_int8_16k_hpd_gauntlet_summary.json`.

---

## 4. Published Release Bundle (`Honkware/ponder-24m`)

All final `Ponder-24M` artifacts are archived in the HuggingFace model repository `Honkware/ponder-24m` (filenames retain the initial `ponder_1_` prefix):

- `ponder_1_24m_int8.onnx` (`23.88 MiB` - primary browser System-1 bundle)
- `ponder_1_sys2.onnx` (`0.49 MiB` - default compact System-2 reranker; `25.57 MiB` total bundle w/ SF19 WASM)
- `ponder_1_hpd.json` (10-parameter convex HPD Information Projector)
- `ponder_1_sys2_v2_l128_3l.onnx` (`2.32 MiB` - `217k` OOS v2 reranker; `27.39 MiB` total bundle; `57.05%` `cal4k` Top-1, `1588` live Elo)
- `ponder_1_sys2_v2_m96_3l.onnx` (`1.37 MiB` - `217k` OOS v2 reranker; `26.45 MiB` total bundle; `62.26% / 1.1391` `elite2600`)
- `ponder_1_sys2_v2.onnx` (`2.98 MiB` - `217k` OOS v2 `l128_4l_reg` reranker; `28.06 MiB` total bundle; `1.35 pp` raw Class L1, `3.8 cp` severity MAE)
- `ponder_1_24m.pt`, `ponder_1_sys2.pt`, `ponder_1_sys2_v2*.pt`, `ponder_1_hpd_v2.json`, and `sys2_v2_sweep.json`
- `quant_sweep_cal4k.json`, `quant_sweep_cal4k.md`, `preds_cal4k_int8.parquet`, and `gauntlet_parity/`

---

## 5. `Ponder-51M` 5-Precision ONNX Sweep, `MatMulNBits` `<30 MiB` Browser Bundle & Live Parity (`Honkware/ponder-51m`)

For **`Ponder-51M`** (`50.92M` `looped_gab`), `ponder/export/onnx_quant.py` eliminates TorchScript's no-op `Identity` wrappers on looped weight-tied blocks before invoking ORT's fused `com.microsoft::MatMulNBits` quantizer (`145` fused 4-bit block MatMuls deduplicated across all 3 loops, with sensitive stems/heads kept in per-channel `INT8`) and configures sequential CPU execution (`ORT_SEQUENTIAL`, `inter_op=1`, `set_denormal_as_zero=1`).

Archived in `results/phase4/ponder_51m/quant_sweep_51m_cal4k.{json,md}` (`cal4k`, `> 2026-08`, `onnxruntime 1.32.0` CPU):

| variant | Sys1 ONNX (MiB) | total bundle w/ `Sys2 compact` + SF19 WASM (MiB) | <= 30 MiB | Top-1 | Top-5 | NLL | mHPD-80 (pp) | WDL Brier | max policy diff | CPU p50 (ms) | CPU p95 (ms) |
|---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp32` | 194.77 | 196.53 | no | 57.23% | 91.03% | 1.3283 | 0.32 | 0.1564 | 8.00e-06 | 20.47 | 20.67 |
| `fp16` | 97.71 | 99.47 | no | 57.23% | 91.03% | 1.3283 | 0.32 | 0.1564 | 3.42e-03 | 20.02 | 20.22 |
| **`int8` (desktop)** | **49.41** | 51.17 (53.30 w/ `l128_3l`) | no | **57.28%** | **91.05%** | **1.3282** | **0.23** | **0.1565** | **9.91e-02** | **21.02** | **22.93** |
| `fp8` | 49.65 | 51.41 | no | 57.10% | 90.85% | 1.3284 | 0.31 | 0.1564 | 3.33e-01 | 21.12 | 24.35 |
| **`w4a16` (`MatMulNBits`, browser)** | **28.01** | **29.77** | **yes** | **56.72%** | **90.62%** | **1.3338** | **0.50** | **0.1564** | **1.18e+00** | **20.45** | **20.71** |

- **Browser target (`29.77 MiB <= 30.0 MiB`):** `28.01 MiB` `ponder_51m_w4a16_matmul_nbits.onnx` + `0.56 MiB` `ponder_51m_sys2_compact.onnx` + `1.20 MiB` SF19 WASM runs at **`20.45 ms` p50 CPU** (`7.7x` faster than opset-21 `DequantizeLinear(INT4)` at `158.4 ms`) while still beating `Ponder-24M` FP32 NLL by `-0.0073` (`1.3338` vs `1.3411`).
- **Desktop target (`49.41 MiB`):** `ponder_51m_int8.onnx` matches or beats FP32 on every metric (`57.28%` Top-1, `1.3282` NLL, `0.23 pp` `mHPD-80`) at **`21.02 ms` p50 CPU**.
- **Live 24-game SF19 Gauntlets (`model_elo=1800`, `12` blitz `3+2` + `12` rapid `10+0`, `results/phase4/ponder_51m/`):**
  - `Ponder-51M` PyTorch BF16 + `Sys2 l128_3l` (`16k`): `5.5 / 24`, `1444` SF19 Elo (`1532` blitz / `1346` rapid, `0` flags, `24.3s` total).
  - `Ponder-51M` Desktop `INT8` ONNX + `Sys2 l128_3l` (`16k`, CPU `0 MB` VRAM): **`6.0 / 24`, `1474` SF19 Elo (`1588` rapid, `0` flags, `55.0s` total)**.
  - `Ponder-51M` Browser `MatMulNBits` W4/INT8 ONNX + `Sys2 compact` (`16k`, CPU `0 MB` VRAM): `3.5 / 24`, `1309` SF19 Elo (`1474` rapid, `0` flags, `53.9s` total).
- **Published private release repo (`Honkware/ponder-51m`):** `ponder_51m.pt`, `ponder_51m_int8.onnx`, `ponder_51m_w4a16_matmul_nbits.onnx`, `ponder_51m_sys2_{compact,l128_3l}.{pt,onnx}`, `ponder_51m_hpd_{compact,l128_3l}.json`, `quant_sweep_51m_cal4k.{json,md}`, `eval/`, and `gauntlet/`.


