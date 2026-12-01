# Phase 1 Error-Shape Forensics (Stockfish 19 MultiPV)

Annotated positions: `3900` (`nodes=40000`, post-cutoff `> 2026-08`).

## Overall Error-Shape Metrics

| model | n | mHPD-80 (pp) | Class L1 (pp) | Severity MAE (cp) | Model Blunder % | Human Blunder % | Model Piece-Drop Share | Human Piece-Drop Share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ponder_1_16k | 3900 | 0.57 | 2.17 | 3.9 | 11.91% | 11.28% | 20.8% | 20.2% |
| ponder_1_24m | 3900 | 0.21 | 3.00 | 4.7 | 12.30% | 11.28% | 20.9% | 20.2% |
| ponder_1_60k_hpd | 3900 | 0.11 | 1.05 | 4.9 | 11.43% | 11.28% | 20.5% | 20.2% |
| ponder_1_onnx_int8 | 3900 | 0.18 | 3.01 | 4.7 | 12.30% | 11.28% | 20.9% | 20.2% |

## 6-Class Move Quality Distribution (%)

| source | best | excellent | good | inaccuracy | mistake | blunder |
|---|---:|---:|---:|---:|---:|---:|
| **human_empirical** | 68.33% | 6.44% | 5.28% | 4.41% | 4.26% | 11.28% |
| ponder_1_16k | 67.52% | 6.54% | 5.01% | 4.61% | 4.41% | 11.91% |
| ponder_1_24m | 67.10% | 6.54% | 5.02% | 4.62% | 4.43% | 12.30% |
| ponder_1_60k_hpd | 68.09% | 6.57% | 5.00% | 4.57% | 4.34% | 11.43% |
| ponder_1_onnx_int8 | 67.10% | 6.54% | 5.01% | 4.62% | 4.43% | 12.30% |

## Class L1 (pp) / Severity MAE (cp) by Clock Pressure

| model | comfortable | critical | moderate | pressured |
|---|---:|---:|---:|---:|
| ponder_1_16k | 2.25 / 6.2 | 6.75 / 23.9 | 1.25 / 32.3 | 4.84 / 51.9 |
| ponder_1_24m | 2.98 / 5.7 | 8.65 / 25.0 | 2.19 / 32.7 | 6.21 / 51.6 |
| ponder_1_60k_hpd | 1.09 / 7.0 | 5.33 / 25.2 | 2.11 / 32.1 | 4.18 / 50.9 |
| ponder_1_onnx_int8 | 2.99 / 5.6 | 8.64 / 24.8 | 2.19 / 32.7 | 6.21 / 51.5 |

## Class L1 (pp) / Severity MAE (cp) by Human Think Time

| model | 0_1s | 1_2s | 2_4s | 4_7s | gt_7s | unknown |
|---|---:|---:|---:|---:|---:|---:|
| ponder_1_16k | 6.91 / 5.7 | 5.25 / 15.5 | 3.33 / 17.9 | 3.74 / 13.1 | 1.97 / 4.9 | - |
| ponder_1_24m | 7.59 / 4.2 | 5.82 / 16.6 | 3.91 / 17.1 | 3.78 / 13.8 | 2.24 / 5.2 | - |
| ponder_1_60k_hpd | 5.85 / 7.0 | 4.48 / 15.4 | 3.02 / 18.9 | 3.65 / 12.3 | 3.12 / 6.2 | - |
| ponder_1_onnx_int8 | 7.61 / 4.1 | 5.83 / 16.6 | 3.91 / 17.0 | 3.77 / 13.8 | 2.25 / 5.2 | - |

## Class L1 (pp) / Severity MAE (cp) by Rating Band

| model | 1200_1599 | 1600_1999 | 2000_2399 | 2400_plus | under_1200 |
|---|---:|---:|---:|---:|---:|
| ponder_1_16k | 1.62 / 6.7 | 2.57 / 7.4 | 7.34 / 5.8 | 5.91 / 9.1 | 2.22 / 16.1 |
| ponder_1_24m | 2.03 / 6.1 | 3.55 / 6.2 | 9.03 / 9.4 | 7.31 / 10.3 | 2.23 / 16.5 |
| ponder_1_60k_hpd | 1.25 / 7.9 | 2.13 / 8.8 | 5.83 / 4.5 | 4.85 / 7.8 | 2.25 / 16.2 |
| ponder_1_onnx_int8 | 2.03 / 6.1 | 3.55 / 6.2 | 9.06 / 9.5 | 7.32 / 10.3 | 2.24 / 16.5 |
