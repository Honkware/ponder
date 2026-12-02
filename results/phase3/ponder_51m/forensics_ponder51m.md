# Phase 1 Error-Shape Forensics (Stockfish 19 MultiPV)

Annotated positions: `3900` (`nodes=40000`, post-cutoff `> 2026-08`).

## Overall Error-Shape Metrics

| model | n | mHPD-80 (pp) | Class L1 (pp) | Severity MAE (cp) | Model Blunder % | Human Blunder % | Model Piece-Drop Share | Human Piece-Drop Share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ponder_51m_sys1 | 3900 | 0.30 | 3.04 | 4.2 | 12.31% | 11.28% | 20.8% | 20.2% |
| ponder_51m_sys2_l128_3l_60k | 3900 | 0.20 | 1.64 | 3.7 | 11.72% | 11.28% | 21.2% | 20.2% |

## 6-Class Move Quality Distribution (%)

| source | best | excellent | good | inaccuracy | mistake | blunder |
|---|---:|---:|---:|---:|---:|---:|
| **human_empirical** | 68.33% | 6.44% | 5.28% | 4.41% | 4.26% | 11.28% |
| ponder_51m_sys1 | 67.08% | 6.55% | 5.02% | 4.63% | 4.42% | 12.31% |
| ponder_51m_sys2_l128_3l_60k | 67.81% | 6.54% | 4.99% | 4.60% | 4.34% | 11.72% |

## Class L1 (pp) / Severity MAE (cp) by Clock Pressure

| model | comfortable | critical | moderate | pressured |
|---|---:|---:|---:|---:|
| ponder_51m_sys1 | 3.04 / 5.4 | 8.45 / 23.9 | 2.44 / 31.8 | 5.27 / 52.2 |
| ponder_51m_sys2_l128_3l_60k | 1.70 / 5.0 | 7.29 / 19.6 | 1.35 / 31.6 | 3.57 / 52.1 |

## Class L1 (pp) / Severity MAE (cp) by Human Think Time

| model | 0_1s | 1_2s | 2_4s | 4_7s | gt_7s | unknown |
|---|---:|---:|---:|---:|---:|---:|
| ponder_51m_sys1 | 7.57 / 4.3 | 6.09 / 17.4 | 3.82 / 18.2 | 3.86 / 14.6 | 2.18 / 5.6 | - |
| ponder_51m_sys2_l128_3l_60k | 6.51 / 4.9 | 4.99 / 18.2 | 2.80 / 18.1 | 3.47 / 14.6 | 2.25 / 5.3 | - |

## Class L1 (pp) / Severity MAE (cp) by Rating Band

| model | 1200_1599 | 1600_1999 | 2000_2399 | 2400_plus | under_1200 |
|---|---:|---:|---:|---:|---:|
| ponder_51m_sys1 | 2.29 / 5.5 | 3.42 / 6.2 | 8.45 / 6.7 | 7.09 / 10.0 | 2.46 / 16.1 |
| ponder_51m_sys2_l128_3l_60k | 1.64 / 5.1 | 2.28 / 7.0 | 5.33 / 4.5 | 5.52 / 9.4 | 2.38 / 15.9 |
