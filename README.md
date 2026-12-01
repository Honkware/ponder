# Ponder-1

**Ponder-1** (short name **Ponder**) is a `<30 MB` client-side human-like chess engine pairing a `24.23M`-parameter clock-conditioned System-1 neural network (**`Ponder-1-24M`**) with a `505 KB` multi-horizon System-2 Stockfish-guided reranker (**`Ponder-Sys2`**) and convex HPD-Preserving Information Projection (**`HpdInfoProjector`**).

Everything in this repository is built clean-room and evaluated strictly out-of-sample on post-cutoff (`> 2026-08`) BOT/TOS-verified human Lichess games.

## Headline Results (`> 2026-08` Strictly Post-Cutoff)

| model | browser bundle | `cal4k` Top-1 / NLL | `eval35k` Top-1 / NLL | `mHPD-80` | `Class L1` | rapid 10+0 SF19 Elo (flags) | CPU p50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Allie 2.1` (9.2B MoE) | 18,400 MB | 57.26% / 1.3025 | - | 0.84 pp | 2.79 pp | 1173 (5/12) | - |
| `Temporal-79M` | 316 MB | 57.54% / 1.3203 | 56.57% / 1.3280 | 1.03 pp | 3.10 pp | 1642 (0/12) | - |
| `Temporal-23M` | 92 MB | 56.85% / 1.3253 | 56.24% / 1.3370 | 1.03 pp | 2.90 pp | 1474 (0/12) | - |
| `Maia-3-79M` (raw) | 316 MB | 55.59% / 1.3632 | 55.35% / 1.3726 | 0.34 pp | 2.80 pp | 1532 (0/12) | - |
| **`Ponder-1-24M` (`INT8` ONNX)** | **23.88 MB** | **56.92% / 1.3410** | **55.85% / 1.3551** (FP32) | **0.18 pp** | 3.01 pp | 1413 (1/12) | **29.9 ms** |
| **`Ponder-1` (`24M + Sys2 v1 + HPD`)** | **25.57 MB** (w/ SF19 WASM) | **56.72% / 1.3378** (`62.02%` on `2600+`) | - | **0.11 pp (#1)** | **1.05 pp (#1)** | **1749 (0/12)** | **29.9 ms** (Sys1) |
| **`Ponder-1` (`24M + Sys2 v2 l128_3l`)** | **27.39 MB** (w/ SF19 WASM) | **57.05% / 1.3380** (`62.10%` @ `16k` `2600+`) | - | 0.69 pp | 1.54 pp (raw) | **1696 (0/12)** | **29.9 ms** (Sys1) |

- Standalone `Ponder-1-24M` (FP32 `57.03% / 1.3411` `cal4k`, `55.85% / 1.3551` `eval35k`) beats 79M `Maia-3-79M` across every split (`+1.44 pp` Top-1 / `-0.0221` NLL on `cal4k`; `+0.50 pp` / `-0.0175` NLL on `eval35k`), beats `Temporal-23M` on `cal4k` Top-1 (`57.03%` vs `56.85%`), WDL AUC, Brier, think MAE, and `mHPD-80`, and lands within `0.23 pp` of 9.2B `Allie 2.1` at 380x fewer parameters.
- Full `Ponder-1` (`25.57 MB` total browser bundle with `0.49 MB` `Ponder-Sys2` v1 + `HpdInfoProjector`) sets `#1` human error-shape fidelity (`0.11 pp` `mHPD-80`, `1.05 pp` 6-class L1, `11.43%` model blunder rate vs `11.28%` human, `20.5%` piece-drop share vs `20.2%` human) and `+262` Elo overall (`+336` Elo in `rapid_10_0` to `1749` SF19 Elo with `0` flag losses). Scaling System-2 to `217k` strictly out-of-sample rows (`Ponder-Sys2` v2, all `<30 MB` total) removes the `cal4k` Top-1 dip (`l128_3l`: `57.05% / 1.3380` raw, `57.13%` with speed-balanced HPD, `1696` rapid Elo with `0/12` flags) and pushes `elite2600` to `62.26% / 1.1391` (`m96_3l`, `26.45 MB` total).
- Browser deployment (`Honkware/ponder-1-24m`) ships packed `INT8` `ponder_1_24m_int8.onnx` (`23.88 MB`) plus `ponder_1_sys2.onnx` (`0.49 MB`) and optional `ponder_1_sys2_v2_*.onnx` upgrades (`1.37-2.98 MB`), running System-1 at `29.94 ms` p50 / `37.01 ms` p95 on CPU with `-0.0001` NLL and `+0.01 pp` Class L1 vs FP32.

## Detailed Phase Reports

- Phase 1 (Universal Post-Cutoff Benchmark): [`results/phase1/README.md`](results/phase1/README.md)
- Phase 2 (System-2 Proof of Value, Style Vectors & Coaching API): [`results/phase2/README.md`](results/phase2/README.md)
- Phase 3 (`Ponder-1-24M` Dual-Teacher Scaling & `Ponder-1` Gate 3 Verification): [`results/phase3/README.md`](results/phase3/README.md)
- Phase 4 (5-Precision ONNX Quantization, `<30 MB` Browser Bundle & CPU Parity): [`results/phase4/README.md`](results/phase4/README.md)

## Repository Layout

- `crates/ponder-scan/`: Rust streaming Lichess PGN-to-JSONL scanner with stratified Elo/speed reservoir sampling and clock extraction.
- `ponder/models/sys1/`: Clean-room `looped_gab`, `fixed_gab`, and `history_gab` System-1 architectures, 64-square board + continuous FiLM clock/Elo/think-history encoder, and ONNX export.
- `ponder/models/sys2/`: Compact `107,590`-param permutation-invariant Set-Transformer reranker (`PonderSys2Reranker`), multi-horizon Stockfish 19 ladder, and 10-param convex `HpdInfoProjector`.
- `ponder/models/style.py` & `ponder/models/coaching.py`: 32-d Elo-disentangled style vectors (`R^2 = 0.0595`) and structured human-value coaching API.
- `ponder/train/`: Dual-teacher distillation (`distill_allie.py` with batched zero-KV-cache FlashAttention prefill + `distill_temporal.py`), System-1 Muon+AdamW trainer (`train_sys1.py`), and System-2 annotator/trainer (`annotate_sys2.py`, `train_sys2.py`).
- `ponder/export/onnx_quant.py`: In-place packed `FP32 / FP16 / INT8 / FP8 / W4A16` ONNX export, latency benchmarker, and `<30 MB` browser budget verifier.

## Quick Verification

```bash
.venv/bin/pytest -q
cargo test -q
```
