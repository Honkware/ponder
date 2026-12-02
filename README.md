# Ponder

**Ponder** is a `<30 MB` client-side human-like chess engine family (**`Ponder-24M`** and **`Ponder-51M`**) pairing clock-conditioned looped Global-Attention-Block System-1 neural networks with a compact multi-horizon Stockfish-guided System-2 reranker (**`Ponder-Sys2`**) and convex HPD-Preserving Information Projection (**`HpdInfoProjector`**).

Everything in this repository is built clean-room and evaluated strictly out-of-sample on post-cutoff (`> 2026-08`) BOT/TOS-verified human Lichess games.

## Headline Results (`> 2026-08` Strictly Post-Cutoff)

| model | deployment bundle | `cal4k` Top-1 / NLL | `elite2600` Top-1 / NLL | `eval35k` Top-1 / NLL | `mHPD-80` | `Class L1` | rapid 10+0 SF19 Elo (flags) | CPU p50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Allie 2.1` (9.2B MoE) | 18,400 MB | 57.26% / 1.3025 | - | - | 0.84 pp | 2.79 pp | 1173 (5/12) | - |
| `Temporal-79M` | 316 MB | 57.54% / 1.3203 | 62.20% / 1.1489 | 56.57% / 1.3280 | 1.03 pp | 3.10 pp | 1642 (0/12) | - |
| `Temporal-23M` | 92 MB | 56.85% / 1.3253 | 61.32% / 1.1670 | 56.24% / 1.3370 | 1.03 pp | 2.90 pp | 1474 (0/12) | - |
| `Maia-3-79M` (raw) | 316 MB | 55.59% / 1.3632 | 59.51% / 1.2130 | 55.35% / 1.3726 | 0.34 pp | 2.80 pp | 1532 (0/12) | - |
| **`Ponder-24M` (`INT8` ONNX)** | **23.88 MB** | **56.92% / 1.3410** | 61.63% / 1.1532 (FP32) | 55.85% / 1.3551 (FP32) | **0.18 pp** | 3.01 pp | 1413 (1/12) | **29.9 ms** |
| **`Ponder-24M + Sys2 v1 + HPD`** | **25.57 MB** (w/ SF19) | 56.72% / 1.3378 | 62.02% / 1.1450 | - | **0.11 pp (#1)** | **1.05 pp (#1)** | **1749 (0/12)** | **29.9 ms** |
| **`Ponder-51M` (`INT8` Desktop)** | **49.41 MiB** | **57.28% / 1.3282** | **62.57% / 1.1322** (BF16) | **56.35% / 1.3425** (BF16) | **0.23 pp** | 3.04 pp | - | **21.0 ms** |
| **`Ponder-51M` (`MatMulNBits` W4 Browser)** | **29.77 MiB** (w/ Sys2 + SF19) | **56.72% / 1.3338** | - | - | 0.50 pp | - | 1474 (0/12) | **20.5 ms** |
| **`Ponder-51M + Sys2 l128_3l`** | **53.30 MiB** (desktop INT8) | **57.10% / 1.3252** (`WDL AUC 0.8403`) | **63.04% / 1.1206 (#1)** | **56.30% / 1.3406** (`think 5.94s`, `F1 0.736`) | **0.20 pp** | **1.64 pp** (`3.7 cp` sev) | **1588 (0/12)** | **21.0 ms** |

- **`Ponder-51M`** (`50.92M` `looped_gab`, `d=768`, `5` unique blocks x `3` loops = `15` effective layers, trained on `18.1M` pre-cutoff rows with `54.6%` `Allie 2.1 + Temporal-79M` super-ensemble distillation) **beats `Temporal-79M` outright on `elite2600` standalone** (`62.57% / 1.1322` vs `62.20% / 1.1489`), **beats 9.2B `Allie 2.1` on `cal4k` Top-1** (`57.31%` BF16 / `57.28%` INT8 vs `57.26%`) at `180x` fewer parameters, and **beats `Temporal-79M` on `eval35k` Resign F1** (`0.7358` vs `0.734`).
- Attaching `Ponder-Sys2` v2 (`l128_3l`, trained on `217k` strictly out-of-sample rows) pushes **`Ponder-51M` on `elite2600` to `63.04% / 1.1206`** (`+0.84 pp` and `-0.0283` NLL ahead of `Temporal-79M`), lifts `cal4k` to `1.3252` NLL / `0.8403` WDL AUC / `6.85s` Think MAE (`-0.60s` better than `Temporal-79M`), cuts `eval35k` Think MAE to **`5.94s`** (`-0.42s` better than `Temporal-79M`), and halves SF19 error-shape `Class L1` from `3.04 pp` to **`1.64 pp`** (`3.7 cp` severity MAE, `11.72%` blunder rate vs `11.28%` human).
- Bare-metal ONNX deployment (`Honkware/ponder-51m`) ships both a **desktop `INT8` bundle** (`49.41 MiB` Sys1, **`21.02 ms` p50 CPU**, zero accuracy loss vs FP32 at `57.28% / 1.3282`) and a **`<= 30 MiB` browser bundle** (`28.01 MiB` fused `com.microsoft::MatMulNBits` mixed W4/INT8 Sys1 + `0.56 MiB` `Sys2 compact` + `1.20 MiB` SF19 WASM = **`29.77 MiB`**, **`20.45 ms` p50 CPU**).
- **`Ponder-24M`** (`24.23M` `looped_gab`, `Honkware/ponder-1-24m`) remains the ultra-compact `25.57 MB` `INT8` browser bundle (`23.88 MB` Sys1 + `0.49 MB` `Sys2 v1` + `1.20 MB` SF19 WASM), holding `#1` post-HPD error-shape fidelity (`0.11 pp` `mHPD-80`, `1.05 pp` `Class L1`) and `1749` SF19 rapid Elo (`0/12` flags).

## Detailed Phase Reports

- Phase 1 (Universal Post-Cutoff Benchmark): [`results/phase1/README.md`](results/phase1/README.md)
- Phase 2 (System-2 Proof of Value, Style Vectors & Coaching API): [`results/phase2/README.md`](results/phase2/README.md)
- Phase 3 (`Ponder-24M` & `Ponder-51M` Super-Ensemble Scaling and Gate 3 Verification): [`results/phase3/README.md`](results/phase3/README.md)
- Phase 4 (5-Precision ONNX Quantization, `MatMulNBits` `<30 MiB` Browser Bundle & CPU Parity): [`results/phase4/README.md`](results/phase4/README.md)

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
