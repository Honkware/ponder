# Ponder

**Ponder** is a client-side human-like chess engine family (**`Ponder-24M`** and **`Ponder-51M`**) pairing clock-conditioned looped Global-Attention-Block System-1 neural networks with a compact multi-horizon Stockfish-guided System-2 reranker (`Ponder-Sys2`) and convex HPD-Preserving Information Projection (`HpdInfoProjector`).

[Results](#headline-results) | [Checkpoints](#checkpoints) | [Quickstart](#quickstart) | [Repository Layout](#repository-layout) | [Phase Reports](#detailed-phase-reports) | [Limits](#limits-and-caveats)

Everything in this repository is built clean-room and evaluated strictly out-of-sample on post-cutoff (`> 2026-08`) BOT/TOS-verified human Lichess games.

## Headline Results (`> 2026-08` Strictly Post-Cutoff)

All baseline figures below match the archived Phase 1 post-cutoff leaderboards (`results/phase1/README.md`, `results/phase1_elite/leaderboard_elite_2600.md`, `results/phase1_gauntlet/`). ONNX disk sizes are reported in MiB (`bytes / 1024^2`); `n/a` marks metrics not shipped or not run for a given baseline (e.g. GPU-only baselines have no CPU ONNX latency).

| model | bundle | `cal4k` Top-1 / NLL | `elite2600` Top-1 / NLL | `eval35k` Top-1 / NLL | `mHPD-80` | `Class L1` | rapid 10+0 SF19 Elo (flags) | CPU p50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Allie 2.1` (9.2B MoE) | 18,400 MiB | 57.26% / 1.3025 | 63.43% / 1.0412 | n/a | 0.84 pp | 2.79 pp | 1173 (5/12) | n/a |
| `Temporal-79M` | 316 MiB | 57.54% / 1.3203 | 62.18% / 1.1091 | 56.57% / 1.3280 | 1.03 pp | 3.10 pp | 1642 (0/12) | n/a |
| `Temporal-23M` | 92 MiB | 56.85% / 1.3253 | 62.96% / 1.1270 | 56.24% / 1.3370 | 1.03 pp | 2.90 pp | 1474 (0/12) | n/a |
| `Maia-3-79M` (raw) | 316 MiB | 55.59% / 1.3632 | 59.51% / 1.2434 | 55.35% / 1.3726 | 0.34 pp | 2.80 pp | 1642 (0/12) | n/a |
| `Ponder-24M` (`INT8` ONNX) | 23.88 MiB | 56.92% / 1.3410 | 61.63% / 1.1531 | 55.85% / 1.3551 (FP32) | 0.18 pp | 3.01 pp | 1413 (1/12) | 29.9 ms |
| **`Ponder-24M + Sys2 v1 + HPD`** | **25.57 MiB** (w/ SF19) | 56.72% / 1.3378 | 62.02% / 1.1450 | n/a | **0.11 pp** | **1.05 pp** | **1749 (0/12)** | 29.9 ms |
| `Ponder-51M` (`INT8` Desktop) | 49.41 MiB | 57.28% / 1.3282 | 62.57% / 1.1319 | 56.35% / 1.3425 (BF16) | 0.23 pp | 3.04 pp (BF16) | 1532 (2/12) | 21.0 ms |
| `Ponder-51M` (`MatMulNBits` W4) | **29.77 MiB** (w/ Sys2 + SF19) | 56.72% / 1.3338 | 61.63% / 1.1400 | n/a | 0.50 pp | n/a | 1474 (0/12) | **20.5 ms** |
| **`Ponder-51M + Sys2 l128_3l`** | 53.30 MiB (desktop INT8) | 57.10% / 1.3252 | **63.04% / 1.1206** | 56.30% / 1.3406 | 0.20 pp | 1.64 pp | 1588 (0/12) | 21.0 ms |

Summary of the two tiers:

- **`Ponder-51M`** (`50.92M` `looped_gab`, `d=768`, `5` unique blocks x `3` loops = `15` effective layers): reaches `57.28% / 1.3282` (`INT8`) on `cal4k`, `62.57% / 1.1322` standalone and `63.04% / 1.1206` with `Sys2 l128_3l` on `elite2600`, and `56.30% / 1.3406` with `5.94s` think MAE and `0.7358` resign F1 on `eval35k` (`1.64 pp` SF19 Class L1, `3.7 cp` severity MAE, `11.72%` blunder rate vs `11.28%` human).
- **`Ponder-51M` deployment:** Ships both a desktop `INT8` bundle (`49.41 MiB` Sys1, `21.02 ms` p50 CPU) and a `<30 MiB` browser bundle (`28.01 MiB` fused `com.microsoft::MatMulNBits` mixed W4/INT8 Sys1 + `0.56 MiB` `Sys2 compact` + `1.20 MiB` SF19 WASM = `29.77 MiB`, `20.45 ms` p50 CPU).
- **`Ponder-24M`** (`24.23M` `looped_gab`, `d=576`, `4` unique blocks x `3` loops = `12` effective layers): ships as a `25.57 MiB` pure-`INT8` browser bundle (`23.88 MiB` Sys1 + `0.49 MiB` `Sys2 v1` + `1.20 MiB` SF19 WASM) with `0.11 pp` `mHPD-80`, `1.05 pp` Class L1 (`11.43%` blunder rate vs `11.28%` human), and `1749` SF19 rapid Elo (`0/12` flags).

## Checkpoints

| repo | params | recommended bundle | total size | CPU p50 | when to pick |
|---|---:|---|---:|---:|---|
| [`Honkware/ponder-51m`](https://huggingface.co/Honkware/ponder-51m) | 50.92M | `ponder_51m_int8.onnx` + `sys2_l128_3l` | 53.30 MiB | 21.0 ms | Desktop / server / highest accuracy (`elite2600` 63.04%, `cal4k` 57.28% INT8) |
| [`Honkware/ponder-51m`](https://huggingface.co/Honkware/ponder-51m) | 50.92M | `ponder_51m_w4a16_matmul_nbits.onnx` + `sys2_compact` | 29.77 MiB | 20.5 ms | `<30 MiB` browser bundle with lowest standalone NLL (`1.3338`) |
| [`Honkware/ponder-24m`](https://huggingface.co/Honkware/ponder-24m) | 24.23M | `ponder_1_24m_int8.onnx` + `ponder_1_sys2.onnx` | 25.57 MiB | 29.9 ms | Smallest pure-INT8 browser bundle; `#1` post-HPD error shape & 1749 rapid Elo |

## Quickstart

Pure ONNX CPU inference requires no PyTorch installation:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[onnx]"
```

```python
from huggingface_hub import hf_hub_download
from ponder.export import OnnxSys1Adapter, OnnxSys2Reranker
from ponder.eval.adapters.sys2_wrapper import Sys2RerankedAdapter
from ponder.schema import EvalPosition

pos = EvalPosition.from_fen(
    moves_prefix=("e2e4", "c7c5", "g1f3", "d7d6"),
    clocks_prefix=(600.0, 600.0, 597.0, 595.0),
    think_prefix=(0.0, 0.0, 3.0, 5.0),
    self_elo=1800,
    opp_elo=1800,
    tc_base=600,
    tc_inc=0,
    self_clock_before=597.0,
    opp_clock_before=595.0,
)

sys1 = OnnxSys1Adapter(hf_hub_download("Honkware/ponder-51m", "ponder_51m_int8.onnx"))
pred = sys1.predict(pos)
top_move, top_prob = next(iter(pred.move_probs.items()))
print(f"Sys1: {top_move} ({top_prob:.1%}), think={pred.think_s:.1f}s, resign={pred.resign_prob:.2%}")

# Optional: attach System-2 ONNX reranker with Stockfish 19
sys2 = OnnxSys2Reranker(hf_hub_download("Honkware/ponder-51m", "ponder_51m_sys2_l128_3l.onnx"))
engine = Sys2RerankedAdapter(sys1, sys2, stockfish_path="stockfish", keep_horizons=(True, True, True, False))
reranked = engine.predict(pos)
engine.close()
```

### Verification

```bash
pip install -e ".[dev,onnx,gpu]"
pytest -q
cargo test -q
```

## Repository Layout

| path | contents |
|---|---|
| `crates/ponder-scan/` | Rust streaming Lichess PGN-to-JSONL scanner with stratified Elo/speed reservoir sampling and clock extraction. |
| `ponder/models/sys1/` | Clean-room `looped_gab`, `fixed_gab`, and `history_gab` System-1 architectures (64-square board + 4 temporal prefix tokens, QK-RMSNorm, learned 68x68 attention bias, per-loop gated residual, 20-ply history cross-attention) and ONNX export. |
| `ponder/models/sys2/` | Permutation-invariant FiLM-conditioned Set-Transformer reranker (`PonderSys2Reranker`, 107k-743k params), multi-horizon Stockfish 19 ladder, convex `HpdInfoProjector`, and 32-d Elo-disentangled `PlayerStyleEncoder` (`style.py`, `R^2 = 0.0595`). |
| `ponder/models/coaching.py` | Structured human-value coaching API (Bellman interventions, horizon-trap analysis, clock fragility, player profiles). |
| `ponder/train/` | Dual-teacher distillation (`distill_allie.py`, `distill_temporal.py`), batched NorMuon + AdamW System-1 trainer (`train_sys1.py`), and System-2 annotator/trainer (`annotate_sys2.py`, `train_sys2.py`). |
| `ponder/export/` | Pure-ONNX inference (`onnx_runtime.py`: `OnnxSys1Adapter`, `OnnxSys2Reranker`) and 5-precision quantization/export (`onnx_quant.py`: `FP32 / FP16 / INT8 / FP8 / MatMulNBits W4A16`). |
| `ponder/uci.py` & `ponder/bot/` | Pure-ONNX UCI engine (`ponder-uci` for En Croissant / CuteChess / Nibbler) and native Lichess Bot API runner (`ponder-lichess-bot`, adaptive & fixed-Elo multi-account support). |
| `deploy/` | Multi-arch `Dockerfile` (x86 + ARM64), `systemd` service unit, `bots.example.toml`, and GCP / Oracle / HF Spaces hosting guide (`deploy/README.md`). |

## Detailed Phase Reports

- Phase 1 (Universal Post-Cutoff Benchmark): [`results/phase1/README.md`](results/phase1/README.md)
- Phase 2 (System-2 Proof of Value, Style Vectors & Coaching API): [`results/phase2/README.md`](results/phase2/README.md)
- Phase 3 (`Ponder-24M` & `Ponder-51M` Super-Ensemble Scaling and Gate 3 Verification): [`results/phase3/README.md`](results/phase3/README.md)
- Phase 4 (5-Precision ONNX Quantization, `MatMulNBits` `<30 MiB` Browser Bundle & CPU Parity): [`results/phase4/README.md`](results/phase4/README.md)

## Limits and Caveats

- Ponder models human move distributions, including human inaccuracies and blunders at the requested rating and clock state; WDL outputs represent human game-outcome probabilities, not Stockfish evaluations.
- System-1 conditions on the current board plus the most recent 20 plies rather than full-game sequences from ply 1. Calibration is strongest between `1000` and `2600` Lichess Elo; human data above `2700` is sparse.
- `ponder_51m_w4a16_matmul_nbits.onnx` requires `onnxruntime >= 1.19` (or `onnxruntime-web`) for `com.microsoft::MatMulNBits`. Stockfish 19 is distributed separately under GPL-3.0.
- Intended for sparring, analysis, research, and Lichess-compliant BOT accounts, not for assisting human play in rated games.

## License and Credits

Released under the [MIT License](LICENSE). Clean-room implementation built independently with PyTorch, ONNX Runtime, `python-chess`, Stockfish 19 (GPL-3.0, distributed separately), and public rated game archives from the Lichess open database. Baselines evaluated from public releases of Allie 2.1, Temporal, and Maia-3 (CSSLab).
