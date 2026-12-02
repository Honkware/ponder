---
license: mit
library_name: onnx
tags:
  - chess
  - human-chess
  - move-prediction
  - human-behavior
  - behavioral-cloning
  - looped-transformer
  - onnx
  - onnxruntime
  - onnxruntime-web
  - webgpu
  - quantized
  - int8
  - 4-bit
  - matmul-nbits
  - ponder
parameters: 50.92M
architecture: looped_gab
training_cutoff: "2026-08"
---

# Ponder-51M

50.9M Looped-GAB human chess engine (49.4 MiB INT8 desktop / 29.8 MiB W4 browser bundle) | 21 ms CPU

[![Honkware: Ponder](https://img.shields.io/badge/Honkware-Ponder-c63010?style=flat-square&labelColor=14120e)](https://github.com/Honkware/ponder) [![Runtime: ONNX CPU 21ms](https://img.shields.io/badge/Runtime-ONNX%20CPU%2021ms-2a2620?style=flat-square&labelColor=14120e)](#quickstart) [![Sibling: Ponder-24M](https://img.shields.io/badge/Sibling-Ponder--24M-2a2620?style=flat-square&labelColor=14120e)](https://huggingface.co/Honkware/ponder-24m)

Ponder-51M predicts human chess move distributions, human game-outcome probabilities (WDL), resignation probability, and think-time distributions conditioned on board state, 20-ply move/clock history, both players' Elo ratings, and remaining clocks. It pairs a 50.92M-parameter looped System-1 transformer with an optional multi-horizon Stockfish-guided System-2 reranker (`Ponder-Sys2`) and convex `HpdInfoProjector`.

## At a Glance

| Spec | Value |
| :--- | :--- |
| Architecture | `looped_gab` (`d_model=768`, `12` heads, `5` unique blocks x `3` loops = `15` effective layers, `d_ff=2048`) |
| Parameters | `50,922,247` (System-1) + `124k` (`compact`) or `577k` (`l128_3l`) System-2 |
| Training cutoff | Strictly `<= 2026-08` rated Lichess games (BOT/TOS filtered); evaluated strictly `> 2026-08` |
| Desktop ONNX | `ponder_51m_int8.onnx` (`49.41 MiB`, `21.0 ms` p50 CPU, zero accuracy loss vs FP32) |
| Browser ONNX (`<30 MiB` total) | `ponder_51m_w4a16_matmul_nbits.onnx` (`28.01 MiB`, `20.5 ms` p50 CPU; `29.77 MiB` w/ `Sys2 compact` + SF19 WASM) |
| `cal4k` (`> 2026-08`) | `57.28% / 1.3282` (`INT8` Sys1); `57.10% / 1.3252`, WDL AUC `0.8403`, Think MAE `6.85s` (`+ Sys2 l128_3l`) |
| `elite2600` (`> 2026-08`) | `62.57% / 1.1322` (Sys1); **`63.04% / 1.1206`** (`+ Sys2 l128_3l`) |
| `eval35k` (`> 2026-08`) | `56.35% / 1.3425` (Sys1); `56.30% / 1.3406`, Think MAE **`5.94s`**, Resign F1 **`0.7358`** (`+ Sys2 l128_3l`) |
| SF19 Error Shape (`cal4k`) | `mHPD-80 = 0.20 pp`, `Class L1 = 1.64 pp`, Severity MAE `3.7 cp`, Blunder `11.72%` vs human `11.28%` |

## Which Model / File Should I Pick?

| Variant | Repo | Sys1 File | Total Bundle (w/ Sys2 + SF19) | `cal4k` Top-1 / NLL | CPU p50 | Best For |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **Ponder-51M Desktop INT8** | **this repo** | `ponder_51m_int8.onnx` (`49.41 MiB`) | `53.30 MiB` (`l128_3l`) | **57.28% / 1.3282** | `21.0 ms` | Desktop GUIs, UCI engines, Lichess bots, highest accuracy |
| **Ponder-51M Browser W4** | **this repo** | `ponder_51m_w4a16_matmul_nbits.onnx` (`28.01 MiB`) | **`29.77 MiB`** (`compact`) | `56.72% / 1.3338` | **`20.5 ms`** | Browser / edge under `30 MiB` with lowest standalone NLL |
| [Ponder-24M Browser INT8](https://huggingface.co/Honkware/ponder-24m) | sibling | `ponder_1_24m_int8.onnx` (`23.88 MiB`) | **`25.57 MiB`** (`v1`) | `56.92% / 1.3410` | `29.9 ms` | Smallest pure-INT8 browser bundle; `#1` post-HPD error shape & `1749` rapid Elo |

### Browser Bundle Size Breakdown (`<= 30.0 MiB`)

| Component | File | Size |
| :--- | :--- | ---: |
| System-1 (`MatMulNBits` mixed W4/INT8) | `ponder_51m_w4a16_matmul_nbits.onnx` | `28.01 MiB` |
| System-2 compact reranker (`64/2L`) | `ponder_51m_sys2_compact.onnx` | `0.56 MiB` |
| Stockfish 19 WASM (distributed separately) | `stockfish-19-lite.wasm` | `1.20 MiB` |
| **Total client-side bundle** | | **`29.77 MiB`** |

## Quickstart

### Download

```bash
hf download Honkware/ponder-51m --local-dir ./ponder-51m
```

### Python (Pure ONNX Runtime, No PyTorch Required)

```bash
pip install "ponder[onnx] @ git+https://github.com/Honkware/ponder.git"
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

# Desktop INT8 (49.41 MiB) or Browser W4 MatMulNBits (28.01 MiB, requires onnxruntime >= 1.19)
sys1 = OnnxSys1Adapter(hf_hub_download("Honkware/ponder-51m", "ponder_51m_int8.onnx"))
pred = sys1.predict(pos)
top_move, top_prob = next(iter(pred.move_probs.items()))
print(f"Sys1: {top_move} ({top_prob:.1%}), WDL={pred.wdl}, think={pred.think_s:.1f}s")

# Optional: attach System-2 ONNX reranker with local Stockfish 19 binary
sys2 = OnnxSys2Reranker(hf_hub_download("Honkware/ponder-51m", "ponder_51m_sys2_l128_3l.onnx"))
engine = Sys2RerankedAdapter(sys1, sys2, stockfish_path="stockfish", keep_horizons=(True, True, True, False))
reranked = engine.predict(pos)
engine.close()
```

### Browser (`onnxruntime-web`)

`ponder_51m_w4a16_matmul_nbits.onnx` uses ONNX Runtime's fused `com.microsoft::MatMulNBits` operator (`onnxruntime-web >= 1.19`, WASM or WebGPU).

```js
import * as ort from "onnxruntime-web";

const session = await ort.InferenceSession.create("./ponder_51m_w4a16_matmul_nbits.onnx", {
  executionProviders: ["webgpu", "wasm"],
});
const out = await session.run({
  board_feats: new ort.Tensor("float32", boardData, [1, 64, 18]),
  temporal_feats: new ort.Tensor("float32", temporalData, [1, 24]),
  history_feats: new ort.Tensor("float32", historyData, [1, 20, 12]),
  history_mask: new ort.Tensor("bool", historyMaskData, [1, 20]),
});
// out.policy_logits [1, 1858], out.wdl_logits [1, 3], out.resign_logit [1], out.think_logits [1, 64]
```

## Benchmarks (`> 2026-08` Strictly Post-Cutoff)

Evaluated strictly out-of-sample on frozen post-cutoff (`2026-09` and `2026-10`) BOT/TOS-verified Lichess games: `cal4k` (`4,300` rows / `3,900` move positions), `elite2600` (`1,277` positions at `>= 2600` Elo), and `eval35k` (`35,479` positions across all time controls and ratings). Note that `Maia-3-79M` has no clock/TC conditioning (blitz-only), while `Temporal-79M` reads full-game move sequences vs Ponder's stateless 20-ply window.

### Move Prediction, Outcome & Time Modeling

| Model | Size | `cal4k` Top-1 / NLL | `elite2600` Top-1 / NLL | `eval35k` Top-1 / NLL | `eval35k` Think MAE | `eval35k` Resign F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Allie 2.1` (9.2B MoE) | 18,400 MiB | 57.26% / 1.3025 | 63.43% / 1.0412 | - | - | - |
| `Temporal-79M` | 316 MiB | 57.54% / 1.3203 | 62.18% / 1.1091 | 56.57% / 1.3280 | 6.36s | 0.734 |
| `Temporal-23M` | 92 MiB | 56.85% / 1.3253 | 62.96% / 1.1270 | 56.24% / 1.3370 | 6.45s | 0.728 |
| `Maia-3-79M` (raw) | 316 MiB | 55.59% / 1.3632 | 59.51% / 1.2434 | 55.35% / 1.3726 | - | - |
| `Ponder-24M` (Sys1 FP32) | 93 MiB | 57.03% / 1.3411 | 61.63% / 1.1532 | 55.85% / 1.3551 | 6.67s | 0.674 |
| `Ponder-51M` (Sys1 BF16) | 194 MiB | 57.31% / 1.3284 | 62.57% / 1.1322 | 56.35% / 1.3425 | 6.37s | **0.7358** |
| `Ponder-51M + Sys2 compact (60k)` | 29.8 MiB (W4) | 57.31% / 1.3254 | 62.88% / 1.1212 | 56.34% / 1.3407 | 5.95s | **0.7358** |
| **`Ponder-51M + Sys2 l128_3l (60k)`** | 53.3 MiB (INT8) | 57.10% / 1.3252 | **63.04% / 1.1206** | 56.30% / 1.3406 | **5.94s** | **0.7358** |

### Stockfish 19 MultiPV Error-Shape Forensics (`cal4k`, `n = 3,900`, `40k` nodes)

| Source / Model | `mHPD-80` | 6-Class L1 | Severity MAE | Blunder % | Piece-Drop Share |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Human Empirical (`cal4k`) | 0.00 pp | 0.00 pp | 0.0 cp | 11.28% | 20.2% |
| `Temporal-79M` | 1.03 pp | 3.10 pp | 4.5 cp | 12.35% | 21.1% |
| `Ponder-51M` (Sys1) | 0.30 pp | 3.04 pp | 4.2 cp | 12.31% | 20.8% |
| **`Ponder-51M + Sys2 l128_3l (60k)`** | **0.20 pp** | **1.64 pp** | **3.7 cp** | **11.72%** | **21.2%** |

### 5-Precision ONNX Quantization & CPU Latency (`cal4k`, `onnxruntime 1.32.0` CPU)

Full receipts in [`quant_sweep_51m_cal4k.json`](./quant_sweep_51m_cal4k.json) and [`quant_sweep_51m_cal4k.md`](./quant_sweep_51m_cal4k.md).

| Variant | Disk Size | Top-1 | Top-5 | NLL | `mHPD-80` | WDL Brier | Max Policy Diff | CPU p50 | CPU p95 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fp32` | 194.77 MiB | 57.23% | 91.03% | 1.3283 | 0.32 pp | 0.1564 | 8.00e-06 | 20.47 ms | 20.67 ms |
| `fp16` | 97.71 MiB | 57.23% | 91.03% | 1.3283 | 0.32 pp | 0.1564 | 3.42e-03 | 20.02 ms | 20.22 ms |
| **`int8` (shipped desktop)** | **49.41 MiB** | **57.28%** | **91.05%** | **1.3282** | **0.23 pp** | **0.1565** | 9.91e-02 | **21.02 ms** | 22.93 ms |
| `fp8` | 49.65 MiB | 57.10% | 90.85% | 1.3284 | 0.31 pp | 0.1564 | 3.33e-01 | 21.12 ms | 24.35 ms |
| **`w4a16` (`MatMulNBits`, shipped browser)** | **28.01 MiB** | 56.72% | 90.62% | 1.3338 | 0.50 pp | 0.1564 | 1.18e+00 | **20.45 ms** | 20.71 ms |

### Live 24-Game Stockfish 19 Gauntlet (`model_elo = 1800`, `12` blitz 3+2 + `12` rapid 10+0)

- `Ponder-51M` Desktop `INT8` ONNX + `Sys2 l128_3l` (`16k`, CPU `0 MiB` VRAM): `6.0 / 24`, `1474` SF19 Elo (`1588` rapid, `0` flags, `55.0s` total; [`gauntlet/ponder_51m_onnx_int8_l128_16k_gauntlet_summary.json`](./gauntlet/ponder_51m_onnx_int8_l128_16k_gauntlet_summary.json)).
- `Ponder-51M` PyTorch BF16 + `Sys2 l128_3l` (`16k`): `5.5 / 24`, `1444` SF19 Elo (`1532` blitz / `1346` rapid, `0` flags; [`gauntlet/ponder_51m_l128_3l_16k_raw_gauntlet_summary.json`](./gauntlet/ponder_51m_l128_3l_16k_raw_gauntlet_summary.json)).
- `Ponder-51M` Browser `MatMulNBits` W4 + `Sys2 compact` (`16k`, CPU `0 MiB` VRAM): `3.5 / 24`, `1309` SF19 Elo (`1474` rapid, `0` flags; [`gauntlet/ponder_51m_onnx_w4_nbits_compact_16k_gauntlet_summary.json`](./gauntlet/ponder_51m_onnx_w4_nbits_compact_16k_gauntlet_summary.json)).

<details>
<summary>Architecture & Exact ONNX I/O Tensor Contract</summary>

### System-1 (`looped_gab`, `50,922,247` params)

- Tokens (`SEQ_LEN = 68`): `4` temporal prefix tokens (global CLS, Elo/time-control, clock state, game state) plus `64` board square tokens.
- Core stack: `5` unique Global-Attention-Block layers looped `3` times (`15` effective layers) with per-loop learned embedding (`loop_emb`) and sigmoid residual gate (`loop_gate`), QK-RMSNorm, learned `68 x 68` attention bias, SwiGLU FFN (`d_ff=2048`), and 20-ply move/clock history cross-attention (K/V cached across loops).
- Outputs: factorized `1,858`-move policy head (`policy_head_dim=192`), 3-class human WDL head, scalar resignation logit, and 64-bin continuous think-time head.
- Perspective and history convention: board squares (`0..63`) and UCI moves are vertically mirrored (`sq ^ 56`) whenever Black is to move. `history_feats` is right-aligned oldest-to-newest (most recent move in slot `19`; unused left slots set `history_mask = False`). Getting slot order or perspective flip wrong degrades policy NLL severely.

| Direction | Tensor Name | Dtype | Shape | Notes |
| :--- | :--- | :--- | :--- | :--- |
| Input | `board_feats` | `float32` | `[B, 64, 18]` | Perspective-canonical piece/castling/ep/repetition planes |
| Input | `temporal_feats` | `float32` | `[B, 24]` | Normalized Elo, TC base/inc, clocks, ply, speed/phase flags |
| Input | `history_feats` | `float32` | `[B, 20, 12]` | Last 20 plies oldest-to-newest (from/to/piece/think/clock) |
| Input | `history_mask` | `bool` | `[B, 20]` | `True` for valid history slots |
| Output | `policy_logits` | `float32` | `[B, 1858]` | Raw logits over canonical UCI vocab (mask illegal moves before softmax) |
| Output | `wdl_logits` | `float32` | `[B, 3]` | Side-to-move `[win, draw, loss]` logits |
| Output | `resign_logit` | `float32` | `[B]` | Sigmoid gives resignation probability |
| Output | `think_logits` | `float32` | `[B, 64]` | Softmax over 64 log-spaced think-time bins (`0..300s`) |

### System-2 (`PonderSys2Reranker`, ONNX)

| Direction | Tensor Name | Dtype | Shape | Notes |
| :--- | :--- | :--- | :--- | :--- |
| Input | `cand_feats` | `float32` | `[B, K, 36]` | Per-candidate prior + 4-horizon SF19 eval features (`K <= 16`) |
| Input | `cand_mask` | `bool` | `[B, K]` | `True` for valid candidate slots |
| Input | `prior_probs` | `float32` | `[B, K]` | System-1 candidate prior probabilities |
| Input | `ctx_feats` | `float32` | `[B, 32]` | Position, clock, Elo, and horizon-availability context |
| Input | `style_vec` | `float32` | `[B, 32]` | Zero vector for neutral style or `PlayerStyleEncoder` embedding |
| Input | `prior_wdl` | `float32` | `[B, 3]` | System-1 `[win, draw, loss]` probabilities |
| Output | `logits`, `probs` | `float32` | `[B, K]` | Reranked candidate policy |
| Output | `wdl_logits`, `wdl_probs` | `float32` | `[B, 3]` | Refined human WDL |
| Output | `log_scale`, `budget_frac_logit` | `float32` | `[B]` | Bounded think-time scaling & clock-survival cap parameters |

</details>

<details>
<summary>Repository Files</summary>

| File | Size | Purpose |
| :--- | ---: | :--- |
| `ponder_51m_int8.onnx` | `49.41 MiB` | Desktop per-channel INT8 System-1 ONNX (`21.0 ms` CPU) |
| `ponder_51m_w4a16_matmul_nbits.onnx` | `28.01 MiB` | Browser fused `com.microsoft::MatMulNBits` W4/INT8 System-1 ONNX (`20.5 ms` CPU) |
| `ponder_51m.pt` | `194.37 MiB` | Full PyTorch BF16/FP32 System-1 checkpoint (EMA weights) |
| `ponder_51m_sys2_l128_3l.onnx` / `.pt` | `2.69 / 2.60 MiB` | Desktop System-2 reranker (`128/3L`, `577k` params) |
| `ponder_51m_sys2_compact.onnx` / `.pt` | `0.56 / 0.49 MiB` | Browser System-2 reranker (`64/2L`, `124k` params) |
| `ponder_51m_hpd_l128_3l.json`, `ponder_51m_hpd_compact.json` | `0.01 MiB` | Hierarchical `HpdInfoProjector` parameters (fitted strictly `<= 2026-08`) |
| [`quant_sweep_51m_cal4k.json`](./quant_sweep_51m_cal4k.json), [`quant_sweep_51m_cal4k.md`](./quant_sweep_51m_cal4k.md) | `<0.01 MiB` | Full 5-precision ONNX benchmark receipts |
| [`eval/`](./eval), [`gauntlet/`](./gauntlet) | `1.59 MiB` | Post-cutoff JSON summaries, clock probes, and 24-game gauntlet receipts |

</details>

<details>
<summary>Training, Distillation & Reproduction</summary>

| Field | Value |
| :--- | :--- |
| Codebase | [`Honkware/ponder`](https://github.com/Honkware/ponder) |
| System-1 corpus | `18.1M` unique pre-cutoff (`<= 2026-08`) Lichess positions (`54.6%` `0.55 Allie 2.1 + 0.45 Temporal-79M` super-ensemble, `45.4%` `Temporal-79M`) |
| System-1 schedule | `86.9k` cumulative steps (`B=1024`), batched NorMuon + AdamW, BF16, EMA (`0.999`), Stage 3B 1-epoch pure `9.85M` super-ensemble cooldown with frozen resign head |
| Pre-cutoff selection | `scripts/polish_sys1.py` on `8,000` strictly pre-cutoff OOS rows (`<= 2026-08`) |
| System-2 corpus | `217,144` strictly pre-cutoff OOS positions annotated with 4-horizon Stockfish 19 ladders (`160 / 1.6k / 16k / 60k` nodes) |
| Counterfactual clock probes | `perm_nll_penalty = +0.0406 nats`, `hi90_vs_lo05` top-1 flip rate `18.0%`, think delta `+0.871s` ([`eval/clock_probes.json`](./eval/clock_probes.json)) |

</details>

## Limitations, Fair Play & License

- Ponder models human move distributions, including human inaccuracies and blunders for the requested Elo and clock state. WDL outputs represent human game-outcome probabilities, not Stockfish evaluations.
- Conditioning is best calibrated between `1000` and `2600` Lichess Elo (data above `2700` is sparse), and System-1 reads the most recent 20 plies rather than full-game sequences from ply 1.
- Intended for human-like sparring, analysis, coaching research, and Lichess-compliant BOT accounts. Do not use to assist human play in rated games.
- Weights and code are released under the MIT License. Built clean-room by Honkware with PyTorch, ONNX Runtime, `python-chess`, Stockfish 19 (GPL-3.0, distributed separately), and public rated game archives from the Lichess open database.
