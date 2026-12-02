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
  - ponder
parameters: 24.23M
architecture: looped_gab
training_cutoff: "2026-08"
---

# Ponder-24M

24.2M Looped-GAB human chess engine (23.9 MiB INT8 / 25.6 MiB full browser bundle) | 30 ms CPU

[![Honkware: Ponder](https://img.shields.io/badge/Honkware-Ponder-c63010?style=flat-square&labelColor=14120e)](https://github.com/Honkware/ponder) [![Runtime: ONNX CPU 30ms](https://img.shields.io/badge/Runtime-ONNX%20CPU%2030ms-2a2620?style=flat-square&labelColor=14120e)](#quickstart) [![Sibling: Ponder-51M](https://img.shields.io/badge/Sibling-Ponder--51M-2a2620?style=flat-square&labelColor=14120e)](https://huggingface.co/Honkware/ponder-51m)

Ponder-24M is the ultra-compact tier of the Ponder human-like chess engine family. It packs a 24.23M-parameter clock- and history-conditioned System-1 looped transformer (`23.88 MiB` pure `INT8` ONNX) together with a `0.49 MiB` multi-horizon Stockfish-guided System-2 reranker and 10-parameter convex `HpdInfoProjector` into a **`25.57 MiB`** client-side browser bundle (including Stockfish 19 WASM).

## At a Glance

| Spec | Value |
| :--- | :--- |
| Architecture | `looped_gab` (`d_model=576`, `9` heads, `4` unique blocks x `3` loops = `12` effective layers) |
| Parameters | `24,230,000` (System-1) + `107k` (v1 default) or `328k-743k` (v2 upgrades) System-2 |
| Training cutoff | Strictly `<= 2026-08` rated Lichess games (BOT/TOS filtered); evaluated strictly `> 2026-08` |
| Primary ONNX | `ponder_1_24m_int8.onnx` (`23.88 MiB`, `29.9 ms` p50 CPU, `-0.0001` NLL vs FP32) |
| Full browser bundle | `25.57 MiB` (`23.88 MiB` Sys1 + `0.49 MiB` Sys2 v1 + `1.20 MiB` SF19 WASM) |
| `cal4k` (`> 2026-08`) | `56.92% / 1.3410` (`INT8` Sys1); `57.05% / 1.3380` (`+ Sys2 v2 l128_3l`) |
| `elite2600` (`> 2026-08`) | `61.63% / 1.1532` (Sys1); `62.26% / 1.1391` (`+ Sys2 v2 m96_3l + HPD`) |
| SF19 Error Shape (`cal4k`) | **`mHPD-80 = 0.11 pp`**, **`Class L1 = 1.05 pp`**, Blunder `11.43%` vs human `11.28%` (`Sys2 v1 + HPD`) |
| Live SF19 Gauntlet (`1800`) | **`1749` rapid 10+0 Elo** (`9.0 / 24`, `0/12` rapid flags, `Sys2 v1 + HPD`) |

## Which Model / File Should I Pick?

| Variant | Repo | Sys1 File | Total Bundle (w/ Sys2 + SF19) | `cal4k` Top-1 / NLL | CPU p50 | Best For |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **Ponder-24M Browser INT8** | **this repo** | `ponder_1_24m_int8.onnx` (`23.88 MiB`) | **`25.57 MiB`** (`v1`) | `56.92% / 1.3410` | `29.9 ms` | Smallest pure-INT8 browser bundle; `#1` post-HPD error shape & `1749` rapid Elo |
| [Ponder-51M Browser W4](https://huggingface.co/Honkware/ponder-51m) | sibling | `ponder_51m_w4a16_matmul_nbits.onnx` (`28.01 MiB`) | `29.77 MiB` (`compact`) | `56.72% / 1.3338` | **`20.5 ms`** | `<30 MiB` browser bundle with lower standalone NLL |
| [Ponder-51M Desktop INT8](https://huggingface.co/Honkware/ponder-51m) | sibling | `ponder_51m_int8.onnx` (`49.41 MiB`) | `53.30 MiB` (`l128_3l`) | **57.28% / 1.3282** | `21.0 ms` | Desktop GUIs, UCI engines, highest accuracy (`elite2600` `63.04%`) |

### Browser Bundle Size Breakdown (`<= 30.0 MiB`)

| Component | Default v1 Bundle | v2 `l128_3l` Upgrade |
| :--- | ---: | ---: |
| System-1 (`ponder_1_24m_int8.onnx`) | `23.88 MiB` | `23.88 MiB` |
| System-2 (`ponder_1_sys2.onnx` / `..._v2_l128_3l.onnx`) | `0.49 MiB` | `2.32 MiB` |
| Stockfish 19 WASM (distributed separately) | `1.20 MiB` | `1.20 MiB` |
| **Total client-side bundle** | **`25.57 MiB`** | **`27.40 MiB`** |

## Quickstart

### Download

```bash
hf download Honkware/ponder-24m --local-dir ./ponder-24m
```

### Python (Pure ONNX Runtime, No PyTorch Required)

```bash
pip install "ponder[onnx] @ git+https://github.com/Honkware/ponder.git"
```

```python
from huggingface_hub import hf_hub_download
from ponder.export import OnnxSys1Adapter, OnnxSys2Reranker
from ponder.eval.adapters.sys2_wrapper import Sys2RerankedAdapter
from ponder.models.sys2.hpd_proj import HpdInfoProjector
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

sys1 = OnnxSys1Adapter(hf_hub_download("Honkware/ponder-24m", "ponder_1_24m_int8.onnx"))
pred = sys1.predict(pos)
top_move, top_prob = next(iter(pred.move_probs.items()))
print(f"Sys1: {top_move} ({top_prob:.1%}), WDL={pred.wdl}, think={pred.think_s:.1f}s")

# Optional: attach System-2 ONNX reranker + convex HPD projector with local Stockfish 19
sys2 = OnnxSys2Reranker(hf_hub_download("Honkware/ponder-24m", "ponder_1_sys2.onnx"))
hpd = HpdInfoProjector.load_json(hf_hub_download("Honkware/ponder-24m", "ponder_1_hpd.json"))
engine = Sys2RerankedAdapter(sys1, sys2, stockfish_path="stockfish", keep_horizons=(True, True, True, False), hpd_projector=hpd)
reranked = engine.predict(pos)
engine.close()
```

### Browser (`onnxruntime-web`)

`ponder_1_24m_int8.onnx` uses standard ONNX opset 17 (`Cast + Mul` weight decompression constant-folded once at session init), so it runs across all `onnxruntime-web` WASM and WebGPU builds without custom operators.

```js
import * as ort from "onnxruntime-web";

const session = await ort.InferenceSession.create("./ponder_1_24m_int8.onnx", {
  executionProviders: ["webgpu", "wasm"],
});
const out = await session.run({
  board_feats: new ort.Tensor("float32", boardData, [1, 64, 18]),
  temporal_feats: new ort.Tensor("float32", temporalData, [1, 24]),
  history_feats: new ort.Tensor("float32", historyData, [1, 20, 12]),
  history_mask: new ort.Tensor("bool", historyMaskData, [1, 20]),
});
```

## Benchmarks (`> 2026-08` Strictly Post-Cutoff)

Evaluated strictly out-of-sample on frozen post-cutoff (`2026-09` and `2026-10`) BOT/TOS-verified Lichess games.

### System-1 & System-2 Variants

| Variant | Bundle (MiB) | `cal4k` Top-1 / NLL | `elite2600` Top-1 / NLL | `mHPD-80` | `Class L1` | Rapid 10+0 SF19 Elo (flags) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Maia-3-79M` (raw) | 316.0 | 55.59% / 1.3632 | 59.51% / 1.2434 | 0.34 pp | 2.80 pp | 1642 (0/12) |
| `Temporal-23M` | 92.0 | 56.85% / 1.3253 | 62.96% / 1.1270 | 1.03 pp | 2.90 pp | 1474 (0/12) |
| `Ponder-24M` (`INT8` Sys1) | 23.88 | 56.92% / 1.3410 | 61.63% / 1.1532 (FP32) | 0.18 pp | 3.01 pp | 1413 (1/12) |
| **`Ponder-24M + Sys2 v1 + HPD`** | **25.57** | 56.72% / 1.3378 | 62.02% / 1.1450 | **0.11 pp** | **1.05 pp** | **1749 (0/12)** |
| `Ponder-24M + Sys2 v2 m96_3l` | 26.45 | 57.00% / 1.3386 | **62.26% / 1.1391** (HPD) | - | 1.68 pp (raw) | 1309 (overall) |
| `Ponder-24M + Sys2 v2 l128_3l` | 27.39 | **57.05% / 1.3380** | 62.10% (`16k`) | 0.69 pp | 1.54 pp (raw) | 1696 (0/12) |

### 5-Precision ONNX Quantization & CPU Latency (`cal4k`, `onnxruntime 1.32.0` CPU)

Full receipts in [`quant_sweep_cal4k.json`](./quant_sweep_cal4k.json) and [`quant_sweep_cal4k.md`](./quant_sweep_cal4k.md).

| Variant | Disk Size | Top-1 | Top-5 | NLL | `mHPD-80` | WDL Brier | Max Policy Diff | CPU p50 | CPU p95 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fp32` | 92.98 MiB | 57.03% | 90.72% | 1.3411 | 0.21 pp | 0.1568 | 8.00e-06 | 43.09 ms | 44.42 ms |
| `fp16` | 46.81 MiB | 57.03% | 90.72% | 1.3411 | 0.21 pp | 0.1568 | 3.56e-03 | 30.30 ms | 38.38 ms |
| **`int8` (shipped winner)** | **23.88 MiB** | **56.92%** | **90.67%** | **1.3410** | **0.18 pp** | **0.1567** | 1.17e-01 | **29.94 ms** | **37.01 ms** |
| `fp8` | 24.11 MiB | 56.90% | 90.67% | 1.3420 | 0.23 pp | 0.1569 | 3.59e-01 | 35.47 ms | 37.72 ms |
| `w4a16` (opset-21 `INT4`) | 13.95 MiB | 56.64% | 90.49% | 1.3502 | 0.61 pp | 0.1581 | 1.68e+00 | 257.81 ms | 262.72 ms |

<details>
<summary>Architecture & Exact ONNX I/O Tensor Contract</summary>

- **System-1 (`looped_gab`, `24.23M` params):** `4` temporal prefix tokens + `64` board square tokens (`SEQ_LEN = 68`), `4` unique Global-Attention-Block layers looped `3` times (`12` effective layers, `d_model=576`, `9` heads), QK-RMSNorm, learned `68 x 68` attention bias, per-loop `loop_emb` and sigmoid `loop_gate`, 20-ply move/clock history cross-attention, factorized `1,858`-move policy head + WDL, resignation, and 64-bin think-time heads.
- **Perspective & history convention:** Mirror board squares (`sq ^ 56`) and UCI moves vertically whenever Black is to move. Right-align `history_feats` oldest-to-newest (most recent move in slot `19`, padded left with `history_mask = False`).

| Direction | Tensor Name | Dtype | Shape |
| :--- | :--- | :--- | :--- |
| Input | `board_feats` | `float32` | `[B, 64, 18]` |
| Input | `temporal_feats` | `float32` | `[B, 24]` |
| Input | `history_feats` | `float32` | `[B, 20, 12]` |
| Input | `history_mask` | `bool` | `[B, 20]` |
| Output | `policy_logits` | `float32` | `[B, 1858]` |
| Output | `wdl_logits` | `float32` | `[B, 3]` |
| Output | `resign_logit` | `float32` | `[B]` |
| Output | `think_logits` | `float32` | `[B, 64]` |

</details>

<details>
<summary>Repository Files</summary>

*(Artifact filenames retain the initial `ponder_1_` prefix from Phase 3/4 exports.)*

| File | Size | Purpose |
| :--- | ---: | :--- |
| `ponder_1_24m_int8.onnx` | `23.88 MiB` | Primary pure-INT8 browser System-1 ONNX (`29.9 ms` CPU) |
| `ponder_1_24m.pt` | `375.79 MiB` | Full PyTorch System-1 checkpoint (weights + EMA + optimizer state) |
| `ponder_1_sys2.onnx` / `.pt` | `0.49 / 0.43 MiB` | Default compact System-2 v1 reranker (`64/2L`, `107k` params) |
| `ponder_1_hpd.json` | `0.01 MiB` | 10-parameter convex `HpdInfoProjector` for System-2 v1 |
| `ponder_1_sys2_v2_l128_3l.onnx` / `.pt` | `2.32 / 2.22 MiB` | System-2 v2 (`217k` OOS) `l128_3l` reranker (`57.05%` `cal4k` Top-1, `1696` rapid Elo) |
| `ponder_1_sys2_v2_m96_3l.onnx` / `.pt` | `1.37 / 1.27 MiB` | System-2 v2 (`217k` OOS) `m96_3l` reranker (`62.26% / 1.1391` `elite2600`) |
| `ponder_1_sys2_v2.onnx` / `.pt` | `2.98 / 2.86 MiB` | System-2 v2 (`217k` OOS) `l128_4l_reg` reranker (`1.35 pp` raw Class L1) |
| [`quant_sweep_cal4k.json`](./quant_sweep_cal4k.json), [`sys2_v2_sweep.json`](./sys2_v2_sweep.json) | `<0.01 MiB` | Quantization & System-2 v2 sweep receipts |
| [`gauntlet_parity/`](./gauntlet_parity), `preds_cal4k_int8.parquet` | `1.35 MiB` | Live CPU ONNX gauntlet PGN/summary and `cal4k` INT8 predictions |

</details>

<details>
<summary>Training, Distillation & Reproduction</summary>

| Field | Value |
| :--- | :--- |
| Codebase | [`Honkware/ponder`](https://github.com/Honkware/ponder) |
| System-1 corpus | `12.42M` unique pre-cutoff (`<= 2026-08`) Lichess positions (`33.5%` `0.55 Allie 2.1 + 0.45 Temporal-79M`, `66.5%` `Temporal-79M`) |
| System-2 v1 / v2 corpus | `42,942` (v1) / `217,144` (v2) strictly pre-cutoff OOS rows with 4-horizon SF19 ladders (`160 / 1.6k / 16k / 60k` nodes) |
| Forensics parity (`INT8` vs `FP32`) | `-0.03 pp` `mHPD-80`, `+0.01 pp` Class L1, `0.0 cp` Severity MAE, `0.00 pp` blunder-rate drift |

</details>

## Limitations, Fair Play & License

- Ponder models human move distributions, including human inaccuracies and blunders for the requested Elo and clock state. WDL outputs represent human game-outcome probabilities, not Stockfish evaluations.
- Conditioning is best calibrated between `1000` and `2600` Lichess Elo, and System-1 reads the most recent 20 plies rather than full-game sequences from ply 1.
- Intended for human-like sparring, analysis, coaching research, and Lichess-compliant BOT accounts. Do not use to assist human play in rated games.
- Weights and code are released under the MIT License. Built clean-room by Honkware with PyTorch, ONNX Runtime, `python-chess`, Stockfish 19 (GPL-3.0, distributed separately), and public rated game archives from the Lichess open database.
