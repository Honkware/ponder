from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
import sys
import types
from typing import Any

import chess
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ponder.eval.adapters.base import board_from_position
from ponder.schema import (
    EvalPosition,
    GameRecord,
    Prediction,
    extract_position,
    game_phase,
    write_positions_parquet,
)
from ponder.train.distill_allie import (
    DISTILL_ARROW_SCHEMA,
    MAX_TEACHER_TOP_K,
    AllieFullGameTeacher,
    TeacherProtocol,
    benchmark_teacher_prefill,
    build_distill_row,
    check_pre_cutoff_month,
    distill_games,
    distill_positions,
    iter_games_jsonl,
    load_pre_cutoff_positions_parquet,
    main,
    read_distill_parquet,
    read_hf_token,
    sample_game_positions,
    truncate_top_k_probs,
    upload_shard_to_hf,
    write_distill_parquet,
)

# 24-ply Sicilian Najdorf snippet (white resigns or black resigns depending on result).
SAMPLE_MOVES_SHORT = (
    "e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6",
    "b1c3", "a7a6", "c1e3", "e7e5", "d4b3", "c8e6", "f2f3", "f8e7",
    "d1d2", "e8g8", "e1c1", "b8d7", "g2g4", "b7b5", "h1g1", "b5b4",
)

# Legal game with queen, rook, and minor piece trades reaching a clean endgame (npm <= 26).
SAMPLE_MOVES_FULL_PHASES = (
    "e2e4", "e7e5", "g1f3", "b8c6", "d2d4", "e5d4", "f3d4", "g8f6",
    "d4c6", "b7c6", "f1d3", "d7d5", "e4d5", "c6d5", "e1g1", "f8e7",
    "f1e1", "e8g8", "b1c3", "c7c6", "c1g5", "h7h6", "g5f6", "e7f6",
    "d1h5", "f6c3", "b2c3", "d8f6", "e1e3", "c8d7", "e3f3", "f6g5",
    "h5g5", "h6g5", "a1e1", "f8e8", "e1e8", "a8e8", "f3e3", "e8e3",
    "f2e3", "g8f8", "g1f2", "f8e7", "f2f3", "e7d6", "e3e4", "d5e4",
    "d3e4", "f7f5", "e4d3", "d6e5", "g2g3", "c6c5", "h2h3", "d7c6",
    "f3e3",
)


def _make_clocks(n: int, *, tc_base: int = 180, step: float = 2.0) -> tuple[float, ...]:
    w = float(tc_base)
    b = float(tc_base)
    out: list[float] = []
    for ply in range(n):
        if ply < 2:
            out.append(float(tc_base))
        elif ply % 2 == 0:
            w = max(5.0, w - step)
            out.append(w)
        else:
            b = max(5.0, b - step)
            out.append(b)
    return tuple(out)


def _make_game(
    *,
    game_id: str = "g_pre_01",
    month: str = "2026-08",
    moves: tuple[str, ...] = SAMPLE_MOVES_SHORT,
    clocks: tuple[float, ...] | None = None,
    result: str = "1-0",
    termination: str = "normal",
    white_elo: int = 2100,
    black_elo: int = 2050,
    tc_base: int = 180,
    tc_inc: int = 2,
    is_verified_human: bool = True,
) -> GameRecord:
    clk = _make_clocks(len(moves), tc_base=tc_base) if clocks is None else clocks
    return GameRecord(
        game_id=game_id,
        month=month,
        white="human_w",
        black="human_b",
        white_elo=white_elo,
        black_elo=black_elo,
        tc_base=tc_base,
        tc_inc=tc_inc,
        result=result,
        termination=termination,
        moves=moves,
        clocks_after=clk,
        venue="lichess",
        is_verified_human=is_verified_human,
    )


class DeterministicStubTeacher:
    """Fast deterministic TeacherProtocol stub for testing distillation pipelines."""

    name = "stub_allie_teacher"

    def __init__(self) -> None:
        self.scored_calls: list[list[int]] = []

    def score_game(self, positions: list[EvalPosition]) -> list[Prediction]:
        self.scored_calls.append([p.ply for p in positions])
        preds: list[Prediction] = []
        for pos in positions:
            board = board_from_position(pos)
            legal = sorted(m.uci() for m in board.legal_moves)
            if not legal:
                preds.append(Prediction(move_probs={}, wdl=None, think_s=None, resign_prob=None))
                continue
            weights = [1.0 / (i + 1) ** 1.3 for i in range(len(legal))]
            tot = sum(weights)
            probs = {u: w / tot for u, w in zip(legal, weights, strict=True)}
            wdl = (0.04, 0.06, 0.90) if pos.target_resign else (0.45, 0.25, 0.30)
            resign_p = 0.85 if pos.target_resign else 0.01
            preds.append(
                Prediction(
                    move_probs=probs,
                    wdl=wdl,
                    think_s=None if pos.ply < 2 else 3.25,
                    resign_prob=resign_p,
                )
            )
        return preds


def test_pre_cutoff_guard_rejects_post_cutoff_everywhere(tmp_path: Path) -> None:
    check_pre_cutoff_month("2026-08", "2026-08")
    check_pre_cutoff_month("2025-12", "2026-08")

    for bad in ("2026-09", "2026-10", "2027-01"):
        with pytest.raises(ValueError, match="exceeds pre-cutoff"):
            check_pre_cutoff_month(bad, "2026-08")

    with pytest.raises(ValueError, match="invalid YYYY-MM"):
        check_pre_cutoff_month("2026-13", "2026-08")

    leaked_game = _make_game(game_id="g_leak", month="2026-09")
    with pytest.raises(ValueError, match="exceeds pre-cutoff"):
        sample_game_positions(leaked_game, max_month="2026-08")

    jsonl_path = tmp_path / "leaked.jsonl"
    jsonl_path.write_text(json.dumps(leaked_game.to_dict()) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="exceeds pre-cutoff"):
        list(iter_games_jsonl(jsonl_path, max_month="2026-08"))

    leaked_pos = extract_position(leaked_game, 10)
    pq_path = tmp_path / "leaked_positions.parquet"
    write_positions_parquet([leaked_pos], pq_path, cutoff="2026-08")
    with pytest.raises(ValueError, match="exceeds pre-cutoff"):
        load_pre_cutoff_positions_parquet(pq_path, max_month="2026-08")

    stub = DeterministicStubTeacher()
    with pytest.raises(ValueError, match="exceeds pre-cutoff"):
        distill_positions([leaked_pos], stub, max_month="2026-08")

    with pytest.raises(ValueError, match="exceeds pre-cutoff"):
        distill_games([leaked_game], stub, max_month="2026-08")

    # Even directly crafting a leaked row must fail on write_distill_parquet.
    good_game = _make_game(month="2026-08")
    good_pos = extract_position(good_game, 10)
    row = build_distill_row(good_pos, stub.score_game([good_pos])[0], max_month="2026-08")
    row["month"] = "2026-09"
    with pytest.raises(ValueError, match="exceeds pre-cutoff"):
        write_distill_parquet([row], tmp_path / "should_fail.parquet", max_month="2026-08")


def test_top_k_truncation_ordering_and_float32_sum_bound() -> None:
    game = _make_game()
    pos = extract_position(game, 14)
    board = board_from_position(pos)
    legal = sorted(m.uci() for m in board.legal_moves)
    assert len(legal) > 20

    # Include an illegal move and unsorted weights to verify masking, sorting, and top-16 cap.
    raw_probs = {uci: float((i * 7) % 19 + 1) for i, uci in enumerate(legal)}
    raw_probs["a1h8"] = 999.0
    ucis, probs = truncate_top_k_probs(raw_probs, board=board, top_k=16)

    assert len(ucis) == 16
    assert len(probs) == 16
    assert "a1h8" not in ucis
    assert set(ucis).issubset(set(legal))
    assert all(probs[i] >= probs[i + 1] for i in range(len(probs) - 1))
    assert 0.0 < sum(probs) <= 1.0

    # Test float32 rounding edge case with 3 equal probabilities (1/3 each can round up in f32).
    three_board = chess.Board("8/8/8/8/8/5k2/7p/7K w - - 0 1")
    # Use a simple synthetic 3-move map without board to stress f32 sum == 1.0000001.
    u3, p3 = truncate_top_k_probs(
        {"a2a3": 1.0 / 3.0, "b2b3": 1.0 / 3.0, "c2c3": 1.0 / 3.0},
        board=None,
        top_k=3,
    )
    assert len(u3) == 3
    assert sum(p3) <= 1.0

    # Checkmate position returns empty lists cleanly.
    mate_board = chess.Board()
    for mv in ("f2f3", "e7e5", "g2g4", "d8h4"):
        mate_board.push_uci(mv)
    assert truncate_top_k_probs({"e1f2": 1.0}, board=mate_board, top_k=16) == ([], [])

    with pytest.raises(ValueError, match="top_k"):
        truncate_top_k_probs(raw_probs, board=board, top_k=MAX_TEACHER_TOP_K + 1)


def test_schema_round_trip_and_eval_position_compatibility(tmp_path: Path) -> None:
    game = _make_game(result="0-1", termination="normal")
    positions = sample_game_positions(game, plies_per_game=6, min_ply=8, include_resign=True)
    stub = DeterministicStubTeacher()
    assert isinstance(stub, TeacherProtocol)

    rows, stats = distill_positions(positions, stub, top_k=16, max_month="2026-08", progress_every=0)
    out_pq = tmp_path / "shard_0000.parquet"
    written = write_distill_parquet(rows, out_pq, max_month="2026-08")
    assert written == len(positions)
    assert stats["positions"] == len(positions)

    table = pq.read_table(out_pq)
    assert table.schema.equals(DISTILL_ARROW_SCHEMA)

    loaded = read_distill_parquet(out_pq, max_month="2026-08")
    assert len(loaded) == len(positions)

    required_fields = {
        "game_id", "month", "ply", "fen", "moves_prefix", "clocks_prefix", "think_prefix",
        "target_move", "target_think_s", "target_resign", "mover_outcome", "self_elo", "opp_elo",
        "tc_base", "tc_inc", "self_clock_before", "opp_clock_before", "speed", "clock_band",
        "think_band", "under_30s", "phase", "venue",
        "teacher_move_ucis", "teacher_move_probs", "teacher_wdl",
        "teacher_think_s", "teacher_resign_prob",
    }
    assert required_fields.issubset(set(loaded[0].keys()))

    for orig_pos, row in zip(positions, loaded, strict=True):
        reconstructed = EvalPosition.from_dict(row)
        reconstructed.validate()
        assert reconstructed.game_id == orig_pos.game_id
        assert reconstructed.ply == orig_pos.ply
        assert reconstructed.fen == orig_pos.fen
        assert reconstructed.target_move == orig_pos.target_move
        assert reconstructed.target_resign == orig_pos.target_resign

        assert 1 <= len(row["teacher_move_ucis"]) <= 16
        assert len(row["teacher_move_ucis"]) == len(row["teacher_move_probs"])
        assert sum(row["teacher_move_probs"]) <= 1.0
        assert all(
            row["teacher_move_probs"][i] >= row["teacher_move_probs"][i + 1]
            for i in range(len(row["teacher_move_probs"]) - 1)
        )
        assert len(row["teacher_wdl"]) == 3
        assert math.isclose(sum(row["teacher_wdl"]), 1.0, abs_tol=1e-5)
        assert row["teacher_think_s"] is not None
        assert 0.0 <= row["teacher_resign_prob"] <= 1.0


def test_allie_teacher_kv_cache_ascending_ply_ordering() -> None:
    call_log: list[int] = []

    class FakeKVAllieModel:
        def analyze(self, moves=(), white_elo=1500, black_elo=1500, time_control=None, clocks=None):
            call_log.append(len(moves))
            board = chess.Board()
            for mv in moves:
                board.push_uci(mv)
            legal = sorted(m.uci() for m in board.legal_moves)
            probs = {m: (3.0 if i == 0 else 1.0) for i, m in enumerate(legal)}
            tot = sum(probs.values())
            probs = {m: v / tot for m, v in probs.items()}
            return {"moves": probs, "wdl": (0.40, 0.20, 0.40), "think_time": 2.5}

    game = _make_game()
    unsorted_positions = [
        extract_position(game, 16),
        extract_position(game, 8),
        extract_position(game, 14),
        extract_position(game, 10),
    ]
    teacher = AllieFullGameTeacher(model=FakeKVAllieModel(), mode="raw")
    assert teacher.active_backend == "kv_analyze"

    preds = teacher.score_game(unsorted_positions)
    # Must execute internally in strictly ascending ply order for KV cache reuse.
    assert call_log == [8, 10, 14, 16]
    # Predictions must align back to caller's original ordering [16, 8, 14, 10].
    assert len(preds) == 4
    for pos, pred in zip(unsorted_positions, preds, strict=True):
        board = board_from_position(pos)
        assert set(pred.move_probs.keys()) == {m.uci() for m in board.legal_moves}
        assert math.isclose(sum(pred.move_probs.values()), 1.0, abs_tol=1e-12)
        assert pred.think_s == 2.5


def test_allie_teacher_single_pass_forward_prefill_and_fallback() -> None:
    game = _make_game()
    positions = [
        extract_position(game, 14),
        extract_position(game, 8),
        extract_position(game, 12),
    ]

    # Collect every legal move across the three positions into a compact vocab.
    vocab_set: set[str] = set()
    for pos in positions:
        for mv in board_from_position(pos).legal_moves:
            vocab_set.add(mv.uci())
    id_to_move = sorted(vocab_set)
    move_to_id = {u: i for i, u in enumerate(id_to_move)}

    class FakePrefillAllieModel:
        header_len = 11

        def __init__(self) -> None:
            self.forward_calls = 0
            self.analyze_calls = 0
            self.id_to_move = id_to_move

        def encode_game(self, moves=(), white_elo=1500, black_elo=1500, time_control=None, clocks=None):
            seq_len = self.header_len + len(moves)
            return {"input_ids": np.arange(seq_len, dtype=np.int64)}

        def forward(self, input_ids):
            self.forward_calls += 1
            seq_len = int(len(input_ids))
            logits = np.zeros((1, seq_len, len(id_to_move)), dtype=np.float32)
            # Boost specific legal move at each ply so we verify exact token-index alignment.
            for pos in positions:
                tok_idx = self.header_len + len(pos.moves_prefix) - 1
                logits[0, tok_idx, move_to_id[pos.target_move]] = 6.0
            wdl_logits = np.tile(np.array([1.2, 0.1, -0.3], dtype=np.float32), (1, seq_len, 1))
            think = np.full((1, seq_len), 4.5, dtype=np.float32)
            return {"move_logits": logits, "wdl_logits": wdl_logits, "think_time": think}

        def analyze(self, moves=(), white_elo=1500, black_elo=1500, time_control=None, clocks=None):
            self.analyze_calls += 1
            board = chess.Board()
            for mv in moves:
                board.push_uci(mv)
            legal = sorted(m.uci() for m in board.legal_moves)
            return {
                "moves": {u: 1.0 / len(legal) for u in legal},
                "wdl": (0.33, 0.34, 0.33),
                "think_time": 1.0,
            }

    fake = FakePrefillAllieModel()
    teacher = AllieFullGameTeacher(model=fake, prefer_prefill=True)
    assert teacher.active_backend == "forward_prefill"

    preds = teacher.score_game(positions)
    assert fake.forward_calls == 1
    assert fake.analyze_calls == 0

    for pos, pred in zip(positions, preds, strict=True):
        top_move = next(iter(pred.move_probs.keys()))
        assert top_move == pos.target_move
        assert pred.think_s == 4.5
        assert pred.wdl is not None and math.isclose(sum(pred.wdl), 1.0, abs_tol=1e-6)

    # Disabling prefill forces KV-cached analyze fallback.
    fallback_teacher = AllieFullGameTeacher(model=fake, prefer_prefill=False)
    assert fallback_teacher.active_backend == "kv_analyze"
    fallback_teacher.score_game(positions)
    assert fake.analyze_calls == 3

    # Also verify analyze_game single-pass backend when exposed by the model.
    class FakeAnalyzeGameModel:
        def __init__(self) -> None:
            self.calls = 0

        def analyze_game(self, moves=(), plies=(), white_elo=1500, black_elo=1500, time_control=None, clocks=None):
            self.calls += 1
            out: list[dict[str, Any]] = []
            for p in plies:
                b = chess.Board()
                for mv in moves[:p]:
                    b.push_uci(mv)
                legal = sorted(m.uci() for m in b.legal_moves)
                out.append(
                    {
                        "moves": {u: 1.0 / len(legal) for u in legal},
                        "wdl": (0.4, 0.3, 0.3),
                        "think_time": 1.5,
                    }
                )
            return out

    ag_model = FakeAnalyzeGameModel()
    ag_teacher = AllieFullGameTeacher(model=ag_model, prefer_prefill=True)
    assert ag_teacher.active_backend == "analyze_game_prefill"
    ag_preds = ag_teacher.score_game(positions)
    assert ag_model.calls == 1
    assert len(ag_preds) == len(positions)
    assert all(p.think_s == 1.5 for p in ag_preds)


def test_canonicalize_teacher_moves_matches_sys1_vocab() -> None:
    from ponder.models.sys1.encoding import VOCAB_SIZE
    from ponder.train.distill_allie import canonicalize_teacher_moves

    game = _make_game()
    stub = DeterministicStubTeacher()
    # Test both white-to-move (ply 10) and black-to-move (ply 11).
    for ply in (10, 11):
        pos = extract_position(game, ply)
        pred = stub.score_game([pos])[0]
        row = build_distill_row(pos, pred, top_k=16, max_month="2026-08")
        idxs = canonicalize_teacher_moves(row["fen"], row["teacher_move_ucis"])
        assert len(idxs) == len(row["teacher_move_ucis"])
        assert all(0 <= idx < VOCAB_SIZE for idx in idxs)
        assert len(set(idxs)) == len(idxs)


def test_smart_ply_sampling_phases_priorities_and_resignation() -> None:
    # Build clocks with explicit deep-think (>7s) and critical (<30s) regions.
    n = len(SAMPLE_MOVES_FULL_PHASES)
    white_clk = 180.0
    black_clk = 180.0
    clocks: list[float] = []
    for ply in range(n):
        if ply < 2:
            clocks.append(180.0)
            continue
        if ply == 24:
            # White thinks 14 seconds in middlegame (spent = prev - curr + inc(0) = 14s).
            white_clk -= 14.0
            clocks.append(white_clk)
        elif ply >= 46:
            # Push both players under 30s in the endgame.
            if ply % 2 == 0:
                white_clk = max(8.0, min(white_clk - 2.0, 22.0))
                clocks.append(white_clk)
            else:
                black_clk = max(8.0, min(black_clk - 2.0, 22.0))
                clocks.append(black_clk)
        else:
            if ply % 2 == 0:
                white_clk -= 1.0
                clocks.append(white_clk)
            else:
                black_clk -= 1.0
                clocks.append(black_clk)

    # After 57 plies (odd), it is Black to move -> result "1-0" means Black resigned.
    game = _make_game(
        game_id="g_phases_resign",
        moves=SAMPLE_MOVES_FULL_PHASES,
        clocks=tuple(clocks),
        result="1-0",
        termination="normal",
        tc_base=180,
        tc_inc=0,
    )

    # Confirm the fixture truly spans opening, middlegame, and endgame.
    b = chess.Board()
    seen_phases: set[str] = set()
    for p, uci in enumerate(game.moves):
        if p >= 8:
            seen_phases.add(game_phase(b, p))
        b.push_uci(uci)
    assert seen_phases == {"opening", "middlegame", "endgame"}

    sampled = sample_game_positions(game, plies_per_game=12, min_ply=8, include_resign=True, seed=7)
    non_terminal = [p for p in sampled if not p.target_resign]
    terminal = [p for p in sampled if p.target_resign]

    assert len(non_terminal) == 12
    assert len(terminal) == 1
    assert terminal[0].ply == len(game.moves)
    assert terminal[0].target_move == ""
    assert terminal[0].mover_outcome == -1

    # Single-pass walker must match schema.extract_position field-for-field.
    for pos in sampled:
        ref = extract_position(game, pos.ply, terminal_resign=pos.target_resign)
        assert pos == ref

    # Balanced phase coverage and prioritization of deep think + critical clock.
    sampled_phases = {p.phase for p in non_terminal}
    assert sampled_phases == {"opening", "middlegame", "endgame"}
    assert any(p.ply == 24 for p in non_terminal)
    assert any(p.under_30s for p in non_terminal)

    # plies_per_game=0 selects all plies >= min_ply plus terminal resign.
    all_sampled = sample_game_positions(game, plies_per_game=0, min_ply=8, include_resign=True)
    assert len(all_sampled) == (len(game.moves) - 8) + 1

    # Checkmate games and draws must NOT emit a terminal resignation position.
    scholars_mate = _make_game(
        game_id="g_mate",
        moves=("e2e4", "e7e5", "f1c4", "b8c6", "d1h5", "a7a6", "b1c3", "g7g6", "h5f3", "a6a5", "f3f7"),
        result="1-0",
        termination="normal",
    )
    mate_board = chess.Board()
    for mv in scholars_mate.moves:
        mate_board.push_uci(mv)
    assert mate_board.is_checkmate()
    mate_sampled = sample_game_positions(scholars_mate, plies_per_game=12, min_ply=8, include_resign=True)
    assert not any(p.target_resign for p in mate_sampled)

    draw_game = _make_game(game_id="g_draw", result="1/2-1/2", termination="normal")
    draw_sampled = sample_game_positions(draw_game, plies_per_game=12, min_ply=8, include_resign=True)
    assert not any(p.target_resign for p in draw_sampled)


def test_private_hf_upload_enforces_private_true_and_hides_token(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    shard_file = tmp_path / "shard_0007.parquet"
    manifest_file = tmp_path / "shard_0007.manifest.json"
    shard_file.write_bytes(b"PAR1fake")
    manifest_file.write_text('{"positions": 10}\n', encoding="utf-8")

    secret_token = "hf_super_secret_token_do_not_print_12345"
    monkeypatch.setenv("HF_TOKEN", secret_token)
    assert read_hf_token() == secret_token

    recorded: dict[str, Any] = {"init_tokens": [], "create_calls": [], "upload_calls": []}

    class FakeHfApi:
        def __init__(self, token: str | None = None) -> None:
            recorded["init_tokens"].append(token)

        def create_repo(self, **kwargs: Any) -> None:
            recorded["create_calls"].append(kwargs)

        def upload_file(self, **kwargs: Any) -> None:
            recorded["upload_calls"].append(kwargs)

    fake_hub_mod = types.ModuleType("huggingface_hub")
    fake_hub_mod.HfApi = FakeHfApi  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub_mod)

    res = upload_shard_to_hf(
        shard_file,
        "Honkware/ponder-allie-distill",
        shard_id=7,
        manifest_path=manifest_file,
    )

    assert recorded["init_tokens"] == [secret_token]
    assert len(recorded["create_calls"]) == 1
    assert recorded["create_calls"][0] == {
        "repo_id": "Honkware/ponder-allie-distill",
        "repo_type": "dataset",
        "private": True,
        "exist_ok": True,
    }
    assert len(recorded["upload_calls"]) == 2
    assert recorded["upload_calls"][0]["path_in_repo"] == "shards/shard_0007.parquet"
    assert recorded["upload_calls"][0]["repo_type"] == "dataset"
    assert recorded["upload_calls"][1]["path_in_repo"] == "shards/shard_0007.manifest.json"
    assert res == {
        "repo_id": "Honkware/ponder-allie-distill",
        "shard_path_in_repo": "shards/shard_0007.parquet",
        "manifest_path_in_repo": "shards/shard_0007.manifest.json",
    }

    captured = capsys.readouterr()
    assert secret_token not in captured.out
    assert secret_token not in captured.err
    assert secret_token not in json.dumps(res)


def test_cli_end_to_end_games_jsonl_input_parquet_and_benchmark(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    human_game = _make_game(game_id="g_cli_1", month="2026-07", result="0-1")
    bot_game = _make_game(game_id="g_cli_bot", month="2026-07", is_verified_human=False)

    gz_path = tmp_path / "games.jsonl.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
        fh.write(json.dumps(human_game.to_dict()) + "\n")
        fh.write(json.dumps(bot_game.to_dict()) + "\n")

    out_pq = tmp_path / "distilled_from_jsonl.parquet"
    stub = DeterministicStubTeacher()
    rc = main(
        [
            "--games-jsonl", str(gz_path),
            "--out-parquet", str(out_pq),
            "--plies-per-game", "5",
            "--max-month", "2026-08",
            "--top-k", "12",
            "--progress-every", "0",
        ],
        teacher=stub,
    )
    assert rc == 0
    rows = read_distill_parquet(out_pq, max_month="2026-08")
    # 5 non-terminal plies + 1 terminal resign for human_game; bot_game skipped.
    assert len(rows) == 6
    assert all(r["game_id"] == "g_cli_1" for r in rows)
    assert all(len(r["teacher_move_ucis"]) <= 12 for r in rows)

    manifest_path = out_pq.with_suffix(".manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["games_skipped_unverified"] == 1
    assert manifest["resign_positions"] == 1

    # Also test --input-parquet CLI mode.
    in_pq = tmp_path / "input_positions.parquet"
    pre_positions = [extract_position(human_game, 10), extract_position(human_game, 12)]
    write_positions_parquet(pre_positions, in_pq, cutoff=None)
    out_pq2 = tmp_path / "distilled_from_parquet.parquet"
    rc2 = main(
        [
            "--input-parquet", str(in_pq),
            "--out-parquet", str(out_pq2),
            "--max-month", "2026-08",
            "--progress-every", "0",
        ],
        teacher=stub,
    )
    assert rc2 == 0
    assert len(read_distill_parquet(out_pq2, max_month="2026-08")) == 2

    # Test --benchmark-prefill CLI mode.
    capsys.readouterr()
    rc3 = main(["--benchmark-prefill", "--max-month", "2026-08"], teacher=stub)
    assert rc3 == 0
    bench_out = json.loads(capsys.readouterr().out)
    assert bench_out["measured_positions"] > 0
    assert bench_out["pos_per_s"] > 0.0

    # Also test benchmark_teacher_prefill directly.
    direct_bench = benchmark_teacher_prefill([pre_positions, pre_positions], stub, warmup_games=1)
    assert direct_bench["measured_games"] == 1
    assert direct_bench["measured_positions"] == 2


def test_allie_fast_prefill_matches_reference_step_and_pipeline() -> None:
    import sys
    import types
    import numpy as np
    import torch
    from torch.nn import functional as F

    # Build a self-contained miniature Allie module matching api.py / model.py signatures.
    mod = types.ModuleType("_fake_allie_fast_mod")
    mod.HEADER = 4
    mod.START = bytes(68)
    mod.TIME = slice(2350, 2413)
    mod.WDL = slice(2413, 2416)
    mod.CENTRES = np.arange(63, dtype=np.float64)

    # Populate MOVE_ID for all legal moves reachable in our test games.
    move_to_id: dict[str, int] = {}

    def _register_game_moves(game: GameRecord) -> None:
        b = chess.Board()
        for m in game.moves:
            for mv in b.legal_moves:
                u = mv.uci()
                if u not in move_to_id:
                    move_to_id[u] = 20 + len(move_to_id)
            b.push_uci(m)
        for mv in b.legal_moves:
            u = mv.uci()
            if u not in move_to_id:
                move_to_id[u] = 20 + len(move_to_id)

    g1 = _make_game(game_id="g_short", moves=SAMPLE_MOVES_FULL_PHASES[:16], clocks=tuple(180.0 - i for i in range(16)))
    g2 = _make_game(game_id="g_long", moves=SAMPLE_MOVES_FULL_PHASES, clocks=tuple(180.0 - i for i in range(len(SAMPLE_MOVES_FULL_PHASES))))
    g3 = _make_game(game_id="g_mid", moves=SAMPLE_MOVES_FULL_PHASES[:30], clocks=tuple(180.0 - i for i in range(30)))
    g4 = _make_game(game_id="g_mid2", moves=SAMPLE_MOVES_FULL_PHASES[:22], clocks=tuple(180.0 - i for i in range(22)))
    for g in (g1, g2, g3, g4):
        _register_game_moves(g)
    mod.MOVE_ID = move_to_id
    mod.fill = lambda clks, _k: [0.0 if c is None else float(c) for c in clks]
    mod.header = lambda b, inc, w, bk: [1, 2, 3, 4]
    mod.features = lambda p, k, inc, clks: [float(p), float(inc or 0), float(clks[p - 1]) if 0 < p <= len(clks) else -1.0]
    mod.advance = lambda prev, tok: bytes([(prev[0] + tok) % 251]) + prev[1:]

    class _MiniCache:
        def __init__(self, model, capacity=128):
            self.n = 0
            self.k = torch.zeros(1, model.heads, capacity, model.head_dim)
            self.v = torch.zeros(1, model.heads, capacity, model.head_dim)
            self.e = torch.zeros(capacity, model.width)

    class _MiniInner:
        def __init__(self):
            gen = torch.Generator().manual_seed(1234)
            self.device = torch.device("cpu")
            self.dtype = torch.float32
            self.heads = 2
            self.head_dim = 8
            self.width = 16
            self.scale = self.head_dim ** -0.5
            self.embed = torch.randn(2500, self.width, generator=gen) * 0.1
            self.qkv = torch.randn(self.width, 3 * self.width, generator=gen) * 0.1
            self.o = torch.randn(self.width, self.width, generator=gen) * 0.1
            self.lm_head = torch.randn(2432, self.width, generator=gen) * 0.1

        @torch.inference_mode()
        def forward(self, ids, pos, feats, boards, previous, attend, last=None):
            x = self.embed[ids] + 0.01 * pos[:, None].float()
            x = x + 0.5 * previous(x)
            qkv = (x @ self.qkv).view(-1, 3 * self.heads, self.head_dim)
            q, k, v = qkv[:, : self.heads], qkv[:, self.heads : 2 * self.heads], qkv[:, 2 * self.heads :]
            y = attend(0, q, k, v).reshape(-1, self.width)
            x = x + y @ self.o
            if last is not None:
                x = x[last]
            return x @ self.lm_head.T

    @torch.inference_mode()
    def _ref_step(model, items, every=False):
        spans, lo = [], 0
        for cache, ids, *_ in items:
            spans.append((cache, lo, lo + len(ids), cache.n))
            lo += len(ids)
        pos = torch.cat([torch.arange(n0, n0 + b - a) for _, a, b, n0 in spans])

        def previous(e):
            p = torch.empty_like(e)
            for c, a, b, n0 in spans:
                p[a] = 0
                p[a + 1 : b] = e[a : b - 1]
                c.e[n0 : n0 + b - a] = e[a:b]
            return p

        def attend(i, q, k, v):
            y = torch.empty_like(q)
            for c, a, b, n0 in spans:
                n1 = n0 + b - a
                c.k[i, :, n0:n1] = k[a:b].transpose(0, 1)
                c.v[i, :, n0:n1] = v[a:b].transpose(0, 1)
                mask = torch.arange(n1) <= torch.arange(n0, n1)[:, None]
                y[a:b] = F.scaled_dot_product_attention(
                    q[a:b].transpose(0, 1), c.k[i, :, :n1], c.v[i, :, :n1], attn_mask=mask, scale=model.scale
                ).transpose(0, 1)
            return y

        ids = torch.cat([it[1] for it in items])
        feats = torch.cat([it[2] for it in items])
        boards = torch.cat([it[3] for it in items])
        return model.forward(ids, pos, feats, boards, previous, attend, None if every else None)

    mod.Cache = _MiniCache
    mod.step = _ref_step
    sys.modules[mod.__name__] = mod
    try:
        class _MiniAllieObj:
            def __init__(self, inner):
                self.model = inner

        _MiniAllieObj.__module__ = mod.__name__

        class _MiniWrapper:
            def __init__(self, inner):
                self.allie = _MiniAllieObj(inner)

        inner = _MiniInner()
        wrapper = _MiniWrapper(inner)
        fast_teacher = AllieFullGameTeacher(model=wrapper, mode="raw", prefer_prefill=True, use_fast_prefill=True)
        ref_teacher = AllieFullGameTeacher(model=wrapper, mode="raw", prefer_prefill=True, use_fast_prefill=False)

        assert fast_teacher.active_backend == "allie_step_prefill"
        games = [g2, g1, g3, g4]
        fast_rows, _ = distill_games(
            games, fast_teacher, plies_per_game=6, min_ply=8, include_resign=True, batch_games=2, progress_every=0
        )
        ref_rows, _ = distill_games(
            games, ref_teacher, plies_per_game=6, min_ply=8, include_resign=True, batch_games=1, progress_every=0
        )
        assert len(fast_rows) == len(ref_rows) > 0
        for fr, rr in zip(fast_rows, ref_rows, strict=True):
            assert fr["game_id"] == rr["game_id"]
            assert fr["ply"] == rr["ply"]
            assert fr["teacher_move_ucis"] == rr["teacher_move_ucis"]
            assert np.allclose(fr["teacher_move_probs"], rr["teacher_move_probs"], atol=1e-5)
            assert np.allclose(fr["teacher_wdl"], rr["teacher_wdl"], atol=1e-5)
            if rr["teacher_think_s"] is None:
                assert fr["teacher_think_s"] is None
            else:
                assert abs(fr["teacher_think_s"] - rr["teacher_think_s"]) < 1e-4
            assert abs(fr["teacher_resign_prob"] - rr["teacher_resign_prob"]) < 1e-5
    finally:
        sys.modules.pop(mod.__name__, None)

