from __future__ import annotations

import pytest

from ponder.schema import (
    CUTOFF_MONTH,
    GameRecord,
    check_month,
    clock_bucket,
    compute_think_times,
    extract_position,
    read_games_jsonl_gz,
    read_positions_parquet,
    speed_bucket,
    think_bucket,
    write_games_jsonl_gz,
    write_positions_parquet,
)


def _sample_game(month: str = "2026-09") -> GameRecord:
    return GameRecord(
        game_id="abc12345",
        month=month,
        white="alice",
        black="bob",
        white_elo=1620,
        black_elo=1590,
        tc_base=600,
        tc_inc=0,
        result="1-0",
        termination="normal",
        moves=("e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"),
        clocks_after=(600.0, 600.0, 597.0, 595.0, 588.0, 25.0),
    )


def test_cutoff_rejects_in_window_months() -> None:
    with pytest.raises(ValueError):
        check_month(CUTOFF_MONTH)
    with pytest.raises(ValueError):
        check_month("2025-12")
    check_month("2026-09")
    check_month("2026-10")


def test_speed_and_pressure_buckets() -> None:
    assert speed_bucket(60, 0) == "bullet"
    assert speed_bucket(180, 2) == "blitz"
    assert speed_bucket(600, 0) == "rapid_10_0"
    assert speed_bucket(900, 10) == "rapid_15_10"
    assert speed_bucket(600, 5) == "rapid_other"
    assert speed_bucket(1800, 0) == "classical"

    assert clock_bucket(400.0, 600) == "comfortable"
    assert clock_bucket(200.0, 600) == "moderate"
    assert clock_bucket(60.0, 600) == "pressured"
    assert clock_bucket(20.0, 600) == "critical"

    assert think_bucket(0.0) == "0_1s"
    assert think_bucket(2.0) == "1_2s"
    assert think_bucket(3.5) == "2_4s"
    assert think_bucket(7.0) == "4_7s"
    assert think_bucket(8.0) == "gt_7s"


def test_think_times_account_for_ply01_and_increment() -> None:
    thinks = compute_think_times((180.0, 180.0, 179.0, 175.0, 173.0, 177.0), tc_base=180, tc_inc=2)
    assert thinks == (0.0, 0.0, 3.0, 7.0, 8.0, 0.0)


def test_extract_position_preserves_prefix_clocks_and_roundtrips(tmp_path) -> None:
    game = _sample_game()
    pos = extract_position(game, ply=4)
    pos.validate()
    assert pos.moves_prefix == ("e2e4", "e7e5", "g1f3", "b8c6")
    assert pos.target_move == "f1b5"
    assert pos.self_clock_before == 597.0
    assert pos.opp_clock_before == 595.0
    assert pos.target_think_s == 9.0
    assert pos.think_band == "gt_7s"
    assert pos.under_30s is False
    assert pos.mover_outcome == 1

    pq_path = tmp_path / "eval.parquet"
    n = write_positions_parquet([pos], pq_path)
    assert n == 1
    loaded = read_positions_parquet(pq_path)
    assert loaded == [pos]

    gz_path = tmp_path / "games.jsonl.gz"
    assert write_games_jsonl_gz([game], gz_path) == 1
    assert read_games_jsonl_gz(gz_path) == [game]


def test_parquet_writer_blocks_pre_cutoff_data(tmp_path) -> None:
    leaked = extract_position(_sample_game(month="2026-08"), ply=2)
    with pytest.raises(ValueError):
        write_positions_parquet([leaked], tmp_path / "bad.parquet")
