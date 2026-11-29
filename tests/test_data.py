from __future__ import annotations

import json
from pathlib import Path
import subprocess

import chess
import pytest

from ponder.data.bot_filter import LichessBotFilter
from ponder.data.ingest import (
    find_ponder_scan_binary,
    is_resignation_terminal,
    run_ingest,
    scan_pgn_games,
)
from ponder.schema import (
    GameRecord,
    read_games_jsonl_gz,
    read_positions_parquet,
)


def _format_clk(seconds: float) -> str:
    whole = int(seconds)
    frac = round(seconds - whole, 1)
    if frac >= 1.0:
        whole += 1
        frac = 0.0
    hours = whole // 3600
    minutes = (whole % 3600) // 60
    secs = whole % 60
    if abs(frac) > 1e-6:
        tenth = int(round(frac * 10))
        return f"{hours}:{minutes:02d}:{secs:02d}.{tenth}"
    return f"{hours}:{minutes:02d}:{secs:02d}"


def _build_pgn_game(
    *,
    game_id: str,
    event: str,
    white: str,
    black: str,
    white_elo: int,
    black_elo: int,
    time_control: str,
    result: str,
    termination: str,
    sans: list[str],
    clocks: list[float],
    extra_headers: dict[str, str] | None = None,
) -> str:
    assert len(sans) == len(clocks)
    headers = [
        f'[Event "{event}"]',
        f'[Site "https://lichess.org/{game_id}"]',
        '[Date "2026.09.14"]',
        f'[White "{white}"]',
        f'[Black "{black}"]',
        f'[Result "{result}"]',
        '[UTCDate "2026.09.14"]',
        f'[WhiteElo "{white_elo}"]',
        f'[BlackElo "{black_elo}"]',
        f'[TimeControl "{time_control}"]',
        f'[Termination "{termination}"]',
    ]
    if extra_headers:
        for k, v in extra_headers.items():
            headers.append(f'[{k} "{v}"]')

    tokens: list[str] = []
    for idx, (san, clk) in enumerate(zip(sans, clocks)):
        move_no = idx // 2 + 1
        if idx % 2 == 0:
            tokens.append(f"{move_no}. {san} {{ [%clk {_format_clk(clk)}] }}")
        else:
            tokens.append(f"{move_no}... {san} {{ [%clk {_format_clk(clk)}] }}")
    tokens.append(result)
    return "\n".join(headers) + "\n\n" + " ".join(tokens) + "\n"


# 18-ply legal Italian Game sequence (not checkmate/stalemate/draw).
_ITALIAN_18 = [
    "e4", "e5", "Nf3", "Nc6", "Bc4", "Bc5",
    "c3", "Nf6", "d3", "d6", "O-O", "a6",
    "Bb3", "Ba7", "Nbd2", "O-O", "h3", "h6",
]

# 19-ply legal game ending with White's move so Black resigns on Black's turn (1-0).
_RESIGN_19 = [
    "e4", "e5", "Nf3", "Nc6", "Bb5", "a6",
    "Ba4", "Nf6", "O-O", "Be7", "Re1", "b5",
    "Bb3", "d6", "c3", "O-O", "h3", "Nb8",
    "d4",
]

def _make_checkmate_sans() -> list[str]:
    # 19-ply real legal sequence ending in checkmate (White wins 1-0).
    mate_19 = [
        "e4", "e5", "Nf3", "Nc6", "Ng1", "Nb8",
        "Nf3", "Nc6", "Ng1", "Nb8", "Nc3", "Nf6",
        "Nb1", "Ng8", "Bc4", "Nc6", "Qh5", "a6",
        "Qxf7#",
    ]
    board = chess.Board()
    for san in mate_19:
        board.push_san(san)
    assert board.is_checkmate()
    assert len(mate_19) == 19
    return mate_19


def _fixture_corpus() -> str:
    bullet_clocks = [
        60.0, 60.0, 58.2, 57.5, 50.1, 48.0,
        35.4, 32.0, 24.5, 21.3, 12.8, 11.4,
        8.9, 7.6, 5.2, 4.1, 1.8, 0.4,
    ]
    blitz_clocks = [180.0, 180.0] + [178.0 - 3.0 * i for i in range(16)]
    rapid10_clocks = [600.0, 600.0] + [590.0 - 8.0 * i for i in range(16)]
    rapid15_clocks = [900.0, 900.0] + [895.0 - 10.0 * i for i in range(16)]
    rapid_other_clocks = [600.0, 600.0] + [592.0 - 7.0 * i for i in range(16)]
    classical_clocks = [1800.0, 1800.0] + [1780.0 - 20.0 * i for i in range(16)]
    resign_clocks = [600.0, 600.0] + [585.0 - 10.0 * i for i in range(17)]
    mate_sans = _make_checkmate_sans()
    mate_clocks = [180.0, 180.0] + [175.0 - 4.0 * i for i in range(len(mate_sans) - 2)]

    games = [
        # 1. Bullet <10s scramble (subsecond clocks, time forfeit)
        _build_pgn_game(
            game_id="bul00001",
            event="Rated Bullet game",
            white="bullet_w",
            black="bullet_b",
            white_elo=1720,
            black_elo=1740,
            time_control="60+0",
            result="1-0",
            termination="Time forfeit",
            sans=_ITALIAN_18,
            clocks=bullet_clocks,
        ),
        # 2. Blitz 3+2
        _build_pgn_game(
            game_id="blz00002",
            event="Rated Blitz game",
            white="blitz_w",
            black="blitz_b",
            white_elo=1920,
            black_elo=1890,
            time_control="180+2",
            result="1/2-1/2",
            termination="Normal",
            sans=_ITALIAN_18,
            clocks=blitz_clocks,
        ),
        # 3. Rapid 10+0 (with resignation terminal)
        _build_pgn_game(
            game_id="rap10003",
            event="Rated Rapid game",
            white="rapid10_w",
            black="rapid10_b",
            white_elo=1620,
            black_elo=1580,
            time_control="600+0",
            result="1-0",
            termination="Normal",
            sans=_RESIGN_19,
            clocks=resign_clocks,
        ),
        # 4. Rapid 15+10
        _build_pgn_game(
            game_id="rap15004",
            event="Rated Rapid game",
            white="rapid15_w",
            black="rapid15_b",
            white_elo=2050,
            black_elo=2020,
            time_control="900+10",
            result="0-1",
            termination="Time forfeit",
            sans=_ITALIAN_18,
            clocks=rapid15_clocks,
        ),
        # 5. Rapid other (10+5)
        _build_pgn_game(
            game_id="rapot005",
            event="Rated Rapid game",
            white="rapid_o_w",
            black="rapid_o_b",
            white_elo=1480,
            black_elo=1510,
            time_control="600+5",
            result="1/2-1/2",
            termination="Normal",
            sans=_ITALIAN_18,
            clocks=rapid_other_clocks,
        ),
        # 6. Classical verified elite human (>= 2600)
        _build_pgn_game(
            game_id="cls00006",
            event="Rated Classical game",
            white="elite_human_w",
            black="elite_human_b",
            white_elo=2680,
            black_elo=2640,
            time_control="1800+0",
            result="1/2-1/2",
            termination="Normal",
            sans=_ITALIAN_18,
            clocks=classical_clocks,
        ),
        # 7. Unmarked TOS violator at >= 2400 (must be caught by LichessBotFilter)
        _build_pgn_game(
            game_id="tos00007",
            event="Rated Blitz game",
            white="sneaky_cheater",
            black="elite_human_b",
            white_elo=2710,
            black_elo=2640,
            time_control="180+2",
            result="1-0",
            termination="Normal",
            sans=_ITALIAN_18,
            clocks=blitz_clocks,
        ),
        # 8. BOT header game (must be rejected directly by ponder-scan)
        _build_pgn_game(
            game_id="bot00008",
            event="Rated Rapid game",
            white="maia_bot",
            black="rapid10_b",
            white_elo=2200,
            black_elo=2180,
            time_control="600+0",
            result="1-0",
            termination="Normal",
            sans=_ITALIAN_18,
            clocks=rapid10_clocks,
            extra_headers={"WhiteTitle": "BOT"},
        ),
        # 9. Checkmate game (Normal termination, must NOT produce a resignation terminal)
        _build_pgn_game(
            game_id="mat00009",
            event="Rated Blitz game",
            white="mate_w",
            black="mate_b",
            white_elo=1350,
            black_elo=1320,
            time_control="180+0",
            result="1-0",
            termination="Normal",
            sans=mate_sans,
            clocks=mate_clocks,
        ),
    ]
    return "\n".join(games)


def test_ponder_scan_binary_file_and_stdin_roundtrip(tmp_path: Path) -> None:
    binary = find_ponder_scan_binary()
    pgn_text = _fixture_corpus()
    pgn_path = tmp_path / "fixture.pgn"
    pgn_path.write_text(pgn_text, encoding="utf-8")

    proc_file = subprocess.run(
        [str(binary), "--month", "2026-09", "--min-plies", "16", str(pgn_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    proc_stdin = subprocess.run(
        [str(binary), "--month", "2026-09", "--min-plies", "16"],
        input=pgn_text,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc_file.stdout == proc_stdin.stdout

    records = [GameRecord.from_dict(json.loads(line)) for line in proc_file.stdout.splitlines() if line.strip()]
    ids = [g.game_id for g in records]
    assert "bot00008" not in ids
    assert len(records) == 8

    by_id = {g.game_id: g for g in records}
    bullet = by_id["bul00001"]
    assert bullet.tc_base == 60
    assert bullet.tc_inc == 0
    assert bullet.termination == "time_forfeit"
    assert len(bullet.moves) == len(bullet.clocks_after) == 18
    assert bullet.moves[10] == "e1g1"
    assert bullet.moves[15] == "e8g8"
    assert bullet.clocks_after[-1] == pytest.approx(0.4, abs=1e-4)
    assert any(c < 10.0 for c in bullet.clocks_after)

    # Also verify zstd-compressed input streaming via scan_pgn_games
    zst_path = tmp_path / "fixture.pgn.zst"
    subprocess.run(["zstd", "-q", "-f", str(pgn_path), "-o", str(zst_path)], check=True)
    zst_records = scan_pgn_games(zst_path, month="2026-09", min_plies=16)
    assert zst_records == records


def test_end_to_end_ingest_parquet_resignations_and_bot_filter(tmp_path: Path) -> None:
    pgn_path = tmp_path / "multi.pgn"
    pgn_path.write_text(_fixture_corpus(), encoding="utf-8")

    # Pre-cutoff month must fail loudly
    with pytest.raises(ValueError, match="cutoff"):
        run_ingest(
            source=pgn_path,
            month="2026-08",
            output_parquet=tmp_path / "leaked.parquet",
        )

    http_calls: list[list[str]] = []

    def mock_transport(
        url: str,
        body: bytes,
        headers: dict[str, str],
        timeout_s: float,
    ) -> tuple[int, bytes, dict[str, str]]:
        assert url == "https://lichess.org/api/users"
        assert "User-Agent" in headers
        names = [n for n in body.decode("utf-8").split(",") if n]
        http_calls.append(names)
        profiles = []
        for name in names:
            if name == "sneaky_cheater":
                profiles.append({"id": name, "username": name, "tosViolation": True})
            else:
                profiles.append({"id": name, "username": name, "title": "GM"})
        return 200, json.dumps(profiles).encode("utf-8"), {}

    cache_path = tmp_path / "bot_cache.json"
    bf = LichessBotFilter(
        cache_path=cache_path,
        min_interval_s=0.0,
        transport=mock_transport,
        sleep_fn=lambda _: None,
    )

    out_pq = tmp_path / "eval_2026_09.parquet"
    out_manifest = tmp_path / "eval_2026_09.manifest.json"
    out_games = tmp_path / "verified_games.jsonl.gz"

    manifest = run_ingest(
        source=pgn_path,
        month="2026-09",
        output_parquet=out_pq,
        manifest_path=out_manifest,
        games_out=out_games,
        bot_filter=bf,
        seed=42,
    )

    # Only >= 2400 accounts (elite_human_w, elite_human_b, sneaky_cheater) should be queried
    assert len(http_calls) == 1
    assert set(http_calls[0]) == {"elite_human_w", "elite_human_b", "sneaky_cheater"}
    assert cache_path.exists()

    verified_games = read_games_jsonl_gz(out_games)
    verified_ids = {g.game_id for g in verified_games}
    assert "tos00007" not in verified_ids
    assert "bot00008" not in verified_ids
    assert "cls00006" in verified_ids
    assert len(verified_games) == 7

    # Check resignation helper explicitly: rap10003 is a resignation, mat00009 is checkmate
    games_by_id = {g.game_id: g for g in verified_games}
    assert is_resignation_terminal(games_by_id["rap10003"])[0] is True
    assert is_resignation_terminal(games_by_id["mat00009"])[0] is False
    assert is_resignation_terminal(games_by_id["bul00001"])[0] is False  # time_forfeit

    positions = read_positions_parquet(out_pq)
    for pos in positions:
        pos.validate()

    move_positions = [p for p in positions if not p.target_resign]
    resign_positions = [p for p in positions if p.target_resign]
    assert len(move_positions) == 7
    assert len(resign_positions) == 1

    resign = resign_positions[0]
    assert resign.game_id == "rap10003"
    assert resign.target_move == ""
    assert resign.target_think_s is None
    assert resign.mover_outcome == -1
    assert resign.ply == 19

    # All 6 speed categories are preserved
    speeds_present = {p.speed for p in move_positions}
    assert speeds_present == {
        "bullet",
        "blitz",
        "rapid_10_0",
        "rapid_15_10",
        "rapid_other",
        "classical",
    }

    # Bullet <30s scramble must be preserved (every ply >= 8 in bullet fixture has clock < 30s)
    bullet_pos = next(p for p in move_positions if p.game_id == "bul00001")
    assert bullet_pos.ply >= 8
    assert bullet_pos.under_30s is True
    assert bullet_pos.self_clock_before is not None and bullet_pos.self_clock_before < 30.0

    # Manifest persisted and matches Parquet
    disk_manifest = json.loads(out_manifest.read_text(encoding="utf-8"))
    assert disk_manifest == manifest
    assert manifest["total_positions"] == len(positions)
    assert manifest["move_eval_positions"] == 7
    assert manifest["resign_terminal_positions"] == 1
    assert manifest["verified_elite_2600_plus_positions"] == 1
    assert manifest["under_30s_positions"] >= 1
    assert manifest["bot_filter_stats"]["games_dropped_bot_or_tos"] == 1


def test_bot_filter_batching_disk_cache_and_retry_backoff(tmp_path: Path) -> None:
    cache_path = tmp_path / "cache.json"
    calls: list[list[str]] = []
    sleeps: list[float] = []
    attempts = {"count": 0}

    def flaky_transport(
        url: str,
        body: bytes,
        headers: dict[str, str],
        timeout_s: float,
    ) -> tuple[int, bytes, dict[str, str]]:
        attempts["count"] += 1
        names = body.decode("utf-8").split(",")
        if attempts["count"] == 1:
            return 429, b"rate limited", {"retry-after": "3"}
        calls.append(names)
        payload = []
        for n in names:
            if n == "bot_acc":
                payload.append({"id": n, "username": "Bot_Acc", "title": "BOT"})
            elif n == "tos_acc":
                payload.append({"id": n, "username": n, "tosViolation": True})
            elif n == "dis_acc":
                payload.append({"id": n, "username": n, "disabled": True})
            elif n != "missing_acc":
                payload.append({"id": n, "username": n})
        return 200, json.dumps(payload).encode("utf-8"), {}

    bf1 = LichessBotFilter(
        cache_path=cache_path,
        batch_size=300,
        min_interval_s=0.0,
        transport=flaky_transport,
        sleep_fn=sleeps.append,
    )

    # 305 unique accounts must split into 2 batches (300 + 5)
    usernames = ["Bot_Acc", "tos_acc", "dis_acc", "missing_acc"] + [f"human_{i}" for i in range(301)]
    verdicts = bf1.lookup(usernames)

    assert sleeps == [3.0]
    assert [len(c) for c in calls] == [300, 5]
    assert verdicts["bot_acc"].flagged is True and verdicts["bot_acc"].is_bot is True
    assert verdicts["tos_acc"].flagged is True and verdicts["tos_acc"].tos_violation is True
    assert verdicts["dis_acc"].flagged is True and verdicts["dis_acc"].disabled is True
    assert verdicts["missing_acc"].found is False and verdicts["missing_acc"].flagged is False
    assert verdicts["human_0"].flagged is False

    # Reload from disk cache: zero HTTP requests for already-cached users
    def fail_if_called(*_args) -> tuple[int, bytes, dict[str, str]]:
        raise AssertionError("HTTP transport should not be called for cached usernames")

    bf2 = LichessBotFilter(
        cache_path=cache_path,
        min_interval_s=0.0,
        transport=fail_if_called,
        sleep_fn=lambda _: None,
    )
    cached = bf2.lookup(["BOT_ACC", "tos_acc", "human_42"])
    assert cached["bot_acc"].is_bot is True
    assert cached["tos_acc"].tos_violation is True
    assert cached["human_42"].flagged is False
    assert bf2.requests_made == 0
