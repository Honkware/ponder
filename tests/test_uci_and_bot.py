from __future__ import annotations

import io
import time
from pathlib import Path

import chess
import numpy as np

from ponder.bot.lichess_bot import (
    BotAccountConfig,
    GameClockTracker,
    evaluate_challenge,
    load_bot_config_file,
    parse_elo_command,
    resolve_game_elos,
)
from ponder.engine import (
    PonderEngine,
    parse_horizon_flags,
    safe_sleep_seconds,
    sample_move_from_probs,
    wdl_to_cp,
)
from ponder.eval.adapters.base import BaseAdapter
from ponder.schema import EvalPosition, Prediction
from ponder.uci import PonderUciSession, UciOptions


class _DeterministicStubAdapter(BaseAdapter):
    name = "stub_ponder"

    def __init__(self) -> None:
        self.last_pos: EvalPosition | None = None

    def predict(self, pos: EvalPosition) -> Prediction:
        self.last_pos = pos
        board = chess.Board(pos.fen)
        moves = sorted(m.uci() for m in board.legal_moves)
        weights = np.linspace(len(moves), 1.0, len(moves), dtype=np.float64)
        weights /= weights.sum()
        return Prediction(
            move_probs={m: float(w) for m, w in zip(moves, weights, strict=True)},
            wdl=(0.55, 0.25, 0.20),
            think_s=3.5,
            resign_prob=0.04,
        )


def test_engine_helpers_sampling_and_safe_sleep() -> None:
    move, ordered = sample_move_from_probs({"e2e4": 0.6, "d2d4": 0.3, "c2c4": 0.1}, temperature=0.0)
    assert move == "e2e4"
    assert ordered[0][0] == "e2e4"

    rng = np.random.default_rng(0)
    sampled, _ = sample_move_from_probs({"e2e4": 0.99, "d2d4": 0.01}, temperature=1.0, top_p=0.5, rng=rng)
    assert sampled == "e2e4"

    assert wdl_to_cp((0.5, 0.5, 0.0)) > 0
    assert wdl_to_cp((0.0, 0.5, 0.5)) < 0
    assert parse_horizon_flags("1,1,1,0") == (True, True, True, False)

    # Under critical clock (<= 3s available), safe_sleep_seconds must not sleep
    assert safe_sleep_seconds(10.0, remaining_s=3.2, inc_s=0.0, move_overhead_s=0.5) == 0.0
    # Comfortable no-increment clock caps at <= 25% of available time
    assert safe_sleep_seconds(50.0, remaining_s=100.0, inc_s=0.0, move_overhead_s=1.0) <= 25.0


def test_uci_session_handshake_options_multipv_and_infinite() -> None:
    stub = _DeterministicStubAdapter()
    buf = io.StringIO()
    session = PonderUciSession(
        options=UciOptions(temperature=0.0),
        engine_factory=lambda _opts: PonderEngine(stub, name="Ponder-Test"),
        out=buf,
        seed=0,
    )

    assert session.handle_line("uci") is True
    assert "uciok" in buf.getvalue()
    assert "option name UCI_Elo" in buf.getvalue()
    assert "option name AutoLatchTC" in buf.getvalue()
    # Engine must not load eagerly during uci handshake
    assert session._engine is None

    assert session.handle_line("setoption name UCI_Elo value 2050") is True
    assert session.handle_line("setoption name MultiPV value 3") is True
    assert session.handle_line("setoption name Move Overhead value 300") is True
    assert session.handle_line("isready") is True
    assert "readyok" in buf.getvalue()

    assert session.handle_line("position startpos moves e2e4 c7c5") is True
    assert session.handle_line("go wtime 300000 btime 295000 winc 2000 binc 2000") is True

    out_lines = buf.getvalue().splitlines()
    multipv_lines = [l for l in out_lines if l.startswith("info depth 1 ") and "multipv" in l]
    assert len(multipv_lines) == 3
    assert "wdl 550 250 200" in multipv_lines[0]
    bestmoves = [l for l in out_lines if l.startswith("bestmove ")]
    assert len(bestmoves) == 1
    assert stub.last_pos is not None
    assert stub.last_pos.self_elo == 2050
    assert stub.last_pos.tc_base == 300
    assert stub.last_pos.tc_inc == 2
    assert stub.last_pos.moves_prefix == ("e2e4", "c7c5")

    # Verify go infinite runs asynchronously and emits bestmove on stop
    buf.truncate(0)
    buf.seek(0)
    assert session.handle_line("go infinite") is True
    time.sleep(0.05)
    assert session.handle_line("stop") is True
    assert any(l.startswith("bestmove ") for l in buf.getvalue().splitlines())
    assert session.handle_line("quit") is False


def test_lichess_bot_elo_resolution_challenges_clocks_and_config(tmp_path: Path, monkeypatch) -> None:
    assert parse_elo_command("!elo 2150") == 2150
    assert parse_elo_command("!ELO 5000", min_elo=1000, max_elo=2600) == 2600
    assert parse_elo_command("good luck!") is None

    adaptive = BotAccountConfig(token="tok", mode="adaptive", min_elo=1000, max_elo=2600)
    assert resolve_game_elos(adaptive, challenger_elo=1920, bot_elo=1700, is_rated=True) == (1920, 1920)
    assert resolve_game_elos(adaptive, challenger_elo=1920, bot_elo=1700, is_rated=True, chat_override_elo=2300) == (
        2300,
        1920,
    )

    adaptive_casual = BotAccountConfig(token="tok", mode="adaptive_casual", target_elo=1750)
    assert resolve_game_elos(adaptive_casual, challenger_elo=2200, bot_elo=1800, is_rated=False) == (2200, 2200)
    assert resolve_game_elos(adaptive_casual, challenger_elo=2200, bot_elo=1800, is_rated=True) == (1800, 2200)

    fixed = BotAccountConfig(token="tok", mode="fixed", target_elo=1500)
    assert resolve_game_elos(fixed, challenger_elo=2100, bot_elo=1500, is_rated=True, chat_override_elo=2300) == (
        1500,
        2100,
    )

    ok, reason = evaluate_challenge(
        adaptive,
        {"variant": {"key": "standard"}, "speed": "rapid", "rated": True, "challenger": {"title": None}},
        active_games=0,
    )
    assert ok is True and reason is None
    ok2, reason2 = evaluate_challenge(
        adaptive,
        {"variant": {"key": "chess960"}, "speed": "rapid", "rated": True},
        active_games=0,
    )
    assert ok2 is False and reason2 == "variant"

    tracker = GameClockTracker(tc_base=300, tc_inc=2)
    tracker.update([], 300000, 300000)
    tracker.update(["e2e4"], 298000, 300000)
    tracker.update(["e2e4", "c7c5"], 298000, 297000)
    assert tracker.clocks_prefix == [298.0, 297.0]
    assert tracker.think_prefix == [4.0, 5.0]

    monkeypatch.setenv("TEST_PONDER_BOT_TOK", "lip_test_123")
    cfg_path = tmp_path / "bots.toml"
    cfg_path.write_text(
        '[engine]\nrepo = "Honkware/ponder-51m"\nthreads = 2\n\n'
        '[[bots]]\ntoken_env = "TEST_PONDER_BOT_TOK"\nmode = "adaptive"\n',
        encoding="utf-8",
    )
    eng, accts = load_bot_config_file(cfg_path)
    assert eng["repo"] == "Honkware/ponder-51m"
    assert len(accts) == 1 and accts[0].token == "lip_test_123"


def test_select_bot_opponent_filters_self_cooldown_and_elo_window() -> None:
    from ponder.bot.lichess_bot import select_bot_opponent

    online = [
        {"id": "ponderbot", "username": "PonderBot", "title": "BOT", "perfs": {"blitz": {"rating": 2400}}},
        {"id": "human1", "username": "Human1", "title": None, "perfs": {"blitz": {"rating": 2400}}},
        {"id": "sf_monster", "username": "SF_Monster", "title": "BOT", "perfs": {"blitz": {"rating": 3250}}},
        {"id": "cool_bot", "username": "Cool_Bot", "title": "BOT", "perfs": {"blitz": {"rating": 2380}}},
        {"id": "fair_bot", "username": "Fair_Bot", "title": "BOT", "perfs": {"blitz": {"rating": 2420}}},
    ]
    rng = np.random.default_rng(7)
    pick = select_bot_opponent(
        online,
        self_id="ponderbot",
        speed="blitz",
        target_elo=2400,
        elo_window=350,
        cooldowns={"cool_bot": 500.0},
        now=100.0,
        rng=rng,
    )
    assert pick == ("Fair_Bot", 2420)

    # Once Fair_Bot is also on cooldown, no valid candidate remains.
    pick2 = select_bot_opponent(
        online,
        self_id="ponderbot",
        speed="blitz",
        target_elo=2400,
        elo_window=350,
        cooldowns={"cool_bot": 500.0, "fair_bot": 500.0},
        now=100.0,
        rng=rng,
    )
    assert pick2 is None

