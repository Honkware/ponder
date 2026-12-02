"""Universal Chess Interface (UCI) entrypoint for Ponder ONNX models.

Compatible with En Croissant, CuteChess, Nibbler, Arena, and lichess-bot.
Responds immediately to ``uci`` and lazy-loads ONNX weights on ``isready``/``go``.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from dataclasses import dataclass
from typing import Callable, TextIO

import chess
import numpy as np

from ponder.engine import (
    DEFAULT_MODEL_REPO,
    DEFAULT_SYS1_FILE,
    PonderEngine,
    parse_horizon_flags,
    safe_sleep_seconds,
    wdl_to_cp,
)
from ponder.schema import EvalPosition


@dataclass
class UciOptions:
    uci_limit_strength: bool = True
    uci_elo: int = 1600
    opponent_elo: int = 0
    uci_show_wdl: bool = True
    multi_pv: int = 1
    temperature: float = 1.0
    top_p: float = 0.95
    auto_latch_tc: bool = True
    tc_base: int = 600
    tc_inc: int = 0
    simulate_think_time: bool = False
    move_overhead_ms: int = 250
    threads: int = 2
    hash_mb: int = 32
    ponder: bool = False
    model_repo: str = DEFAULT_MODEL_REPO
    model_file: str = DEFAULT_SYS1_FILE
    sys2_file: str = ""
    hpd_file: str = ""
    stockfish_path: str = ""
    sys2_horizons: str = "1,1,1,0"


def _parse_position_command(tokens: list[str]) -> tuple[chess.Board, tuple[str, ...]]:
    idx = 1
    if idx >= len(tokens):
        return chess.Board(), ()
    if tokens[idx] == "startpos":
        board = chess.Board()
        idx += 1
    elif tokens[idx] == "fen":
        idx += 1
        fen_parts: list[str] = []
        while idx < len(tokens) and tokens[idx] != "moves":
            fen_parts.append(tokens[idx])
            idx += 1
        board = chess.Board(" ".join(fen_parts))
    else:
        return chess.Board(), ()

    moves: list[str] = []
    if idx < len(tokens) and tokens[idx] == "moves":
        for uci in tokens[idx + 1 :]:
            mv = chess.Move.from_uci(uci)
            if mv not in board.legal_moves:
                break
            board.push(mv)
            moves.append(uci)
    return board, tuple(moves)


def _parse_go_command(tokens: list[str]) -> dict[str, int | bool]:
    parsed: dict[str, int | bool] = {"infinite": False}
    idx = 1
    while idx < len(tokens):
        tok = tokens[idx]
        if tok in ("infinite", "ponder"):
            parsed[tok] = True
            idx += 1
        elif tok in ("wtime", "btime", "winc", "binc", "movetime", "depth", "nodes", "movestogo"):
            if idx + 1 < len(tokens):
                try:
                    parsed[tok] = int(tokens[idx + 1])
                except ValueError:
                    pass
                idx += 2
            else:
                idx += 1
        else:
            idx += 1
    return parsed


class PonderUciSession:
    """Stateful UCI protocol handler wrapping a lazily loaded PonderEngine."""

    def __init__(
        self,
        *,
        options: UciOptions | None = None,
        engine_factory: Callable[[UciOptions], PonderEngine] | None = None,
        out: TextIO | None = None,
        seed: int | None = None,
    ) -> None:
        self.options = options or UciOptions()
        self._engine_factory = engine_factory or self._default_factory
        self._out: TextIO = out if out is not None else sys.stdout
        self._rng = np.random.default_rng(seed)

        self._engine: PonderEngine | None = None
        self._engine_dirty = True
        self._board = chess.Board()
        self._moves: tuple[str, ...] = ()
        self._latched_tc: tuple[int, int] | None = None
        self._last_clocks_s: tuple[float, float] | None = None
        self._clocks_history: list[float] = []
        self._think_history: list[float] = []
        self._last_ply_count = 0

        self._stop_event = threading.Event()
        self._search_thread: threading.Thread | None = None
        self._write_lock = threading.Lock()

    @staticmethod
    def _default_factory(opts: UciOptions) -> PonderEngine:
        return PonderEngine.from_onnx(
            repo_id=opts.model_repo,
            sys1_file=opts.model_file,
            sys2_file=opts.sys2_file or None,
            hpd_file=opts.hpd_file or None,
            stockfish_path=opts.stockfish_path or None,
            keep_horizons=parse_horizon_flags(opts.sys2_horizons),
            threads=opts.threads,
            sf_hash_mb=opts.hash_mb,
        )

    def _emit(self, line: str) -> None:
        with self._write_lock:
            self._out.write(line + "\n")
            self._out.flush()

    def _ensure_engine(self) -> PonderEngine:
        if self._engine is None or self._engine_dirty:
            if self._engine is not None:
                self._engine.close()
            self._engine = self._engine_factory(self.options)
            self._engine_dirty = False
        return self._engine

    def _reset_game_state(self) -> None:
        self._board = chess.Board()
        self._moves = ()
        self._latched_tc = None
        self._last_clocks_s = None
        self._clocks_history = []
        self._think_history = []
        self._last_ply_count = 0

    def _cancel_search(self) -> None:
        self._stop_event.set()
        if self._search_thread is not None and self._search_thread.is_alive():
            self._search_thread.join(timeout=5.0)
        self._search_thread = None

    def _handle_uci(self) -> None:
        o = self.options
        self._emit("id name Ponder")
        self._emit("id author Honkware")
        self._emit(f"option name UCI_LimitStrength type check default {'true' if o.uci_limit_strength else 'false'}")
        self._emit(f"option name UCI_Elo type spin default {o.uci_elo} min 400 max 2800")
        self._emit(f"option name OpponentElo type spin default {o.opponent_elo} min 0 max 2800")
        self._emit(f"option name UCI_ShowWDL type check default {'true' if o.uci_show_wdl else 'false'}")
        self._emit(f"option name MultiPV type spin default {o.multi_pv} min 1 max 20")
        self._emit(f"option name Temperature type string default {o.temperature}")
        self._emit(f"option name TopP type string default {o.top_p}")
        self._emit(f"option name AutoLatchTC type check default {'true' if o.auto_latch_tc else 'false'}")
        self._emit(f"option name TimeControlBase type spin default {o.tc_base} min 10 max 7200")
        self._emit(f"option name TimeControlInc type spin default {o.tc_inc} min 0 max 120")
        self._emit(
            f"option name SimulateThinkTime type check default {'true' if o.simulate_think_time else 'false'}"
        )
        self._emit(f"option name Move Overhead type spin default {o.move_overhead_ms} min 0 max 5000")
        self._emit(f"option name Threads type spin default {o.threads} min 1 max 64")
        self._emit(f"option name Hash type spin default {o.hash_mb} min 1 max 1024")
        self._emit(f"option name Ponder type check default {'true' if o.ponder else 'false'}")
        self._emit(f"option name ModelRepo type string default {o.model_repo}")
        self._emit(f"option name ModelFile type string default {o.model_file}")
        self._emit(f"option name Sys2File type string default {o.sys2_file}")
        self._emit(f"option name HpdFile type string default {o.hpd_file}")
        self._emit(f"option name StockfishPath type string default {o.stockfish_path}")
        self._emit(f"option name Sys2Horizons type string default {o.sys2_horizons}")
        self._emit("uciok")

    def _handle_setoption(self, line: str) -> None:
        # Format: setoption name <Name> [value <Value>]
        rest = line[len("setoption") :].strip()
        if not rest.lower().startswith("name "):
            return
        body = rest[5:]
        lower = body.lower()
        val_idx = lower.find(" value ")
        if val_idx >= 0:
            name = body[:val_idx].strip()
            value = body[val_idx + 7 :].strip()
        else:
            name = body.strip()
            value = ""

        key = name.lower()
        o = self.options

        def _as_bool(v: str) -> bool:
            return v.strip().lower() in ("true", "1", "yes", "on")

        if key == "uci_limitstrength":
            o.uci_limit_strength = _as_bool(value)
        elif key == "uci_elo":
            o.uci_elo = max(400, min(2800, int(value)))
        elif key == "opponentelo":
            o.opponent_elo = max(0, min(2800, int(value)))
        elif key == "uci_showwdl":
            o.uci_show_wdl = _as_bool(value)
        elif key == "multipv":
            o.multi_pv = max(1, min(20, int(value)))
        elif key == "temperature":
            o.temperature = max(0.0, float(value))
        elif key == "topp":
            o.top_p = max(0.01, min(1.0, float(value)))
        elif key == "autolatchtc":
            o.auto_latch_tc = _as_bool(value)
        elif key == "timecontrolbase":
            o.tc_base = max(10, int(value))
        elif key == "timecontrolinc":
            o.tc_inc = max(0, int(value))
        elif key == "simulatethinktime":
            o.simulate_think_time = _as_bool(value)
        elif key == "move overhead":
            o.move_overhead_ms = max(0, int(value))
        elif key == "threads":
            o.threads = max(1, int(value))
            self._engine_dirty = True
        elif key == "hash":
            o.hash_mb = max(1, int(value))
            self._engine_dirty = True
        elif key == "ponder":
            o.ponder = _as_bool(value)
        elif key == "modelrepo":
            o.model_repo = value
            self._engine_dirty = True
        elif key == "modelfile":
            o.model_file = value
            self._engine_dirty = True
        elif key == "sys2file":
            o.sys2_file = value
            self._engine_dirty = True
        elif key == "hpdfile":
            o.hpd_file = value
            self._engine_dirty = True
        elif key == "stockfishpath":
            o.stockfish_path = value
            self._engine_dirty = True
        elif key == "sys2horizons":
            o.sys2_horizons = value
            self._engine_dirty = True

    def _build_eval_position(self, go_params: dict[str, int | bool]) -> tuple[EvalPosition, float | None, int]:
        o = self.options
        wtime_ms = go_params.get("wtime")
        btime_ms = go_params.get("btime")
        winc_ms = go_params.get("winc")
        binc_ms = go_params.get("binc")

        has_clocks = isinstance(wtime_ms, int) and isinstance(btime_ms, int)
        wtime_s = float(wtime_ms) / 1000.0 if isinstance(wtime_ms, int) else None
        btime_s = float(btime_ms) / 1000.0 if isinstance(btime_ms, int) else None
        inc_s = 0
        if isinstance(winc_ms, int) or isinstance(binc_ms, int):
            raw_inc = winc_ms if self._board.turn == chess.WHITE else binc_ms
            if isinstance(raw_inc, int):
                inc_s = max(0, int(round(raw_inc / 1000.0)))
        else:
            inc_s = o.tc_inc

        if has_clocks and o.auto_latch_tc and self._latched_tc is None:
            assert wtime_s is not None and btime_s is not None
            est_base = max(10, int(round(max(wtime_s, btime_s))))
            self._latched_tc = (est_base, inc_s)

        tc_base, tc_inc = self._latched_tc if self._latched_tc is not None else (o.tc_base, inc_s)

        # Track approximate move-by-move clock history when moves advance cleanly
        if has_clocks:
            assert wtime_s is not None and btime_s is not None
            if len(self._moves) < self._last_ply_count:
                self._clocks_history = []
                self._think_history = []
                self._last_clocks_s = None
            elif len(self._moves) == self._last_ply_count + 1 and self._last_clocks_s is not None:
                prev_w, prev_b = self._last_clocks_s
                mover_was_white = self._board.turn == chess.BLACK
                if mover_was_white:
                    spent = max(0.0, prev_w + tc_inc - wtime_s)
                    self._clocks_history.append(wtime_s)
                else:
                    spent = max(0.0, prev_b + tc_inc - btime_s)
                    self._clocks_history.append(btime_s)
                self._think_history.append(spent)
            elif len(self._moves) != self._last_ply_count:
                self._clocks_history = []
                self._think_history = []
            self._last_clocks_s = (wtime_s, btime_s)
            self._last_ply_count = len(self._moves)

        if self._board.turn == chess.WHITE:
            self_clk = wtime_s if wtime_s is not None else float(tc_base)
            opp_clk = btime_s if btime_s is not None else float(tc_base)
        else:
            self_clk = btime_s if btime_s is not None else float(tc_base)
            opp_clk = wtime_s if wtime_s is not None else float(tc_base)

        target_elo = o.uci_elo if o.uci_limit_strength else 2600
        opp_elo = o.opponent_elo if o.opponent_elo > 0 else target_elo
        clocks_prefix = tuple(self._clocks_history) if len(self._clocks_history) == len(self._moves) else ()
        think_prefix = tuple(self._think_history) if len(self._think_history) == len(self._moves) else ()

        pos = EvalPosition.from_fen(
            self._board.fen(),
            moves_prefix=self._moves,
            clocks_prefix=clocks_prefix,
            think_prefix=think_prefix,
            self_elo=target_elo,
            opp_elo=opp_elo,
            tc_base=tc_base,
            tc_inc=tc_inc,
            self_clock_before=self_clk,
            opp_clock_before=opp_clk,
        )
        return pos, (self_clk if has_clocks else None), tc_inc

    def _run_go(self, go_params: dict[str, int | bool]) -> None:
        t0 = time.monotonic()
        if self._board.is_game_over():
            self._emit("bestmove 0000")
            return

        engine = self._ensure_engine()
        pos, self_clk_live, tc_inc = self._build_eval_position(go_params)
        decision = engine.select_move(
            pos,
            temperature=self.options.temperature,
            top_p=self.options.top_p,
            rng=self._rng,
        )
        elapsed_ms = max(1, int(round((time.monotonic() - t0) * 1000.0)))
        cp = wdl_to_cp(decision.prediction.wdl)
        wdl_str = ""
        if self.options.uci_show_wdl and decision.prediction.wdl is not None:
            w, d, l = decision.prediction.wdl
            wi = int(round(w * 1000.0))
            di = int(round(d * 1000.0))
            li = max(0, 1000 - wi - di)
            wdl_str = f" wdl {wi} {di} {li}"

        k = min(self.options.multi_pv, len(decision.ordered_moves))
        for rank in range(k):
            mv_uci, prob = decision.ordered_moves[rank]
            self._emit(
                f"info depth 1 seldepth 1 multipv {rank + 1} score cp {cp}{wdl_str} "
                f"nodes 1 time {elapsed_ms} pv {mv_uci}"
            )
            if rank == 0:
                self._emit(
                    f"info string top_prob={prob:.3f} think_s={decision.think_s:.2f} "
                    f"resign_prob={decision.resign_prob:.3f} elo={pos.self_elo}"
                )

        if go_params.get("infinite"):
            while not self._stop_event.is_set():
                self._stop_event.wait(0.05)
        elif self.options.simulate_think_time:
            sleep_s = safe_sleep_seconds(
                decision.think_s,
                remaining_s=self_clk_live,
                inc_s=float(tc_inc),
                move_overhead_s=float(self.options.move_overhead_ms) / 1000.0,
            )
            rem = sleep_s - (time.monotonic() - t0)
            if rem > 0.0:
                self._stop_event.wait(rem)

        self._emit(f"bestmove {decision.move_uci}")

    def handle_line(self, raw_line: str) -> bool:
        """Process one UCI command line. Returns False on ``quit``."""
        line = raw_line.strip()
        if not line:
            return True
        tokens = line.split()
        cmd = tokens[0]

        if cmd == "uci":
            self._handle_uci()
        elif cmd == "isready":
            self._ensure_engine()
            self._emit("readyok")
        elif cmd == "setoption":
            self._handle_setoption(line)
        elif cmd == "ucinewgame":
            self._cancel_search()
            self._reset_game_state()
        elif cmd == "position":
            self._cancel_search()
            self._board, self._moves = _parse_position_command(tokens)
        elif cmd == "go":
            self._cancel_search()
            self._stop_event.clear()
            go_params = _parse_go_command(tokens)
            if go_params.get("infinite") or self.options.simulate_think_time:
                self._search_thread = threading.Thread(
                    target=self._run_go, args=(go_params,), daemon=True
                )
                self._search_thread.start()
            else:
                self._run_go(go_params)
        elif cmd == "stop":
            self._cancel_search()
        elif cmd == "quit":
            self._cancel_search()
            if self._engine is not None:
                self._engine.close()
                self._engine = None
            return False
        return True

    def run_stdio(self, inp: TextIO | None = None) -> None:
        stream = inp if inp is not None else sys.stdin
        for raw in stream:
            if not self.handle_line(raw):
                break


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Ponder UCI chess engine (pure ONNX Runtime).")
    ap.add_argument("--repo", default=DEFAULT_MODEL_REPO, help="Hugging Face repo ID for ONNX files")
    ap.add_argument("--model", default=DEFAULT_SYS1_FILE, help="System-1 ONNX filename or local path")
    ap.add_argument("--sys2", default="", help="Optional System-2 ONNX filename or local path")
    ap.add_argument("--hpd", default="", help="Optional HPD projector JSON filename or local path")
    ap.add_argument("--stockfish", default="", help="Optional Stockfish 19 binary path for System-2")
    ap.add_argument("--elo", type=int, default=1600, help="Default UCI_Elo")
    ap.add_argument("--temperature", type=float, default=1.0, help="Default move sampling temperature")
    ap.add_argument("--threads", type=int, default=2, help="ONNX Runtime intra-op CPU threads")
    ap.add_argument("--simulate-think-time", action="store_true", help="Sleep for predicted human think time")
    ap.add_argument("--seed", type=int, default=None, help="Optional RNG seed")
    args = ap.parse_args(argv)

    opts = UciOptions(
        uci_elo=args.elo,
        temperature=args.temperature,
        threads=args.threads,
        simulate_think_time=args.simulate_think_time,
        model_repo=args.repo,
        model_file=args.model,
        sys2_file=args.sys2,
        hpd_file=args.hpd,
        stockfish_path=args.stockfish,
    )
    session = PonderUciSession(options=opts, seed=args.seed)
    session.run_stdio()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
