from __future__ import annotations

import gzip
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import chess
import pyarrow as pa
import pyarrow.parquet as pq

# Latest training cutoff across all 2026 baseline models (Allie 2.1 and DSC end at 2026-08).
CUTOFF_MONTH = "2026-08"

_MONTH_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")
_PIECE_WEIGHT = {
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}


def check_month(month: str, cutoff: str | None = CUTOFF_MONTH) -> None:
    if not _MONTH_RE.match(month):
        raise ValueError(f"invalid YYYY-MM month: {month!r}")
    if cutoff is not None:
        if not _MONTH_RE.match(cutoff):
            raise ValueError(f"invalid YYYY-MM cutoff: {cutoff!r}")
        if month <= cutoff:
            raise ValueError(f"month {month} is not strictly after cutoff {cutoff}")


def speed_bucket(tc_base: int, tc_inc: int) -> str:
    est = tc_base + 40 * tc_inc
    if est < 180:
        return "bullet"
    if est < 480:
        return "blitz"
    if est < 1500:
        if tc_base == 600 and tc_inc == 0:
            return "rapid_10_0"
        if tc_base == 900 and tc_inc == 10:
            return "rapid_15_10"
        return "rapid_other"
    return "classical"


def coarse_speed(speed: str) -> str:
    return "rapid" if speed.startswith("rapid") else speed


def clock_bucket(rem_s: float, tc_base: int) -> str:
    frac = rem_s / max(tc_base, 1)
    if frac > 0.50:
        return "comfortable"
    if frac > 0.20:
        return "moderate"
    if frac > 0.05:
        return "pressured"
    return "critical"


def think_bucket(think_s: float) -> str:
    if think_s <= 1.0:
        return "0_1s"
    if think_s <= 2.0:
        return "1_2s"
    if think_s <= 4.0:
        return "2_4s"
    if think_s <= 7.0:
        return "4_7s"
    return "gt_7s"


def game_phase(board: chess.Board, ply: int) -> str:
    if ply < 20:
        return "opening"
    npm = 0
    for piece in board.piece_map().values():
        npm += _PIECE_WEIGHT.get(piece.piece_type, 0)
    return "endgame" if npm <= 26 else "middlegame"


def compute_think_times(
    clocks_after: Iterable[float],
    tc_base: int,
    tc_inc: int,
) -> tuple[float, ...]:
    # Lichess clocks do not tick on ply 0/1; subsequent plies spend (prev_self - curr_self + inc).
    clks = tuple(float(c) for c in clocks_after)
    if not clks:
        return ()
    out: list[float] = []
    prev_white = float(tc_base)
    prev_black = float(tc_base)
    for ply, clk in enumerate(clks):
        if ply < 2:
            out.append(0.0)
            if ply == 0:
                prev_white = clk
            else:
                prev_black = clk
            continue
        if ply % 2 == 0:
            spent = max(0.0, prev_white - clk + tc_inc)
            prev_white = clk
        else:
            spent = max(0.0, prev_black - clk + tc_inc)
            prev_black = clk
        out.append(spent)
    return tuple(out)


def outcome_for_mover(result: str, white_to_move: bool) -> int:
    if result == "1-0":
        return 1 if white_to_move else -1
    if result == "0-1":
        return -1 if white_to_move else 1
    if result == "1/2-1/2":
        return 0
    raise ValueError(f"unsupported game result: {result!r}")


@dataclass(slots=True, frozen=True)
class GameRecord:
    game_id: str
    month: str
    white: str
    black: str
    white_elo: int
    black_elo: int
    tc_base: int
    tc_inc: int
    result: str
    termination: str
    moves: tuple[str, ...]
    clocks_after: tuple[float, ...]
    venue: str = "lichess"
    is_verified_human: bool = True

    def __post_init__(self) -> None:
        if self.clocks_after and len(self.clocks_after) != len(self.moves):
            raise ValueError(
                f"clocks_after length {len(self.clocks_after)} != moves length {len(self.moves)}"
            )

    def think_times(self) -> tuple[float, ...]:
        return compute_think_times(self.clocks_after, self.tc_base, self.tc_inc)

    def to_dict(self) -> dict:
        return {
            "game_id": self.game_id,
            "month": self.month,
            "white": self.white,
            "black": self.black,
            "white_elo": self.white_elo,
            "black_elo": self.black_elo,
            "tc_base": self.tc_base,
            "tc_inc": self.tc_inc,
            "result": self.result,
            "termination": self.termination,
            "moves": list(self.moves),
            "clocks_after": list(self.clocks_after),
            "venue": self.venue,
            "is_verified_human": self.is_verified_human,
        }

    @classmethod
    def from_dict(cls, row: dict) -> GameRecord:
        return cls(
            game_id=str(row["game_id"]),
            month=str(row["month"]),
            white=str(row["white"]),
            black=str(row["black"]),
            white_elo=int(row["white_elo"]),
            black_elo=int(row["black_elo"]),
            tc_base=int(row["tc_base"]),
            tc_inc=int(row["tc_inc"]),
            result=str(row["result"]),
            termination=str(row["termination"]),
            moves=tuple(row["moves"]),
            clocks_after=tuple(float(c) for c in row.get("clocks_after", ())),
            venue=str(row.get("venue", "lichess")),
            is_verified_human=bool(row.get("is_verified_human", True)),
        )


@dataclass(slots=True, frozen=True)
class EvalPosition:
    game_id: str
    month: str
    ply: int
    fen: str
    moves_prefix: tuple[str, ...]
    clocks_prefix: tuple[float, ...]
    think_prefix: tuple[float, ...]
    target_move: str
    target_think_s: float | None
    target_resign: bool
    mover_outcome: int
    self_elo: int
    opp_elo: int
    tc_base: int
    tc_inc: int
    self_clock_before: float | None
    opp_clock_before: float | None
    speed: str
    clock_band: str | None
    think_band: str | None
    under_30s: bool | None
    phase: str
    venue: str = "lichess"
    is_verified_human: bool = True

    def validate(self) -> None:
        board = chess.Board()
        for mv in self.moves_prefix:
            move = chess.Move.from_uci(mv)
            if move not in board.legal_moves:
                raise ValueError(f"illegal prefix move {mv} in game {self.game_id}")
            board.push(move)
        if board.fen() != self.fen:
            raise ValueError(f"fen mismatch at ply {self.ply} in game {self.game_id}")
        if self.target_move:
            target = chess.Move.from_uci(self.target_move)
            if target not in board.legal_moves:
                raise ValueError(f"illegal target move {self.target_move} in game {self.game_id}")
        if self.clocks_prefix and len(self.clocks_prefix) != len(self.moves_prefix):
            raise ValueError("clocks_prefix length must match moves_prefix length")
        if self.think_prefix and len(self.think_prefix) != len(self.moves_prefix):
            raise ValueError("think_prefix length must match moves_prefix length")

    @classmethod
    def from_fen(
        cls,
        fen: str | None = None,
        *,
        moves_prefix: tuple[str, ...] | list[str] = (),
        clocks_prefix: tuple[float, ...] | list[float] = (),
        think_prefix: tuple[float, ...] | list[float] = (),
        self_elo: int = 1500,
        opp_elo: int | None = None,
        tc_base: int = 600,
        tc_inc: int = 0,
        self_clock_before: float | None = None,
        opp_clock_before: float | None = None,
        ply: int | None = None,
        game_id: str = "live",
        month: str = "2026-09",
    ) -> "EvalPosition":
        """Construct an EvalPosition for live inference from a FEN and/or UCI move history."""
        moves = tuple(str(m) for m in moves_prefix)
        if fen is None:
            board = chess.Board()
            for uci in moves:
                board.push_uci(uci)
            resolved_fen = board.fen()
        else:
            board = chess.Board(fen)
            resolved_fen = board.fen()

        resolved_ply = int(ply) if ply is not None else (
            len(moves) if moves else max(0, (board.fullmove_number - 1) * 2 + (0 if board.turn == chess.WHITE else 1))
        )
        opp_rating = int(self_elo) if opp_elo is None else int(opp_elo)
        self_clk = float(tc_base) if self_clock_before is None else float(self_clock_before)
        opp_clk = float(tc_base) if opp_clock_before is None else float(opp_clock_before)

        return cls(
            game_id=game_id,
            month=month,
            ply=resolved_ply,
            fen=resolved_fen,
            moves_prefix=moves,
            clocks_prefix=tuple(float(c) for c in clocks_prefix),
            think_prefix=tuple(float(t) for t in think_prefix),
            target_move="",
            target_think_s=None,
            target_resign=False,
            mover_outcome=0,
            self_elo=int(self_elo),
            opp_elo=opp_rating,
            tc_base=int(tc_base),
            tc_inc=int(tc_inc),
            self_clock_before=self_clk,
            opp_clock_before=opp_clk,
            speed=speed_bucket(int(tc_base), int(tc_inc)),
            clock_band=clock_bucket(self_clk, int(tc_base)),
            think_band=None,
            under_30s=bool(self_clk < 30.0),
            phase=game_phase(board, resolved_ply),
        )

    def to_dict(self) -> dict:
        return {
            "game_id": self.game_id,
            "month": self.month,
            "ply": self.ply,
            "fen": self.fen,
            "moves_prefix": list(self.moves_prefix),
            "clocks_prefix": list(self.clocks_prefix),
            "think_prefix": list(self.think_prefix),
            "target_move": self.target_move,
            "target_think_s": self.target_think_s,
            "target_resign": self.target_resign,
            "mover_outcome": self.mover_outcome,
            "self_elo": self.self_elo,
            "opp_elo": self.opp_elo,
            "tc_base": self.tc_base,
            "tc_inc": self.tc_inc,
            "self_clock_before": self.self_clock_before,
            "opp_clock_before": self.opp_clock_before,
            "speed": self.speed,
            "clock_band": self.clock_band,
            "think_band": self.think_band,
            "under_30s": self.under_30s,
            "phase": self.phase,
            "venue": self.venue,
            "is_verified_human": self.is_verified_human,
        }

    @classmethod
    def from_dict(cls, row: dict) -> EvalPosition:
        return cls(
            game_id=str(row["game_id"]),
            month=str(row["month"]),
            ply=int(row["ply"]),
            fen=str(row["fen"]),
            moves_prefix=tuple(row["moves_prefix"]),
            clocks_prefix=tuple(float(c) for c in (row.get("clocks_prefix") or ())),
            think_prefix=tuple(float(t) for t in (row.get("think_prefix") or ())),
            target_move=str(row["target_move"]),
            target_think_s=(
                None if row.get("target_think_s") is None else float(row["target_think_s"])
            ),
            target_resign=bool(row["target_resign"]),
            mover_outcome=int(row["mover_outcome"]),
            self_elo=int(row["self_elo"]),
            opp_elo=int(row["opp_elo"]),
            tc_base=int(row["tc_base"]),
            tc_inc=int(row["tc_inc"]),
            self_clock_before=(
                None if row.get("self_clock_before") is None else float(row["self_clock_before"])
            ),
            opp_clock_before=(
                None if row.get("opp_clock_before") is None else float(row["opp_clock_before"])
            ),
            speed=str(row["speed"]),
            clock_band=row.get("clock_band"),
            think_band=row.get("think_band"),
            under_30s=row.get("under_30s"),
            phase=str(row["phase"]),
            venue=str(row.get("venue", "lichess")),
            is_verified_human=bool(row.get("is_verified_human", True)),
        )


def extract_position(game: GameRecord, ply: int, *, terminal_resign: bool = False) -> EvalPosition:
    if not (0 <= ply <= len(game.moves)):
        raise ValueError(f"ply {ply} out of range for game of length {len(game.moves)}")
    if not terminal_resign and ply == len(game.moves):
        raise ValueError("non-terminal extraction requires ply < len(game.moves)")

    board = chess.Board()
    for mv in game.moves[:ply]:
        board.push_uci(mv)

    white_to_move = board.turn == chess.WHITE
    self_elo = game.white_elo if white_to_move else game.black_elo
    opp_elo = game.black_elo if white_to_move else game.white_elo
    has_clocks = bool(game.clocks_after)
    thinks = game.think_times() if has_clocks else ()

    if has_clocks:
        self_clk = float(game.tc_base)
        opp_clk = float(game.tc_base)
        for i in range(ply):
            if (i % 2 == 0) == white_to_move:
                self_clk = game.clocks_after[i]
            else:
                opp_clk = game.clocks_after[i]
        clk_band = clock_bucket(self_clk, game.tc_base)
        under_30 = self_clk < 30.0
        target_think = None if terminal_resign else thinks[ply]
        t_band = None if target_think is None else think_bucket(target_think)
    else:
        self_clk = None
        opp_clk = None
        clk_band = None
        under_30 = None
        target_think = None
        t_band = None

    return EvalPosition(
        game_id=game.game_id,
        month=game.month,
        ply=ply,
        fen=board.fen(),
        moves_prefix=game.moves[:ply],
        clocks_prefix=game.clocks_after[:ply] if has_clocks else (),
        think_prefix=thinks[:ply] if has_clocks else (),
        target_move="" if terminal_resign else game.moves[ply],
        target_think_s=target_think,
        target_resign=terminal_resign,
        mover_outcome=outcome_for_mover(game.result, white_to_move),
        self_elo=self_elo,
        opp_elo=opp_elo,
        tc_base=game.tc_base,
        tc_inc=game.tc_inc,
        self_clock_before=self_clk,
        opp_clock_before=opp_clk,
        speed=speed_bucket(game.tc_base, game.tc_inc),
        clock_band=clk_band,
        think_band=t_band,
        under_30s=under_30,
        phase=game_phase(board, ply),
        venue=game.venue,
        is_verified_human=game.is_verified_human,
    )


@dataclass(slots=True, frozen=True)
class Prediction:
    move_probs: dict[str, float]
    # (win, draw, loss) probabilities from side to move's perspective.
    wdl: tuple[float, float, float] | None = None
    think_s: float | None = None
    resign_prob: float | None = None


_EVAL_ARROW_SCHEMA = pa.schema(
    [
        ("game_id", pa.string()),
        ("month", pa.string()),
        ("ply", pa.int32()),
        ("fen", pa.string()),
        ("moves_prefix", pa.list_(pa.string())),
        ("clocks_prefix", pa.list_(pa.float32())),
        ("think_prefix", pa.list_(pa.float32())),
        ("target_move", pa.string()),
        ("target_think_s", pa.float32()),
        ("target_resign", pa.bool_()),
        ("mover_outcome", pa.int8()),
        ("self_elo", pa.int32()),
        ("opp_elo", pa.int32()),
        ("tc_base", pa.int32()),
        ("tc_inc", pa.int32()),
        ("self_clock_before", pa.float32()),
        ("opp_clock_before", pa.float32()),
        ("speed", pa.string()),
        ("clock_band", pa.string()),
        ("think_band", pa.string()),
        ("under_30s", pa.bool_()),
        ("phase", pa.string()),
        ("venue", pa.string()),
        ("is_verified_human", pa.bool_()),
    ]
)


def write_positions_parquet(
    positions: Iterable[EvalPosition],
    path: str | Path,
    *,
    cutoff: str | None = CUTOFF_MONTH,
) -> int:
    rows = []
    for pos in positions:
        check_month(pos.month, cutoff)
        rows.append(pos.to_dict())
    table = pa.Table.from_pylist(rows, schema=_EVAL_ARROW_SCHEMA)
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, dest, compression="zstd")
    return len(rows)


def read_positions_parquet(
    path: str | Path,
    *,
    cutoff: str | None = CUTOFF_MONTH,
) -> list[EvalPosition]:
    table = pq.read_table(path)
    out: list[EvalPosition] = []
    for row in table.to_pylist():
        check_month(row["month"], cutoff)
        out.append(EvalPosition.from_dict(row))
    return out


def write_games_jsonl_gz(games: Iterable[GameRecord], path: str | Path) -> int:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with gzip.open(dest, "wt", encoding="utf-8") as fh:
        for game in games:
            fh.write(json.dumps(game.to_dict(), separators=(",", ":")) + "\n")
            count += 1
    return count


def read_games_jsonl_gz(path: str | Path) -> list[GameRecord]:
    out: list[GameRecord] = []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                out.append(GameRecord.from_dict(json.loads(line)))
    return out
