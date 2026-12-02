"""Native Lichess Bot API runner for Ponder ONNX models (adaptive & fixed-Elo, multi-account).

Uses Python stdlib HTTPS NDJSON streaming (zero extra HTTP dependencies) and shares a
single thread-safe PonderEngine across all active games and configured bot accounts.
"""

from __future__ import annotations

import argparse
import http.server
import json
import logging
import os
import re
import signal
import socketserver
import threading
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import chess
import numpy as np

from ponder.engine import (
    DEFAULT_MODEL_REPO,
    DEFAULT_SYS1_FILE,
    PonderEngine,
    parse_horizon_flags,
    safe_sleep_seconds,
)
from ponder.schema import EvalPosition

LICHESS_BASE_URL = "https://lichess.org"
log = logging.getLogger("ponder.bot")

_ELO_CMD_RE = re.compile(r"^\s*!elo\s+(\d{3,4})\s*$", re.IGNORECASE)


def parse_elo_command(text: str, *, min_elo: int = 600, max_elo: int = 2800) -> int | None:
    """Parse an in-game ``!elo <rating>`` chat override command, clamped to [min_elo, max_elo]."""
    m = _ELO_CMD_RE.match(text or "")
    if not m:
        return None
    val = int(m.group(1))
    return max(min_elo, min(max_elo, val))


@dataclass
class BotAccountConfig:
    """Per-account settings for one Lichess BOT handle."""

    token: str
    mode: str = "adaptive"  # "adaptive" | "adaptive_casual" | "fixed"
    target_elo: int = 1600
    min_elo: int = 600
    max_elo: int = 2800
    allow_rated: bool = True
    allow_casual: bool = True
    allow_variants: tuple[str, ...] = ("standard",)
    allow_speeds: tuple[str, ...] = ("bullet", "blitz", "rapid", "classical")
    accept_bots: bool = True
    max_concurrent_games: int = 4
    temperature: float = 1.0
    top_p: float = 0.95
    simulate_think_time: bool = True
    move_overhead_s: float = 1.2
    max_sleep_s: float = 35.0
    allow_resign: bool = True
    resign_threshold: float = 0.70
    resign_consecutive_plies: int = 2
    resign_min_ply: int = 24
    allow_elo_chat_override: bool = True
    bot_max_strength: bool = True
    auto_challenge_bots: bool = False
    max_bot_games: int = 1
    auto_challenge_rated: bool = True
    auto_challenge_interval_s: float = 60.0
    auto_challenge_timeout_s: float = 25.0
    auto_challenge_cooldown_s: float = 1800.0
    auto_challenge_elo_window: int = 500
    auto_challenge_tcs: tuple[tuple[str, int, int], ...] = (
        ("bullet", 120, 1),
        ("blitz", 180, 0),
        ("blitz", 180, 2),
        ("bullet", 60, 1),
        ("blitz", 300, 0),
        ("blitz", 300, 3),
        ("rapid", 600, 0),
    )
    greeting: str = ""

    def __post_init__(self) -> None:
        if self.mode not in ("adaptive", "adaptive_casual", "fixed"):
            raise ValueError(f"unsupported bot mode {self.mode!r}; use adaptive, adaptive_casual, or fixed")
        self.target_elo = max(400, min(2800, int(self.target_elo)))
        self.min_elo = max(400, min(2800, int(self.min_elo)))
        self.max_elo = max(self.min_elo, min(2800, int(self.max_elo)))
        self.max_bot_games = max(1, int(self.max_bot_games))


def resolve_game_elos(
    cfg: BotAccountConfig,
    *,
    challenger_elo: int | None,
    bot_elo: int | None,
    is_rated: bool,
    chat_override_elo: int | None = None,
    opponent_is_bot: bool = False,
) -> tuple[int, int]:
    """Resolve (self_elo, opp_elo) conditioned into Ponder for a Lichess game."""
    opp = int(challenger_elo) if challenger_elo is not None else cfg.target_elo
    opp = max(cfg.min_elo, min(cfg.max_elo, opp))

    if chat_override_elo is not None and cfg.allow_elo_chat_override and cfg.mode != "fixed":
        self_elo = max(cfg.min_elo, min(cfg.max_elo, int(chat_override_elo)))
        return self_elo, opp

    if opponent_is_bot and cfg.bot_max_strength:
        return cfg.max_elo, max(opp, cfg.max_elo)

    if cfg.mode == "fixed":
        return max(cfg.min_elo, min(cfg.max_elo, cfg.target_elo)), opp
    if cfg.mode == "adaptive_casual" and is_rated:
        own = int(bot_elo) if bot_elo is not None else cfg.target_elo
        return max(cfg.min_elo, min(cfg.max_elo, own)), opp
    # adaptive (or adaptive_casual in casual games)
    return opp, opp


def select_bot_opponent(
    online_bots: list[dict[str, Any]],
    *,
    self_id: str,
    speed: str,
    target_elo: int,
    elo_window: int = 500,
    cooldowns: dict[str, float] | None = None,
    now: float = 0.0,
    rng: np.random.Generator | None = None,
) -> tuple[str, int] | None:
    """Pick a random online BOT opponent within our fair rating band, respecting per-bot cooldowns."""
    self_key = self_id.lower()
    cd = cooldowns or {}
    strict: list[tuple[str, int]] = []
    wide: list[tuple[str, int]] = []
    for bot in online_bots:
        if str(bot.get("title") or "").upper() != "BOT":
            continue
        if bot.get("disabled") or bot.get("tosViolation"):
            continue
        uid = str(bot.get("id") or bot.get("username") or "").strip()
        uname = str(bot.get("username") or uid).strip()
        if not uid or uid.lower() == self_key:
            continue
        if cd.get(uid.lower(), 0.0) > now:
            continue
        perf = (bot.get("perfs") or {}).get(speed) or {}
        rating = perf.get("rating")
        if rating is None:
            continue
        r = int(rating)
        if r < 1600 or r > 2850:
            continue
        diff = abs(r - int(target_elo))
        if diff <= elo_window:
            strict.append((uname, r))
        elif diff <= elo_window + 250:
            wide.append((uname, r))

    pool = strict if strict else wide
    if not pool:
        return None
    gen = rng if rng is not None else np.random.default_rng()
    chosen_name, chosen_rating = pool[int(gen.integers(0, len(pool)))]
    return chosen_name, chosen_rating


def evaluate_challenge(
    cfg: BotAccountConfig,
    challenge: dict[str, Any],
    *,
    active_games: int,
) -> tuple[bool, str | None]:
    """Decide whether to accept a Lichess challenge. Returns (accept, decline_reason)."""
    if active_games >= cfg.max_concurrent_games:
        return False, "later"
    variant = str((challenge.get("variant") or {}).get("key", "standard"))
    if variant not in cfg.allow_variants:
        return False, "variant"
    speed = str(challenge.get("speed", ""))
    if speed and speed not in cfg.allow_speeds:
        return False, "timeControl"
    rated = bool(challenge.get("rated", False))
    if rated and not cfg.allow_rated:
        return False, "casual"
    if not rated and not cfg.allow_casual:
        return False, "rated"
    challenger = challenge.get("challenger") or {}
    if challenger.get("title") == "BOT" and not cfg.accept_bots:
        return False, "noBot"
    return True, None


class LichessApiClient:
    """Minimal stdlib HTTP client for Lichess's official Bot API."""

    def __init__(self, token: str, *, base_url: str = LICHESS_BASE_URL) -> None:
        self.token = token.strip()
        self.base_url = base_url.rstrip("/")

    def _headers(self, *, accept: str = "application/json") -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.token}",
            "Accept": accept,
            "User-Agent": "Ponder-Lichess-Bot/0.1",
        }

    def get_account(self) -> dict[str, Any]:
        req = urllib.request.Request(f"{self.base_url}/api/account", headers=self._headers())
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def get_online_bots(self, nb: int = 60) -> list[dict[str, Any]]:
        url = f"{self.base_url}/api/bot/online?nb={max(1, int(nb))}"
        req = urllib.request.Request(url, headers=self._headers(accept="application/x-ndjson"))
        bots: list[dict[str, Any]] = []
        with urllib.request.urlopen(req, timeout=15) as resp:
            for raw in resp:
                text = raw.decode("utf-8", errors="replace").strip()
                if not text:
                    continue
                try:
                    obj = json.loads(text)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    bots.append(obj)
        return bots

    def post(self, path: str, data: dict[str, str] | None = None) -> tuple[int, str]:
        url = f"{self.base_url}{path}"
        body = urllib.parse.urlencode(data).encode("utf-8") if data else b""
        headers = self._headers()
        if data:
            headers["Content-Type"] = "application/x-www-form-urlencoded"
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                return int(resp.status), resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            msg = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
            return int(exc.code), msg

    def stream_ndjson(self, path: str, stop_event: threading.Event) -> Iterator[dict[str, Any]]:
        url = f"{self.base_url}{path}"
        req = urllib.request.Request(url, headers=self._headers(accept="application/x-ndjson"))
        with urllib.request.urlopen(req, timeout=90) as resp:
            while not stop_event.is_set():
                raw = resp.readline()
                if not raw:
                    break
                text = raw.decode("utf-8", errors="replace").strip()
                if not text:
                    continue
                try:
                    yield json.loads(text)
                except json.JSONDecodeError:
                    continue


@dataclass
class GameClockTracker:
    """Reconstructs move-by-move clocks_prefix and think_prefix from Lichess gameState updates."""

    tc_base: int
    tc_inc: int
    clocks_prefix: list[float] = field(default_factory=list)
    think_prefix: list[float] = field(default_factory=list)
    _prev_w_s: float | None = None
    _prev_b_s: float | None = None
    _ply_seen: int = 0

    def update(self, moves: list[str], wtime_ms: int | None, btime_ms: int | None) -> tuple[float, float]:
        w_s = float(self.tc_base) if wtime_ms is None else max(0.0, float(wtime_ms) / 1000.0)
        b_s = float(self.tc_base) if btime_ms is None else max(0.0, float(btime_ms) / 1000.0)
        n_moves = len(moves)

        if self._prev_w_s is None or self._prev_b_s is None:
            # First snapshot (either start of game or mid-game reconnect)
            self.clocks_prefix = [w_s if i % 2 == 0 else b_s for i in range(n_moves)]
            self.think_prefix = [0.0] * n_moves
        elif n_moves == self._ply_seen + 1:
            # One new half-move played since previous state
            moved_by_white = (n_moves % 2) == 1
            if moved_by_white:
                spent = max(0.0, self._prev_w_s + self.tc_inc - w_s)
                self.clocks_prefix.append(w_s)
            else:
                spent = max(0.0, self._prev_b_s + self.tc_inc - b_s)
                self.clocks_prefix.append(b_s)
            self.think_prefix.append(spent)
        elif n_moves > self._ply_seen:
            # Multiple plies elapsed between snapshots; pad conservatively
            delta = n_moves - self._ply_seen
            for i in range(self._ply_seen, n_moves):
                self.clocks_prefix.append(w_s if i % 2 == 0 else b_s)
                self.think_prefix.append(0.0 if delta > 1 else 0.0)

        self._prev_w_s = w_s
        self._prev_b_s = b_s
        self._ply_seen = n_moves
        return w_s, b_s


class LichessBotRunner:
    """Runs one or more Lichess BOT accounts on top of a shared PonderEngine."""

    def __init__(
        self,
        engine: PonderEngine,
        accounts: list[BotAccountConfig],
        *,
        base_url: str = LICHESS_BASE_URL,
        health_port: int | None = None,
        seed: int | None = None,
    ) -> None:
        if not accounts:
            raise ValueError("at least one BotAccountConfig is required")
        self.engine = engine
        self.accounts = accounts
        self.base_url = base_url
        self.health_port = health_port
        self._rng = np.random.default_rng(seed)
        self.stop_event = threading.Event()
        self._started_at = time.time()
        self._stats_lock = threading.Lock()
        self._active_games: dict[str, set[str]] = {}
        self._active_bot_games: dict[str, set[str]] = {}
        self._last_bot_game_end: dict[str, float] = {}
        self._outbound_challenge_id: dict[str, str | None] = {}
        self._outbound_declined: dict[str, threading.Event] = {}
        self._account_ids: dict[int, str] = {}
        self._games_finished = 0
        self._moves_played = 0
        self._bot_usernames: list[str] = []

    def status_payload(self) -> dict[str, Any]:
        with self._stats_lock:
            active_total = sum(len(s) for s in self._active_games.values())
            active_bots = sum(len(s) for s in self._active_bot_games.values())
            return {
                "status": "ok",
                "engine": self.engine.name,
                "bots": list(self._bot_usernames),
                "active_games": active_total,
                "active_bot_games": active_bots,
                "games_finished": self._games_finished,
                "moves_played": self._moves_played,
                "uptime_s": round(time.time() - self._started_at, 1),
            }

    def _start_health_server(self) -> socketserver.TCPServer | None:
        if self.health_port is None or self.health_port <= 0:
            return None
        runner = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                body = json.dumps(runner.status_payload(), indent=2).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:
                return

        socketserver.TCPServer.allow_reuse_address = True
        httpd = socketserver.TCPServer(("0.0.0.0", int(self.health_port)), _Handler)
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        log.info("Health server listening on port %d", self.health_port)
        return httpd

    def _play_game(self, api: LichessApiClient, cfg: BotAccountConfig, bot_id: str, game_id: str) -> None:
        log.info("[%s] Starting game stream %s", bot_id, game_id)
        bot_is_white: bool | None = None
        opponent_is_bot = False
        is_rated = False
        challenger_elo: int | None = None
        bot_elo: int | None = None
        chat_override_elo: int | None = None
        initial_fen = "startpos"
        tracker: GameClockTracker | None = None
        consec_resign = 0
        greeted = False
        last_acted_ply = -1

        game_over = False
        stream_backoff = 2.0
        reconnects = 0

        try:
            while not self.stop_event.is_set() and not game_over:
                try:
                    for event in api.stream_ndjson(f"/api/bot/game/stream/{game_id}", self.stop_event):
                        stream_backoff = 2.0
                        etype = event.get("type")
                        if etype == "chatLine":
                            if event.get("username", "").lower() != bot_id.lower() and tracker is not None:
                                override = parse_elo_command(
                                    str(event.get("text", "")),
                                    min_elo=cfg.min_elo,
                                    max_elo=cfg.max_elo,
                                )
                                if override is not None and len(tracker.clocks_prefix) < 4 and cfg.allow_elo_chat_override:
                                    chat_override_elo = override
                                    api.post(
                                        f"/api/bot/game/{game_id}/chat",
                                        {"room": "player", "text": f"Target Elo set to {override} for this game."},
                                    )
                            continue

                        if etype == "gameFull":
                            white = event.get("white") or {}
                            black = event.get("black") or {}
                            bot_is_white = str(white.get("id", "")).lower() == bot_id.lower()
                            is_rated = bool(event.get("rated", False))
                            if bot_is_white:
                                bot_elo = white.get("rating")
                                challenger_elo = black.get("rating")
                                opponent_is_bot = str(black.get("title") or "").upper() == "BOT"
                            else:
                                bot_elo = black.get("rating")
                                challenger_elo = white.get("rating")
                                opponent_is_bot = str(white.get("title") or "").upper() == "BOT"
                            if opponent_is_bot:
                                with self._stats_lock:
                                    self._active_bot_games.setdefault(bot_id, set()).add(game_id)
                            clock = event.get("clock") or {}
                            tc_base = max(10, int(round(int(clock.get("initial", 600000)) / 1000.0)))
                            tc_inc = max(0, int(round(int(clock.get("increment", 0)) / 1000.0)))
                            initial_fen = str(event.get("initialFen", "startpos"))
                            if tracker is None:
                                tracker = GameClockTracker(tc_base=tc_base, tc_inc=tc_inc)
                            state = event.get("state") or {}
                            if not greeted:
                                greeted = True
                                self_elo, _ = resolve_game_elos(
                                    cfg,
                                    challenger_elo=challenger_elo,
                                    bot_elo=bot_elo,
                                    is_rated=is_rated,
                                    chat_override_elo=chat_override_elo,
                                    opponent_is_bot=opponent_is_bot,
                                )
                                show_override = cfg.mode != "fixed" and cfg.allow_elo_chat_override and not (opponent_is_bot and cfg.bot_max_strength)
                                msg = cfg.greeting or (
                                    f"Playing as Ponder ({self.engine.name}) conditioned at ~{self_elo} Elo. "
                                    f"{'Send !elo <rating> before move 2 to override.' if show_override else ''}"
                                ).strip()
                                if msg:
                                    api.post(f"/api/bot/game/{game_id}/chat", {"room": "player", "text": msg})
                        elif etype == "gameState":
                            state = event
                        else:
                            continue

                        status = str(state.get("status", "started"))
                        if status not in ("created", "started"):
                            log.info("[%s] Game %s ended (%s)", bot_id, game_id, status)
                            game_over = True
                            break

                        if bot_is_white is None or tracker is None:
                            continue

                        moves_str = str(state.get("moves", "")).strip()
                        moves = moves_str.split() if moves_str else []
                        w_s, b_s = tracker.update(moves, state.get("wtime"), state.get("btime"))

                        board = chess.Board() if initial_fen == "startpos" else chess.Board(initial_fen)
                        for mv in moves:
                            board.push_uci(mv)

                        my_turn = (board.turn == chess.WHITE) == bot_is_white
                        if not my_turn or board.is_game_over() or len(moves) == last_acted_ply:
                            continue
                        last_acted_ply = len(moves)

                        self_elo, opp_elo = resolve_game_elos(
                            cfg,
                            challenger_elo=challenger_elo,
                            bot_elo=bot_elo,
                            is_rated=is_rated,
                            chat_override_elo=chat_override_elo,
                            opponent_is_bot=opponent_is_bot,
                        )
                        self_clk = w_s if bot_is_white else b_s
                        opp_clk = b_s if bot_is_white else w_s

                        pos = EvalPosition.from_fen(
                            board.fen(),
                            moves_prefix=tuple(moves) if initial_fen == "startpos" else (),
                            clocks_prefix=tuple(tracker.clocks_prefix) if initial_fen == "startpos" else (),
                            think_prefix=tuple(tracker.think_prefix) if initial_fen == "startpos" else (),
                            self_elo=self_elo,
                            opp_elo=opp_elo,
                            tc_base=tracker.tc_base,
                            tc_inc=tracker.tc_inc,
                            self_clock_before=self_clk,
                            opp_clock_before=opp_clk,
                        )

                        max_bot_mode = opponent_is_bot and cfg.bot_max_strength
                        t0 = time.monotonic()
                        decision = self.engine.select_move(
                            pos,
                            temperature=0.0 if max_bot_mode else cfg.temperature,
                            top_p=cfg.top_p,
                            rng=self._rng,
                        )

                        if cfg.allow_resign and len(moves) >= cfg.resign_min_ply and decision.resign_prob >= cfg.resign_threshold:
                            consec_resign += 1
                        else:
                            consec_resign = 0

                        if cfg.allow_resign and consec_resign >= cfg.resign_consecutive_plies:
                            log.info(
                                "[%s] Resigning %s at ply %d (resign_prob=%.2f)",
                                bot_id,
                                game_id,
                                len(moves),
                                decision.resign_prob,
                            )
                            api.post(f"/api/bot/game/{game_id}/resign")
                            game_over = True
                            break

                        if cfg.simulate_think_time and not max_bot_mode and len(moves) >= 2:
                            sleep_s = safe_sleep_seconds(
                                decision.think_s,
                                remaining_s=self_clk,
                                inc_s=float(tracker.tc_inc),
                                move_overhead_s=cfg.move_overhead_s,
                                max_sleep_s=cfg.max_sleep_s,
                            )
                            rem = sleep_s - (time.monotonic() - t0)
                            if rem > 0.0:
                                self.stop_event.wait(rem)
                                if self.stop_event.is_set():
                                    game_over = True
                                    break

                        code, resp_text = api.post(f"/api/bot/game/{game_id}/move/{decision.move_uci}")
                        if code >= 400:
                            log.warning("[%s] Move %s rejected on %s (HTTP %d): %s", bot_id, decision.move_uci, game_id, code, resp_text)
                        else:
                            with self._stats_lock:
                                self._moves_played += 1
                except (OSError, urllib.error.URLError) as exc:
                    if self.stop_event.is_set():
                        break
                    reconnects += 1
                    if reconnects > 6:
                        log.warning("[%s] Game stream %s lost after retries (%s)", bot_id, game_id, exc)
                        break
                    log.warning("[%s] Game stream %s dropped (%s); reconnecting in %.1fs", bot_id, game_id, exc, stream_backoff)
                    self.stop_event.wait(stream_backoff)
                    stream_backoff = min(20.0, stream_backoff * 2.0)
                    continue
                if not game_over and not self.stop_event.is_set():
                    reconnects += 1
                    if reconnects > 6:
                        break
                    log.info("[%s] Game stream %s closed while active; reconnecting in %.1fs", bot_id, game_id, stream_backoff)
                    self.stop_event.wait(stream_backoff)
                    stream_backoff = min(20.0, stream_backoff * 2.0)
        except (ValueError, RuntimeError) as exc:
            log.exception("[%s] Error in game %s: %s", bot_id, game_id, exc)
        finally:
            with self._stats_lock:
                self._active_games.setdefault(bot_id, set()).discard(game_id)
                bot_set = self._active_bot_games.setdefault(bot_id, set())
                was_bot_game = game_id in bot_set or opponent_is_bot
                bot_set.discard(game_id)
                if was_bot_game:
                    self._last_bot_game_end[bot_id] = time.monotonic()
                self._games_finished += 1

    def _auto_challenge_loop(self, acct_idx: int, cfg: BotAccountConfig) -> None:
        api = LichessApiClient(cfg.token, base_url=self.base_url)
        cooldowns: dict[str, float] = {}
        tc_idx = 0
        cached_perfs: dict[str, Any] = {}
        last_acct_fetch = 0.0

        # Wait briefly for account loop to connect and identify bot_id.
        if self.stop_event.wait(15.0):
            return

        while not self.stop_event.is_set():
            with self._stats_lock:
                bot_id = self._account_ids.get(acct_idx)
            if not bot_id:
                self.stop_event.wait(3.0)
                continue

            with self._stats_lock:
                n_active = len(self._active_games.get(bot_id, set()))
                n_bot = len(self._active_bot_games.get(bot_id, set()))
                last_end = self._last_bot_game_end.get(bot_id, 0.0)

            if n_bot >= cfg.max_bot_games or n_active >= cfg.max_concurrent_games:
                self.stop_event.wait(5.0)
                continue

            since_end = time.monotonic() - last_end
            if last_end > 0.0 and since_end < cfg.auto_challenge_interval_s:
                self.stop_event.wait(min(5.0, cfg.auto_challenge_interval_s - since_end))
                continue

            try:
                now = time.monotonic()
                if now - last_acct_fetch > 600.0 or not cached_perfs:
                    acct = api.get_account()
                    cached_perfs = dict(acct.get("perfs") or {})
                    last_acct_fetch = now

                speed, limit_s, inc_s = cfg.auto_challenge_tcs[tc_idx % len(cfg.auto_challenge_tcs)]
                tc_idx += 1
                perf = cached_perfs.get(speed) or {}
                own_games = int(perf.get("games", 0))
                target_elo = int(perf["rating"]) if own_games >= 5 and perf.get("rating") else 2350

                online = api.get_online_bots(nb=200)
                pick = select_bot_opponent(
                    online,
                    self_id=bot_id,
                    speed=speed,
                    target_elo=target_elo,
                    elo_window=cfg.auto_challenge_elo_window,
                    cooldowns=cooldowns,
                    now=now,
                    rng=self._rng,
                )
                if pick is None:
                    self.stop_event.wait(30.0)
                    continue

                opp_name, opp_rating = pick
                cooldowns[opp_name.lower()] = now + cfg.auto_challenge_cooldown_s

                # Re-check bot slot right before posting to avoid races with inbound bot challenges.
                with self._stats_lock:
                    if len(self._active_bot_games.get(bot_id, set())) >= cfg.max_bot_games:
                        continue
                    declined_ev = self._outbound_declined.setdefault(bot_id, threading.Event())
                    declined_ev.clear()

                log.info(
                    "[%s] Auto-challenging BOT %s (%d %s, %d+%d %s)",
                    bot_id,
                    opp_name,
                    opp_rating,
                    speed,
                    limit_s // 60,
                    inc_s,
                    "rated" if cfg.auto_challenge_rated else "casual",
                )
                code, body = api.post(
                    f"/api/challenge/{urllib.parse.quote(opp_name)}",
                    {
                        "rated": "true" if cfg.auto_challenge_rated else "false",
                        "clock.limit": str(limit_s),
                        "clock.increment": str(inc_s),
                        "variant": "standard",
                        "color": "random",
                    },
                )
                if code == 429:
                    log.warning("[%s] Auto-challenge rate-limited (HTTP 429); backing off 120s", bot_id)
                    self.stop_event.wait(120.0)
                    continue
                if code >= 400:
                    log.info("[%s] Outbound challenge to %s failed (HTTP %d): %s", bot_id, opp_name, code, body[:160])
                    self.stop_event.wait(10.0)
                    continue

                ch_id = ""
                try:
                    ch_obj = json.loads(body)
                    ch_id = str((ch_obj.get("challenge") or ch_obj).get("id") or "")
                except json.JSONDecodeError:
                    ch_id = ""

                with self._stats_lock:
                    self._outbound_challenge_id[bot_id] = ch_id or None

                deadline = time.monotonic() + cfg.auto_challenge_timeout_s
                accepted = False
                while not self.stop_event.is_set() and time.monotonic() < deadline:
                    with self._stats_lock:
                        if len(self._active_bot_games.get(bot_id, set())) >= cfg.max_bot_games:
                            accepted = True
                            break
                        if self._outbound_challenge_id.get(bot_id) is None:
                            break
                    if declined_ev.is_set():
                        break
                    self.stop_event.wait(1.0)

                with self._stats_lock:
                    pending_id = self._outbound_challenge_id.get(bot_id)
                    self._outbound_challenge_id[bot_id] = None

                if not accepted and pending_id:
                    log.info("[%s] Canceling unanswered outbound challenge %s to %s", bot_id, pending_id, opp_name)
                    api.post(f"/api/challenge/{pending_id}/cancel")
                    self.stop_event.wait(8.0)
                elif not accepted:
                    self.stop_event.wait(4.0)
            except Exception as exc:
                log.warning("[%s] Auto-challenge error (%s); retrying in 30s", bot_id, exc)
                self.stop_event.wait(30.0)

    def _run_account_loop(self, acct_idx: int, cfg: BotAccountConfig) -> None:
        api = LichessApiClient(cfg.token, base_url=self.base_url)
        backoff = 2.0
        bot_id = "unknown"

        while not self.stop_event.is_set():
            try:
                acct = api.get_account()
                bot_id = str(acct.get("id") or acct.get("username") or "ponder")
                title = acct.get("title")
                if title != "BOT":
                    log.warning(
                        "[%s] Account title is %r (not 'BOT'). Upgrade via POST /api/bot/account/upgrade first.",
                        bot_id,
                        title,
                    )
                with self._stats_lock:
                    self._account_ids[acct_idx] = bot_id
                    if bot_id not in self._bot_usernames:
                        self._bot_usernames.append(bot_id)
                    self._active_games.setdefault(bot_id, set())
                    self._active_bot_games.setdefault(bot_id, set())

                log.info("[%s] Connected event stream (mode=%s)", bot_id, cfg.mode)
                backoff = 2.0
                for event in api.stream_ndjson("/api/stream/event", self.stop_event):
                    etype = event.get("type")
                    if etype == "challenge":
                        ch = event.get("challenge") or {}
                        ch_id = str(ch.get("id", ""))
                        if not ch_id:
                            continue
                        challenger = ch.get("challenger") or {}
                        if str(challenger.get("id") or "").lower() == bot_id.lower():
                            # Ignore our own outbound challenge echoed on the event stream.
                            continue
                        with self._stats_lock:
                            n_active = len(self._active_games.get(bot_id, set()))
                        accept, reason = evaluate_challenge(cfg, ch, active_games=n_active)
                        if accept:
                            log.info("[%s] Accepting challenge %s", bot_id, ch_id)
                            api.post(f"/api/challenge/{ch_id}/accept")
                            if str(challenger.get("title") or "").upper() == "BOT":
                                with self._stats_lock:
                                    out_id = self._outbound_challenge_id.get(bot_id)
                                    self._outbound_challenge_id[bot_id] = None
                                if out_id:
                                    api.post(f"/api/challenge/{out_id}/cancel")
                        else:
                            log.info("[%s] Declining challenge %s (%s)", bot_id, ch_id, reason)
                            api.post(f"/api/challenge/{ch_id}/decline", {"reason": reason or "generic"})
                    elif etype in ("challengeDeclined", "challengeCanceled"):
                        ch = event.get("challenge") or {}
                        ch_id = str(ch.get("id", ""))
                        with self._stats_lock:
                            if ch_id and self._outbound_challenge_id.get(bot_id) == ch_id:
                                self._outbound_challenge_id[bot_id] = None
                                ev = self._outbound_declined.get(bot_id)
                                if ev is not None:
                                    ev.set()
                    elif etype == "gameStart":
                        g = event.get("game") or {}
                        game_id = str(g.get("gameId") or g.get("id") or "")
                        if not game_id:
                            continue
                        with self._stats_lock:
                            active = self._active_games.setdefault(bot_id, set())
                            if game_id in active:
                                continue
                            active.add(game_id)
                            if self._outbound_challenge_id.get(bot_id) == game_id:
                                self._outbound_challenge_id[bot_id] = None
                                self._active_bot_games.setdefault(bot_id, set()).add(game_id)
                        t = threading.Thread(
                            target=self._play_game,
                            args=(api, cfg, bot_id, game_id),
                            daemon=True,
                        )
                        t.start()
            except Exception as exc:
                log.warning("[%s] Event stream disconnected (%s); reconnecting in %.1fs", bot_id, exc, backoff)
                self.stop_event.wait(backoff)
                backoff = min(60.0, backoff * 2.0)

    def run_forever(self) -> None:
        httpd = self._start_health_server()
        threads: list[threading.Thread] = []
        for idx, cfg in enumerate(self.accounts):
            threads.append(threading.Thread(target=self._run_account_loop, args=(idx, cfg), daemon=True))
            if cfg.auto_challenge_bots:
                threads.append(threading.Thread(target=self._auto_challenge_loop, args=(idx, cfg), daemon=True))
        for t in threads:
            t.start()
        try:
            while not self.stop_event.is_set():
                time.sleep(0.5)
        finally:
            self.stop_event.set()
            if httpd is not None:
                httpd.shutdown()
            for t in threads:
                t.join(timeout=3.0)
            self.engine.close()


def load_bot_config_file(path: str | Path) -> tuple[dict[str, Any], list[BotAccountConfig]]:
    """Load engine settings + 1..N bot accounts from a TOML or JSON config file."""
    p = Path(path)
    raw = p.read_bytes()
    data = tomllib.loads(raw.decode("utf-8")) if p.suffix.lower() == ".toml" else json.loads(raw.decode("utf-8"))
    engine_cfg = dict(data.get("engine") or {})
    accounts: list[BotAccountConfig] = []
    for entry in data.get("bots") or []:
        item = dict(entry)
        tok = str(item.get("token", ""))
        tok_env = item.pop("token_env", None)
        if not tok and tok_env:
            tok = os.environ.get(str(tok_env), "")
        if not tok:
            raise ValueError(f"Bot entry missing 'token' or populated 'token_env' ({tok_env!r})")
        item["token"] = tok
        if "allow_variants" in item:
            item["allow_variants"] = tuple(item["allow_variants"])
        if "allow_speeds" in item:
            item["allow_speeds"] = tuple(item["allow_speeds"])
        if "auto_challenge_tcs" in item:
            item["auto_challenge_tcs"] = tuple((str(s), int(lim), int(inc)) for s, lim, inc in item["auto_challenge_tcs"])
        accounts.append(BotAccountConfig(**item))
    return engine_cfg, accounts


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    ap = argparse.ArgumentParser(description="Run Ponder as one or more Lichess BOT accounts.")
    ap.add_argument("--config", default=None, help="Optional TOML or JSON multi-bot config file")
    ap.add_argument("--token", default=None, help="Lichess BOT API token (or set LICHESS_BOT_TOKEN)")
    ap.add_argument("--mode", default="adaptive", choices=["adaptive", "adaptive_casual", "fixed"])
    ap.add_argument("--elo", type=int, default=1600, help="Target Elo for fixed mode / fallback")
    ap.add_argument("--min-elo", type=int, default=600, help="Minimum conditioned Elo clamp")
    ap.add_argument("--max-elo", type=int, default=2800, help="Maximum conditioned Elo clamp")
    ap.add_argument("--max-games", type=int, default=4, help="Maximum concurrent Lichess games")
    ap.add_argument("--no-bots", action="store_true", help="Decline challenges from other BOT accounts")
    ap.add_argument(
        "--auto-challenge-bots",
        action="store_true",
        help="Politely challenge online BOT accounts whenever active bot games < --max-bot-games",
    )
    ap.add_argument("--max-bot-games", type=int, default=1, help="Max concurrent bot games for auto-challenging")
    ap.add_argument("--repo", default=DEFAULT_MODEL_REPO, help="HF model repo ID")
    ap.add_argument("--model", default=DEFAULT_SYS1_FILE, help="System-1 ONNX file or local path")
    ap.add_argument("--sys2", default="", help="Optional System-2 ONNX file or local path")
    ap.add_argument("--hpd", default="", help="Optional HPD JSON file or local path")
    ap.add_argument("--stockfish", default="", help="Optional Stockfish 19 binary path")
    ap.add_argument("--horizons", default="1,1,1,0", help="4 comma-separated horizon flags")
    ap.add_argument("--threads", type=int, default=2, help="ONNX Runtime intra-op CPU threads")
    ap.add_argument(
        "--tactical-beta",
        type=float,
        default=0.020,
        help="Max CPL penalty per centipawn at 2800 Elo (0 disables; ramps from --tactical-floor)",
    )
    ap.add_argument("--tactical-floor", type=int, default=2000, help="Elo below which tactical CPL filtering is off")
    ap.add_argument("--no-think-sleep", action="store_true", help="Disable human think-time pacing")
    ap.add_argument("--health-port", type=int, default=int(os.environ.get("PORT", "0")), help="Optional HTTP status port (e.g. 7860)")
    args = ap.parse_args(argv)

    if args.config:
        eng_cfg, accounts = load_bot_config_file(args.config)
    else:
        token = args.token or os.environ.get("LICHESS_BOT_TOKEN", "")
        if not token:
            ap.error("Provide --config, --token, or set LICHESS_BOT_TOKEN")
        eng_cfg = {}
        accounts = [
            BotAccountConfig(
                token=token,
                mode=args.mode,
                target_elo=args.elo,
                min_elo=args.min_elo,
                max_elo=args.max_elo,
                max_concurrent_games=args.max_games,
                accept_bots=not args.no_bots,
                auto_challenge_bots=args.auto_challenge_bots,
                max_bot_games=args.max_bot_games,
                simulate_think_time=not args.no_think_sleep,
            )
        ]

    engine = PonderEngine.from_onnx(
        repo_id=str(eng_cfg.get("repo", args.repo)),
        sys1_file=str(eng_cfg.get("model", args.model)),
        sys2_file=str(eng_cfg.get("sys2", args.sys2)) or None,
        hpd_file=str(eng_cfg.get("hpd", args.hpd)) or None,
        stockfish_path=str(eng_cfg.get("stockfish", args.stockfish)) or None,
        keep_horizons=parse_horizon_flags(str(eng_cfg.get("horizons", args.horizons))),
        threads=int(eng_cfg.get("threads", args.threads)),
        elo_tactical_floor=int(eng_cfg.get("tactical_floor", args.tactical_floor)),
        elo_tactical_max_beta=float(eng_cfg.get("tactical_beta", args.tactical_beta)),
    )
    runner = LichessBotRunner(
        engine,
        accounts,
        health_port=args.health_port if args.health_port > 0 else None,
    )

    def _handle_sig(_signum: int, _frame: Any) -> None:
        runner.stop_event.set()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)
    runner.run_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
