from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import time
from typing import Callable, Iterable
import urllib.error
import urllib.request

from ponder.schema import GameRecord

LICHESS_USERS_URL = "https://lichess.org/api/users"
MAX_BATCH_SIZE = 300
DEFAULT_USER_AGENT = "ponder-eval/0.1 (chess research; polite batch lookup)"

TransportFn = Callable[[str, bytes, dict[str, str], float], tuple[int, bytes, dict[str, str]]]


@dataclass(slots=True, frozen=True)
class AccountVerdict:
    username: str
    is_bot: bool
    tos_violation: bool
    disabled: bool
    title: str | None = None
    found: bool = True

    @property
    def flagged(self) -> bool:
        return self.is_bot or self.tos_violation or self.disabled

    def to_dict(self) -> dict:
        return {
            "username": self.username,
            "is_bot": self.is_bot,
            "tos_violation": self.tos_violation,
            "disabled": self.disabled,
            "title": self.title,
            "found": self.found,
        }

    @classmethod
    def from_dict(cls, row: dict) -> AccountVerdict:
        return cls(
            username=str(row["username"]).strip().lower(),
            is_bot=bool(row["is_bot"]),
            tos_violation=bool(row["tos_violation"]),
            disabled=bool(row["disabled"]),
            title=None if row.get("title") is None else str(row["title"]),
            found=bool(row.get("found", True)),
        )


def normalize_username(username: str) -> str:
    return username.strip().lower()


def _default_transport(
    url: str,
    body: bytes,
    headers: dict[str, str],
    timeout_s: float,
) -> tuple[int, bytes, dict[str, str]]:
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return int(resp.status), resp.read(), resp_headers
    except urllib.error.HTTPError as err:
        resp_headers = {k.lower(): v for k, v in err.headers.items()} if err.headers else {}
        payload = err.read() if err.fp is not None else b""
        return int(err.code), payload, resp_headers


def _parse_retry_after(headers: dict[str, str]) -> float | None:
    raw = headers.get("retry-after")
    if raw is None:
        return None
    try:
        val = float(raw.strip())
    except ValueError:
        return None
    return val if val >= 0.0 else None


class LichessBotFilter:
    """Polite batch client and disk cache for verifying Lichess accounts."""

    def __init__(
        self,
        cache_path: str | Path | None = None,
        *,
        endpoint: str = LICHESS_USERS_URL,
        batch_size: int = MAX_BATCH_SIZE,
        min_interval_s: float = 1.0,
        max_retries: int = 5,
        backoff_base_s: float = 2.0,
        timeout_s: float = 20.0,
        user_agent: str = DEFAULT_USER_AGENT,
        transport: TransportFn | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        if not (1 <= batch_size <= MAX_BATCH_SIZE):
            raise ValueError(f"batch_size must be in 1..={MAX_BATCH_SIZE}, got {batch_size}")
        if min_interval_s < 0.0:
            raise ValueError(f"min_interval_s must be non-negative, got {min_interval_s}")
        if max_retries < 0:
            raise ValueError(f"max_retries must be non-negative, got {max_retries}")

        self.cache_path = None if cache_path is None else Path(cache_path)
        self.endpoint = endpoint
        self.batch_size = batch_size
        self.min_interval_s = min_interval_s
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self.timeout_s = timeout_s
        self.user_agent = user_agent
        self._transport = transport if transport is not None else _default_transport
        self._sleep = sleep_fn
        self._clock = clock_fn
        self._last_request_at: float | None = None
        self._cache: dict[str, AccountVerdict] = {}
        self.requests_made: int = 0

        if self.cache_path is not None and self.cache_path.exists():
            self._load_cache()

    def _load_cache(self) -> None:
        assert self.cache_path is not None
        raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"invalid bot filter cache format in {self.cache_path}")
        for key, value in raw.items():
            verdict = AccountVerdict.from_dict(value)
            self._cache[normalize_username(key)] = verdict

    def save_cache(self) -> None:
        if self.cache_path is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.cache_path.with_suffix(self.cache_path.suffix + ".tmp")
        serialized = {k: v.to_dict() for k, v in sorted(self._cache.items())}
        tmp_path.write_text(json.dumps(serialized, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp_path, self.cache_path)

    def _pace(self) -> None:
        if self._last_request_at is None or self.min_interval_s <= 0.0:
            return
        elapsed = self._clock() - self._last_request_at
        wait_s = self.min_interval_s - elapsed
        if wait_s > 0.0:
            self._sleep(wait_s)

    def _fetch_batch(self, usernames: list[str]) -> list[dict]:
        body = ",".join(usernames).encode("utf-8")
        headers = {
            "Accept": "application/json",
            "Content-Type": "text/plain; charset=utf-8",
            "User-Agent": self.user_agent,
        }

        for attempt in range(self.max_retries + 1):
            self._pace()
            self._last_request_at = self._clock()
            self.requests_made += 1
            try:
                status, payload, resp_headers = self._transport(
                    self.endpoint, body, headers, self.timeout_s
                )
            except (urllib.error.URLError, TimeoutError, OSError) as err:
                if attempt >= self.max_retries:
                    raise RuntimeError(
                        f"Lichess user lookup failed after {attempt + 1} attempts: {err}"
                    ) from err
                self._sleep(self.backoff_base_s * (2**attempt))
                continue

            if status == 200:
                parsed = json.loads(payload.decode("utf-8"))
                if not isinstance(parsed, list):
                    raise RuntimeError(f"unexpected Lichess /api/users response type: {type(parsed).__name__}")
                return parsed

            if status == 429 or 500 <= status < 600:
                if attempt >= self.max_retries:
                    raise RuntimeError(
                        f"Lichess /api/users returned HTTP {status} after {attempt + 1} attempts"
                    )
                retry_after = _parse_retry_after(resp_headers)
                if retry_after is not None:
                    delay_s = retry_after
                elif status == 429:
                    delay_s = max(60.0, self.backoff_base_s * (2**attempt))
                else:
                    delay_s = self.backoff_base_s * (2**attempt)
                self._sleep(delay_s)
                continue

            snippet = payload[:200].decode("utf-8", errors="replace")
            raise RuntimeError(f"Lichess /api/users returned HTTP {status}: {snippet}")

        raise RuntimeError("unreachable retry loop termination")

    def lookup(self, usernames: Iterable[str]) -> dict[str, AccountVerdict]:
        ordered_keys: list[str] = []
        seen: set[str] = set()
        for raw in usernames:
            key = normalize_username(raw)
            if key and key not in seen:
                seen.add(key)
                ordered_keys.append(key)

        missing = [k for k in ordered_keys if k not in self._cache]
        if missing:
            for start in range(0, len(missing), self.batch_size):
                chunk = missing[start : start + self.batch_size]
                users = self._fetch_batch(chunk)
                returned: dict[str, dict] = {}
                for item in users:
                    uid = normalize_username(str(item.get("id") or item.get("username") or ""))
                    if uid:
                        returned[uid] = item
                for key in chunk:
                    item = returned.get(key)
                    if item is None:
                        self._cache[key] = AccountVerdict(
                            username=key,
                            is_bot=False,
                            tos_violation=False,
                            disabled=False,
                            title=None,
                            found=False,
                        )
                    else:
                        raw_title = item.get("title")
                        title = None if raw_title is None else str(raw_title)
                        self._cache[key] = AccountVerdict(
                            username=key,
                            is_bot=(title is not None and title.upper() == "BOT"),
                            tos_violation=bool(item.get("tosViolation", False)),
                            disabled=bool(item.get("disabled", False)),
                            title=title,
                            found=True,
                        )
                self.save_cache()

        return {k: self._cache[k] for k in ordered_keys}

    def is_flagged(self, username: str) -> bool:
        key = normalize_username(username)
        if not key:
            return False
        return self.lookup([key])[key].flagged

    def filter_games(
        self,
        games: Iterable[GameRecord],
        *,
        min_elo: int = 2400,
    ) -> tuple[list[GameRecord], dict[str, int]]:
        game_list = list(games)
        to_verify: set[str] = set()
        games_checked = 0
        for game in game_list:
            if max(game.white_elo, game.black_elo) >= min_elo:
                games_checked += 1
                to_verify.add(normalize_username(game.white))
                to_verify.add(normalize_username(game.black))

        verdicts = self.lookup(sorted(to_verify)) if to_verify else {}
        flagged_accounts = {u for u, v in verdicts.items() if v.flagged}

        kept: list[GameRecord] = []
        dropped = 0
        for game in game_list:
            if max(game.white_elo, game.black_elo) >= min_elo:
                w = normalize_username(game.white)
                b = normalize_username(game.black)
                if w in flagged_accounts or b in flagged_accounts:
                    dropped += 1
                    continue
            kept.append(game)

        stats = {
            "games_in": len(game_list),
            "games_checked": games_checked,
            "accounts_checked": len(verdicts),
            "accounts_flagged": len(flagged_accounts),
            "games_dropped_bot_or_tos": dropped,
            "games_kept": len(kept),
        }
        return kept, stats
