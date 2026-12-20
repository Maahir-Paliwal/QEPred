"""Budgeted, cached access to Alpha Vantage quarterly estimates and reported EPS."""

import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

URL = "https://www.alphavantage.co/query"
FIELDS = {"EARNINGS_ESTIMATES": "estimates", "EARNINGS": "quarterlyEarnings"}
DAILY_LIMIT = 25  # free tier
WINDOW = timedelta(hours=24)  # a trailing window is safe whatever the provider's reset time
REFUSALS = ("Information", "Note")  # throttling or premium-only answers, sent with HTTP 200


class Stopped(RuntimeError):
    """The request budget is spent, the provider refused or the network failed. Rerun later."""


class SymbolError(ValueError):
    """The provider rejected this symbol or sent an unusable answer. Nothing was cached."""


def now() -> datetime:
    return datetime.now(UTC)


class Budget:
    """Request times in a JSON file. Each request is recorded before it is sent."""

    def __init__(self, path: Path, limit: int = DAILY_LIMIT, clock: Callable[[], datetime] = now):
        if not 0 < limit <= DAILY_LIMIT:
            raise ValueError(f"limit must be 1–{DAILY_LIMIT}")
        self.path, self.limit, self.clock = path, limit, clock

    def used(self) -> list[datetime]:
        if not self.path.exists():
            return []
        stamps = [datetime.fromisoformat(s) for s in json.loads(self.path.read_text())["requests"]]
        if any(s.tzinfo is None for s in stamps):
            raise ValueError(f"{self.path}: request times need a UTC offset")
        return stamps

    def remaining(self) -> int:
        start = self.clock() - WINDOW
        return max(0, self.limit - sum(s > start for s in self.used()))

    def next_free(self) -> datetime | None:
        """When one more request becomes available, if none is now."""
        if self.remaining():
            return None
        recent = sorted(s for s in self.used() if s > self.clock() - WINDOW)
        return recent[len(recent) - self.limit] + WINDOW

    def spend(self) -> None:
        if not self.remaining():
            raise Stopped(f"request budget spent; next request allowed at {self.next_free()}")
        saved = json.loads(self.path.read_text()) if self.path.exists() else {}
        saved["requests"] = [s.isoformat() for s in [*self.used(), self.clock()]]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        partial = self.path.with_suffix(".part")
        partial.write_text(json.dumps(saved, indent=0))
        partial.replace(self.path)


@dataclass(frozen=True)
class Response:
    function: str
    symbol: str
    retrieved: datetime
    body: dict[str, Any]

    @property
    def source_id(self) -> str:
        return f"{self.function}/{self.symbol}/{self.retrieved:%Y-%m-%dT%H:%M:%SZ}"


def download(url: str) -> bytes:
    with urlopen(
        Request(url, headers={"User-Agent": "research-archive-client/0.1"}), timeout=30
    ) as r:
        body: bytes = r.read()
        return body


def api_key(env_file: Path) -> str:
    """The key from the environment or a KEY=VALUE file, or "" if absent. Never printed."""
    key = os.environ.get("ALPHAVANTAGE_API_KEY", "")
    if not key and env_file.exists():
        for line in env_file.read_text().splitlines():
            name, _, value = line.partition("=")
            if name.strip().removeprefix("export ").strip() == "ALPHAVANTAGE_API_KEY":
                key = value.strip().strip("'\"")
    return key


def cache_path(cache: Path, function: str, symbol: str) -> Path:
    if function not in FIELDS or not symbol.replace(".", "").replace("-", "").isalnum():
        raise ValueError(f"unsupported request {function} {symbol}")
    return cache / f"{function}_{symbol}.json"


def cached(cache: Path, function: str, symbol: str) -> Response | None:
    """A cached answer, read without a key or budget, or None if it was never fetched."""
    path = cache_path(cache, function, symbol)
    if not path.exists():
        return None
    saved = json.loads(path.read_text())
    if (saved["function"], saved["symbol"]) != (function, symbol):
        raise ValueError(f"{path}: cache entry is for another request")
    return Response(function, symbol, datetime.fromisoformat(saved["retrieved"]), saved["body"])


class Client:
    """Serial requests with a pause. Cached answers never use the budget."""

    def __init__(
        self,
        cache: Path,
        budget: Budget,
        key: str,
        pause: float = 15,
        get: Callable[[str], bytes] = download,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if pause < 1:
            raise ValueError("pause must be at least one second")
        self.cache, self.budget, self.key, self.pause = cache, budget, key, pause
        self.get, self.sleep = get, sleep
        self.requests = 0

    def path(self, function: str, symbol: str) -> Path:
        return cache_path(self.cache, function, symbol)

    def cached(self, function: str, symbol: str) -> Response | None:
        return cached(self.cache, function, symbol)

    def clean(self, text: str) -> str:
        return text.replace(self.key, "<key>") if self.key else text

    def fetch(self, function: str, symbol: str) -> Response:
        if found := self.cached(function, symbol):
            return found
        if not self.key:
            raise Stopped("ALPHAVANTAGE_API_KEY is not set; no request was sent")
        if self.requests:
            self.sleep(self.pause)
        self.budget.spend()
        self.requests += 1
        url = f"{URL}?{urlencode({'function': function, 'symbol': symbol, 'apikey': self.key})}"
        try:
            raw = self.get(url)
        except HTTPError as error:
            raise Stopped(self.clean(f"HTTP {error.code} for {function} {symbol}")) from None
        except (URLError, TimeoutError, OSError) as error:
            raise Stopped(self.clean(f"network error for {function} {symbol}: {error}")) from None
        retrieved = self.budget.clock()
        body = self.check(function, symbol, raw)
        saved = {
            "function": function,
            "symbol": symbol,
            "retrieved": retrieved.isoformat(),
            "url": f"{URL}?function={function}&symbol={symbol}",  # the key is left out
            "body": body,
        }
        self.cache.mkdir(parents=True, exist_ok=True)
        path = self.path(function, symbol)
        partial = path.with_suffix(".part")
        partial.write_text(json.dumps(saved))
        partial.replace(path)
        return Response(function, symbol, retrieved, body)

    def check(self, function: str, symbol: str, raw: bytes) -> dict[str, Any]:
        """Refusals stop the run. Only a well-formed answer, possibly empty, is returned."""
        try:
            body = json.loads(raw)
        except ValueError:
            raise SymbolError(f"{function} {symbol}: response is not JSON") from None
        if not isinstance(body, dict):
            raise SymbolError(f"{function} {symbol}: response is not a JSON object")
        for name in REFUSALS:
            if name in body:
                raise Stopped(self.clean(f"provider refused {function} {symbol}: {body[name]}"))
        if "Error Message" in body:
            raise SymbolError(self.clean(f"{function} {symbol}: {body['Error Message']}"))
        if body and (
            body.get("symbol") != symbol or not isinstance(body.get(FIELDS[function]), list)
        ):
            raise SymbolError(f"{function} {symbol}: unexpected response fields {sorted(body)}")
        return body
