"""Collect Alpaca SIP daily bars as unadjusted `market_prices` records.

Closes and volumes are stored raw. Splits come from Alpaca corporate actions and are checked
against split-adjusted bars; each split starts a new `split_basis`, so no trailing window mixes
bases (spec §14). Every daily close is compared with the last one-minute bar before the close
and differences over 1% are flagged, not corrected. Zero-volume bars, bars off the XNYS
calendar and unfinished sessions are rejected. Raw answers are cached; reruns send no requests.
"""

import json
import os
import sys
import time
from argparse import ArgumentParser
from collections import Counter
from collections.abc import Callable, Iterable
from datetime import UTC, date, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from pydantic import TypeAdapter

from .collect import Issuer
from .contracts import Price, Record
from .timing import ET, calendar, session_close

BASE = "https://data.alpaca.markets"
SOURCE = "alpaca-sip"
PROVIDER = "Alpaca market data v2, feed=sip, timeframe=1Day, adjustment=raw"
BENCHMARK = "SPY"
MINUTE_TOLERANCE = 0.01  # daily close vs last minute bar
JUMP = 0.4  # a raw daily move this large without a split suggests a reused ticker
SPLIT_TOLERANCE = 0.005  # change in raw/adjusted ratio treated as a split (spin-offs ~1%)
DELAY = timedelta(minutes=16)  # the free plan withholds the latest 15 minutes of SIP data
PAUSE = 0.5  # seconds between requests: at most 120 a minute, under the free plan's 200
KEYS = ("APCA_API_KEY_ID", "APCA_API_SECRET_KEY")

type Transport = Callable[[str, dict[str, str]], bytes]
type Bars = dict[str, list[dict[str, Any]]]


class Stopped(RuntimeError):
    """The provider refused or the network failed. Nothing was cached for that request."""


class Flag(Record):
    company: str
    ticker: str
    session: date | None
    action: Literal["rejected", "flagged", "missing"]
    reason: str
    detail: str | None = None


class Split(Record):
    ticker: str
    ex_date: date
    ratio: float
    source: Literal["corporate_actions", "adjusted_bars", "both"]


def now() -> datetime:
    return datetime.now(UTC)


def download(url: str, headers: dict[str, str]) -> bytes:
    request = Request(url, headers={"User-Agent": "research-archive-client/0.1", **headers})
    with urlopen(request, timeout=60) as response:
        body: bytes = response.read()
        return body


def credentials(env_file: Path) -> dict[str, str]:
    """Alpaca headers from the environment or a KEY=VALUE file. Values are never printed."""
    values = {k: os.environ.get(k, "") for k in KEYS}
    if not all(values.values()) and env_file.exists():
        for line in env_file.read_text().splitlines():
            name, _, value = line.partition("=")
            name = name.strip().removeprefix("export ").strip()
            if name in values and not values[name]:
                values[name] = value.strip().strip("'\"")
    if not all(values.values()):
        raise Stopped(f"missing {[k for k, v in values.items() if not v]}; no request was sent")
    return {"APCA-API-KEY-ID": values[KEYS[0]], "APCA-API-SECRET-KEY": values[KEYS[1]]}


class Client:
    """Paged, cached GET requests. Credentials are loaded only when a request is needed."""

    def __init__(
        self,
        cache: Path,
        auth: Callable[[], dict[str, str]],
        transport: Transport = download,
        clock: Callable[[], datetime] = now,
        sleep: Callable[[float], None] = time.sleep,
        pause: float = PAUSE,
    ):
        self.cache, self.auth, self.transport = cache, auth, transport
        self.clock, self.sleep, self.pause = clock, sleep, pause
        self.headers: dict[str, str] | None = None
        self.requests = 0
        self.used: dict[str, dict[str, Any]] = {}  # cache name -> provenance

    def get(self, name: str, path: str, params: dict[str, str]) -> tuple[datetime, list[Any]]:
        """All pages of one request and the time the last page arrived."""
        if not name.replace("_", "").replace("-", "").isalnum():
            raise ValueError(f"unsafe cache name {name}")
        file = self.cache / f"{name}.json"
        if file.exists():
            saved = json.loads(file.read_text())
            if (saved["path"], saved["params"]) != (path, params):
                raise ValueError(f"{file}: cache entry is for another request")
        else:
            saved = self.fetch(path, params)
            self.cache.mkdir(parents=True, exist_ok=True)
            partial = file.with_suffix(".part")
            partial.write_text(json.dumps(saved))
            partial.replace(file)
        self.used[name] = {
            "file": file.name,
            "sha256": sha256(file.read_bytes()).hexdigest(),
            "url": f"{BASE}{path}",
            "params": params,
            "retrieved": saved["retrieved"],
        }
        return datetime.fromisoformat(saved["retrieved"]), saved["pages"]

    def fetch(self, path: str, params: dict[str, str]) -> dict[str, Any]:
        if self.headers is None:
            self.headers = self.auth()
        pages: list[Any] = []
        token: str | None = None
        while True:
            query = params | ({"page_token": token} if token else {})
            body = json.loads(self.request(f"{BASE}{path}?{urlencode(query)}"))
            if not isinstance(body, dict):
                raise Stopped(f"{path}: response is not a JSON object")
            pages.append(body)
            token = body.get("next_page_token")
            if not token:
                break
        return {
            "path": path,
            "params": params,
            "retrieved": self.clock().isoformat(),
            "pages": pages,
        }

    def request(self, url: str) -> bytes:
        assert self.headers is not None
        for attempt in range(4):
            if self.requests:
                self.sleep(self.pause)
            self.requests += 1
            try:
                return self.transport(url, self.headers)
            except HTTPError as error:
                if error.code != 429 or attempt == 3:
                    detail = error.read().decode(errors="replace")[:200]
                    raise Stopped(f"HTTP {error.code} for {url}: {detail}") from None
            except (URLError, TimeoutError, OSError) as error:
                if attempt == 3:
                    raise Stopped(f"network error for {url}: {error}") from None
            self.sleep(60)
        raise AssertionError("unreachable")


def last_complete(end: date, at: datetime) -> date:
    """The latest XNYS session on or before `end` whose close is published on the free plan."""
    market = calendar()
    day: date = market.date_to_session(str(end), direction="previous").date()
    while session_close(day) + DELAY > at:
        day = market.previous_session(str(day)).date()
    return day


def sessions(start: date, end: date) -> list[date]:
    return [d.date() for d in calendar().sessions_in_range(str(start), str(end))]


def daily(
    client: Client, ticker: str, start: date, end: date, adjustment: str
) -> tuple[datetime, Bars]:
    params = {
        "symbols": ticker,
        "timeframe": "1Day",
        "start": str(start),
        "end": str(end),
        "adjustment": adjustment,
        "feed": "sip",
        "limit": "10000",
    }
    retrieved, pages = client.get(
        f"bars_{ticker}_{adjustment}_{start}_{end}", "/v2/stocks/bars", params
    )
    return retrieved, merge(pages)


def merge(pages: Iterable[dict[str, Any]]) -> Bars:
    bars: Bars = {}
    for page in pages:
        for symbol, rows in (page.get("bars") or {}).items():
            bars.setdefault(symbol, []).extend(rows)
    return bars


def minute_closes(client: Client, tickers: list[str], day: date) -> dict[str, float]:
    """Close of each ticker's last one-minute bar before the session close (15:59 ET normally)."""
    at = session_close(day) - timedelta(minutes=1)
    stamp = at.strftime("%Y-%m-%dT%H:%M:%SZ")
    params = {
        "symbols": ",".join(sorted(tickers)),
        "timeframe": "1Min",
        "start": stamp,
        "end": stamp,
        "adjustment": "raw",
        "feed": "sip",
        "limit": "10000",
    }
    _, pages = client.get(f"minute_{day}", "/v2/stocks/bars", params)
    return {s: rows[0]["c"] for s, rows in merge(pages).items() if rows}


def corporate_splits(client: Client, tickers: list[str], start: date, end: date) -> list[Split]:
    params = {
        "symbols": ",".join(sorted(tickers)),
        "types": "forward_split,reverse_split",
        "start": str(start),
        "end": str(end),
        "limit": "1000",
    }
    _, pages = client.get(f"splits_{start}_{end}", "/v1/corporate-actions", params)
    return [
        Split(
            ticker=row["symbol"],
            ex_date=date.fromisoformat(row["ex_date"]),
            ratio=row["new_rate"] / row["old_rate"],
            source="corporate_actions",
        )
        for page in pages
        for kind in ("forward_splits", "reverse_splits")
        for row in (page.get("corporate_actions") or {}).get(kind) or []
    ]


def bar_date(bar: dict[str, Any]) -> date:
    return datetime.fromisoformat(bar["t"]).astimezone(ET).date()


def implied_splits(
    ticker: str, raw: list[dict[str, Any]], adjusted: list[dict[str, Any]]
) -> list[Split]:
    """Sessions where the raw/split-adjusted close ratio steps, with the step as split ratio."""
    adj = {bar_date(b): b["c"] for b in adjusted}
    factors = [(bar_date(b), b["c"] / adj[bar_date(b)]) for b in raw if adj.get(bar_date(b))]
    return [
        Split(ticker=ticker, ex_date=day, ratio=round(before / after, 4), source="adjusted_bars")
        for (_, before), (day, after) in zip(factors, factors[1:], strict=False)
        if abs(before / after - 1) > SPLIT_TOLERANCE
    ]


def reconcile(
    ticker: str, listed: list[Split], implied: list[Split]
) -> tuple[list[Split], list[str]]:
    """Every split either source shows; disagreements are returned as problems."""
    found = {s.ex_date: s for s in implied}
    merged, problems = [], []
    for s in listed:
        other = found.pop(s.ex_date, None)
        if other is None:
            problems.append(f"{s.ex_date} {s.ratio:g}:1 not visible in adjusted bars")
        elif abs(other.ratio / s.ratio - 1) > SPLIT_TOLERANCE:
            problems.append(f"{s.ex_date} ratio {s.ratio:g} vs adjusted bars {other.ratio:g}")
        merged.append(s.model_copy(update={"source": "both" if other else s.source}))
    for s in found.values():
        problems.append(f"{s.ex_date} {s.ratio:g}:1 only in adjusted bars")
        merged.append(s)
    return sorted(merged, key=lambda s: s.ex_date), [f"{ticker} split {p}" for p in problems]


def normalize(
    company: str,
    ticker: str,
    retrieved: datetime,
    bars: list[dict[str, Any]],
    splits: list[Split],
    minutes: dict[date, dict[str, float]],
    expected: list[date],
) -> tuple[list[Price], list[Flag]]:
    """One record per accepted session, and every rejection, missing session and warning."""
    market = calendar()
    prices: list[Price] = []
    flags: list[Flag] = []
    split_days = {s.ex_date for s in splits}
    ratios = {s.ex_date: s.ratio for s in splits}

    def flag(day: date | None, action: str, reason: str, detail: str | None = None) -> None:
        flags.append(
            Flag.model_validate(
                dict(
                    company=company,
                    ticker=ticker,
                    session=day,
                    action=action,
                    reason=reason,
                    detail=detail,
                )
            )
        )

    window = set(expected)
    for bar in bars:
        day = bar_date(bar)
        close, volume = bar["c"], bar["v"]
        if not market.is_session(str(day)):
            flag(day, "rejected", "not_xnys_session")
        elif day not in window:
            flag(day, "rejected", "outside_requested_sessions")
        elif session_close(day) > retrieved:
            flag(day, "rejected", "incomplete_session")
        elif prices and prices[-1].session >= day:
            flag(day, "rejected", "duplicate_or_unordered_bar")
        elif not volume:
            flag(day, "rejected", "zero_volume", f"close {close}")
        elif not close or close <= 0:
            flag(day, "rejected", "nonpositive_close", f"close {close}")
        else:
            basis = sum(d <= day for d in split_days)
            previous = prices[-1] if prices else None
            if previous and day not in split_days and abs(close / previous.close - 1) > JUMP:
                flag(day, "flagged", "jump_without_split", f"{previous.close} -> {close}")
            if previous and day in ratios and abs(previous.close / close / ratios[day] - 1) > JUMP:
                detail = f"{previous.close} -> {close}, ratio {ratios[day]:g}"
                flag(day, "flagged", "split_not_in_raw_prices", detail)
            last = minutes.get(day, {}).get(ticker)
            if last is None:
                flag(day, "flagged", "no_last_minute_bar")
            elif abs(close / last - 1) > MINUTE_TOLERANCE:
                flag(
                    day,
                    "flagged",
                    "close_differs_from_last_minute",
                    f"daily {close} vs minute {last}",
                )
            if float(volume) != int(volume):
                flag(day, "flagged", "fractional_volume", str(volume))
            prices.append(
                Price(
                    company=company,
                    source=SOURCE,
                    source_id=f"bars/1Day/raw/{ticker}/{day}",
                    effective_timestamp=session_close(day),
                    retrieval_timestamp=retrieved,
                    session=day,
                    close=float(close),
                    volume=int(volume) if float(volume) == int(volume) else None,
                    split_basis=f"{company}:raw:{basis}",
                )
            )
    have = {p.session for p in prices}
    for day in expected:
        if day not in have and session_close(day) <= retrieved:
            flag(day, "missing", "missing_session")
    return prices, flags


def longest_gap(expected: list[date], have: set[date]) -> int:
    run = best = 0
    for day in expected:
        run = 0 if day in have else run + 1
        best = max(best, run)
    return best


def collect(
    client: Client, targets: list[tuple[str, str]], start: date, end: date
) -> dict[str, Any]:
    """Prices, flags and a per-ticker summary for (company, ticker) pairs."""
    tickers = [t for _, t in targets]
    expected = sessions(start, end)
    listed = corporate_splits(client, tickers, start, end)
    minutes: dict[date, dict[str, float]] = {}
    for n, day in enumerate(expected):
        minutes[day] = minute_closes(client, tickers, day)
        if n % 250 == 0:
            print(
                f"minute bars: {day} ({n}/{len(expected)}), requests {client.requests}",
                file=sys.stderr,
            )
    prices: list[Price] = []
    flags: list[Flag] = []
    summary: dict[str, Any] = {}
    for company, ticker in targets:
        retrieved, raw = daily(client, ticker, start, end, "raw")
        _, adjusted = daily(client, ticker, start, end, "split")
        rows, adj = raw.get(ticker, []), adjusted.get(ticker, [])
        splits, problems = reconcile(
            ticker, [s for s in listed if s.ticker == ticker], implied_splits(ticker, rows, adj)
        )
        found, issues = normalize(company, ticker, retrieved, rows, splits, minutes, expected)
        issues += [
            Flag(
                company=company,
                ticker=ticker,
                session=None,
                action="flagged",
                reason="split_sources_disagree",
                detail=p,
            )
            for p in problems
        ]
        prices += found
        flags += issues
        have = {p.session for p in found}
        summary[ticker] = {
            "company": company,
            "bars": len(rows),
            "records": len(found),
            "first": str(found[0].session) if found else None,
            "last": str(found[-1].session) if found else None,
            "missing_sessions": [str(f.session) for f in issues if f.action == "missing"],
            "longest_gap": longest_gap(
                [d for d in expected if session_close(d) <= retrieved], have
            ),
            "splits": [s.model_dump(mode="json") for s in splits],
            "flags": dict(Counter(f"{f.action}:{f.reason}" for f in issues)),
        }
    return {"prices": prices, "flags": flags, "summary": summary}


def write(path: Path, rows: Iterable[str]) -> None:
    partial = path.with_suffix(".part")
    partial.write_text("".join(f"{r}\n" for r in rows))
    partial.replace(path)


def targets(universe: Path) -> list[tuple[str, str]]:
    issuers = TypeAdapter(list[Issuer]).validate_json(universe.read_bytes())
    pairs = [(i.company, i.ticker) for i in issuers] + [(BENCHMARK, BENCHMARK)]
    for index in (0, 1):
        counts = Counter(p[index] for p in pairs)
        if repeated := [k for k, v in counts.items() if v > 1]:
            raise ValueError(f"universe repeats {repeated}")
    return pairs


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("universe", type=Path, help="JSON list of company, ticker and cik")
    parser.add_argument("output", type=Path, help="directory for JSON Lines and run.json")
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument("--cache", type=Path, help="raw answers (default: OUTPUT/cache)")
    parser.add_argument("--env", type=Path, default=Path(".env"))
    args = parser.parse_args()
    started = now()
    end = last_complete(args.end, started)
    if end < args.start:
        raise SystemExit(f"no completed session between {args.start} and {args.end}")
    client = Client(args.cache or args.output / "cache", lambda: credentials(args.env))
    result = collect(client, targets(args.universe), args.start, end)
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / "market_prices.jsonl", (p.model_dump_json() for p in result["prices"]))
    write(args.output / "flags.jsonl", (f.model_dump_json() for f in result["flags"]))
    (args.output / "provenance.json").write_text(
        json.dumps(sorted(client.used.values(), key=lambda u: u["file"]), indent=1)
    )
    run = {
        "started": started.isoformat(),
        "universe": str(args.universe),
        "universe_sha256": sha256(args.universe.read_bytes()).hexdigest(),
        "start": str(args.start),
        "requested_end": str(args.end),
        "end": str(end),
        "providers": {SOURCE: PROVIDER},
        "benchmark": BENCHMARK,
        "requests": client.requests,
        "records": len(result["prices"]),
        "flags": dict(Counter(f"{f.action}:{f.reason}" for f in result["flags"])),
        "rules": {
            "close_check": f"every session: daily close vs last 1-minute bar, flag over {MINUTE_TOLERANCE:.0%}",
            "jump_check": f"flag raw moves over {JUMP:.0%} on a non-split session",
            "split_basis": "<company>:raw:<splits with ex-date on or before the session, since start>",
        },
        "tickers": result["summary"],
    }
    (args.output / "run.json").write_text(json.dumps(run, indent=1))
    print(
        f"{len(result['prices'])} records, {len(result['flags'])} flags, {client.requests} requests"
    )


if __name__ == "__main__":
    main()
