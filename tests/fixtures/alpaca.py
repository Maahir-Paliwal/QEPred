"""Fictional Alpaca answers for one company (FAKE, 4:1 split on 2020-08-31) and SPY."""

import json
from datetime import date, datetime, timedelta
from typing import Any
from urllib.parse import parse_qs, urlparse

from qepred.timing import ET, session_close

START, END = date(2020, 8, 24), date(2020, 9, 4)
SPLIT = date(2020, 8, 31)
# session -> (raw close, raw volume); 08-26 is absent, 08-29 is a Saturday
FAKE = {
    date(2020, 8, 24): (100.0, 1000),
    date(2020, 8, 25): (101.0, 1100),
    date(2020, 8, 27): (102.0, 0),  # zero-volume filler
    date(2020, 8, 28): (104.0, 1200),
    date(2020, 8, 29): (104.0, 5),  # not a session
    date(2020, 8, 31): (26.0, 4800),  # first post-split session
    date(2020, 9, 1): (26.5, 4000),  # last minute bar is 25.0: over 1% apart
    date(2020, 9, 2): (50.0, 4100),  # an unexplained jump
    date(2020, 9, 3): (50.5, 4200),
    date(2020, 9, 4): (51.0, 4300),  # unfinished when retrieved
}
RETRIEVED = datetime(2020, 9, 4, 14, tzinfo=ET)  # before that close


def stamp(day: date) -> str:
    return datetime(day.year, day.month, day.day, tzinfo=ET).isoformat()


def bar(day: date, close: float, volume: int) -> dict[str, Any]:
    return {"t": stamp(day), "o": close, "h": close, "l": close, "c": close, "v": volume}


def daily(symbol: str, adjustment: str) -> list[dict[str, Any]]:
    if symbol == "SPY":
        days = [d for d in FAKE if d != date(2020, 8, 29)] + [date(2020, 8, 26)]
        return [bar(d, 300.0, 10) for d in sorted(days)]
    factor = 4 if adjustment == "split" else 1
    return [bar(d, c / factor if d < SPLIT else c, v) for d, (c, v) in FAKE.items()]


def minute(day: date) -> dict[str, list[dict[str, Any]]]:
    at = session_close(day) - timedelta(minutes=1)
    close = 25.0 if day == date(2020, 9, 1) else FAKE.get(day, (0.0, 0))[0]
    found = {"SPY": [{"t": at.isoformat(), "c": 300.0, "v": 1}]}
    if close:
        found["FAKE"] = [{"t": at.isoformat(), "c": close, "v": 1}]
    return found


def respond(url: str, headers: dict[str, str]) -> bytes:
    """Answer like Alpaca, paging SPY daily bars in two parts."""
    assert headers["APCA-API-KEY-ID"] == "id"
    parsed = urlparse(url)
    query = {k: v[0] for k, v in parse_qs(parsed.query).items()}
    assert query.get("feed", "sip") == "sip"
    if parsed.path == "/v1/corporate-actions":
        split = {"symbol": "FAKE", "ex_date": str(SPLIT), "new_rate": 4, "old_rate": 1}
        body: dict[str, Any] = {"corporate_actions": {"forward_splits": [split]}}
    elif query["timeframe"] == "1Min":
        body = {"bars": minute(datetime.fromisoformat(query["start"]).astimezone(ET).date())}
    else:
        rows = daily(query["symbols"], query["adjustment"])
        if query["symbols"] == "SPY" and "page_token" not in query:
            body = {"bars": {"SPY": rows[:4]}, "next_page_token": "more"}
        elif query["symbols"] == "SPY":
            body = {"bars": {"SPY": rows[4:]}, "next_page_token": None}
        else:
            body = {"bars": {query["symbols"]: rows}, "next_page_token": None}
    return json.dumps(body).encode()
