import json
from datetime import UTC, datetime, timedelta
from urllib.error import HTTPError

import pytest

from qepred.alphavantage import Budget, Client, Stopped, SymbolError, api_key

T0 = datetime(2026, 12, 20, 19, 30, tzinfo=UTC)
KEY = "SECRETKEY123"


class Clock:
    def __init__(self) -> None:
        self.at = T0

    def __call__(self) -> datetime:
        return self.at


def answer(function: str, symbol: str) -> bytes:
    field = "estimates" if function == "EARNINGS_ESTIMATES" else "quarterlyEarnings"
    return json.dumps({"symbol": symbol, field: []}).encode()


class Fake:
    def __init__(self, replies: dict[str, bytes] | None = None):
        self.urls: list[str] = []
        self.replies = replies or {}

    def __call__(self, url: str) -> bytes:
        self.urls.append(url)
        function = url.split("function=")[1].split("&")[0]
        symbol = url.split("symbol=")[1].split("&")[0]
        return self.replies.get(symbol, answer(function, symbol))


def client(tmp_path, get, clock=None, limit=25, key=KEY):
    budget = Budget(tmp_path / "budget.json", limit, clock or Clock())
    return Client(tmp_path / "cache", budget, key, pause=1, get=get, sleep=lambda s: None)


def test_budget_is_a_trailing_window_shared_across_runs(tmp_path):
    clock = Clock()
    path = tmp_path / "budget.json"
    path.write_text(json.dumps({"requests": [T0.isoformat()] * 12, "note": "kept"}))
    budget = Budget(path, 25, clock)
    assert budget.remaining() == 13
    for _ in range(13):
        budget.spend()
    with pytest.raises(Stopped, match="next request allowed"):
        Budget(path, 25, clock).spend()  # a new run sees the same ledger
    assert budget.next_free() == T0 + timedelta(hours=24)
    clock.at = T0 + timedelta(hours=24, seconds=1)
    assert budget.remaining() == 25
    assert json.loads(path.read_text())["note"] == "kept"


def test_cache_avoids_requests_and_records_retrieval(tmp_path):
    fake = Fake()
    c = client(tmp_path, fake)
    first = c.fetch("EARNINGS", "KO")
    again = client(tmp_path, fake).fetch("EARNINGS", "KO")
    assert len(fake.urls) == 1 and again == first and first.retrieved == T0
    saved = (tmp_path / "cache" / "EARNINGS_KO.json").read_text()
    assert KEY not in saved and KEY in fake.urls[0]
    assert len(c.budget.used()) == 1


@pytest.mark.parametrize("name", ["Information", "Note"])
def test_refusal_stops_without_caching_or_leaking_key(tmp_path, name):
    reply = json.dumps({name: f"limit reached for apikey={KEY}"}).encode()
    c = client(tmp_path, Fake({"KO": reply}))
    with pytest.raises(Stopped) as raised:
        c.fetch("EARNINGS", "KO")
    assert KEY not in str(raised.value)
    assert c.cached("EARNINGS", "KO") is None
    assert len(c.budget.used()) == 1  # the refused request was sent, so it counts


def test_http_throttle_stops(tmp_path):
    def get(url: str) -> bytes:
        raise HTTPError(url, 429, "too many", None, None)  # type: ignore[arg-type]

    with pytest.raises(Stopped, match="HTTP 429") as raised:
        client(tmp_path, get).fetch("EARNINGS", "KO")
    assert KEY not in str(raised.value)


def test_missing_key_sends_and_counts_nothing(tmp_path):
    fake = Fake()
    c = client(tmp_path, fake, key="")
    with pytest.raises(Stopped, match="not set"):
        c.fetch("EARNINGS", "KO")
    assert fake.urls == [] and c.budget.used() == []


def test_symbol_errors_and_malformed_answers_are_not_cached(tmp_path):
    replies = {
        "BAD": json.dumps({"Error Message": "Invalid API call"}).encode(),
        "ODD": json.dumps({"symbol": "OTHER", "quarterlyEarnings": []}).encode(),
        "TXT": b"<html>",
    }
    c = client(tmp_path, Fake(replies))
    for symbol in replies:
        with pytest.raises(SymbolError):
            c.fetch("EARNINGS", symbol)
        assert c.cached("EARNINGS", symbol) is None
    assert c.fetch("EARNINGS", "NEW").body["symbol"] == "NEW"


def test_api_key_reads_env_file_without_environment(tmp_path, monkeypatch):
    monkeypatch.delenv("ALPHAVANTAGE_API_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_text("OTHER=1\nexport ALPHAVANTAGE_API_KEY='abc'\n")
    assert api_key(env) == "abc"
    assert api_key(tmp_path / "missing") == ""
