import json
from datetime import UTC, date, datetime
from io import BytesIO
from urllib.error import HTTPError

import pytest

from qepred.archive import Archive
from qepred.prices import (
    PROVIDER,
    SOURCE,
    Client,
    Split,
    Stopped,
    collect,
    credentials,
    last_complete,
    normalize,
    reconcile,
)
from tests.fixtures import alpaca

TARGETS = [("co-1", "FAKE"), ("SPY", "SPY")]


def client(tmp_path, transport=alpaca.respond):
    return Client(
        tmp_path / "cache",
        lambda: {"APCA-API-KEY-ID": "id", "APCA-API-SECRET-KEY": "secret"},
        transport,
        clock=lambda: alpaca.RETRIEVED,
        sleep=lambda _: None,
    )


def run(tmp_path, transport=alpaca.respond):
    c = client(tmp_path, transport)
    return c, collect(c, TARGETS, alpaca.START, alpaca.END)


def test_split_basis_changes_at_each_split_and_problems_are_kept(tmp_path):
    _, result = run(tmp_path)
    fake = {p.session: p for p in result["prices"] if p.company == "co-1"}
    assert sorted(fake) == [date(2020, 8, d) for d in (24, 25, 28, 31)] + [
        date(2020, 9, d) for d in (1, 2, 3)
    ]
    assert {d: p.split_basis for d, p in fake.items() if d.month == 8} == {
        date(2020, 8, 24): "co-1:raw:0",
        date(2020, 8, 25): "co-1:raw:0",
        date(2020, 8, 28): "co-1:raw:0",
        date(2020, 8, 31): "co-1:raw:1",
    }
    assert fake[date(2020, 8, 28)].close == 104.0  # raw, never adjusted
    assert fake[date(2020, 8, 31)].effective_timestamp == datetime(2020, 8, 31, 20, tzinfo=UTC)
    reasons = {(f.session, f.action, f.reason) for f in result["flags"] if f.ticker == "FAKE"}
    assert reasons == {
        (date(2020, 8, 26), "missing", "missing_session"),
        (date(2020, 8, 27), "rejected", "zero_volume"),
        (date(2020, 8, 27), "missing", "missing_session"),
        (date(2020, 8, 29), "rejected", "not_xnys_session"),
        (date(2020, 9, 1), "flagged", "close_differs_from_last_minute"),
        (date(2020, 9, 2), "flagged", "jump_without_split"),
        (date(2020, 9, 4), "rejected", "incomplete_session"),
    }
    summary = result["summary"]["FAKE"]
    assert summary["splits"] == [
        {"ticker": "FAKE", "ex_date": "2020-08-31", "ratio": 4.0, "source": "both"}
    ]
    assert summary["longest_gap"] == 2
    spy = [p for p in result["prices"] if p.company == "SPY"]
    assert len(spy) == 9 and {p.split_basis for p in spy} == {"SPY:raw:0"}  # both pages
    assert not [f for f in result["flags"] if f.ticker == "SPY" and f.action != "rejected"]


def test_cached_answers_send_no_requests(tmp_path):
    first, result = run(tmp_path)
    assert first.requests > 0

    def refuse(url, headers):
        raise AssertionError("request sent")

    again, repeat = run(tmp_path, refuse)
    assert again.requests == 0 and again.headers is None
    assert repeat["prices"] == result["prices"] and repeat["flags"] == result["flags"]
    assert all("secret" not in json.dumps(u) for u in again.used.values())


def test_archive_accepts_collected_prices(tmp_path):
    _, result = run(tmp_path / "raw")
    folder = tmp_path / "archive"
    folder.mkdir()
    info = dict(
        schema_version="v0.1",
        snapshot_id="prices-fixture",
        providers={SOURCE: PROVIDER, "fake": "1"},
        universe_method="fixture",
        survivorship_notes="fixture",
        benchmark="SPY",
    )
    (folder / "snapshot.json").write_text(json.dumps(info))
    company = dict(
        company="co-1",
        source="fake",
        source_id="co-1",
        effective_timestamp="2020-01-01T00:00Z",
        retrieval_timestamp="2020-01-01T00:00Z",
        ticker="FAKE",
        sector="fictional",
        megacap=False,
    )
    (folder / "companies.jsonl").write_text(json.dumps(company) + "\n")
    for table in (
        "earnings_events",
        "consensus_snapshots",
        "quarterly_financials",
        "news_articles",
        "news_retrievals",
    ):
        (folder / f"{table}.jsonl").write_text("")
    lines = "".join(p.model_dump_json() + "\n" for p in result["prices"])
    (folder / "market_prices.jsonl").write_text(lines)
    db = Archive(folder)
    assert db.counts["market_prices"] == len(result["prices"]) == 16
    assert db.prices["SPY", date(2020, 8, 26)][0].close == 300.0


def test_split_sources_disagreeing_are_reported():
    listed = [Split(ticker="X", ex_date=date(2021, 1, 4), ratio=2.0, source="corporate_actions")]
    implied = [Split(ticker="X", ex_date=date(2022, 1, 3), ratio=3.0, source="adjusted_bars")]
    merged, problems = reconcile("X", listed, implied)
    assert [s.ex_date for s in merged] == [date(2021, 1, 4), date(2022, 1, 3)]
    assert len(problems) == 2


def test_last_complete_session_waits_for_the_free_plan_delay():
    assert last_complete(date(2026, 12, 21), datetime(2026, 12, 21, 7, 53, tzinfo=UTC)) == date(
        2026, 12, 18
    )
    assert last_complete(date(2020, 9, 4), datetime(2020, 9, 4, 20, 10, tzinfo=UTC)) == date(
        2020, 9, 3
    )
    assert last_complete(date(2020, 9, 6), datetime(2020, 9, 4, 20, 20, tzinfo=UTC)) == date(
        2020, 9, 4
    )


def test_provider_errors_stop_without_caching(tmp_path):
    def forbidden(url, headers):
        raise HTTPError(url, 403, "Forbidden", {}, BytesIO(b"subscription does not permit"))  # type: ignore[arg-type]

    with pytest.raises(Stopped, match="HTTP 403"):
        run(tmp_path, forbidden)
    assert not (tmp_path / "cache").exists()


def test_missing_credentials_stop_before_any_request(tmp_path, monkeypatch):
    for key in ("APCA_API_KEY_ID", "APCA_API_SECRET_KEY"):
        monkeypatch.delenv(key, raising=False)
    (tmp_path / ".env").write_text("APCA_API_KEY_ID=id\n")
    with pytest.raises(Stopped, match="APCA_API_SECRET_KEY"):
        credentials(tmp_path / ".env")


def test_listed_split_without_a_raw_price_step_is_flagged():
    bars = [alpaca.bar(date(2020, 8, d), 100.0 + d, 10) for d in (27, 28, 31)]
    reverse = Split(ticker="X", ex_date=date(2020, 8, 31), ratio=0.5, source="corporate_actions")
    sessions = [date(2020, 8, d) for d in (27, 28, 31)]
    retrieved = datetime(2020, 9, 1, tzinfo=UTC)
    prices, flags = normalize("co-x", "X", retrieved, bars, [reverse], {}, sessions)
    assert [p.split_basis for p in prices] == ["co-x:raw:0", "co-x:raw:0", "co-x:raw:1"]
    assert [f.reason for f in flags if f.session == date(2020, 8, 31)] == [
        "split_not_in_raw_prices",
        "no_last_minute_bar",
    ]
