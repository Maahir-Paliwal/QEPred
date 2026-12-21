import json
from datetime import timedelta

from qepred.avcollect import fetch, uncached
from qepred.collect import Issuer
from tests.test_alphavantage import T0, Clock, Fake, client


def issuers(*tickers: str) -> list[Issuer]:
    return [Issuer(company=f"cik-{i + 1}", ticker=t, cik=i + 1) for i, t in enumerate(tickers)]


def test_fetch_finishes_whole_companies_within_budget(tmp_path):
    fake = Fake()
    c = client(tmp_path, fake, limit=5)
    c.fetch("EARNINGS", "AAA")  # one answer already cached
    pending, stop = fetch(c, issuers("AAA", "BBB", "CCC"), {})
    assert pending == ["CCC"] and stop is not None and "CCC" in stop
    assert c.budget.remaining() == 1  # 1 + 1 + 2 used; CCC needs 2, so none is started
    assert c.cached("EARNINGS", "CCC") is None


def test_fetch_records_rejected_symbols_and_continues(tmp_path):
    bad = json.dumps({"Error Message": "Invalid API call"}).encode()
    c = client(tmp_path, Fake({"BAD": bad}))
    failed: dict[str, str] = {}
    pending, stop = fetch(c, issuers("BAD", "GOOD"), failed)
    assert list(failed) == ["BAD"] and pending == [] and stop is None
    assert c.cached("EARNINGS", "GOOD") is not None
    fetch(c, issuers("BAD"), failed)
    assert len(c.budget.used()) == 3  # a recorded failure is not retried


def test_offline_run_lists_companies_without_answers_as_pending(tmp_path):
    c = client(tmp_path, Fake())
    fetch(c, issuers("AAA"), {})
    c.fetch("EARNINGS", "BBB")  # half a company
    assert uncached(c, issuers("AAA", "BBB", "CCC", "BAD"), {"BAD": "rejected"}) == ["BBB", "CCC"]


def test_next_day_run_resumes_after_cached_companies(tmp_path):
    clock, fake = Clock(), Fake()
    c = client(tmp_path, fake, clock=clock, limit=4)
    assert fetch(c, issuers("AAA", "BBB", "CCC"), {})[0] == ["CCC"]
    clock.at = T0 + timedelta(hours=24, seconds=1)
    later = client(tmp_path, fake, clock=clock, limit=4)
    assert fetch(later, issuers("AAA", "BBB", "CCC"), {}) == ([], None)
    assert len(fake.urls) == 6 and all("CCC" in u for u in fake.urls[4:])
