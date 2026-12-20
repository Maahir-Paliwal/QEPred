import json

from qepred.avcollect import fetch
from qepred.collect import Issuer
from tests.test_alphavantage import Fake, client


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
