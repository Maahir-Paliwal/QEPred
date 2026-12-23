"""Offline archive assembly from fictional collector outputs."""

import json
from datetime import UTC, date, datetime, timedelta

import pytest

from qepred.archive import Archive
from qepred.assemble import Inputs, assemble, public_at
from qepred.collect import ReleaseTime
from qepred.contracts import Article, Price, Retrieval
from qepred.estimates import basis, prediction_cutoff
from qepred.financials import Evidence
from qepred.news import articles_as_of
from qepred.timing import ET

COMPANY, TICKER = "cik-1", "KO"  # fictional figures; the ticker only selects a sector
RETRIEVED = datetime(2026, 12, 20, tzinfo=UTC)
# (quarter, start, end, release, timing, agreement, release flags)
QUARTERS = [
    (1, date(2019, 1, 1), date(2019, 3, 31), datetime(2019, 4, 23, 11, tzinfo=UTC), "BMO"),
    (2, date(2019, 4, 1), date(2019, 6, 30), datetime(2019, 7, 23, 20, 30, tzinfo=UTC), "AMC"),
    (3, date(2019, 7, 1), date(2019, 9, 30), datetime(2019, 10, 22, 11, tzinfo=UTC), "BMO"),
    (4, date(2019, 10, 1), date(2019, 12, 31), datetime(2020, 2, 11, 15, tzinfo=UTC), "BMO"),
]


def jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in rows))


def financial(q, start, end, filed, revenue, factor=4):
    return dict(
        company=COMPANY,
        source="sec_companyfacts",
        source_id=f"CIK0000000001:{start}:{end}",
        effective_timestamp=filed.isoformat(),
        retrieval_timestamp=RETRIEVED.isoformat(),
        fiscal_year=2019,
        fiscal_quarter=q,
        period_start=str(start),
        period_end=str(end),
        basis=dict(
            currency="USD",
            unit="ones",
            duration="quarter",
            eps_basis="GAAP",
            shares="diluted",
            revenue_basis="GAAP",
            split_basis=f"cik-1:as-filed:x{factor}",
        ),
        eps=0.5,
        revenue=revenue,
        gross_profit=None,
        operating_income=None,
        net_income=1e8,
        diluted_shares=4e8,
    )


@pytest.fixture
def raw(tmp_path):
    root = tmp_path / "raw"
    reported, consensus, originals, found = [], [], [], []
    for q, start, end, released, timing in QUARTERS:
        mismatch = q == 4
        reported.append(
            dict(
                company=COMPANY,
                ticker=TICKER,
                source_id=f"EARNINGS/{TICKER}/{end}",
                retrieved=RETRIEVED.isoformat(),
                fiscal_year=2019,
                fiscal_quarter=q,
                period_start=str(start),
                period_end=str(end),
                reported_date=str(released.astimezone(ET).date()),
                reported_eps=0.6 + q / 100,
                timing=None if mismatch else timing,
                earnings_timestamp=None if mismatch else released.isoformat(),
                accepted=released.isoformat(),
                agreement="time_mismatch" if mismatch else "agree",
                flags=["timing_conflict"] if mismatch else ["timestamp_is_8k_acceptance"],
            )
        )
        cut = prediction_cutoff(released.astimezone(ET).date(), timing, 5)
        consensus.append(
            dict(
                company=COMPANY,
                source="alphavantage",
                source_id=f"EARNINGS_ESTIMATES/{TICKER}/{end}",
                effective_timestamp=cut.isoformat(),
                retrieval_timestamp=RETRIEVED.isoformat(),
                fiscal_year=2019,
                fiscal_quarter=q,
                period_start=str(start),
                period_end=str(end),
                basis=basis(RETRIEVED).model_dump(),
                eps=0.6,
                revenue=1e9,
                analyst_count_eps=10,
                analyst_count_revenue=9,
            )
        )
        filed = released + timedelta(days=10)
        originals.append(financial(q, start, end, filed, 1e9 + q, factor=1 if q == 1 else 4))
        found.append(
            ReleaseTime(
                accepted=released,
                accession=f"acc-{q}",
                rule="alphavantage_date",
                quarter_label=end,
                flags=["earlier_item_202_filing"] if q == 3 else [],
            )
        )
    restated = [financial(2, QUARTERS[1][1], QUARTERS[1][2], datetime(2020, 7, 30, tzinfo=UTC), 7)]
    av = root / "alphavantage"
    jsonl(av / "reported.jsonl", reported)
    jsonl(av / "consensus_snapshots.jsonl", consensus)
    jsonl(
        av / "estimates.jsonl",
        [
            dict(company=COMPANY, period_end=str(end), eps_days_ago={"7": 0.6, "30": 0.6})
            for _, _, end, _, _ in QUARTERS
        ],
    )
    (av / "run.json").write_text(json.dumps({"run_at": RETRIEVED.isoformat()}))
    (av / "cache").mkdir()
    (av / "cache" / f"EARNINGS_{TICKER}.json").write_text(
        json.dumps(
            dict(function="EARNINGS", symbol=TICKER, retrieved=RETRIEVED.isoformat(), body={})
        )
    )
    sec = root / "sec_financials"
    jsonl(sec / "quarterly_financials.jsonl", originals)
    jsonl(sec / "restated_financials.jsonl", restated)
    (sec / "run.json").write_text(json.dumps({"failed": {}, "created": "fixture"}))
    q1, q2 = QUARTERS[0][3], prediction_cutoff(date(2019, 7, 23), "AMC", 5)

    def article(source_id, published, modified):
        return Article(
            company=COMPANY,
            source="prnewswire",
            source_id=source_id,
            effective_timestamp=modified,
            retrieval_timestamp=RETRIEVED,
            published=published,
            headline=f"Fictional release {source_id}",
            publisher="Fictional Co",
        ).model_dump_json()

    news = root / "disclosures"
    jsonl(
        news / "news_articles.jsonl",
        [
            article("kept", q1 + timedelta(days=5), q1 + timedelta(days=5, minutes=1)),
            article("redated", q1 + timedelta(days=6), q2 + timedelta(days=400)),
            article("between", q2 + timedelta(minutes=1), q2 + timedelta(days=400)),
        ],
    )
    jsonl(news / "rejected.jsonl", [])
    jsonl(news / "coverage.jsonl", [dict(company=COMPANY)])
    (news / "run.json").write_text(
        json.dumps(dict(status="complete", start="2019-01-01", end="2020-06-01"))
    )
    universe = root / "universe.json"
    universe.write_text(json.dumps([dict(company=COMPANY, ticker=TICKER, cik=1)]))
    inputs = Inputs(av, sec, news, root / "sec")
    return universe, inputs, lambda issuer, earnings: found, (q1, q2)


def build(tmp_path, raw, **changes):
    universe, inputs, find, _ = raw
    for k, v in changes.items():
        setattr(inputs, k, v)
    out = tmp_path / "archive"
    summary = assemble(
        universe, inputs, out, date(2019, 1, 1), datetime(2018, 1, 1, tzinfo=UTC), find
    )
    audit = [json.loads(line) for line in (out / "assembly_audit.jsonl").read_text().splitlines()]
    return Archive(out), summary, audit


def test_events_actuals_and_exclusions(tmp_path, raw):
    db, summary, audit = build(tmp_path, raw)
    assert sorted(k[1] % 4 or 4 for k in db.events) == [1, 2]
    reasons = {(r["fiscal_quarter"], r["reason"]) for r in audit if r["kind"] == "excluded"}
    assert (3, "release flagged earlier_item_202_filing") in reasons
    assert (4, "release time unverified or during the session (time_mismatch)") in reasons
    q2 = db.events[COMPANY, 2019 * 4 + 2]
    assert (q2.eps, q2.revenue) == (0.62, 1e9 + 2)  # provider EPS, original SEC revenue
    assert q2.basis.eps_basis == "adjusted" and q2.basis.revenue_basis == "GAAP"
    assert q2.basis == db.consensus[q2.key][0].basis
    assert q2.effective_timestamp == QUARTERS[1][3] + timedelta(days=10)
    assert q2.schedule_known_at == datetime(2019, 7, 16, tzinfo=ET)
    flags = [r["reason"] for r in audit if r["kind"] == "flag" and r["fiscal_quarter"] == 2]
    assert "schedule_assumed" in flags
    vintages = sorted(db.financials[q2.key], key=lambda f: f.effective_timestamp)
    assert [f.revenue for f in vintages] == [1e9 + 2, 7]
    assert all(f.eps == 0.62 and f.diluted_shares is None for f in vintages)
    assert all(f.basis == q2.basis for f in vintages)
    # A 4-for-1 split after Q1: provider EPS is restated, its consensus is not.
    q1 = db.events[COMPANY, 2019 * 4 + 1]
    assert q1.eps == pytest.approx(0.61 * 4) and q1.basis.split_basis == "cik-1:as-filed:x1"
    assert db.consensus[q1.key][0].basis == q1.basis
    assert db.financials[q1.key][0].eps == q1.eps
    assert set(db.info.providers) >= {"universe", "alphavantage", "alphavantage+sec", "prnewswire"}
    assert summary["prices"].startswith("absent")


def test_news_drop_out_and_receipts(tmp_path, raw):
    db, _, audit = build(tmp_path, raw)
    q1, q2 = raw[3]
    assert {a.source_id for a in db.articles[COMPANY]} == {"kept", "between"}
    dropped = [r for r in audit if r["table"] == "news_articles"]
    assert [r["source_id"] for r in dropped] == ["redated"]
    (receipt,) = db.retrievals[COMPANY]
    assert (receipt.start, receipt.end, receipt.error, receipt.article_count) == (q1, q2, None, 1)
    found = articles_as_of(db, COMPANY, q1, Evidence(q2))  # the coverage check passes
    assert [a.source_id for a in found] == ["kept"]


def test_windows_before_gdelt_coverage_fail(tmp_path, raw):
    q1, q2 = raw[3]
    gdelt = tmp_path / "gdelt"
    receipt = Retrieval(
        company=COMPANY,
        source="gdelt",
        source_id="g1",
        effective_timestamp=RETRIEVED,
        retrieval_timestamp=RETRIEVED,
        start=q1 + timedelta(days=1),
        end=q2 + timedelta(days=1),
        error=None,
        article_count=0,
    )
    jsonl(gdelt / "news_retrievals.jsonl", [receipt.model_dump_json()])
    jsonl(gdelt / "news_articles.jsonl", [])
    db, summary, _ = build(tmp_path, raw, gdelt=gdelt)
    (made,) = db.retrievals[COMPANY]
    assert made.error == "window starts before GDELT coverage" and made.article_count is None
    assert summary["news"] == "disclosures and GDELT"


def test_prices_keep_universe_and_benchmark(tmp_path, raw):
    def price(company):
        return Price(
            company=company,
            source="alpaca",
            source_id=f"{company}/2019-04-22",
            effective_timestamp=datetime(2019, 4, 22, 21, tzinfo=UTC),
            retrieval_timestamp=RETRIEVED,
            session=date(2019, 4, 22),
            close=50.0,
            volume=1000,
            split_basis="unadjusted",
        ).model_dump_json()

    path = tmp_path / "market_prices.jsonl"
    jsonl(path, [price(COMPANY), price("SPY"), price("cik-999")])
    db, summary, audit = build(tmp_path, raw, prices=path)
    assert sorted(company for company, _ in db.prices) == ["SPY", COMPANY]
    assert "alpaca" in db.info.providers and summary["prices"] == "supplied"
    assert [r["company"] for r in audit if r["table"] == "market_prices"] == ["cik-999"]


def test_provider_eps_is_public_with_the_release_not_the_evening_filing():
    evening, morning = "2025-05-19T22:01:00+00:00", "2025-05-20T10:00:00+00:00"
    assert public_at(dict(accepted=evening, earnings_timestamp=morning)) == datetime.fromisoformat(
        morning
    )
    assert public_at(dict(accepted=evening, earnings_timestamp=None)) == datetime.fromisoformat(
        evening
    )
    assert public_at(dict(accepted=None, earnings_timestamp=None)) is None


def test_quality_rules_exclude_consensus_and_labels_with_reasons(tmp_path, raw, monkeypatch):
    universe, inputs, find, _ = raw
    estimates = inputs.alphavantage / "estimates.jsonl"
    rows = [json.loads(line) for line in estimates.read_text().splitlines()]
    rows[1]["eps_days_ago"]["7"] = 0.7  # Q2's average 0.6 is 14% below its own 7-day value
    jsonl(estimates, rows)
    q1 = (COMPANY, 2019 * 4 + 1)
    monkeypatch.setattr(
        "qepred.assemble.gaap_labels", lambda quarters: {q1: "provider_basis_switch_gaap: test"}
    )
    db, _, audit = build(tmp_path, raw)
    q2 = (COMPANY, 2019 * 4 + 2)
    assert db.consensus[q2] == [] and db.consensus[q1]
    [a] = [r for r in audit if r.get("rule") == "A"]
    assert a["table"] == "consensus_snapshots" and a["kind"] == "excluded"
    assert a["fiscal_quarter"] == 2 and "7-day value 0.7" in a["reason"]
    [c] = [r for r in audit if r.get("rule") == "C-switch"]
    assert c["table"] == "earnings_events" and c["reason"].startswith("EPS label:")
    assert db.events[q1].eps is None and db.events[q1].revenue is not None
    assert db.financials[q1][0].eps == pytest.approx(0.61 * 4)  # feature inputs are kept
