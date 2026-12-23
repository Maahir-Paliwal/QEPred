import json
from datetime import UTC, date, datetime, time, timedelta

import pytest

from qepred.alphavantage import Response
from qepred.avcollect import gaap_equality, normalize, split_scales
from qepred.collect import Issuer
from qepred.contracts import Basis, Consensus, Event, Financial
from qepred.estimates import (
    Reported,
    basis,
    estimates,
    period,
    prediction_cutoff,
    release,
    reports,
)
from qepred.secfacts import Period, interim_quarter, periods
from qepred.timing import ET, cutoff

RETRIEVED = datetime(2026, 12, 20, 20, tzinfo=UTC)


def fact(start, end, val, accn, fy, fp, form, filed):
    return dict(start=start, end=end, val=val, accn=accn, fy=fy, fp=fp, form=form, filed=filed)


# A retailer whose quarters end on Sundays near the month end (fiscal year ends ~1 Feb).
FACTS = {
    "facts": {
        "us-gaap": {
            "EarningsPerShareDiluted": {
                "units": {
                    "USD/shares": [
                        fact(
                            "2025-02-03", "2025-05-04", 3.0, "q1", 2025, "Q1", "10-Q", "2025-05-30"
                        ),
                        fact(
                            "2025-05-05", "2025-08-03", 4.0, "q2", 2025, "Q2", "10-Q", "2025-08-29"
                        ),
                        fact(
                            "2025-02-03", "2025-08-03", 7.0, "q2", 2025, "Q2", "10-Q", "2025-08-29"
                        ),
                        fact(
                            "2025-08-04", "2025-11-02", 3.5, "q3", 2025, "Q3", "10-Q", "2025-11-26"
                        ),
                        # prior-year comparative inside the Q3 filing must be ignored
                        fact(
                            "2024-07-29", "2024-10-27", 9.9, "q3", 2025, "Q3", "10-Q", "2025-11-26"
                        ),
                        fact(
                            "2025-02-03", "2026-02-01", 13.0, "k", 2025, "FY", "10-K", "2026-03-20"
                        ),
                        fact(
                            "2025-02-03",
                            "2025-11-02",
                            3.5,
                            "q3a",
                            2025,
                            "Q3",
                            "10-Q/A",
                            "2026-01-05",
                        ),
                    ]
                }
            }
        }
    }
}


def test_periods_use_current_quarters_and_derive_q4():
    found = periods(FACTS)
    assert [(p.fiscal_year, p.fiscal_quarter, p.start, p.end) for p in found] == [
        (2025, 1, date(2025, 2, 3), date(2025, 5, 4)),
        (2025, 2, date(2025, 5, 5), date(2025, 8, 3)),
        (2025, 3, date(2025, 8, 4), date(2025, 11, 2)),
        (2025, 4, date(2025, 11, 3), date(2026, 2, 1)),
    ]
    assert [p.eps_diluted for p in found] == [3.0, 4.0, 3.5, None]  # no standalone Q4 fact


def test_mis_tagged_10q_takes_its_quarter_from_year_to_date_length():
    # Disney's FY2022 10-Qs tag the fiscal period as FY; a 10-Q never reports a full year.
    rows = [
        fact("2021-10-03", "2022-01-01", 0.6, "a", 2022, "FY", "10-Q", "2022-02-09"),
        fact("2022-01-02", "2022-04-02", 0.26, "b", 2022, "FY", "10-Q", "2022-05-11"),
        fact("2021-10-03", "2022-04-02", 0.86, "b", 2022, "FY", "10-Q", "2022-05-11"),
        fact("2022-04-03", "2022-07-02", 0.77, "c", 2022, "FY", "10-Q", "2022-08-10"),
        fact("2021-10-03", "2022-07-02", 1.63, "c", 2022, "FY", "10-Q", "2022-08-10"),
        fact("2021-10-03", "2022-10-01", 1.75, "k", 2022, "FY", "10-K", "2022-11-29"),
    ]
    found = periods(
        {"facts": {"us-gaap": {"EarningsPerShareDiluted": {"units": {"USD/shares": rows}}}}}
    )
    assert [(p.fiscal_quarter, p.end, p.eps_diluted) for p in found] == [
        (1, date(2022, 1, 1), 0.6),
        (2, date(2022, 4, 2), 0.26),
        (3, date(2022, 7, 2), 0.77),
        (4, date(2022, 10, 1), None),
    ]


def facts_of(rows):
    return {"facts": {"us-gaap": {"EarningsPerShareDiluted": {"units": {"USD/shares": rows}}}}}


def nvidia_like(q1_fy: int, q2_fy: int) -> list[dict]:
    """Two fiscal years ending in late January; FY2021's Q1 and Q2 10-Q fy tags vary."""
    return [
        fact("2019-01-28", "2019-04-28", 0.6, "a1", 2020, "Q1", "10-Q", "2019-05-16"),
        fact("2019-04-29", "2019-07-28", 0.9, "a2", 2020, "Q2", "10-Q", "2019-08-15"),
        fact("2019-01-28", "2019-07-28", 1.5, "a2", 2020, "Q2", "10-Q", "2019-08-15"),
        fact("2019-07-29", "2019-10-27", 1.45, "a3", 2020, "Q3", "10-Q", "2019-11-14"),
        fact("2019-01-28", "2019-10-27", 2.95, "a3", 2020, "Q3", "10-Q", "2019-11-14"),
        fact("2019-01-28", "2020-01-26", 4.52, "ak", 2020, "FY", "10-K", "2020-02-20"),
        fact("2020-01-27", "2020-04-26", 1.47, "b1", q1_fy, "Q1", "10-Q", "2020-05-21"),
        fact("2020-04-27", "2020-07-26", 0.99, "b2", q2_fy, "Q2", "10-Q", "2020-08-19"),
        fact("2020-01-27", "2020-07-26", 2.47, "b2", q2_fy, "Q2", "10-Q", "2020-08-19"),
        fact("2020-07-27", "2020-10-25", 2.12, "b3", 2021, "Q3", "10-Q", "2020-11-18"),
        fact("2020-01-27", "2020-10-25", 4.59, "b3", 2021, "Q3", "10-Q", "2020-11-18"),
        fact("2020-01-27", "2021-01-31", 6.9, "bk", 2021, "FY", "10-K", "2021-02-26"),
    ]


def labels(rows):
    return [
        (p.fiscal_year, p.fiscal_quarter, str(p.start), str(p.end)) for p in periods(facts_of(rows))
    ]


def test_mis_tagged_10q_fiscal_year_follows_the_years_majority():
    # NVIDIA's FY2021 Q1 and Q2 10-Qs are tagged fy 2020, which collided with FY2020's quarters
    # and dropped FY2021 Q1, Q2 and Q4. Years are numbered by start date instead.
    expected = labels(nvidia_like(2021, 2021))
    assert [(y, q) for y, q, _, _ in expected] == [(2020, n) for n in (1, 2, 3, 4)] + [
        (2021, n) for n in (1, 2, 3, 4)
    ]
    assert labels(nvidia_like(2020, 2020)) == expected


def test_mis_tagged_10q_quarter_and_10k_year_are_corrected():
    # Honeywell: the 2021 Q3 10-Q is tagged Q2 (nine-month year to date) and the FY2021 10-K
    # is tagged fy 2020. Before, Q3 collided with Q2 and the year's Q4 was never derived.
    rows = [
        fact("2020-01-01", "2020-03-31", 2.0, "a1", 2020, "Q1", "10-Q", "2020-04-24"),
        fact("2020-04-01", "2020-06-30", 1.0, "a2", 2020, "Q2", "10-Q", "2020-07-24"),
        fact("2020-01-01", "2020-06-30", 3.0, "a2", 2020, "Q2", "10-Q", "2020-07-24"),
        fact("2020-07-01", "2020-09-30", 1.5, "a3", 2020, "Q3", "10-Q", "2020-10-23"),
        fact("2020-01-01", "2020-09-30", 4.5, "a3", 2020, "Q3", "10-Q", "2020-10-23"),
        fact("2020-01-01", "2020-12-31", 6.0, "ak", 2020, "FY", "10-K", "2021-02-12"),
        fact("2021-01-01", "2021-03-31", 2.0, "b1", 2021, "Q1", "10-Q", "2021-04-23"),
        fact("2021-04-01", "2021-06-30", 2.0, "b2", 2021, "Q2", "10-Q", "2021-07-23"),
        fact("2021-01-01", "2021-06-30", 4.0, "b2", 2021, "Q2", "10-Q", "2021-07-23"),
        fact("2021-07-01", "2021-09-30", 2.0, "b3", 2021, "Q2", "10-Q", "2021-10-22"),
        fact("2021-01-01", "2021-09-30", 6.0, "b3", 2021, "Q2", "10-Q", "2021-10-22"),
        fact("2021-01-01", "2021-12-31", 8.0, "bk", 2020, "FY", "10-K", "2022-02-11"),
    ]
    assert labels(rows)[-2:] == [
        (2021, 3, "2021-07-01", "2021-09-30"),
        (2021, 4, "2021-10-01", "2021-12-31"),
    ]
    assert len(labels(rows)) == 8


def test_10k_tagged_q4_still_closes_the_year():
    # Costco's FY2019 10-K tags its fiscal period Q4, not FY; its year still derives Q4.
    rows = [
        fact("2018-09-03", "2018-11-25", 1.73, "a", 2019, "Q1", "10-Q", "2018-12-20"),
        fact("2018-11-26", "2019-02-17", 2.01, "b", 2019, "Q2", "10-Q", "2019-03-13"),
        fact("2018-09-03", "2019-02-17", 3.74, "b", 2019, "Q2", "10-Q", "2019-03-13"),
        fact("2019-02-18", "2019-05-12", 2.05, "c", 2019, "Q3", "10-Q", "2019-06-06"),
        fact("2018-09-03", "2019-05-12", 5.79, "c", 2019, "Q3", "10-Q", "2019-06-06"),
        fact("2018-09-03", "2019-09-01", 8.26, "k", 2019, "Q4", "10-K", "2019-10-11"),
        fact("2019-05-13", "2019-09-01", 2.47, "k", 2019, "Q4", "10-K", "2019-10-11"),
    ]
    assert labels(rows)[-1] == (2019, 4, "2019-05-13", "2019-09-01")
    assert periods(facts_of(rows))[-1].eps_diluted == 2.47


def test_twelve_week_year_to_date_keeps_the_tagged_quarter():
    # PepsiCo's Q2 year to date is 24 weeks: it implies Q2, so the tag stands.
    assert interim_quarter({"fp": "Q2"}, 168) == 2
    assert interim_quarter({"fp": "Q3"}, 252) == 3
    assert interim_quarter({"fp": "Q2"}, 91) == 2  # no year-to-date fact: the tag stands
    assert interim_quarter({"fp": "Q2"}, 273) == 3  # nine months contradict the tag
    assert interim_quarter({"fp": "FY"}, 182) == 2


def test_month_end_labels_map_to_fiscal_quarters():
    known = periods(FACTS)
    assert period(date(2025, 4, 30), known)[0] == known[0]
    assert period(date(2026, 1, 31), known)[0] == known[3]
    assert period(date(2026, 4, 30), known) == (None, "period_unmapped")
    twins = [known[0], known[0].model_copy(update={"end": date(2025, 5, 1)})]
    assert period(date(2025, 4, 30), twins) == (None, "period_ambiguous")


def test_sixteen_week_fourth_quarter_maps():
    # A Costco-style year: three 12-week quarters, then 16 weeks (17 in a 53-week year).
    q4 = Period(
        fiscal_year=2025,
        fiscal_quarter=4,
        start=date(2025, 5, 12),
        end=date(2025, 8, 31),
        accession="k",
        filed=date(2025, 10, 8),
        eps_diluted=None,
    )
    assert period(date(2025, 8, 31), [q4]) == (q4, None)
    longer = q4.model_copy(update={"start": date(2025, 5, 5)})  # 118 days, 17 weeks
    assert period(date(2025, 8, 31), [longer]) == (longer, None)
    four_months = q4.model_copy(update={"start": date(2025, 4, 30)})
    assert period(date(2025, 8, 31), [four_months]) == (None, "period_not_standalone_quarter")


def test_twelve_week_interim_quarter_maps_to_its_month_label():
    # PepsiCo: Q3 ends 2024-09-07 but Alpha Vantage labels it 2024-09-30.
    q2 = Period(
        fiscal_year=2024,
        fiscal_quarter=2,
        start=date(2024, 3, 24),
        end=date(2024, 6, 15),
        accession="q2",
        filed=date(2024, 7, 11),
        eps_diluted=2.23,
    )
    q3 = q2.model_copy(
        update={"fiscal_quarter": 3, "start": date(2024, 6, 16), "end": date(2024, 9, 7)}
    )
    assert period(date(2024, 9, 30), [q2, q3]) == (q3, None)
    assert period(date(2024, 6, 30), [q2, q3]) == (q2, None)
    assert period(date(2024, 7, 31), [q2, q3]) == (None, "period_unmapped")  # no reach back


ROW = {
    "date": "2025-04-30",
    "horizon": "fiscal quarter",
    "eps_estimate_average": "3.6121",
    "eps_estimate_analyst_count": "20.0000",
    "eps_estimate_average_7_days_ago": "0.0000",
    "eps_estimate_average_30_days_ago": "3.70",
    "eps_estimate_average_60_days_ago": None,
    "revenue_estimate_average": "43043458950.00",
    "revenue_estimate_analyst_count": "16.00",
}


def test_estimate_values_nulls_and_zeros():
    rows = estimates(
        {
            "estimates": [
                ROW,
                ROW
                | {
                    "date": "2025-07-31",
                    "eps_estimate_average": "0",
                    "eps_estimate_analyst_count": "0",
                },
                ROW | {"date": "2025-10-31", "revenue_estimate_average": "0.00"},
                ROW
                | {
                    "date": "2026-01-31",
                    "eps_estimate_average": "None",
                    "revenue_estimate_analyst_count": "1.5",
                },
                ROW | {"horizon": "fiscal year"},
            ]
        }
    )
    assert len(rows) == 4
    first = rows[0]
    assert (first.eps, first.revenue, first.analyst_count_eps, first.analyst_count_revenue) == (
        3.6121,
        43043458950.0,
        20,
        16,
    )
    assert first.eps_days_ago == {"7": None, "30": 3.70, "60": None, "90": None}
    assert first.flags == ["zero_eps_7_days_ago"]
    assert rows[1].eps is None and "zero_eps_without_analysts" in rows[1].flags
    assert "zero_analysts" in rows[1].flags
    assert rows[2].revenue is None and "nonpositive_revenue" in rows[2].flags
    assert rows[3].eps is None and "missing_eps" in rows[3].flags
    assert rows[3].analyst_count_revenue is None and "invalid_revenue_count" in rows[3].flags


def test_duplicate_labels_are_flagged_not_dropped():
    rows = estimates({"estimates": [ROW, ROW]})
    assert len(rows) == 2 and all("duplicate_label" in r.flags for r in rows)
    reported = reports(
        {
            "quarterlyEarnings": [
                {"fiscalDateEnding": "2025-04-30", "reportedDate": "", "reportedEPS": "None"}
            ]
        }
    )
    assert reported[0].reported_eps is None and reported[0].reported_date is None
    assert {"missing_reported_eps", "missing_reported_date"} <= set(reported[0].flags)


def rep(day: str, when: str | None) -> Reported:
    return Reported(
        label_end=date(2025, 4, 30),
        reported_date=date.fromisoformat(day),
        report_time=when,
        reported_eps=3.0,
        estimated_eps=3.0,
        flags=[],
    )


def at(text: str) -> datetime:
    return datetime.fromisoformat(text)


def test_release_agreement_and_cutoffs():
    # Tuesday 2025-05-20; BMO filing 06:05 ET, AMC filing 16:05 ET (EDT = UTC-4)
    bmo = release(rep("2025-05-20", "pre-market"), [at("2025-05-20T10:05:00+00:00")])
    assert (bmo.agreement, bmo.timing) == ("agree", "BMO")
    assert bmo.earnings_timestamp == at("2025-05-20T10:05:00+00:00")
    assert bmo.cutoff == at("2025-05-19T19:55:00+00:00")  # previous close less 5 minutes
    amc = release(rep("2025-05-20", "post-market"), [at("2025-05-20T20:05:00+00:00")])
    assert (amc.agreement, amc.cutoff) == ("agree", at("2025-05-20T19:55:00+00:00"))


def test_conflicts_use_the_earlier_cutoff_and_drop_timing():
    late = release(rep("2025-05-20", "post-market"), [at("2025-05-20T14:00:00+00:00")])
    assert (late.agreement, late.timing, late.earnings_timestamp) == ("time_mismatch", None, None)
    assert late.cutoff == at("2025-05-19T19:55:00+00:00") and "timing_conflict" in late.flags
    next_day = release(rep("2025-05-20", "post-market"), [at("2025-05-21T10:00:00+00:00")])
    assert next_day.agreement == "date_mismatch"
    assert next_day.cutoff == at("2025-05-19T19:55:00+00:00")


def test_unverified_and_preliminary_releases_are_flagged():
    none = release(rep("2025-05-20", None), [])
    assert none.agreement == "no_8k" and none.earnings_timestamp is None
    assert {"unknown_report_time", "release_unverified"} <= set(none.flags)
    assert none.cutoff == at("2025-05-19T19:55:00+00:00")  # BMO rule when timing is unknown
    early = release(
        rep("2025-05-20", "pre-market"),
        [at("2025-05-08T10:00:00+00:00"), at("2025-05-20T10:05:00+00:00")],
    )
    assert early.agreement == "agree" and "earlier_item_202_filing" in early.flags


def test_pre_market_release_filed_the_evening_before_agrees():
    # PepsiCo files at ~18:00 ET the evening before a pre-market release (EDT = UTC-4).
    # EDGAR publishes it at 06:00 ET on the release day, which is the release time.
    evening = at("2025-05-19T22:01:00+00:00")
    bmo = release(rep("2025-05-20", "pre-market"), [evening])
    published = at("2025-05-20T10:00:00+00:00")
    assert (bmo.agreement, bmo.timing, bmo.earnings_timestamp) == ("agree", "BMO", published)
    assert bmo.accepted == evening and "timestamp_is_8k_publication" in bmo.flags
    assert "earlier_item_202_filing" not in bmo.flags
    assert bmo.cutoff == at("2025-05-19T19:55:00+00:00") < evening
    before_close = release(rep("2025-05-20", "pre-market"), [at("2025-05-19T15:00:00+00:00")])
    assert before_close.agreement == "no_8k" and "earlier_item_202_filing" in before_close.flags
    amc = release(rep("2025-05-20", "post-market"), [evening])  # not an AMC release's filing
    assert amc.agreement == "no_8k" and "earlier_item_202_filing" in amc.flags


def event_for(found, day: str) -> Event:
    return Event(
        company="cik-1",
        source="test",
        source_id="e",
        effective_timestamp=found.earnings_timestamp,
        retrieval_timestamp=found.earnings_timestamp,
        fiscal_year=2025,
        fiscal_quarter=1,
        period_start=date(2025, 2, 1),
        period_end=date(2025, 4, 30),
        basis=basis(RETRIEVED),
        eps=3.0,
        revenue=1e9,
        earnings_timestamp=found.earnings_timestamp,
        schedule_known_at=datetime.combine(date.fromisoformat(day), time(), ET) - timedelta(days=7),
        timing=found.timing,
    )


def test_evening_before_release_gives_the_pipeline_cutoff_before_the_filing():
    # The archive event must pass timing.cutoff with the same cutoff, before the 8-K.
    for evening, day in (
        ("2025-05-19T22:01:00+00:00", "2025-05-20"),  # Monday evening, Tuesday release
        ("2025-05-16T22:30:00+00:00", "2025-05-19"),  # Friday evening, Monday release
    ):
        found = release(rep(day, "pre-market"), [at(evening)])
        assert found.agreement == "agree" and found.cutoff is not None
        assert cutoff(event_for(found, day), 5) == found.cutoff < at(evening)


def test_evening_filing_public_before_the_provider_date_conflicts():
    # Accepted at 16:45 ET, after the close but before 17:30: public the evening before the
    # provider's pre-market date, so the sources disagree and the cutoff moves a session earlier.
    filed = at("2025-05-19T20:45:00+00:00")
    found = release(rep("2025-05-20", "pre-market"), [filed])
    assert (found.agreement, found.timing, found.earnings_timestamp) == (
        "date_mismatch",
        None,
        None,
    )
    assert found.cutoff == at("2025-05-16T19:55:00+00:00") < filed


def test_cutoff_respects_holidays_and_early_closes():
    # Friday 2025-07-04 is a holiday; 2025-07-03 closes at 13:00 ET
    assert prediction_cutoff(date(2025, 7, 7), "BMO", 5) == at("2025-07-03T16:55:00+00:00")
    assert prediction_cutoff(date(2025, 7, 3), "AMC", 5) == at("2025-07-03T16:55:00+00:00")


def response(function: str, body: dict) -> Response:
    return Response(function, "HD", RETRIEVED, body)


def test_normalize_builds_contract_valid_consensus():
    issuer = Issuer(company="cik-354950", ticker="HD", cik=354950)
    est = response(
        "EARNINGS_ESTIMATES",
        {"symbol": "HD", "estimates": [ROW, ROW | {"date": "2026-04-30"}]},
    )
    earn = response(
        "EARNINGS",
        {
            "symbol": "HD",
            "quarterlyEarnings": [
                {
                    "fiscalDateEnding": "2025-04-30",
                    "reportedDate": "2025-05-20",
                    "reportedEPS": "3.56",
                    "estimatedEPS": "3.60",
                    "surprise": "-0.04",
                    "reportTime": "pre-market",
                }
            ],
        },
    )
    known: list[Period] = periods(FACTS)
    scales = {(q.start, q.end): 1.0 for q in known}
    est_rows, rep_rows, snaps = normalize(
        issuer, est, earn, [at("2025-05-20T10:05:00+00:00")], known, 5, scales
    )
    assert len(est_rows) == 2 and len(rep_rows) == 1 and len(snaps) == 1
    future = est_rows[1]
    assert {"unreported", "period_unmapped"} <= set(future["flags"]) and future["undated"]
    assert "eps_differs_from_earnings_endpoint" in est_rows[0]["flags"]
    c = Consensus.model_validate_json(json.dumps(snaps[0]))  # as the archive reads it
    assert (c.fiscal_year, c.fiscal_quarter, c.period_end) == (2025, 1, date(2025, 5, 4))
    assert c.effective_timestamp == at("2025-05-19T19:55:00+00:00")
    assert c.retrieval_timestamp == RETRIEVED
    assert c.basis.eps_basis == "adjusted" and c.basis.split_basis == "alphavantage-2026-12-20"
    r = rep_rows[0]
    assert r["sec_eps_diluted_gaap"] == 3.0 and r["eps_equals_gaap"] is False
    assert r["timing"] == "BMO" and r["agreement"] == "agree"


def test_consensus_is_withheld_when_the_release_is_unverified():
    issuer = Issuer(company="cik-354950", ticker="HD", cik=354950)
    est = response("EARNINGS_ESTIMATES", {"symbol": "HD", "estimates": [ROW]})
    reported = {
        "fiscalDateEnding": "2025-04-30",
        "reportedDate": "2025-05-20",
        "reportedEPS": "3.56",
        "estimatedEPS": "3.60",
        "surprise": "-0.04",
        "reportTime": "pre-market",
    }
    earn = response("EARNINGS", {"symbol": "HD", "quarterlyEarnings": [reported]})
    known: list[Period] = periods(FACTS)
    for accepted, agreement in (
        ([], "no_8k"),  # no filing: the provider's time is unverified
        ([at("2025-05-20T20:30:00+00:00")], "time_mismatch"),  # filed after the close
    ):
        est_rows, rep_rows, snaps = normalize(issuer, est, earn, accepted, known, 5)
        assert rep_rows[0]["agreement"] == agreement and snaps == []
        assert "snapshot_withheld_unverified_release" in est_rows[0]["flags"]
        assert est_rows[0]["eps"] is not None  # the raw estimate row is kept


def test_gaap_equality_compares_on_the_provider_split_basis():
    # Walmart 2023-04: provider 0.21 is GAAP 0.62 restated for the later 3-for-1 split.
    assert gaap_equality(0.21, 0.62, 3.0) == (True, None)
    assert gaap_equality(0.0559, 0.17, 3.0) == (True, None)
    assert gaap_equality(0.62, 0.62, 3.0) == (False, None)  # the old comparison said equal
    assert gaap_equality(0.21, 0.62, None) == (None, "gaap_split_scale_unknown")
    assert gaap_equality(None, 0.62, 3.0) == (None, None)


def test_split_scales_use_the_latest_quarter_basis():
    def row(start, end, factor):
        return Financial(
            company="c",
            source="sec_companyfacts",
            source_id=f"c:{start}",
            effective_timestamp=at(f"{end}T21:00:00+00:00"),
            retrieval_timestamp=RETRIEVED,
            fiscal_year=int(end[:4]),
            fiscal_quarter=1,
            period_start=date.fromisoformat(start),
            period_end=date.fromisoformat(end),
            basis=Basis(
                currency="USD",
                unit="ones",
                duration="quarter",
                eps_basis="GAAP",
                shares="diluted",
                revenue_basis="GAAP",
                split_basis=f"c:as-filed:x{factor:g}",
            ),
            eps=1.0,
            revenue=1.0,
        )

    scales = split_scales([row("2023-01-01", "2023-03-31", 1), row("2024-01-01", "2024-03-31", 3)])
    assert scales == {
        "c": {
            (date(2023, 1, 1), date(2023, 3, 31)): 3.0,
            (date(2024, 1, 1), date(2024, 3, 31)): 1.0,
        }
    }


def test_unparseable_numbers_raise():
    with pytest.raises(ValueError):
        estimates({"estimates": [ROW | {"eps_estimate_average": "n/a"}]})
