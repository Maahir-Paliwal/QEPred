import json
from datetime import UTC, date, datetime
from email.message import Message
from urllib.error import HTTPError

import pytest

from qepred.alphavantage import Response
from qepred.collect import Filing, Issuer, collect, limit, select
from qepred.wayback import Client, Stopped, ascii_url
from qepred.yahoo import PageError, parse, upcoming

AT = datetime(2019, 4, 15, 12, tzinfo=UTC)


def payload(eps=0.46, analysts=20, last="2018-12-31"):
    def raw(v):
        return {"raw": v, "fmt": str(v)}

    trend = {
        "trend": [
            {
                "period": p,
                "endDate": end,
                "earningsEstimate": {"avg": raw(eps), "numberOfAnalysts": raw(analysts)},
                "revenueEstimate": {"avg": raw(7915400000), "numberOfAnalysts": raw(9)},
            }
            for p, end in (("0q", "2019-03-31"), ("+1q", "2019-06-30"), ("0y", "2019-12-31"))
        ]
    }
    history = {"history": [{"quarter": raw(1) | {"fmt": last}, "epsActual": raw(0.43)}]}
    return f'"earningsTrend":{json.dumps(trend, separators=(",", ":"))},"earningsHistory":' + (
        json.dumps(history, separators=(",", ":"))
    )


TABLE = """<table><tr><th>Earnings Estimate</th><th>Current Qtr. (<b>Dec</b> 2022)</th>
<th>Next Qtr. (Mar 2023)</th></tr><tr><td>No. of Analysts</td><td>27</td><td>0</td></tr>
<tr><td>Avg. Estimate</td><td>1.97</td><td>0</td></tr></table><table><tr><th>Revenue Estimate</th>
<th>Current Qtr. (Dec 2022)</th><th>Next Qtr. (Mar 2023)</th></tr>
<tr><td>No. of Analysts</td><td>23</td><td>23</td></tr><tr><td>Avg. Estimate</td><td>122.56B</td>
<td>98.57B</td></tr></table><table><tr><th>Earnings History</th><th>9/29/2022</th></tr>
<tr><td>EPS Est.</td><td>1.27</td></tr><tr><td>EPS Actual</td><td>1.29</td></tr></table>"""


@pytest.mark.parametrize("escape", [False, True])
def test_embedded_layouts(escape):
    text = payload()
    page = parse(text.replace('"', '\\"') if escape else text, AT)
    found = upcoming(page, date(2019, 4, 23))
    assert (found.period_end, found.eps, found.revenue) == (date(2019, 3, 31), 0.46, 7915400000)
    assert (found.analyst_count_eps, found.analyst_count_revenue) == (20, 9)


def test_rendered_table():
    page = parse(TABLE, AT)
    found = upcoming(page, date(2023, 2, 2))
    assert (found.period_end, found.eps, found.layout) == (date(2022, 12, 31), 1.97, "table")
    assert found.revenue == pytest.approx(122.56e9)
    assert page.estimates[1].eps is None  # zero analysts is missing, not a zero estimate
    assert page.reported[0].period_end == date(2022, 9, 30)


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        (payload(eps=0, analysts=0), "missing eps"),
        (payload(last="2019-03-31"), "already shows"),
        ("<html>script only</html>", "no estimates"),
    ],
)
def test_unusable_pages(text, reason):
    with pytest.raises(PageError, match=reason):
        upcoming(parse(text, AT), date(2019, 4, 23))


def test_limit_precedes_both_release_timings():
    expected = datetime(2019, 4, 22, 19, 55, tzinfo=UTC)
    assert limit(datetime(2019, 4, 23, 11, tzinfo=UTC)) == expected  # before open
    assert limit(datetime(2019, 4, 23, 20, 30, tzinfo=UTC)) == expected  # after close
    assert limit(datetime(2019, 4, 24, 1, tzinfo=UTC)) == expected  # still 23 April in New York


class Web:
    def __init__(self, served="20190418000000"):
        self.calls, self.served = [], served

    def __call__(self, url):
        self.calls.append(url)
        if "data.sec.gov" in url:
            recent = {
                "accessionNumber": ["a-1", "a-2"],
                "acceptanceDateTime": ["2019-04-23T11:00:00.000Z", "2019-07-23T11:00:00.000Z"],
                "form": ["8-K", "8-K"],
                "items": ["2.02,9.01", "2.02"],
            }
            return url, json.dumps({"filings": {"recent": recent, "files": []}}).encode()
        if "/cdx/" in url:
            # The second capture follows the release and must never be requested.
            rows = "" if "%3F" in url else "20190418000000 u/quote/KO/analysis\n20190423120000 u"
            return url, rows.encode()
        final = f"https://web.archive.org/web/{self.served}id_/https://x/quote/KO/analysis"
        return final, payload().encode()


def run(tmp_path, web, earnings=None):
    client = Client(tmp_path, seconds=60, get=web, sleep=lambda _: None)
    return collect(client, Issuer(company="c", ticker="KO", cik=1), 2018, 7, earnings)


def test_collects_only_prior_captures_and_resumes_from_cache(tmp_path):
    web = Web()
    rows = run(tmp_path, web)
    assert [r["status"] for r in rows] == ["found", "missing"]
    assert rows[0]["captured"] == "2019-04-18T00:00:00+00:00"
    assert rows[1]["reasons"] == ["no capture in window"]
    assert rows[0]["release_provisional"] and rows[0]["release_rule"] == "first_in_45_days"
    assert rows[0]["release_reason"] == "no cached Alpha Vantage EARNINGS response"
    assert not any("20190423120000" in u for u in web.calls)
    again = Web()
    assert run(tmp_path, again) == rows
    assert again.calls == []


def test_redirect_past_cutoff_is_rejected(tmp_path):
    rows = run(tmp_path, Web(served="20190423120000"))
    assert rows[0]["status"] == "missing"
    assert "outside the window" in rows[0]["reasons"][0]


def test_throttling_stops_without_caching(tmp_path):
    def busy(url):
        raise HTTPError(url, 429, "slow down", Message(), None)

    with pytest.raises(Stopped, match="429"):
        Client(tmp_path, seconds=60, get=busy).read("https://example.test")
    assert list(tmp_path.iterdir()) == []


def test_non_ascii_urls_are_percent_encoded():
    url = "https://www.prnewswire.com/news-releases/the-home-depot-organizar\u00e1-1.html?a=b&c=%20"
    assert ascii_url(url) == url.replace("\u00e1", "%C3%A1")
    assert ascii_url(ascii_url(url)) == ascii_url(url)


def test_rows_from_alphavantage_dates_are_not_provisional(tmp_path):
    av = earnings(("2019-03-31", "2019-04-23"), ("2019-06-30", "2019-07-23"))
    rows = run(tmp_path, Web(), av)
    assert [r["release_rule"] for r in rows] == ["alphavantage_date"] * 2
    assert [r["release_provisional"] for r in rows] == [False, False]
    assert rows[0]["release_accession"] == "a-1" and rows[0]["release_reason"] is None


RETRIEVED = datetime(2026, 12, 20, 19, tzinfo=UTC)


def item(accession: str, at: str, items: str = "2.02,9.01", form: str = "8-K") -> Filing:
    return Filing(
        accession=accession, form=form, accepted=datetime.fromisoformat(at), items=items.split(",")
    )


def earnings(*quarters: tuple[str, str | None]) -> Response:
    rows = [
        {
            "fiscalDateEnding": label,
            "reportedDate": day,
            "reportedEPS": "1.0",
            "estimatedEPS": "1.0",
            "reportTime": "pre-market",
        }
        for label, day in quarters
    ]
    return Response("EARNINGS", "LLY", RETRIEVED, {"symbol": "LLY", "quarterlyEarnings": rows})


def days(picked) -> list[str]:
    return [r.accepted.date().isoformat() for r in picked]


# Shaped like LLY in 2019-20: December guidance, a January pre-announcement, then the release.
PREANNOUNCED = [
    item("q3", "2019-10-22T11:00:00+00:00"),
    item("guidance", "2019-12-17T12:00:00+00:00"),
    item("preliminary", "2020-01-14T12:00:00+00:00", "2.02,7.01"),
    item("q4", "2020-01-30T11:30:00+00:00"),
    item("amended", "2020-01-31T11:30:00+00:00", form="8-K/A"),
    item("other", "2020-01-30T11:30:00+00:00", "8.01"),
]


def test_alphavantage_date_picks_the_release_after_a_pre_announcement():
    old = select(PREANNOUNCED, None)  # the 45-day rule alone skips the real release
    assert days(old) == ["2019-10-22", "2019-12-17"]
    assert all(r.provisional and r.reason for r in old)
    av = earnings(("2019-12-31", "2020-01-30"), ("2019-09-30", "2019-10-22"))
    q3, q4 = select(PREANNOUNCED, av)
    assert (q3.accession, q4.accession) == ("q3", "q4")
    assert not q4.provisional and q4.rule == "alphavantage_date" and q4.reason is None
    assert (q4.quarter_label, q4.reported_date) == (date(2019, 12, 31), date(2020, 1, 30))
    assert q4.passed_over == ["guidance", "preliminary"]
    assert q4.flags == ["earlier_item_202_filing"]  # results may have been public on 14 Jan
    assert q4.describe()["release_flags"] == ["earlier_item_202_filing"]


def test_guidance_before_the_quarter_end_is_not_a_quarter():
    # Shaped like LLY 2017: a December guidance 8-K made a spurious quarter under the 45-day rule.
    found = [
        item("q3", "2017-10-24T10:30:00+00:00"),
        item("guidance", "2017-12-13T12:00:00+00:00"),
        item("q4", "2018-01-31T11:30:00+00:00"),
    ]
    assert days(select(found, None)) == ["2017-10-24", "2017-12-13", "2018-01-31"]
    av = earnings(("2017-09-30", "2017-10-24"), ("2017-12-31", "2018-01-31"))
    picked = select(found, av)
    assert days(picked) == ["2017-10-24", "2018-01-31"]
    assert picked[1].passed_over == ["guidance"] and picked[1].flags == []


def test_missing_alphavantage_dates_are_provisional_with_reasons():
    found = [
        item("q3", "2019-10-22T11:00:00+00:00"),
        item("guidance", "2019-12-17T12:00:00+00:00"),
        item("q4", "2020-01-30T11:30:00+00:00"),
        item("q1", "2020-04-23T11:30:00+00:00"),  # after the last quarter listed
        item("q1-recast", "2020-05-01T11:30:00+00:00"),
    ]
    av = earnings(("2019-09-30", "2019-10-22"), ("2019-12-31", None))
    q3, q4, q1 = select(found, av)
    assert not q3.provisional
    assert (q4.accession, q4.rule, q4.provisional) == ("q4", "first_after_quarter_end", True)
    assert q4.reason == "Alpha Vantage gives no reported date"
    assert q4.passed_over == ["guidance"]
    assert (q1.accession, q1.rule, q1.provisional) == ("q1", "first_in_45_days", True)
    assert q1.reason == "outside the quarters Alpha Vantage lists (retrieved 2026-12-20)"
    empty = Response("EARNINGS", "LLY", RETRIEVED, {})
    assert {r.reason for r in select(found, empty)} == {
        "Alpha Vantage EARNINGS lists no usable quarters"
    }


def test_a_date_without_an_item_202_filing_is_flagged_not_guessed():
    found = [
        item("q3", "2015-10-22T11:00:00+00:00"),
        item("exhibit-only", "2016-01-28T11:00:00+00:00", "9.01"),
        item("q1", "2016-04-26T11:00:00+00:00", "8.01"),
        item("q2", "2016-07-26T11:00:00+00:00"),
    ]
    av = earnings(
        ("2015-09-30", "2015-10-22"),
        ("2015-12-31", "2016-01-28"),
        ("2016-03-31", "2016-04-26"),
        ("2016-06-30", "2016-07-26"),
    )
    q3, q2 = select(found, av)
    assert (q3.flags, q2.accession, q2.flags) == ([], "q2", ["unlocated_quarter"])
