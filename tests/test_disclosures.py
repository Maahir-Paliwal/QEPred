import json
import sys
from datetime import UTC, date, datetime
from email.message import Message
from urllib.error import HTTPError

import pytest

from qepred import disclosures
from qepred.collect import Issuer, ReleaseTime
from qepred.disclosures import coverage, notices, public, wire
from qepred.newswire import INDEX, ReleaseError, english, links, months, parse, titled
from qepred.wayback import Client

BASE = "https://www.prnewswire.com/news-releases"
KO = Issuer(
    company="cik-21344",
    ticker="KO",
    cik=21344,
    newswire_titles=["Coca-Cola"],
    newswire_authors=["The Coca-Cola Company"],
)


def html(author="The Coca-Cola Company", title="Coca-Cola Names a New Officer", **kw):
    at = kw.get("at", "2019-05-01T13:00:00+01:00")
    changed = kw.get("changed", "2019-05-01T13:00:40+01:00")
    summary = kw.get(
        "summary", "/PRNewswire/ -- The company today announced a change in the board."
    )
    return (
        f'<html><head><meta property="og:title" content="{title}"><meta name="author" '
        f'content="{author}"><meta name="date" content="{at}"><meta name="description" '
        f'content="{summary}"><script>{{"dateModified": "{changed}"}}</script>'
    )


def client(tmp_path, pages):
    def get(url):
        body = pages[url]
        if isinstance(body, int):
            raise HTTPError(url, body, "refused", Message(), None)
        return url, body.encode()

    return Client(tmp_path / "web", 60, get=get, sleep=lambda _: None)


def submissions(*rows):
    names = ("accessionNumber", "form", "acceptanceDateTime", "items")
    recent = {n: [r[i] for r in rows] for i, n in enumerate(names)}
    return json.dumps({"filings": {"recent": recent, "files": []}})


def test_parse_keeps_time_issuer_and_revision():
    release = parse(html(title="Johnson &amp; Johnson to Present"))
    assert release.headline == "Johnson & Johnson to Present"
    assert release.published == datetime(2019, 5, 1, 12, tzinfo=UTC)
    assert release.modified == datetime(2019, 5, 1, 12, 0, 40, tzinfo=UTC)
    assert release.summary == "The company today announced a change in the board."


@pytest.mark.parametrize(
    "page",
    [
        html().replace('name="author"', 'name="other"'),
        html().replace("dateModified", "other"),
        html(at="2019-05-01T13:00:00"),
        html(at="May 1"),
    ],
)
def test_incomplete_metadata_is_rejected(page):
    with pytest.raises(ReleaseError):
        parse(page)


def test_title_match_needs_whole_leading_name():
    names = ["Johnson & Johnson", "Home Depot"]
    assert titled(f"{BASE}/johnson--johnson-to-present-300.html", names)
    assert titled(f"{BASE}/the-home-depot-to-present-300.html", names)
    assert not titled(f"{BASE}/report-on-home-depot-300.html", names)
    assert not titled(f"{BASE}/home-depots-300.html", names)


def test_language():
    assert english("Coca-Cola Names a New Officer")
    assert not english("The Home Depot organizará la conferencia de resultados del trimestre")
    assert not english("THE HOME DEPOT COMIENZA LA PRIMAVERA")
    assert not english("Johnson & Johnson gibt verbindliches Angebot von Platinum Equity")
    assert not english("Johnson & Johnson")


def test_missing_archive_month_is_an_error():
    index = "<loc>https://x/Sitemap_Index_Dec_2018.xml.gz</loc>"
    assert months(index, date(2018, 12, 1), date(2018, 12, 31)) == [index[5:-6]]
    with pytest.raises(ValueError, match="2019-01"):
        months(index, date(2018, 12, 1), date(2019, 1, 31))
    with pytest.raises(ValueError, match="no releases"):
        links("<urlset/>")


def test_wire_confirms_issuer_and_records_every_rejection(tmp_path):
    pages = {
        f"{BASE}/coca-cola-names-officer-1.html": html(),
        f"{BASE}/coca-cola-deals-2.html": html(author="Deal Hunters"),
        f"{BASE}/coca-cola-anuncia-3.html": html(
            title="Coca-Cola anuncia la llegada de un director", summary=""
        ),
        f"{BASE}/coca-cola-gone-4.html": 404,
        f"{BASE}/coca-cola-undated-5.html": html(at="May 1"),
    }
    urls = [*pages, f"{BASE}/report-on-coca-cola-6.html"]
    articles, rejected = wire(client(tmp_path, pages), KO, urls)
    assert [a.source_id for a in articles] == ["1"]
    assert articles[0].effective_timestamp > articles[0].published
    assert {(r.url[-6], r.status) for r in rejected} == {
        ("2", "excluded"),
        ("3", "excluded"),
        ("4", "failed"),
        ("5", "excluded"),
    }


@pytest.mark.parametrize(
    ("accepted", "expected"),
    [
        ((2019, 5, 1, 20, 5), (2019, 5, 1, 20, 5)),
        ((2019, 5, 1, 21, 30), (2019, 5, 2, 10)),  # 17:30 ET
        ((2019, 5, 3, 22), (2019, 5, 6, 10)),  # Friday evening
    ],
)
def test_filing_is_public_only_after_dissemination(accepted, expected):
    assert public(datetime(*accepted, tzinfo=UTC)) == datetime(*expected, tzinfo=UTC)


def test_notices_use_item_titles_only(tmp_path):
    url = "https://data.sec.gov/submissions/CIK0000021344.json"
    rows = [
        ("a-1", "8-K", "2019-05-01T20:05:00.000Z", "5.02,9.01"),
        ("a-2", "10-Q", "2019-05-02T20:05:00.000Z", ""),
        ("a-3", "8-K", "2018-05-02T20:05:00.000Z", "8.01"),
    ]
    span = date(2019, 1, 1), date(2020, 1, 1)
    (found,) = notices(client(tmp_path, {url: submissions(*rows)}), KO, *span)
    assert (found.source_id, found.summary) == ("a-1", None)
    assert found.headline == "8-K: Departure, Election or Compensation of Directors or Officers"
    odd = client(tmp_path / "odd", {url: submissions(("a-4", "8-K", rows[0][2], "5.99"))})
    with pytest.raises(ValueError, match="unknown 8-K items"):
        notices(odd, KO, *span)


def test_coverage_counts_windows_and_late_revisions(tmp_path):
    dates = [
        ReleaseTime(
            accepted=datetime(2019, 4, 23, 11, tzinfo=UTC),
            accession="a-1",
            rule="alphavantage_date",
        ),
        ReleaseTime(
            accepted=datetime(2019, 7, 23, 11, tzinfo=UTC),
            accession="a-2",
            rule="first_in_45_days",
            reason="no cached Alpha Vantage EARNINGS response",
        ),
    ]
    pages = {
        f"{BASE}/coca-cola-a-1.html": html(),
        f"{BASE}/coca-cola-b-2.html": html(
            title="Coca-Cola Opens a Plant", changed="2021-01-01T00:00:00Z"
        ),
        f"{BASE}/coca-cola-c-3.html": html(
            at="2019-07-23T06:00:00Z", changed="2019-07-23T06:00:00Z"
        ),
    }
    articles, _ = wire(client(tmp_path, pages), KO, pages)
    (row,) = coverage(KO, dates, articles, date(2019, 1, 1), date(2020, 1, 1))
    assert (row["prnewswire_early"], row["prnewswire_late"]) == (2, 0)
    assert row["changed_after_cutoff"] == 1
    assert row["provisional"] and not row["start_provisional"] and row["end_provisional"]
    assert row["end_reason"] == "no cached Alpha Vantage EARNINGS response"


@pytest.mark.parametrize("refused", [False, True])
def test_run_reports_whether_it_is_complete(tmp_path, monkeypatch, refused):
    month = "https://www.prnewswire.com/Sitemap_Index_May_2019.xml.gz"
    release = f"{BASE}/coca-cola-names-officer-1.html"
    pages = {
        INDEX: f"<loc>{month}</loc>",
        month: f"<loc>{release}</loc>",
        release: 429 if refused else html(),
        "https://data.sec.gov/submissions/CIK0000021344.json": submissions(
            ("a-1", "8-K", "2019-05-01T20:05:00.000Z", "8.01")
        ),
    }
    fake = client(tmp_path, pages)
    monkeypatch.setattr(disclosures, "Client", lambda *_, **__: fake)
    (tmp_path / "issuers.json").write_text(json.dumps([KO.model_dump()]))
    out = tmp_path / "out"
    argv = ["x", str(tmp_path / "issuers.json"), str(out), "--start=2019-05-01", "--end=2019-06-01"]
    argv.append(f"--av-cache={tmp_path / 'av'}")  # no cached answer: the 45-day fallback
    monkeypatch.setattr(sys, "argv", argv)
    disclosures.main()
    run = json.loads((out / "run.json").read_text())
    assert (run["status"] == "complete") is not refused
    assert run["issuers_done"] == (0 if refused else 1)
    assert run["provisional_quarters"] == run["quarters"] == 0
    assert len((out / "news_articles.jsonl").read_text().splitlines()) == (0 if refused else 2)


def test_release_bodies_are_not_stored(monkeypatch):
    from qepred import newswire

    page = html().encode() + b"</head><body>full text</body>"
    monkeypatch.setattr(newswire, "download", lambda url: (url, page))
    assert b"full text" not in newswire.fetch(f"{BASE}/coca-cola-1.html")[1]
    assert newswire.fetch(INDEX)[1] == page


def test_wire_copies_under_another_id_are_excluded(tmp_path):
    pages = {
        f"{BASE}/coca-cola-names-officer-1.html": html(),
        f"{BASE}/coca-cola-names-officer-2.html": html(at="2019-05-02T13:00:00+01:00"),
        f"{BASE}/coca-cola-names-officer-3.html": html(at="2019-06-20T13:00:00+01:00"),
    }
    articles, rejected = wire(client(tmp_path, pages), KO, pages)
    assert sorted(a.source_id for a in articles) == ["1", "3"]
    assert [(r.url[-6], r.reason.startswith("copy")) for r in rejected] == [("2", True)]
