import gzip
import json
import re
import subprocess
from collections import Counter
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from qepred import gdelt
from qepred.contracts import Retrieval
from qepred.gdelt import Alias, Config, Matcher, Row

RETRIEVED = datetime(2026, 12, 21, 8, tzinfo=UTC)
CONFIG = Config.model_validate(
    {
        "version": "test",
        "publishers": ["reuters.com", "cnbc.com"],
        "companies": [
            {
                "company": "cik-320193",
                "ticker": "AAPL",
                "names": ["Apple", "iPhone"],
                "url": ["apple-inc"],
                "exclude": ["Apple (Pie|Festival)", "Big Apple"],
            },
            {
                "company": "cik-59478",
                "ticker": "LLY",
                "names": ["Eli Lilly"],
                "ambiguous": ["Lilly"],
                "context": ["drug", "shares"],
                "exclude": ["Lilly Endowment"],
            },
            {
                "company": "cik-93410",
                "ticker": "CVX",
                "names": ["Chevron"],
                "exclude": ["Chevron (deference|doctrine)"],
            },
            {"company": "cik-21344", "ticker": "KO", "names": ["Coca-Cola", "McDonald's"]},
        ],
    }
)
APPLE, LILLY, CHEVRON, KO = (Matcher(a) for a in CONFIG.companies)


def row(title: str | None, url: str = "https://reuters.com/a", when: int = 20240105120000) -> Row:
    return Row(when, url, "reuters.com", title)


def test_extraction_sql_scans_only_needed_columns_and_partitions() -> None:
    sql = gdelt.extraction_sql(CONFIG, gdelt.TITLES_FROM, date(2026, 12, 22))
    assert "_PARTITIONTIME >= TIMESTAMP('2019-09-22')" in sql
    assert "_PARTITIONTIME < TIMESTAMP('2026-12-22')" in sql
    assert "DATE >= 20190922143000" in sql
    assert "FROM `gdelt-bq.gdeltv2.gkg_partitioned`" in sql
    for unused in ("V2Organizations", "V2Themes", "GCAM", "V2Tone"):
        assert unused not in sql
    title, url = gdelt.prefilter(CONFIG)
    assert r"\b(apple|chevron|coca-cola|eli lilly|iphone|lilly|mcdonald.s)\b" in title
    assert "(aapl|cvx|ko|lly)" in title
    assert url == "(^|[^a-z0-9])(apple-inc)([^a-z0-9]|$)"


def test_prefilter_accepts_everything_the_matcher_accepts() -> None:
    title, url = (re.compile(p) for p in gdelt.prefilter(CONFIG))
    for text in ["Apple sells iPhone", "Lilly drug wins", "NYSE: CVX falls", "McDonald's sales"]:
        assert any(m.match(text, "https://x.com/") == "title" for m in (APPLE, LILLY, CHEVRON, KO))
        assert title.search(text.casefold())
    assert APPLE.match("Results", "https://x.com/news/apple-inc-results") == "url"
    assert url.search("https://x.com/news/apple-inc-results")


def test_sql_literal_escapes_re2_specials() -> None:
    assert gdelt.sql_literal("Amazon.com") == r"amazon\.com"
    assert gdelt.sql_literal("McDonald's") == "mcdonald.s"


@pytest.mark.parametrize("name", ["Disney+", " Apple", "O'Brien"])
def test_names_must_be_word_bounded(name: str) -> None:
    with pytest.raises(ValidationError):
        Alias(company="c", ticker="T", names=[name])


def test_url_tokens_must_be_lowercase_slugs() -> None:
    with pytest.raises(ValidationError):
        Alias(company="c", ticker="T", names=["T"], url=["Home Depot"])


@pytest.mark.parametrize(
    ("matcher", "title", "expected"),
    [
        (APPLE, "Apple unveils new iPhone", "title"),
        (APPLE, "apple orchard opens", None),  # case-sensitive
        (APPLE, "Pineapple prices rise", None),  # whole words
        (APPLE, "Apple Festival returns downtown", "excluded"),
        (APPLE, "Restaurants of the Big Apple", "excluded"),
        (LILLY, "Eli Lilly beats estimates", "title"),
        (LILLY, "Lilly drug cuts weight", "title"),
        (LILLY, "Lilly wins swimming gold", None),  # ambiguous name without context
        (LILLY, "Lilly Endowment gives shares", "excluded"),
        (CHEVRON, "Court overturns Chevron deference", "excluded"),
        (CHEVRON, "NYSE: CVX slips", "title"),
        (KO, "McDonald's and Coca-Cola renew deal", "title"),
    ],
)
def test_title_matching(matcher: Matcher, title: str, expected: str | None) -> None:
    assert matcher.match(title, "https://reuters.com/x") == expected


def test_url_match_uses_last_segment_only() -> None:
    assert APPLE.match("Quarterly results", "https://reuters.com/apple-inc/results") is None
    assert APPLE.match("Quarterly results", "https://reuters.com/a/apple-inc-results") == "url"


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("Apple iPhone 15 Pro Max review", True),
        ("Apple to buy startup for $1 billion", True),
        ("Aktien New York: J&J und Boeing sacken ab", False),
        ("Apple lanza el nuevo iPhone para los usuarios", False),
        ("Apple представил новый iPhone", False),
        ("Les résultats d'Apple seront connus le 30 octobre", False),
    ],
)
def test_english(title: str, expected: bool) -> None:
    assert gdelt.english(title) is expected


def test_headline_unescapes_entities_and_apostrophes() -> None:
    assert gdelt.headline("McDonald&#x2019;s  sales &#x26; profit") == "McDonald's sales & profit"
    assert gdelt.headline("  ") is None


@pytest.mark.parametrize(
    ("title", "domain", "reason"),
    [
        (
            "Apple Inc. (NASDAQ:AAPL) Shares Sold by Smith LLC",
            "x.com",
            "stock holdings or rating bot",
        ),
        ("Smith Capital raises stake in Apple", "x.com", "stock holdings or rating bot"),
        ("Shares of Apple rose 2% today", "x.com", "stock holdings or rating bot"),
        ("Apple earnings beat", "www.marketbeat.com", "spam domain"),
        (
            "Smartphone Market Size Report 2024-2030: Key Players Apple, Samsung",
            "x.com",
            "market research listing",
        ),
        ("Apple earnings beat estimates", "reuters.com", None),
    ],
)
def test_spam(title: str, domain: str, reason: str | None) -> None:
    assert gdelt.spam(title, domain) == reason


def test_availability_uses_record_time_unless_url_is_later() -> None:
    seen = datetime(2024, 1, 5, 23, 45, tzinfo=UTC)
    assert gdelt.available(row("t", "https://x.com/2024/01/04/a")) == datetime(
        2024, 1, 5, 12, tzinfo=UTC
    )
    late = row("t", "https://x.com/2024/01/06/a", when=20240105234500)
    assert gdelt.available(late) == datetime(2024, 1, 6, tzinfo=UTC) > seen
    assert gdelt.available(row("t", "https://x.com/2024/01/08/a")) == (
        "URL date more than a day after GDELT record"
    )
    assert gdelt.available(row("t", "https://x.com/news-2024-13-40")) == datetime(
        2024, 1, 5, 12, tzinfo=UTC
    )


def test_clean_keeps_one_article_per_company_and_url() -> None:
    rows = [
        row("Apple and Eli Lilly team up", "https://reuters.com/a", 20240105120000),
        row("Apple and Eli Lilly team up", "https://reuters.com/a", 20240105110000),
        row("Apple stock falls", "https://reuters.com/b"),
        row("Apple Pie recipes", "https://reuters.com/c"),
        row("Wall Street ends higher", "https://reuters.com/d"),
        row("Apple lanza el nuevo iPhone para los usuarios", "https://reuters.com/e"),
        row(None, "https://reuters.com/f"),
    ]
    articles, rejected = gdelt.clean(rows, CONFIG, RETRIEVED)
    assert sorted((a.company, a.headline) for a in articles) == [
        ("cik-320193", "Apple and Eli Lilly team up"),
        ("cik-320193", "Apple stock falls"),
        ("cik-59478", "Apple and Eli Lilly team up"),
    ]
    first = next(a for a in articles if a.company == "cik-59478")
    assert first.published == first.effective_timestamp == datetime(2024, 1, 5, 11, tzinfo=UTC)
    assert (first.source, first.publisher, first.summary) == ("gdelt", "reuters.com", None)
    assert first.source_id == gdelt.source_id("https://reuters.com/a", "cik-59478")
    assert len({a.source_id for a in articles}) == 3
    assert Counter(r.reason for r in rejected) == {
        "repeat record of a URL": 1,
        "excluded phrase": 1,
        "no company match": 1,
        "not English": 1,
        "no page title": 1,
    }
    assert next(r for r in rejected if r.reason == "excluded phrase").company == "cik-320193"
    assert len(rows) == len({a.source_id for a in articles}) - 1 + len(rejected)


def test_listed_counts_every_row() -> None:
    rows = [
        row("Apple stock falls"),
        Row(20240105120000, "https://www.cnbc.com/x", None, "Apple rises"),
        Row(20240105120000, "https://spam.com/x", "spam.com", "Apple sinkt und fällt"),
    ]
    stats: Counter[str] = Counter()
    kept = list(gdelt.listed(rows, frozenset(CONFIG.publishers), stats))
    assert kept == rows[:2]
    assert stats == {
        "rows": 3,
        "titled": 3,
        "titled_english": 2,
        "listed": 2,
        "unlisted publisher": 1,
    }


def test_retrievals_cover_extraction_interval_with_counts() -> None:
    rows = [row("Apple stock falls", f"https://reuters.com/{i}") for i in range(3)]
    articles, _ = gdelt.clean(rows, CONFIG, RETRIEVED)
    end = datetime(2026, 12, 21, 7, 45, tzinfo=UTC)
    requests = gdelt.retrievals(CONFIG, articles, end, RETRIEVED)
    assert [(r.company, r.article_count) for r in requests] == [
        ("cik-320193", 3),
        ("cik-59478", 0),
        ("cik-93410", 0),
        ("cik-21344", 0),
    ]
    for r in requests:
        Retrieval.model_validate_json(r.model_dump_json())
        assert (r.start, r.end, r.error) == (gdelt.TITLES_FROM, end, None)
    assert len({r.source_id for r in requests}) == len(requests)


def test_quarterly_counts_complete_quarters_including_empty_ones() -> None:
    rows = [row("Apple stock falls", f"https://reuters.com/{i}") for i in range(3)]
    articles, _ = gdelt.clean(rows, CONFIG, RETRIEVED)
    summary = gdelt.quarterly(articles, CONFIG, datetime(2024, 7, 2, tzinfo=UTC))
    assert summary["AAPL"] == dict(total=3, quarters=19, median=0, min=0, min_quarter="2019Q4")


def test_uncovered_flags_names_added_after_extraction() -> None:
    sql = gdelt.extraction_sql(CONFIG, gdelt.TITLES_FROM, date(2026, 12, 22))
    assert gdelt.uncovered(CONFIG, sql) == []
    wider = CONFIG.model_copy(
        update={"companies": [*CONFIG.companies, Alias(company="c", ticker="NKE", names=["Nike"])]}
    )
    assert gdelt.uncovered(wider, sql) == ["nike", "nke"]


def test_read_pages(tmp_path: Path) -> None:
    page = [{"DATE": "20240105120000", "url": "https://x.com/a", "domain": None, "title": "T"}]
    with gzip.open(tmp_path / "page_00000000.json.gz", "wt") as stream:
        json.dump(page, stream)
    assert list(gdelt.read_pages(tmp_path)) == [Row(20240105120000, "https://x.com/a", None, "T")]
    with pytest.raises(ValueError, match="no pages"):
        list(gdelt.read_pages(tmp_path / "missing"))


def test_project_comes_only_from_the_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "shell-project")
    env = tmp_path / ".env"
    with pytest.raises(RuntimeError, match="no query was sent"):
        gdelt.project(env)
    env.write_text("OTHER=x\nGOOGLE_CLOUD_PROJECT='file-project'\n")
    assert gdelt.project(env) == "file-project"


@pytest.fixture(autouse=True)
def configured_project(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if request.function is not test_project_comes_only_from_the_env_file:
        monkeypatch.setattr(gdelt, "project", lambda: "test-project")


class FakeBq:
    def __init__(self, estimate: int) -> None:
        self.estimate = estimate
        self.calls: list[list[str]] = []

    def __call__(self, command: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append(command)
        if "--dry_run" in command:
            out = {"statistics": {"totalBytesProcessed": str(self.estimate)}}
        elif command[3] == "show":
            out = {"statistics": {"query": {"totalBytesProcessed": "10", "totalBytesBilled": "20"}}}
        else:
            out = []
        return subprocess.CompletedProcess(command, 0, json.dumps(out), "")


def test_query_dry_runs_caps_and_logs_in_the_configured_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeBq(1_000)
    monkeypatch.setattr(subprocess, "run", fake)
    ledger = tmp_path / "ledger.jsonl"
    gdelt.query("SELECT 1", "test", ledger, budget=10**9, destination="gdelt.t")
    assert all(c[:2] == ["bq", "--project_id=test-project"] for c in fake.calls)
    assert "--dry_run" in fake.calls[0]
    run = fake.calls[1]
    assert f"--maximum_bytes_billed={int(1_000 * 1.05) + 100_000_000}" in run
    assert "--destination_table=test-project:gdelt.t" in run
    entry = json.loads(ledger.read_text())
    assert (entry["estimate_bytes"], entry["billed_bytes"]) == (1_000, 20)


def test_query_refuses_to_pass_the_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeBq(600)
    monkeypatch.setattr(subprocess, "run", fake)
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text(json.dumps({"billed_bytes": 500}) + "\n")
    with pytest.raises(RuntimeError, match="budget"):
        gdelt.query("SELECT 1", "test", ledger, budget=1_000)
    assert len(fake.calls) == 1 and "--dry_run" in fake.calls[0]
