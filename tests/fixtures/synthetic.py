"""Deterministic, fictional archive. Includes warmup history and no real securities."""

import json
from datetime import date, timedelta
from pathlib import Path

from qepred.timing import calendar, session_close


def model_info(name: str, end: str) -> dict[str, object]:
    return dict(
        model=name, revision="fixture", license="fictional", training_data_end=end, released_at=None
    )


def encoder_info(dimensions: int, end: str = "2015-01-01T00:00Z") -> dict[str, object]:
    """Fictional models whose training text ends before every fixture cutoff."""
    return dict(
        embedding=model_info("fake-embedding", end),
        sentiment=model_info("fake-sentiment", end),
        dimensions=dimensions,
    )


def generate(folder: Path, firms: int = 1, quarters: int = 8) -> None:
    folder.mkdir(exist_ok=True, parents=True)
    tables = {
        key: []
        for key in (
            "companies",
            "earnings_events",
            "consensus_snapshots",
            "quarterly_financials",
            "market_prices",
            "news_articles",
            "news_retrievals",
        )
    }

    def add(table, company, at, **fields):
        tables[table].append(
            dict(
                source="fake",
                source_id=f"{table}-{len(tables[table])}",
                company=company,
                effective_timestamp=at,
                retrieval_timestamp="2026-01-01T00:00Z",
                **fields,
            )
        )

    info = dict(
        schema_version="v0.1",
        snapshot_id="fixture",
        providers={"fake": "1"},
        universe_method="synthetic",
        survivorship_notes="synthetic",
        benchmark="index",
    )
    (folder / "snapshot.json").write_text(json.dumps(info))
    basis = dict(
        currency="USD",
        unit="ones",
        duration="quarter",
        eps_basis="GAAP",
        shares="diluted",
        revenue_basis="GAAP",
        split_basis="original",
    )
    for n in range(firms):
        company = f"id{n}"
        add(
            "companies",
            company,
            "2015-01-01T00:00Z",
            ticker=f"T{n}",
            megacap=n % 3 == 0,
            sector=f"group{n % 2}",
        )
        previous = None
        for q in range(quarters):
            year = 2016 + q // 4
            start = date(year, 1 + 3 * (q % 4), 1)
            end = date(year + int(q % 4 == 3), 1 + 3 * ((q + 1) % 4), 1) - timedelta(days=1)
            day = calendar().date_to_session(str(end + timedelta(days=28)), direction="next").date()
            close = session_close(day)
            at = close - timedelta(minutes=5)
            released = close + timedelta(minutes=15)
            eps = 0.1 * (q + n)
            revenue = 100 + q + n
            period = dict(
                fiscal_year=year,
                fiscal_quarter=q % 4 + 1,
                period_start=start,
                period_end=end,
                basis=basis,
            )
            actual = dict(eps=eps + (q % 3 - 1) * 0.05, revenue=revenue + (n + q) % 5 - 2)
            add(
                "earnings_events",
                company,
                released,
                **period,
                **actual,
                earnings_timestamp=released,
                schedule_known_at=at - timedelta(days=10),
                timing="AMC",
            )
            add(
                "consensus_snapshots",
                company,
                at,
                **period,
                eps=eps,
                revenue=revenue,
                analyst_count_eps=12,
                analyst_count_revenue=16,
            )
            add(
                "quarterly_financials",
                company,
                released,
                **period,
                **actual,
                net_income=10,
                gross_profit=20,
                operating_income=15,
            )
            if previous:
                add(
                    "news_retrievals",
                    company,
                    at,
                    start=previous,
                    end=at,
                    error=None,
                    article_count=3,
                )
                for w in range(3):
                    published = previous + (at - previous) * (1 + 2 * w) / 6
                    add(
                        "news_articles",
                        company,
                        published,
                        published=published,
                        publisher="wire",
                        headline=f"Fictional story {n} {q} {w}",
                    )
            previous = released
        for i, d in enumerate(calendar().sessions_in_range("2016-03-01", str(day))):
            for symbol in [company, "index"] if n == 0 else [company]:
                add(
                    "market_prices",
                    symbol,
                    session_close(d.date()),
                    session=d.date(),
                    close=100 + i * (1 if symbol == "index" else 2),
                    volume=500 + i,
                    split_basis="original",
                )
    for name, rows in tables.items():
        with (folder / f"{name}.jsonl").open("x") as f:
            for row in rows:
                print(json.dumps(row, default=lambda v: v.isoformat()), file=f)
    from random import Random

    from qepred.encoding import text_id

    rng = Random(27)
    (folder / "encoder.json").write_text(json.dumps(encoder_info(64)))
    with (folder / "article_embeddings.jsonl").open("x") as stream:
        for article in tables["news_articles"]:
            print(
                json.dumps(
                    dict(
                        text_sha256=text_id(article["headline"]),
                        vector=[rng.gauss() for _ in range(64)],
                        sentiment=rng.uniform(-1, 1),
                    )
                ),
                file=stream,
            )


if __name__ == "__main__":
    import sys

    generate(Path(sys.argv[1]), firms=6, quarters=36)
