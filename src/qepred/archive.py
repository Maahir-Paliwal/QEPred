"""Read-only provider for normalized, versioned JSON Lines exports."""

from collections import defaultdict
from collections.abc import Iterator
from datetime import date, datetime
from hashlib import sha256
from pathlib import Path
from typing import Literal

from .contracts import (
    Article,
    Company,
    Consensus,
    Event,
    Financial,
    Key,
    Price,
    Record,
    Retrieval,
    Source,
)
from .timing import calendar, session_close


class Snapshot(Record):
    schema_version: Literal["v0.1"]
    snapshot_id: str
    providers: dict[str, str]
    universe_method: str
    survivorship_notes: str
    benchmark: str


def records[T: Source](
    folder: Path, table: str, model: type[T], digests: dict[str, str]
) -> Iterator[T]:
    path = folder / f"{table}.jsonl"
    digest = sha256()
    with path.open("rb") as stream:
        for number, line in enumerate(stream, 1):
            digest.update(line)
            try:
                yield model.model_validate_json(line)
            except ValueError as error:
                raise ValueError(f"{path}:{number}: {error}") from error
    digests[path.name] = digest.hexdigest()


class Archive:
    def __init__(self, folder: Path):
        raw = (folder / "snapshot.json").read_bytes()
        self.info = Snapshot.model_validate_json(raw)
        self.hashes = {"snapshot.json": sha256(raw).hexdigest()}
        self.companies: dict[str, Company] = {}
        self.events: dict[Key, Event] = {}
        self.consensus: dict[Key, list[Consensus]] = defaultdict(list)
        self.financials: dict[Key, list[Financial]] = defaultdict(list)
        self.prices: dict[tuple[str, date], list[Price]] = defaultdict(list)
        self.articles: dict[str, list[Article]] = defaultdict(list)
        self.retrievals: dict[str, list[Retrieval]] = defaultdict(list)
        self.counts: dict[str, int] = {}

        def read[T: Source](name: str, model: type[T]) -> Iterator[T]:
            seen: set[tuple[str, str, str, datetime]] = set()
            for item in records(folder, name, model, self.hashes):
                identity = (item.company, item.source, item.source_id, item.effective_timestamp)
                if identity in seen:
                    raise ValueError(f"duplicate {name} record {identity}")
                seen.add(identity)
                if item.source not in self.info.providers:
                    raise ValueError(f"unversioned source {item.source}")
                if (
                    name != "companies"
                    and item.company not in self.companies
                    and not (name == "market_prices" and item.company == self.info.benchmark)
                ):
                    raise ValueError(f"unmapped company {item.company}")
                yield item
            self.counts[name] = len(seen)

        for company in read("companies", Company):
            if company.company in self.companies:
                raise ValueError(f"ambiguous company {company.company}")
            self.companies[company.company] = company
        if self.info.benchmark in self.companies:
            raise ValueError("benchmark overlaps universe")
        periods: set[tuple[str, date]] = set()
        for event in read("earnings_events", Event):
            period = (event.company, event.period_end)
            if event.key in self.events or period in periods:
                raise ValueError(f"ambiguous event {event.key}")
            periods.add(period)
            self.events[event.key] = event
        for estimate in read("consensus_snapshots", Consensus):
            if estimate.key not in self.events:
                raise ValueError(f"orphan consensus {estimate.key}")
            self.consensus[estimate.key].append(estimate)
        for report in read("quarterly_financials", Financial):
            self.financials[report.key].append(report)
        for price in read("market_prices", Price):
            if not calendar().is_session(
                str(price.session)
            ) or price.effective_timestamp < session_close(price.session):
                raise ValueError(f"invalid close timestamp {price.source_id}")
            self.prices[price.company, price.session].append(price)
        for article in read("news_articles", Article):
            self.articles[article.company].append(article)
        for retrieval in read("news_retrievals", Retrieval):
            self.retrievals[retrieval.company].append(retrieval)


def as_of[T: Source](rows: list[T], at: datetime) -> T | None:
    eligible = [r for r in rows if r.effective_timestamp <= at]
    if not eligible:
        return None
    result = max(eligible, key=lambda r: r.effective_timestamp)
    if sum(r.effective_timestamp == result.effective_timestamp for r in eligible) > 1:
        raise ValueError(f"ambiguous {type(result).__name__} vintage {result.source_id}")
    return result
