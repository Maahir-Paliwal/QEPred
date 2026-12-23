"""Assemble the free collectors' raw outputs into a normalized archive (docs/archive.md).

Rules for the preliminary free-data run (spec §14), chosen to be simple and point in time:

- Events: one per Alpha Vantage reported quarter mapped to an SEC fiscal period. The release
  is the 8-K item 2.02 filing `collect.releases` matches to the provider date, and
  `earnings_timestamp` is its acceptance. Releases that are provisional, that follow an earlier
  item 2.02 filing after quarter end, or whose time disagrees with the provider's category
  (including releases during the session) are excluded. `schedule_known_at` is the release
  date minus 7 calendar days, flagged `schedule_assumed`.
- Actuals: EPS is the provider's adjusted reported EPS, available at the release. Revenue is
  SEC GAAP revenue from the original vintage, available at that filing. The event becomes
  effective when both are public. Every financial vintage pairs the provider EPS with that
  SEC vintage, so events, history and consensus share one basis.
- News: an article version modified after the cutoff of the window it was published in is
  dropped from that window (§14). One coverage receipt per event window counts the distinct
  articles left, and fails when any configured source does not cover the whole window.

Every exclusion and quality flag is written to `assembly_audit.jsonl`.
"""

import json
from argparse import ArgumentParser
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from hashlib import sha256
from pathlib import Path
from typing import Any

from pydantic import BaseModel, TypeAdapter

from .alphavantage import Response, cached
from .archive import Snapshot
from .collect import Issuer, ReleaseTime, releases
from .contracts import (
    Article,
    Basis,
    Company,
    Consensus,
    Event,
    Financial,
    Key,
    Price,
    Quarter,
    Retrieval,
    Source,
)
from .quality import HISTORY, Comparison, gaap_labels, plausibility, self_consistency
from .timing import ET, Excluded, cutoff
from .wayback import Client, Stopped

VERSION = "assemble-v1"
COMBINED = "alphavantage+sec"  # events and financials: provider EPS with SEC GAAP figures
COVERAGE = "news-coverage"
UNIVERSE = "universe"
BENCHMARK = "SPY"
BUFFER_MINUTES = 5  # Alpha Vantage consensus is effective at the 5-minute cutoff
SCHEDULE_LEAD = timedelta(days=7)
BLOCKING_RELEASE_FLAGS = {"earlier_item_202_filing"}
# Hand-maintained GICS sectors for the 30-company universe (spec §14).
SECTORS = {
    "AAPL": "Information Technology",
    "MSFT": "Information Technology",
    "NVDA": "Information Technology",
    "INTC": "Information Technology",
    "CSCO": "Information Technology",
    "AMZN": "Consumer Discretionary",
    "HD": "Consumer Discretionary",
    "MCD": "Consumer Discretionary",
    "NKE": "Consumer Discretionary",
    "SBUX": "Consumer Discretionary",
    "GOOGL": "Communication Services",
    "NFLX": "Communication Services",
    "VZ": "Communication Services",
    "DIS": "Communication Services",
    "XOM": "Energy",
    "CVX": "Energy",
    "KO": "Consumer Staples",
    "PEP": "Consumer Staples",
    "PG": "Consumer Staples",
    "WMT": "Consumer Staples",
    "COST": "Consumer Staples",
    "JNJ": "Health Care",
    "LLY": "Health Care",
    "PFE": "Health Care",
    "MRK": "Health Care",
    "UNH": "Health Care",
    "CAT": "Industrials",
    "HON": "Industrials",
    "UNP": "Industrials",
    "BA": "Industrials",
}
# The four companies of the universe above $900B market capitalisation at 2019-12-31.
MEGACAP = frozenset({"AAPL", "MSFT", "AMZN", "GOOGL"})
MEGACAP_RULE = "the four largest by market capitalisation at 2019-12-31 (each above $900B)"


@dataclass
class Inputs:
    alphavantage: Path
    sec_financials: Path
    disclosures: Path
    sec_cache: Path
    prices: Path | None = None  # market_prices.jsonl of contracts.Price, benchmark SPY
    gdelt: Path | None = None  # directory with news_articles.jsonl and news_retrievals.jsonl


@dataclass
class Audit:
    rows: list[dict[str, Any]] = field(default_factory=list)

    def add(self, table: str, kind: str, reason: str, row: Any = None, **extra: Any) -> None:
        item: dict[str, Any] = dict(table=table, kind=kind, reason=reason)
        values = row if isinstance(row, dict) else vars(row) if isinstance(row, BaseModel) else {}
        for k in ("company", "source_id", "fiscal_year", "fiscal_quarter"):
            item[k] = values.get(k)
        self.rows.append(item | extra)


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def table[T: Source](path: Path, model: type[T]) -> list[T]:
    return [model.model_validate_json(line) for line in path.read_text().splitlines() if line]


def stamp(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


def public_at(row: dict[str, Any]) -> datetime | None:
    """When the provider's reported EPS was public: the release 8-K's acceptance, or its EDGAR
    publication when it was filed the evening before a pre-market release."""
    times = [t for t in (stamp(row["accepted"]), stamp(row["earnings_timestamp"])) if t]
    return max(times, default=None)


def release_problem(row: dict[str, Any], found: ReleaseTime | None) -> str | None:
    """Why a provider quarter cannot be an event, or None."""
    if row["agreement"] != "agree" or row["earnings_timestamp"] is None:
        return f"release time unverified or during the session ({row['agreement']})"
    if found is None:
        return "no matching release in collect.releases"
    if found.provisional:
        return f"provisional release time ({found.rule})"
    flags = BLOCKING_RELEASE_FLAGS & {*found.flags, *row["flags"]}
    if flags:
        return f"release flagged {', '.join(sorted(flags))}"
    return None


def factor(row: Quarter) -> float:
    return float(row.basis.split_basis.rsplit(":x", 1)[1])


def as_filed(original: Financial, latest: Financial) -> tuple[Basis, float]:
    """A quarter's basis as first filed, and the factor that undoes the provider's restatement.

    Alpha Vantage EARNINGS restates EPS for later splits, while EARNINGS_ESTIMATES keeps each
    quarter's own share basis (NFLX consensus is 10 times its restated EPS before the 2025
    split). Multiplying by the SEC split epochs' ratio recovers EPS as reported, so actuals,
    history and consensus share the quarter's as-filed basis without later knowledge.
    """
    return Basis(
        currency="USD",
        unit="ones",
        duration="quarter",
        eps_basis="adjusted",
        shares="diluted",
        revenue_basis="GAAP",
        split_basis=original.basis.split_basis,
    ), factor(latest) / factor(original)


def consensus_problem(
    c: Consensus, event: Event, company_events: list[Event], week_ago: float | None
) -> tuple[str, str] | None:
    """The quality rule a consensus snapshot fails (A or B, §14), with its reason."""
    earlier = sorted(
        (e for e in company_events if e.period_end < event.period_end), key=lambda e: e.period_end
    )
    scales = [factor(earlier[-1]) / factor(event)] if earlier else []
    problem = self_consistency(c.eps, week_ago, scales)
    if problem:
        return "A", f"consensus self-consistency: {problem}"
    visible = [e for e in earlier if e.effective_timestamp <= c.effective_timestamp]
    trailing = [
        (None if e.eps is None else e.eps * factor(e) / factor(event), e.revenue)
        for e in visible[-HISTORY:]
    ]
    problem = plausibility(c.eps, c.revenue, trailing)
    return ("B", f"consensus implausible against trailing actuals: {problem}") if problem else None


def gaap_comparisons(reported: list[dict[str, Any]], since: date) -> list[Comparison]:
    return [
        Comparison(
            (r["company"], r["fiscal_year"] * 4 + r["fiscal_quarter"]),
            date.fromisoformat(r["period_end"]),
            stamp(r.get("cutoff")),
            r.get("eps_equals_gaap"),
        )
        for r in reported
        if r["fiscal_year"] is not None and date.fromisoformat(r["period_end"]) >= since
    ]


def events(
    reported: list[dict[str, Any]],
    found: list[ReleaseTime],
    originals: dict[tuple[str, date, date], Financial],
    since: date,
    audit: Audit,
) -> list[Event]:
    latest = max(originals.values(), key=lambda f: f.period_end)
    by_time = {r.accepted: r for r in found}
    chosen: dict[tuple[str, date], tuple[Event, list[str]]] = {}
    ambiguous: set[tuple[str, date]] = set()
    for row in reported:
        if row["fiscal_year"] is None:
            if row["reported_date"] and date.fromisoformat(row["reported_date"]) >= since:
                audit.add("earnings_events", "excluded", "period not mapped to SEC", row)
            continue
        end = date.fromisoformat(row["period_end"])
        if end < since:
            continue
        if row["reported_eps"] is None and row["reported_date"] is None:
            audit.add("earnings_events", "excluded", "not yet reported", row)
            continue
        accepted = stamp(row["accepted"])
        release = by_time.get(accepted) if accepted else None
        problem = release_problem(row, release)
        if problem:
            audit.add("earnings_events", "excluded", problem, row)
            continue
        assert release is not None
        released = datetime.fromisoformat(row["earnings_timestamp"])
        start = date.fromisoformat(row["period_start"])
        sec = originals.get((row["company"], start, end))
        flags = ["schedule_assumed", "eps_alphavantage_adjusted_preliminary"]
        flags += [f for f in release.flags if f not in BLOCKING_RELEASE_FLAGS]
        if sec is None:
            audit.add("earnings_events", "excluded", "no SEC original vintage", row)
            continue
        if (sec.fiscal_year, sec.fiscal_quarter) != (row["fiscal_year"], row["fiscal_quarter"]):
            audit.add("earnings_events", "excluded", "fiscal label differs from SEC", row)
            continue
        if sec.revenue is None:
            flags.append("missing SEC original revenue")
        quarter_basis, scale = as_filed(sec, latest)
        if scale != 1:
            flags.append(f"provider EPS multiplied by {scale:g} to the as-filed split basis")
        retrieved = datetime.fromisoformat(row["retrieved"])
        revenue = sec.revenue
        effective = max(released, sec.effective_timestamp) if revenue else released
        eps = row["reported_eps"]
        local = released.astimezone(ET).date()
        event = Event(
            company=row["company"],
            source=COMBINED,
            source_id=row["source_id"],
            effective_timestamp=effective,
            retrieval_timestamp=max(retrieved, sec.retrieval_timestamp),
            fiscal_year=row["fiscal_year"],
            fiscal_quarter=row["fiscal_quarter"],
            period_start=start,
            period_end=end,
            basis=quarter_basis,
            eps=None if eps is None else round(eps * scale, 6),
            revenue=revenue,
            earnings_timestamp=released,
            schedule_known_at=datetime.combine(local - SCHEDULE_LEAD, time(), ET),
            timing=row["timing"],
        )
        key = (event.company, end)
        if key in chosen:
            ambiguous.add(key)
        chosen[key] = (event, flags)
    kept = []
    for key, (event, flags) in chosen.items():
        if key in ambiguous:
            audit.add("earnings_events", "excluded", "several provider quarters map here", event)
            continue
        for flag in flags:
            audit.add("earnings_events", "flag", flag, event)
        kept.append(event)
    return kept


def financials(
    vintages: list[Financial],
    reported: list[dict[str, Any]],
    since: date,
    audit: Audit,
) -> list[Financial]:
    """Each SEC vintage with provider EPS on its quarter's basis, effective once both were public."""
    first: dict[tuple[date, date], Financial] = {}
    for f in sorted(vintages, key=lambda f: f.effective_timestamp):
        first.setdefault((f.period_start, f.period_end), f)
    latest = max(first.values(), key=lambda f: f.period_end)
    eps: dict[tuple[date, date], tuple[float | None, datetime | None, datetime]] = {}
    for row in reported:
        if row["period_start"]:
            span = (date.fromisoformat(row["period_start"]), date.fromisoformat(row["period_end"]))
            eps[span] = (
                row["reported_eps"],
                public_at(row),
                datetime.fromisoformat(row["retrieved"]),
            )
    rows: dict[tuple[str, datetime], Financial] = {}
    for v in vintages:
        if v.period_end < since:
            continue
        value, available, retrieved = eps.get((v.period_start, v.period_end), (None, None, None))
        reason = None
        if value is None:
            reason = "no provider adjusted EPS"
        elif available is None:
            reason, value = "provider EPS release time unknown", None
        effective = max(v.effective_timestamp, available) if available else v.effective_timestamp
        quarter_basis, scale = as_filed(first[v.period_start, v.period_end], latest)
        record = Financial(
            **v.model_dump(
                exclude={"source", "basis", "eps", "diluted_shares", "effective_timestamp"}
                | {"retrieval_timestamp"}
            ),
            source=COMBINED,
            basis=quarter_basis,
            eps=None if value is None else round(value * scale, 6),
            diluted_shares=None,  # as-filed share counts are on another split basis
            effective_timestamp=effective,
            retrieval_timestamp=max(v.retrieval_timestamp, retrieved or v.retrieval_timestamp),
        )
        if reason:
            audit.add("quarterly_financials", "flag", reason, record)
        identity = (record.source_id, record.effective_timestamp)
        if identity in rows:
            audit.add(
                "quarterly_financials", "excluded", "superseded at the same time", rows[identity]
            )
        rows[identity] = record
    return list(rows.values())


@dataclass(frozen=True)
class Window:
    event: Event
    start: datetime  # previous release
    end: datetime  # cutoff


def windows(kept: dict[Key, Event]) -> list[Window]:
    found = []
    for key, event in kept.items():
        prior = kept.get((key[0], key[1] - 1))
        if prior is None or prior.earnings_timestamp is None:
            continue
        try:
            end = cutoff(event, BUFFER_MINUTES)
        except Excluded:
            continue
        if prior.earnings_timestamp < end:
            found.append(Window(event, prior.earnings_timestamp, end))
    return found


def drop_out(articles: list[Article], spans: list[Window], audit: Audit) -> list[Article]:
    """Remove versions modified after the cutoff of the window they were published in."""
    by_company = defaultdict(list)
    for w in spans:
        by_company[w.event.company].append(w)
    kept = []
    for a in articles:
        late = [
            w
            for w in by_company[a.company]
            if w.start <= a.published <= w.end and a.effective_timestamp > w.end
        ]
        if late:
            audit.add("news_articles", "excluded", "modified after its window's cutoff (§14)", a)
        else:
            kept.append(a)
    return kept


def merged(retrievals: list[Retrieval]) -> list[tuple[datetime, datetime]]:
    spans: list[tuple[datetime, datetime]] = []
    for r in sorted(retrievals, key=lambda r: r.start):
        if spans and r.start <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(spans[-1][1], r.end))
        else:
            spans.append((r.start, r.end))
    return spans


def gdelt_problems(
    receipts: list[Retrieval], articles: list[Article], audit: Audit
) -> dict[str, tuple[list[tuple[datetime, datetime]], list[Retrieval]]]:
    """Per company: covered spans of successful, count-consistent receipts, and failures."""
    out: dict[str, tuple[list[tuple[datetime, datetime]], list[Retrieval]]] = {}
    by_company = defaultdict(list)
    for r in receipts:
        by_company[r.company].append(r)
    for company, rows in by_company.items():
        ids = [(a.published, a.source_id) for a in articles if a.company == company]
        good, bad = [], []
        for r in rows:
            count = len({i for t, i in ids if r.start <= t <= r.end})
            if r.error is None and r.article_count is not None and r.article_count != count:
                audit.add(
                    "news_retrievals", "excluded", f"GDELT count {r.article_count} != {count}", r
                )
                bad.append(r)
            elif r.error is None:
                good.append(r)
            else:
                bad.append(r)
        out[company] = (merged(good), bad)
    return out


def receipts(
    spans: list[Window],
    articles: list[Article],
    disclosures: tuple[datetime, datetime, set[str]],
    gdelt: dict[str, tuple[list[tuple[datetime, datetime]], list[Retrieval]]] | None,
    retrieved: datetime,
) -> list[Retrieval]:
    first, last, covered = disclosures
    out = []
    for w in spans:
        company = w.event.company
        problems = []
        if company not in covered or not first <= w.start or not w.end < last:
            problems.append("outside disclosures collection")
        if gdelt is not None:
            good, bad = gdelt.get(company, ([], []))
            if not any(a <= w.start and w.end <= b for a, b in good):
                start = good[0][0] if good else None
                problems.append(
                    "window starts before GDELT coverage"
                    if start and w.start < start
                    else "GDELT coverage gap"
                )
            if any(r.start <= w.end and w.start <= r.end for r in bad):
                problems.append("GDELT retrieval failed")
        ids = {
            (a.source, a.source_id)
            for a in articles
            if a.company == company and w.start <= a.published <= w.end
        }
        e = w.event
        out.append(
            Retrieval(
                company=company,
                source=COVERAGE,
                source_id=f"{company}/{e.fiscal_year}Q{e.fiscal_quarter}",
                effective_timestamp=max(retrieved, w.end),
                retrieval_timestamp=max(retrieved, w.end),
                start=w.start,
                end=w.end,
                error="; ".join(problems) or None,
                article_count=None if problems else len(ids),
            )
        )
    return out


def write(path: Path, rows: Iterable[BaseModel | dict[str, Any]]) -> int:
    count = 0
    with path.open("x") as stream:
        for row in rows:
            text = row.model_dump_json() if isinstance(row, BaseModel) else json.dumps(row)
            stream.write(text + "\n")
            count += 1
    return count


def span(times: Iterable[datetime]) -> str:
    values = sorted({t.date().isoformat() for t in times})
    return f"{values[0]}..{values[-1]}" if values else "none"


def assemble(
    universe: Path,
    inputs: Inputs,
    out: Path,
    since: date,
    universe_as_of: datetime,
    find: Callable[[Issuer, Response], list[ReleaseTime]] | None = None,
) -> dict[str, Any]:
    issuers = TypeAdapter(list[Issuer]).validate_json(universe.read_bytes())
    audit = Audit()
    av = inputs.alphavantage
    reported_all = lines(av / "reported.jsonl")
    av_run = json.loads((av / "run.json").read_text())
    sec_run = json.loads((inputs.sec_financials / "run.json").read_text())
    if sec_run.get("failed"):
        raise ValueError(f"SEC financials run has failures: {sec_run['failed']}")
    originals_all = table(inputs.sec_financials / "quarterly_financials.jsonl", Financial)
    restated_all = table(inputs.sec_financials / "restated_financials.jsonl", Financial)
    consensus_all = table(av / "consensus_snapshots.jsonl", Consensus)
    sec_client = Client(inputs.sec_cache, seconds=0)  # cached filings only, never fetched
    find = find or (lambda issuer, earnings: releases(sec_client, issuer.cik, earnings))

    companies: list[Company] = []
    all_events: dict[Key, Event] = {}
    all_financials: list[Financial] = []
    for issuer in issuers:
        reported = [r for r in reported_all if r["company"] == issuer.company]
        originals = {
            (f.company, f.period_start, f.period_end): f
            for f in originals_all
            if f.company == issuer.company
        }
        earnings = cached(av / "cache", "EARNINGS", issuer.ticker)
        missing = [
            name
            for name, ok in (
                ("Alpha Vantage reported EPS", reported and earnings),
                ("SEC financials", originals),
                ("sector", issuer.ticker in SECTORS),
            )
            if not ok
        ]
        if missing:
            audit.add("companies", "excluded", f"missing {', '.join(missing)}", issuer.model_dump())
            continue
        assert earnings is not None
        try:
            found = find(issuer, earnings)
        except Stopped as error:
            audit.add(
                "companies", "excluded", f"SEC filings not cached: {error}", issuer.model_dump()
            )
            continue
        company_events = events(reported, found, originals, since, audit)
        if not company_events:
            audit.add("companies", "excluded", "no events", issuer.model_dump())
            continue
        vintages = [*originals.values(), *(f for f in restated_all if f.company == issuer.company)]
        all_financials += financials(vintages, reported, since, audit)
        for e in company_events:
            all_events[e.key] = e
        companies.append(
            Company(
                company=issuer.company,
                source=UNIVERSE,
                source_id=issuer.ticker,
                effective_timestamp=universe_as_of,
                retrieval_timestamp=earnings.retrieved,
                ticker=issuer.ticker,
                sector=SECTORS[issuer.ticker],
                megacap=issuer.ticker in MEGACAP,
            )
        )
    names = {c.company for c in companies}

    week_ago = {
        (r["company"], r["period_end"]): r["eps_days_ago"].get("7")
        for r in lines(av / "estimates.jsonl")
        if r["period_end"]
    }
    by_company: dict[str, list[Event]] = defaultdict(list)
    for e in all_events.values():
        by_company[e.company].append(e)
    consensus = []
    for c in consensus_all:
        if c.company not in names:
            continue
        event = all_events.get(c.key)
        if event is None:
            audit.add("consensus_snapshots", "excluded", "event not in archive", c)
            continue
        if c.basis.split_basis.startswith("alphavantage-"):
            # EARNINGS_ESTIMATES values are on the quarter's own share basis (see as_filed).
            c = c.model_copy(
                update={
                    "basis": c.basis.model_copy(update=dict(split_basis=event.basis.split_basis))
                }
            )
            audit.add("consensus_snapshots", "flag", "split basis relabelled as filed", c)
        if c.basis != event.basis:
            audit.add("consensus_snapshots", "flag", "basis differs from event", c)
        quality = consensus_problem(
            c, event, by_company[c.company], week_ago.get((c.company, str(c.period_end)))
        )
        if quality:
            audit.add("consensus_snapshots", "excluded", quality[1], c, rule=quality[0])
            continue
        audit.add("consensus_snapshots", "flag", "preliminary, undated (§14)", c)
        consensus.append(c)
    for company in sorted(names):
        provider = [r for r in reported_all if r["company"] == company]
        for key, reason in gaap_labels(gaap_comparisons(provider, since)).items():
            event = all_events.get(key)
            if event is None or event.eps is None:
                continue
            rule = "C-switch" if reason.startswith("provider_basis_switch_gaap") else "C"
            all_events[key] = event.model_copy(update={"eps": None})
            audit.add("earnings_events", "excluded", f"EPS label: {reason}", event, rule=rule)

    spans = windows(all_events)
    articles = [
        a for a in table(inputs.disclosures / "news_articles.jsonl", Article) if a.company in names
    ]
    run = json.loads((inputs.disclosures / "run.json").read_text())
    failed = [
        r
        for r in lines(inputs.disclosures / "rejected.jsonl")
        if r["status"] == "failed" and r["company"] in names
    ]
    collected = {r["company"] for r in lines(inputs.disclosures / "coverage.jsonl")}
    if run["status"] != "complete":
        audit.add("news_retrievals", "flag", f"disclosures run: {run['status']}")
    for company in {r["company"] for r in failed}:
        collected.discard(company)
        audit.add(
            "news_retrievals", "flag", "disclosures had failed requests", {"company": company}
        )

    def midnight(day: str) -> datetime:
        return datetime.combine(date.fromisoformat(day), time(), ET)

    disclosures = (midnight(run["start"]), midnight(run["end"]), collected)
    gdelt = None
    gdelt_receipts: list[Retrieval] = []
    if inputs.gdelt:
        found_articles = table(inputs.gdelt / "news_articles.jsonl", Article)
        gdelt_receipts = table(inputs.gdelt / "news_retrievals.jsonl", Retrieval)
        mine = [a for a in found_articles if a.company in names]
        articles += mine
        gdelt = gdelt_problems([r for r in gdelt_receipts if r.company in names], mine, audit)
    articles = drop_out(articles, spans, audit)
    latest = max(a.retrieval_timestamp for a in articles) if articles else universe_as_of
    coverage = receipts(spans, articles, disclosures, gdelt, latest)
    for r in coverage:
        if r.error:
            audit.add("news_retrievals", "flag", r.error, r)

    prices: list[Price] = []
    if inputs.prices:
        for p in table(inputs.prices, Price):
            if p.company in names or p.company == BENCHMARK:
                prices.append(p)
            else:
                audit.add("market_prices", "excluded", "company not in archive", p)

    tables: dict[str, list[Any]] = dict(
        companies=companies,
        earnings_events=sorted(all_events.values(), key=lambda e: (e.company, e.key[1])),
        consensus_snapshots=consensus,
        quarterly_financials=sorted(
            all_financials, key=lambda f: (f.company, f.key[1], f.effective_timestamp)
        ),
        market_prices=prices,
        news_articles=sorted(articles, key=lambda a: (a.company, a.published, a.source_id)),
        news_retrievals=coverage,
    )
    hashes = {
        str(p): digest(p)
        for p in [
            universe,
            av / "reported.jsonl",
            av / "consensus_snapshots.jsonl",
            av / "estimates.jsonl",
            inputs.sec_financials / "quarterly_financials.jsonl",
            inputs.sec_financials / "restated_financials.jsonl",
            inputs.disclosures / "news_articles.jsonl",
            *([inputs.prices] if inputs.prices else []),
            *([inputs.gdelt / "news_articles.jsonl"] if inputs.gdelt else []),
            *([inputs.gdelt / "news_retrievals.jsonl"] if inputs.gdelt else []),
        ]
    }
    short = {str(p): h[:12] for p, h in hashes.items()}
    providers = {
        UNIVERSE: f"{universe.name} sha256:{short[str(universe)]}; sectors: hand-maintained "
        f"GICS map ({VERSION}); megacap: {MEGACAP_RULE}",
        "alphavantage": f"EARNINGS_ESTIMATES retrieved {span(c.retrieval_timestamp for c in consensus)}"
        f", run {av_run.get('run_at')}; undated, assumed effective at the {BUFFER_MINUTES}-minute "
        "cutoff; preliminary (§14)",
        COMBINED: f"{VERSION}: EPS = Alpha Vantage EARNINGS reportedEPS (adjusted, retrieved "
        f"{span(datetime.fromisoformat(r['retrieved']) for r in reported_all)}); revenue and "
        f"income = SEC companyfacts vintages (run {sec_run.get('created')}); release = 8-K item "
        "2.02 acceptance; schedule_known_at = release date - 7 days (schedule_assumed, §14); "
        "EPS converted to the quarter's as-filed SEC split basis; diluted_shares omitted",
        COVERAGE: f"{VERSION}: one receipt per event window counting distinct article IDs after "
        f"the §14 drop-out; disclosures {run['start']}..{run['end']} ({run['status']})"
        + ("; GDELT receipts" if inputs.gdelt else "; no GDELT, disclosures only"),
    }
    exported = (
        f"GDELT export sha256:{short[str(inputs.gdelt / 'news_articles.jsonl')]}"
        if inputs.gdelt
        else ""
    )
    for a in articles:
        if a.source not in providers:
            providers[a.source] = (
                f"disclosures run {run['start']}..{run['end']} ({run['status']})"
                if a.source in ("prnewswire", "sec-8k")
                else exported
            )
    for p in prices:
        if p.source not in providers and inputs.prices:
            providers[p.source] = f"{inputs.prices.name} sha256:{short[str(inputs.prices)]}"
    snapshot = Snapshot(
        schema_version="v0.1",
        snapshot_id=out.name,
        providers=providers,
        universe_method=(
            f"{len(issuers)} hand-picked, currently listed, non-financial US large caps with heavy "
            f"news and analyst coverage (spec §14), {len(companies)} assembled. Membership was "
            f"chosen in 2026 and is dated {universe_as_of:%Y-%m-%d} only so that the runner accepts "
            f"it; sectors are current GICS sectors; megacap is {MEGACAP_RULE}."
        ),
        survivorship_notes=(
            "Survivorship-biased: only currently listed firms with free consensus history were "
            "chosen. No delisted, acquired or failed companies are included."
        ),
        benchmark=BENCHMARK,
    )
    out.mkdir(parents=True, exist_ok=False)
    (out / "snapshot.json").write_text(snapshot.model_dump_json(indent=2) + "\n")
    counts = {name: write(out / f"{name}.jsonl", rows) for name, rows in tables.items()}
    write(out / "assembly_audit.jsonl", audit.rows)
    summary = dict(
        version=VERSION,
        since=since.isoformat(),
        universe_as_of=universe_as_of.isoformat(),
        buffer_minutes=BUFFER_MINUTES,
        inputs=hashes,
        prices="supplied" if inputs.prices else "absent: market features will be missing",
        news="disclosures and GDELT" if inputs.gdelt else "disclosures only",
        counts=counts,
        audit=dict(
            Counter(f"{r['table']} {r['kind']}: {r['reason']}" for r in audit.rows).most_common()
        ),
    )
    (out / "assembly.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--universe", type=Path, required=True, help="JSON issuer list")
    parser.add_argument("--out", type=Path, required=True, help="new archive directory")
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--sec-financials", type=Path, help="default RAW/sec_financials")
    parser.add_argument("--disclosures", type=Path, help="default RAW/disclosures")
    parser.add_argument("--prices", type=Path, help="market_prices.jsonl of Price records")
    parser.add_argument("--gdelt", type=Path, help="directory of GDELT Article and Retrieval")
    parser.add_argument("--since", type=date.fromisoformat, default=date(2015, 1, 1))
    parser.add_argument(
        "--universe-as-of",
        type=datetime.fromisoformat,
        default=datetime(2018, 1, 1, tzinfo=UTC),
        help="effective time given to company records; at or before train_start",
    )
    args = parser.parse_args()
    raw = args.raw
    inputs = Inputs(
        alphavantage=raw / "alphavantage",
        sec_financials=args.sec_financials or raw / "sec_financials",
        disclosures=args.disclosures or raw / "disclosures",
        sec_cache=raw / "sec",
        prices=args.prices,
        gdelt=args.gdelt,
    )
    summary = assemble(args.universe, inputs, args.out, args.since, args.universe_as_of)
    print(json.dumps({k: summary[k] for k in ("counts", "prices", "news", "audit")}, indent=2))


if __name__ == "__main__":
    main()
