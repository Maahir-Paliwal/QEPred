"""Collect quarterly financials from SEC XBRL company facts. Free, no key."""

import json
from argparse import ArgumentParser
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError

from pydantic import TypeAdapter

from .collect import Issuer, filings
from .contracts import Financial
from .prices import Split as PriceSplit
from .secfacts import FACTS, company_facts, periods
from .wayback import Client, Stopped
from .xbrl import (
    FIELDS,
    Builder,
    ListedSplit,
    Provenance,
    Result,
    deduplicate,
    extract,
    index_filings,
)

type Listing = tuple[dict[str, list[ListedSplit]], date]


def listing(prices: Path) -> Listing:
    """Splits by ticker from a price run, and the date its corporate-action listing starts."""
    run = json.loads((prices / "run.json").read_text())
    splits = TypeAdapter(dict[str, list[PriceSplit]]).validate_json(
        json.dumps({t: v["splits"] for t, v in run["tickers"].items()})
    )
    by_ticker = {t: [ListedSplit(s.ex_date, s.ratio) for s in v] for t, v in splits.items()}
    return by_ticker, date.fromisoformat(run["start"])


def gather(client: Client, issuer: Issuer, since: date, listed: Listing | None = None) -> Result:
    """Every vintage of the issuer's quarters. With a price `listed`, its splits back up the
    share-count split detection; a ticker missing from it raises KeyError."""
    data = company_facts(client, issuer.cik)
    accepted = {f.accession: (f.form, f.accepted) for _, f in filings(client, issuer.cik)}
    facts, audit = extract(issuer.company, data)
    facts, conflicts = deduplicate(issuer.company, facts)
    reference = {(p.start, p.end): (p.fiscal_year, p.fiscal_quarter) for p in periods(data)}
    splits, coverage = ([], None) if listed is None else (listed[0][issuer.ticker], listed[1])
    filed = index_filings(facts, accepted)
    builder = Builder(issuer.company, issuer.cik, facts, filed, reference, splits, coverage)
    url = f"{FACTS}/CIK{issuer.cik:010d}.json"
    result = builder.build(client.retrieved(url), since)
    result.audit[:0] = [a for a in audit + conflicts if a.period_end and a.period_end >= since]
    return result


def switches(rows: list[Financial], provenance: list[Provenance], name: str) -> list[str]:
    """Concept changes between consecutive original quarters."""
    used = {p.source_id: p.concepts.get(name) for p in provenance if p.vintage == "original"}
    out, last = [], None
    for row in sorted(rows, key=lambda r: r.period_end):
        concept = used.get(row.source_id)
        if concept and last and concept != last:
            out.append(f"{row.fiscal_year}Q{row.fiscal_quarter}: {last} -> {concept}")
        last = concept or last
    return out


def summarize(issuer: Issuer, result: Result, years: tuple[int, int]) -> dict[str, Any]:
    rows = [r for r in result.original if years[0] <= r.fiscal_year <= years[1]]
    ids = {r.source_id for r in rows}
    original = [p for p in result.provenance if p.vintage == "original" and p.source_id in ids]
    q4 = {r.source_id for r in rows if r.fiscal_quarter == 4}
    restated = Counter(
        a.reason.split(";")[0]
        for a in result.audit
        if a.kind == "restated" and a.fiscal_year and years[0] <= a.fiscal_year <= years[1]
    )
    return dict(
        company=issuer.company,
        ticker=issuer.ticker,
        quarters=len(rows),
        first=min((f"{r.fiscal_year}Q{r.fiscal_quarter}" for r in rows), default=None),
        last=max((f"{r.fiscal_year}Q{r.fiscal_quarter}" for r in rows), default=None),
        coverage={k: sum(getattr(r, k) is not None for r in rows) for k in FIELDS},
        derived={k: sum(k in p.derived for p in original) for k in FIELDS},
        missing_eps=sum(r.eps is None for r in rows),
        missing_q4_eps=sum(r.eps is None and r.source_id in q4 for r in rows),
        restated_vintages=dict(restated),
        concepts={
            k: dict(Counter(p.concepts[k] for p in original if k in p.concepts)) for k in FIELDS
        },
        switches={k: s for k in FIELDS if (s := switches(rows, original, k))},
        inexact_acceptance=sum(not p.exact_acceptance for p in original),
        splits=[
            dict(
                ratio=s.ratio,
                last_old=s.last_old,
                first_new=s.first_new,
                evidence=s.evidence,
                source=s.source,
            )
            for s in result.splits
        ],
        listed_splits=result.listing,
        excluded=dict(Counter(a.reason for a in result.audit if a.kind == "excluded")),
    )


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("issuers", type=Path, help="JSON list of company, ticker and cik")
    parser.add_argument("output", type=Path, help="directory rewritten on each run")
    parser.add_argument("--cache", type=Path, default=Path("data/raw/sec"))
    parser.add_argument("--prices", type=Path, help="price run whose listed splits back up SEC's")
    parser.add_argument("--since", type=date.fromisoformat, default=date(2014, 1, 1))
    parser.add_argument("--summary-years", type=int, nargs=2, default=(2016, 2026))
    parser.add_argument("--pause", type=float, default=1, help="seconds between requests")
    parser.add_argument("--seconds", type=float, default=600, help="stop and resume later")
    args = parser.parse_args()
    issuers = TypeAdapter(list[Issuer]).validate_json(args.issuers.read_bytes())
    client = Client(args.cache, args.seconds, pause=args.pause)
    listed = None if args.prices is None else listing(args.prices)
    total = Result()
    companies: list[dict[str, Any]] = []
    failed: dict[str, str] = {}
    note = "complete"
    for issuer in issuers:
        try:
            result = gather(client, issuer, args.since, listed)
        except Stopped as stop:
            note = f"stopped early, rerun to resume: {stop}"
            break
        except (HTTPError, URLError, TimeoutError, KeyError, ValueError) as error:
            failed[issuer.company] = f"{type(error).__name__}: {error}"
            continue
        for name in ("original", "restated", "provenance", "audit"):
            getattr(total, name).extend(getattr(result, name))
        companies.append(summarize(issuer, result, tuple(args.summary_years)))
    if failed and note == "complete":
        note = "incomplete: some issuers failed"
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in (
        ("quarterly_financials", total.original),
        ("restated_financials", total.restated),
        ("provenance", total.provenance),
        ("audit", total.audit),
    ):
        lines = "".join(r.model_dump_json() + "\n" for r in rows)
        (args.output / f"{name}.jsonl").write_text(lines)
    run = dict(
        status=note,
        created=datetime.now().astimezone().isoformat(),
        since=args.since.isoformat(),
        prices=None if args.prices is None else str(args.prices),
        issuers=len(issuers),
        issuers_done=len(companies),
        failed=failed,
        records=dict(original=len(total.original), restated=len(total.restated)),
        audit=dict(Counter(a.kind for a in total.audit)),
        companies=companies,
    )
    (args.output / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(json.dumps({k: v for k, v in run.items() if k != "companies"}), client.requests)


if __name__ == "__main__":
    main()
