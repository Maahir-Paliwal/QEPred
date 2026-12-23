"""Collect Alpha Vantage quarterly estimates and reported EPS within the free daily budget.

Each run requests only uncached answers, two per company, and only for companies it can
finish. Outputs are rebuilt from the cache on every run, so rerun daily until complete.
"""

import json
from argparse import ArgumentParser
from collections import Counter, defaultdict
from collections.abc import Iterable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError

from pydantic import TypeAdapter

from . import wayback
from .alphavantage import FIELDS, Budget, Client, Response, Stopped, SymbolError, api_key
from .assemble import factor
from .collect import Issuer, filings, item_202
from .contracts import Financial
from .estimates import consensus, estimates, period, release, reports
from .secfacts import Period, company_facts, periods

BLOCKING = {
    "duplicate_label",
    "period_unmapped",
    "period_ambiguous",
    "period_not_standalone_quarter",
}
EXCEPTION = (
    "Alpha Vantage estimates carry no as-of date. Used under the exception approved on "
    "2026-12-20: results are preliminary and consensus timing is unproven."
)


def fetch(
    client: Client, issuers: list[Issuer], failed: dict[str, str]
) -> tuple[list[str], str | None]:
    """Request whole companies in order until the budget or the provider stops the run."""
    pending: list[str] = []
    stop: str | None = None
    for issuer in issuers:
        missing = [f for f in FIELDS if client.cached(f, issuer.ticker) is None]
        if not missing or issuer.ticker in failed:
            continue
        if stop is None and len(missing) > client.budget.remaining():
            stop = (
                f"request budget too small for {issuer.ticker}; next at {client.budget.next_free()}"
            )
        if stop is not None:
            pending.append(issuer.ticker)
            continue
        try:
            for function in missing:
                client.fetch(function, issuer.ticker)
        except SymbolError as error:
            failed[issuer.ticker] = str(error)
        except Stopped as error:
            stop = str(error)
            pending.append(issuer.ticker)
    return pending, stop


def uncached(client: Client, issuers: list[Issuer], failed: dict[str, str]) -> list[str]:
    """Companies still missing an answer, which an offline run must not report as complete."""
    return [
        i.ticker
        for i in issuers
        if i.ticker not in failed and any(client.cached(f, i.ticker) is None for f in FIELDS)
    ]


def sec_context(sec: wayback.Client, cik: int) -> tuple[list[datetime], list[Period]]:
    """Every original 8-K item 2.02 acceptance, and fiscal quarters from company facts."""
    accepted = [f.accepted for f in item_202([f for _, f in filings(sec, cik)])]
    return accepted, periods(company_facts(sec, cik))


GAAP_TOLERANCE = 0.005  # USD per share, on the provider's split-restated basis


def gaap_equality(
    reported: float | None, gaap: float | None, scale: float | None
) -> tuple[bool | None, str | None]:
    """Whether provider EPS equals SEC diluted GAAP EPS once both are on the provider's basis.

    Alpha Vantage restates EPS for later splits; SEC values are as filed. `scale` is the shares
    per share added by splits after the quarter was filed.
    """
    if reported is None or gaap is None:
        return None, None
    if scale is None:
        return None, "gaap_split_scale_unknown"
    return abs(gaap / scale - reported) < GAAP_TOLERANCE, None


def split_scales(originals: Iterable[Financial]) -> dict[str, dict[tuple[date, date], float]]:
    """Per company and quarter, the factor that later splits added: the latest quarter's split
    basis over the quarter's own (the factor `assemble.as_filed` applies to provider EPS)."""
    by_company: dict[str, list[Financial]] = defaultdict(list)
    for row in originals:
        by_company[row.company].append(row)
    out: dict[str, dict[tuple[date, date], float]] = {}
    for company, rows in by_company.items():
        latest = factor(max(rows, key=lambda r: r.period_end))
        out[company] = {(r.period_start, r.period_end): latest / factor(r) for r in rows}
    return out


def normalize(
    issuer: Issuer,
    est: Response,
    earn: Response,
    accepted: list[datetime],
    known: list[Period],
    buffer_minutes: int,
    scales: dict[tuple[date, date], float] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Estimate rows, reported rows and contract-valid consensus snapshots for one company.

    Snapshots are written only for releases whose 8-K agrees with the provider's date and time.
    `scales` gives each quarter's later split factor (see `split_scales`), which puts SEC GAAP
    EPS on the provider's split-restated basis before comparing. Without it, no comparison.
    """
    common = {"company": issuer.company, "ticker": issuer.ticker, "preliminary": True}
    listed = reports(earn.body)
    reported = {r.label_end: r for r in listed if "duplicate_label" not in r.flags}
    est_rows, rep_rows, snapshots = [], [], []
    for r in listed:
        quarter, problem = period(r.label_end, known)
        released = release(r, accepted, buffer_minutes)
        gaap = quarter.eps_diluted if quarter else None
        scale = (scales or {}).get((quarter.start, quarter.end)) if quarter else None
        equal, problem_gaap = gaap_equality(r.reported_eps, gaap, scale)
        rep_rows.append(
            common
            | {
                "source_id": f"EARNINGS/{issuer.ticker}/{r.label_end}",
                "retrieved": earn.retrieved.isoformat(),
                "fiscal_year": quarter.fiscal_year if quarter else None,
                "fiscal_quarter": quarter.fiscal_quarter if quarter else None,
                "period_start": str(quarter.start) if quarter else None,
                "period_end": str(quarter.end) if quarter else None,
                "sec_eps_diluted_gaap": gaap,
                "sec_accession": quarter.accession if quarter else None,
                "eps_split_scale": scale,
                "eps_equals_gaap": equal,
            }
            | r.model_dump(mode="json", exclude={"flags"})
            | released.model_dump(mode="json", exclude={"flags"})
            | {
                "flags": [
                    *r.flags,
                    *released.flags,
                    *([problem] if problem else []),
                    *([problem_gaap] if problem_gaap else []),
                ]
            }
        )
    for e in estimates(est.body):
        quarter, problem = period(e.label_end, known)
        flags = [*e.flags, *([problem] if problem else [])]
        match = reported.get(e.label_end)
        when = release(match, accepted, buffer_minutes) if match else None
        if match is None:
            flags.append("unreported")
        elif match.estimated_eps is not None and e.eps is not None:
            if abs(match.estimated_eps - e.eps) >= 0.005:
                flags.append("eps_differs_from_earnings_endpoint")
        if when:
            flags += [f for f in when.flags if f not in flags]
        row = common | {
            "undated": True,
            "source_id": f"EARNINGS_ESTIMATES/{issuer.ticker}/{e.label_end}",
            "retrieved": est.retrieved.isoformat(),
            "fiscal_year": quarter.fiscal_year if quarter else None,
            "fiscal_quarter": quarter.fiscal_quarter if quarter else None,
            "period_start": str(quarter.start) if quarter else None,
            "period_end": str(quarter.end) if quarter else None,
            "assumed_effective": when.cutoff.isoformat() if when and when.cutoff else None,
        }
        if when and when.cutoff and when.agreement != "agree":
            # The release time is unverified, so the assumed effective time may follow the
            # real release (AV's reportTime is wrong for some Costco and Microsoft quarters).
            flags.append("snapshot_withheld_unverified_release")
        elif quarter and when and when.cutoff and not BLOCKING & set(flags):
            try:
                snapshot = consensus(issuer.company, e, quarter, when, est)
                snapshots.append(snapshot.model_dump(mode="json"))
            except ValueError as error:
                flags.append(f"invalid_consensus: {error}".splitlines()[0])
        est_rows.append(row | e.model_dump(mode="json", exclude={"flags"}) | {"flags": flags})
    return est_rows, rep_rows, snapshots


def write(path: Path, rows: list[dict[str, Any]]) -> None:
    partial = path.with_suffix(".part")
    partial.write_text("".join(json.dumps(r) + "\n" for r in rows))
    partial.replace(path)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("issuers", type=Path, help="JSON list of company, ticker and cik")
    parser.add_argument("output", type=Path, help="directory for JSON Lines and run.json")
    parser.add_argument("--cache", type=Path, default=Path("data/raw/alphavantage/cache"))
    parser.add_argument("--ledger", type=Path, default=Path("data/raw/alphavantage/budget.json"))
    parser.add_argument("--sec-cache", type=Path, default=Path("data/raw/web"))
    parser.add_argument("--env", type=Path, default=Path(".env"))
    parser.add_argument("--limit", type=int, default=25, help="requests per trailing 24 hours")
    parser.add_argument("--pause", type=float, default=15, help="seconds between requests")
    parser.add_argument("--buffer-minutes", type=int, default=5)
    parser.add_argument("--offline", action="store_true", help="rebuild outputs from the cache")
    parser.add_argument(
        "--sec-financials",
        type=Path,
        help="sec_financials output whose split bases put SEC GAAP EPS on the provider's basis",
    )
    parser.add_argument("--retry-failed", action="store_true", help="retry rejected symbols")
    args = parser.parse_args()
    issuers = TypeAdapter(list[Issuer]).validate_json(args.issuers.read_bytes())
    args.output.mkdir(parents=True, exist_ok=True)
    failed_path = args.output / "failed.json"
    failed: dict[str, str] = {}
    if failed_path.exists() and not args.retry_failed:
        failed = json.loads(failed_path.read_text())
    budget = Budget(args.ledger, args.limit)
    key = "" if args.offline else api_key(args.env)
    client = Client(args.cache, budget, key, args.pause)
    stop: str | None = "offline"
    if args.offline:
        pending = uncached(client, issuers, failed)
    else:
        pending, stop = fetch(client, issuers, failed)
    failed_path.write_text(json.dumps(failed, indent=1))

    sec = wayback.Client(args.sec_cache, seconds=3600, pause=1)
    scales: dict[str, dict[tuple[date, date], float]] = {}
    if args.sec_financials:
        lines = (args.sec_financials / "quarterly_financials.jsonl").read_text().splitlines()
        scales = split_scales(Financial.model_validate_json(line) for line in lines if line)
    est_all, rep_all, snap_all = [], [], []
    done, empty, errors = [], [], {}
    counts: dict[str, dict[str, int]] = {}
    for issuer in issuers:
        est, earn = (client.cached(f, issuer.ticker) for f in FIELDS)
        if est is None or earn is None:
            continue
        if not est.body or not earn.body:
            empty.append(issuer.ticker)
            continue
        try:
            accepted, known = sec_context(sec, issuer.cik)
            e, r, s = normalize(
                issuer,
                est,
                earn,
                accepted,
                known,
                args.buffer_minutes,
                scales.get(issuer.company) if args.sec_financials else None,
            )
        except (HTTPError, URLError, TimeoutError, wayback.Stopped, ValueError, KeyError) as error:
            errors[issuer.ticker] = f"{type(error).__name__}: {error}"
            continue
        est_all += e
        rep_all += r
        snap_all += s
        done.append(issuer.ticker)
        counts[issuer.ticker] = {
            "estimate_quarters": len(e),
            "reported_quarters": len(r),
            "consensus_snapshots": len(s),
            "missing_eps": sum("missing_eps" in x["flags"] for x in e),
            "missing_revenue": sum("missing_revenue" in x["flags"] for x in e),
        }
    write(args.output / "estimates.jsonl", est_all)
    write(args.output / "reported.jsonl", rep_all)
    write(args.output / "consensus_snapshots.jsonl", snap_all)
    since = [r for r in rep_all if (r["reported_date"] or "") >= "2018"]
    summary = {
        "run_at": datetime.now(UTC).isoformat(),
        "complete": not pending and not failed and not errors and not empty,
        "stopped": stop,
        "preliminary": True,
        "exception": EXCEPTION,
        "requests_this_run": client.requests,
        "budget_remaining": budget.remaining(),
        "next_request_allowed": str(budget.next_free() or "now"),
        "issuers": len(issuers),
        "done": done,
        "pending": pending,
        "no_data": empty,
        "failed_symbols": failed,
        "sec_errors": errors,
        "per_company": counts,
        "releases_since_2018": {
            "timing_agreement": dict(Counter(r["agreement"] for r in since)),
            "eps_equals_gaap": dict(Counter(str(r["eps_equals_gaap"]) for r in since)),
        },
        "flags": dict(Counter(f for row in est_all + rep_all for f in row["flags"])),
    }
    (args.output / "run.json").write_text(json.dumps(summary, indent=1))
    print(
        f"{'complete' if summary['complete'] else 'incomplete'}; {len(done)}/{len(issuers)} "
        f"companies normalized, {client.requests} requests, {budget.remaining()} left in 24h"
    )
    if stop:
        print(f"stopped: {stop}")


if __name__ == "__main__":
    main()
