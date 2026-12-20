"""Collect company-issued news: PR Newswire releases and SEC 8-K filing notices."""

import json
from argparse import ArgumentParser
from collections import Counter
from collections.abc import Iterable
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from urllib.error import HTTPError, URLError

from pydantic import TypeAdapter

from .alphavantage import cached
from .collect import Issuer, ReleaseTime, filings, limit, releases
from .contracts import Article, Record
from .news import window
from .newswire import INDEX, ReleaseError, english, fetch, links, months, normalize, parse, titled
from .timing import ET, calendar
from .wayback import Client, Stopped

WIRE, SEC = "prnewswire", "sec-8k"
ITEMS = {
    "1.01": "Entry into a Material Definitive Agreement",
    "1.02": "Termination of a Material Definitive Agreement",
    "1.03": "Bankruptcy or Receivership",
    "1.04": "Mine Safety",
    "1.05": "Material Cybersecurity Incidents",
    "2.01": "Completion of Acquisition or Disposition of Assets",
    "2.02": "Results of Operations and Financial Condition",
    "2.03": "Creation of a Direct Financial Obligation",
    "2.04": "Triggering Events That Accelerate a Financial Obligation",
    "2.05": "Costs Associated with Exit or Disposal Activities",
    "2.06": "Material Impairments",
    "3.01": "Notice of Delisting or Failure to Satisfy a Listing Rule",
    "3.02": "Unregistered Sales of Equity Securities",
    "3.03": "Material Modification to Rights of Security Holders",
    "4.01": "Changes in Certifying Accountant",
    "4.02": "Non-Reliance on Previously Issued Financial Statements",
    "5.01": "Changes in Control",
    "5.02": "Departure, Election or Compensation of Directors or Officers",
    "5.03": "Amendments to Articles or Bylaws",
    "5.04": "Suspension of Trading Under Employee Benefit Plans",
    "5.05": "Amendments to the Code of Ethics",
    "5.07": "Submission of Matters to a Vote of Security Holders",
    "5.08": "Shareholder Director Nominations",
    "7.01": "Regulation FD Disclosure",
    "8.01": "Other Events",
    "9.01": "Financial Statements and Exhibits",
}


class Rejected(Record):
    company: str
    url: str
    status: str  # "excluded" is a decision, "failed" is a source error to retry
    reason: str


def public(accepted: datetime) -> datetime:
    """EDGAR releases filings accepted after 17:30 ET at 06:00 on the next business day."""
    local = accepted.astimezone(ET)
    if local.time() < time(17, 30) and calendar().is_session(str(local.date())):
        return accepted
    following = calendar().date_to_session(
        str(local.date() + timedelta(days=1 if local.time() >= time(17, 30) else 0)),
        direction="next",
    )
    return datetime.combine(following.date(), time(6), ET).astimezone(UTC)


def notices(client: Client, issuer: Issuer, start: date, end: date) -> list[Article]:
    """One item per 8-K. The headline lists the official item titles, never filing text."""
    found = []
    for url, f in filings(client, issuer.cik):
        at = public(f.accepted)
        if not f.form.startswith("8-K") or not start <= at.date() < end:
            continue
        if unknown := [i for i in f.items if i not in ITEMS]:
            raise ValueError(f"{f.accession}: unknown 8-K items {unknown}")
        titles = "; ".join(ITEMS[i] for i in f.items if i != "9.01" or len(f.items) == 1)
        found.append(
            Article(
                company=issuer.company,
                source=SEC,
                source_id=f.accession,
                effective_timestamp=at,
                retrieval_timestamp=client.retrieved(url),
                published=at,
                headline=f"{f.form}: {titles}" if titles else f.form,
                publisher="SEC EDGAR",
            )
        )
    return found


def wire(
    client: Client, issuer: Issuer, urls: Iterable[str]
) -> tuple[list[Article], list[Rejected]]:
    """Releases titled with the company's name and confirmed as issued by the company."""
    authors = {normalize(a) for a in issuer.newswire_authors}
    articles: dict[str, Article] = {}
    sources: dict[str, str] = {}
    rejected = []
    for url in sorted({u for u in urls if titled(u, issuer.newswire_titles)}):

        def reject(status: str, reason: str, url: str = url) -> None:
            rejected.append(Rejected(company=issuer.company, url=url, status=status, reason=reason))

        try:
            release = parse(client.read(url)[1].decode(errors="replace"))
        except ReleaseError as error:
            reject("excluded", str(error))
            continue
        except (HTTPError, URLError, TimeoutError) as error:
            reject("failed", str(error) or type(error).__name__)
            continue
        if normalize(release.author) not in authors:
            reject("excluded", f"issued by {release.author}")
        elif not english(f"{release.headline} {release.summary or ''}"):
            reject("excluded", "not English")
        else:
            key = url.removesuffix(".html").rsplit("-", 1)[-1]
            if key in articles:
                reject("excluded", f"repeats release {key}")
                continue
            articles[key] = Article(
                company=issuer.company,
                source=WIRE,
                source_id=key,
                effective_timestamp=release.modified,
                retrieval_timestamp=client.retrieved(url),
                published=release.published,
                headline=release.headline,
                summary=release.summary,
                publisher=release.author,
            )
            sources[key] = url
    for key in copies(list(articles.values())):
        rejected.append(
            Rejected(
                company=issuer.company,
                url=sources[key],
                status="excluded",
                reason="copy of an earlier release with the same headline and issuer",
            )
        )
        del articles[key]
    return list(articles.values()), rejected


def copies(articles: list[Article], days: int = 3) -> list[str]:
    """Releases repeating an earlier one, such as a US and a Canadian wire copy."""
    seen: dict[tuple[str, str], datetime] = {}
    repeated = []
    for a in sorted(articles, key=lambda a: (a.published, a.source_id)):
        key = normalize(a.headline), normalize(a.publisher)
        if key in seen and a.published - seen[key] <= timedelta(days=days):
            repeated.append(a.source_id)
        else:
            seen[key] = a.published
    return repeated


def coverage(
    issuer: Issuer, times: list[ReleaseTime], articles: list[Article], start: date, end: date
) -> list[dict[str, object]]:
    """Article counts per quarter and window, between release times, flagged when provisional."""
    rows: list[dict[str, object]] = []
    for first, second in zip(times, times[1:], strict=False):
        before, after = first.accepted, second.accepted
        stop = limit(after)
        if before.date() < start or stop.date() >= end:
            continue
        inside = [a for a in articles if before <= a.published <= stop]
        counts = Counter(f"{a.source}_{window(a.published, before, stop)}" for a in inside)
        rows.append(
            dict(
                company=issuer.company,
                ticker=issuer.ticker,
                start=before.isoformat(),
                end=stop.isoformat(),
                days=(after - before).days,
                changed_after_cutoff=sum(a.effective_timestamp > stop for a in inside),
                **{
                    f"{s}_{w}": counts[f"{s}_{w}"]
                    for s in (WIRE, SEC)
                    for w in ("early", "middle", "late")
                },
                provisional=first.provisional or second.provisional,
                **first.describe("start_"),
                **second.describe("end_"),
            )
        )
    return rows


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("issuers", type=Path, help="JSON issuer list, see docs/collection.md")
    parser.add_argument("output", type=Path, help="directory rewritten on each run")
    parser.add_argument("--cache", type=Path, default=Path("data/raw/web"))
    parser.add_argument(
        "--av-cache",
        type=Path,
        default=Path("data/raw/alphavantage/cache"),
        help="cached Alpha Vantage EARNINGS responses that confirm release dates; never fetched",
    )
    parser.add_argument("--start", type=date.fromisoformat, default=date(2017, 10, 1))
    parser.add_argument("--end", type=date.fromisoformat, help="exclusive, default this month")
    parser.add_argument("--pause", type=float, default=2, help="seconds between requests")
    parser.add_argument("--seconds", type=float, default=50, help="stop and resume later")
    args = parser.parse_args()
    this_month = datetime.now(UTC).date().replace(day=1)
    end = args.end or this_month
    if end > this_month or end.day != 1 or args.start.day != 1 or args.start >= end:
        parser.error("start and end must be first days of months, ending by this month")
    issuers = TypeAdapter(list[Issuer]).validate_json(args.issuers.read_bytes())
    client = Client(args.cache, args.seconds, pause=args.pause, get=fetch)
    articles: list[Article] = []
    rejected: list[Rejected] = []
    quarters: list[dict[str, object]] = []
    done, note = 0, "complete"
    try:
        index = client.read(INDEX)[1].decode()
        urls: set[str] = set()
        names = [n for i in issuers for n in i.newswire_titles]
        for month in months(index, args.start, end - timedelta(days=1)):
            urls.update(u for u in links(client.read(month)[1].decode()) if titled(u, names))
        for issuer in issuers:
            wired, missed = wire(client, issuer, urls)
            found = wired + notices(client, issuer, args.start, end)
            dates = releases(client, issuer.cik, cached(args.av_cache, "EARNINGS", issuer.ticker))
            articles += found
            rejected += missed
            quarters += coverage(issuer, dates, found, args.start, end)
            done += 1
    except Stopped as stop:
        note = f"stopped early, rerun to resume: {stop}"
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in (
        ("news_articles", [a.model_dump_json() for a in articles]),
        ("rejected", [r.model_dump_json() for r in rejected]),
        ("coverage", [json.dumps(q) for q in quarters]),
    ):
        (args.output / f"{name}.jsonl").write_text("".join(r + "\n" for r in rows))
    run = dict(
        status=note,
        issuers_done=done,
        issuers=len(issuers),
        start=args.start.isoformat(),
        end=end.isoformat(),
        articles=dict(Counter(a.source for a in articles)),
        rejected=dict(Counter(r.status for r in rejected)),
        provisional_quarters=sum(bool(q["provisional"]) for q in quarters),
        quarters=len(quarters),
    )
    (args.output / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(json.dumps(run), f"{client.requests} requests")


if __name__ == "__main__":
    main()
