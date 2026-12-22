"""Collect dated Yahoo consensus from public web captures made before each SEC-filed release."""

import json
from argparse import ArgumentParser
from calendar import monthrange
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal
from urllib.error import HTTPError, URLError

from pydantic import Field, TypeAdapter

from .alphavantage import Response, cached
from .contracts import Record, Timestamp
from .estimates import Reported, matching, reports
from .timing import ET, calendar, session_close
from .wayback import Capture, Client, Stopped
from .yahoo import PageError, parse, upcoming

SEC = "https://data.sec.gov/submissions"
GAP = timedelta(days=45)  # fallback: the first item 2.02 filing in any 45 days
Rule = Literal["alphavantage_date", "first_after_quarter_end", "first_in_45_days"]


class Issuer(Record):
    company: str
    ticker: str
    cik: int = Field(gt=0)
    newswire_titles: list[str] = []  # names that start the company's release titles
    newswire_authors: list[str] = []  # issuers accepted as the company


class Filing(Record):
    accession: str
    form: str
    accepted: Timestamp
    items: list[str]


def filings(client: Client, cik: int) -> list[tuple[str, Filing]]:
    """Every listed filing with the URL of the index that listed it."""
    url = f"{SEC}/CIK{cik:010d}.json"
    listed = json.loads(client.read(url)[1])["filings"]
    tables: list[tuple[str, dict[str, Any]]] = [(url, listed["recent"])]
    for f in listed["files"]:
        url = f"{SEC}/{f['name']}"
        tables.append((url, json.loads(client.read(url)[1])))
    return [
        (
            url,
            Filing(
                accession=accession,
                form=form,
                accepted=datetime.fromisoformat(at),
                items=[i for i in items.split(",") if i],
            ),
        )
        for url, t in tables
        for accession, form, at, items in zip(
            t["accessionNumber"], t["form"], t["acceptanceDateTime"], t["items"], strict=True
        )
    ]


class ReleaseTime(Record):
    """An earnings release, located by the 8-K item 2.02 filing that announced it.

    Only `alphavantage_date` times are confirmed. The others are provisional and `reason` says why.
    """

    accepted: Timestamp  # 8-K acceptance; it can trail the press release
    accession: str
    rule: Rule
    reason: str | None = None
    quarter_label: date | None = None  # Alpha Vantage fiscalDateEnding
    reported_date: date | None = None  # Alpha Vantage reportedDate
    passed_over: list[str] = []  # other item 2.02 filings since the previous release
    flags: list[str] = []  # see annotate()

    @property
    def provisional(self) -> bool:
        return self.rule != "alphavantage_date"

    def describe(self, prefix: str = "release_") -> dict[str, object]:
        """Output columns that let a reader keep or drop provisional releases."""
        return {
            f"{prefix}accession": self.accession,
            f"{prefix}rule": self.rule,
            f"{prefix}provisional": self.provisional,
            f"{prefix}reason": self.reason,
            f"{prefix}passed_over": self.passed_over,
            f"{prefix}flags": self.flags,
        }


def item_202(found: list[Filing]) -> list[Filing]:
    """Original 8-K filings under item 2.02, Results of Operations, oldest first."""
    return sorted(
        (f for f in found if f.form == "8-K" and "2.02" in f.items), key=lambda f: f.accepted
    )


def quarter_after(label: date) -> date:
    """The month end three months after a month-end quarter label."""
    month = label.month + 3
    year, month = label.year + (month - 1) // 12, (month - 1) % 12 + 1
    return date(year, month, monthrange(year, month)[1])


def by_gap(candidates: list[Filing], confirmed: list[datetime], reason: str) -> list[ReleaseTime]:
    """The first filing in any 45 days, at least 45 days from every confirmed release."""
    picked: list[ReleaseTime] = []
    for f in candidates:
        if any(abs(f.accepted - c) < GAP for c in confirmed):
            continue
        if picked and f.accepted - picked[-1].accepted < GAP:
            continue
        picked.append(
            ReleaseTime(
                accepted=f.accepted, accession=f.accession, rule="first_in_45_days", reason=reason
            )
        )
    return picked


def select(found: list[Filing], earnings: Response | None) -> list[ReleaseTime]:
    """Earnings releases among item 2.02 filings, matched to Alpha Vantage reported dates.

    A quarter Alpha Vantage lists takes the filing `estimates.matching` pairs with its
    reportedDate. A quarter without a reportedDate takes its first item 2.02 filing after the
    quarter end, as a provisional time. A quarter whose date matches no filing gets no time
    and flags the next release. Filings outside the quarters Alpha Vantage lists, or every
    filing if no response is cached, fall back to the first filing in any 45 days, also
    provisional. Other filings are not releases; each release lists those it passed over.
    """
    filed = item_202(found)
    listed = reports(earnings.body) if earnings else []
    quarters = sorted(
        (r for r in listed if "duplicate_label" not in r.flags), key=lambda r: r.label_end
    )
    if earnings is None:
        outside = "no cached Alpha Vantage EARNINGS response"
    elif not quarters:
        outside = "Alpha Vantage EARNINGS lists no usable quarters"
    else:
        outside = (
            f"outside the quarters Alpha Vantage lists (retrieved {earnings.retrieved:%Y-%m-%d})"
        )
    times = [f.accepted for f in filed]
    by_time = {f.accepted: f for f in filed}
    chosen: dict[str, ReleaseTime] = {}
    undated: list[tuple[Reported, date]] = []
    unlocated: list[date] = []
    covered: list[tuple[date, date]] = []
    for i, q in enumerate(quarters):
        end = quarter_after(q.label_end)
        if i + 1 < len(quarters):
            end = min(end, quarters[i + 1].label_end)
        covered.append((q.label_end, end))
        if q.reported_date is None:
            undated.append((q, end))
            continue
        at = matching(q.reported_date, times, "BMO" if q.report_time == "pre-market" else None)
        if at is None or by_time[at].accession in chosen:
            unlocated.append(q.label_end)
            continue
        chosen[by_time[at].accession] = ReleaseTime(
            accepted=at,
            accession=by_time[at].accession,
            rule="alphavantage_date",
            quarter_label=q.label_end,
            reported_date=q.reported_date,
        )
    for q, end in undated:
        inside = [
            f
            for f in filed
            if q.label_end < f.accepted.astimezone(ET).date() <= end and f.accession not in chosen
        ]
        if not inside:
            unlocated.append(q.label_end)
            continue
        chosen[inside[0].accession] = ReleaseTime(
            accepted=inside[0].accepted,
            accession=inside[0].accession,
            rule="first_after_quarter_end",
            reason="Alpha Vantage gives no reported date",
            quarter_label=q.label_end,
        )

    def in_quarters(f: Filing) -> bool:
        day = f.accepted.astimezone(ET).date()
        return any(start < day <= end for start, end in covered)

    rest = [f for f in filed if f.accession not in chosen and not in_quarters(f)]
    for r in by_gap(rest, [r.accepted for r in chosen.values()], outside):
        chosen[r.accession] = r
    return annotate(sorted(chosen.values(), key=lambda r: r.accepted), filed, unlocated)


def annotate(
    picked: list[ReleaseTime], filed: list[Filing], unlocated: list[date]
) -> list[ReleaseTime]:
    """List the item 2.02 filings passed over before each release, and flag what needs review.

    `earlier_item_202_filing`: one of them came after the quarter end, possibly preliminary
    results. `unlocated_quarter`: since the previous release, Alpha Vantage lists a quarter
    whose release has no item 2.02 filing, so this interval spans two quarters.
    """
    used = {r.accession for r in picked}
    first = filed[0].accepted.astimezone(ET).date() if filed else None
    result = []
    for i, r in enumerate(picked):
        after = picked[i - 1].accepted if i else None
        skipped = [
            f
            for f in filed
            if f.accession not in used
            and f.accepted < r.accepted
            and (after is None or f.accepted > after)
        ]
        flags = list(r.flags)
        label, day = r.quarter_label, r.accepted.astimezone(ET).date()
        if label and any(label < f.accepted.astimezone(ET).date() for f in skipped):
            flags.append("earlier_item_202_filing")
        since = after.astimezone(ET).date() if after else first
        if since and any(since < q < day for q in unlocated):
            flags.append("unlocated_quarter")
        result.append(
            r.model_copy(update={"passed_over": [f.accession for f in skipped], "flags": flags})
        )
    return result


def releases(client: Client, cik: int, earnings: Response | None) -> list[ReleaseTime]:
    """Earnings release times for one issuer, from SEC filings and cached Alpha Vantage dates."""
    return select([f for _, f in filings(client, cik)], earnings)


def limit(accepted: datetime, buffer_minutes: int = 5) -> datetime:
    """Previous session close, safe whether the release came before or after the open."""
    day = calendar().date_to_session(str(accepted.astimezone(ET).date()), direction="next")
    previous = calendar().previous_session(day).date()
    return session_close(previous) - timedelta(minutes=buffer_minutes)


def eligible(captures: list[Capture], start: datetime, end: datetime) -> list[Capture]:
    return sorted((c for c in captures if start < c.at <= end), key=lambda c: c.at, reverse=True)


def collect(
    client: Client,
    issuer: Issuer,
    start_year: int,
    max_age_days: int,
    earnings: Response | None,
    attempts: int = 3,
) -> list[dict[str, object]]:
    """One row per release, including every miss and its reason."""
    times = releases(client, issuer.cik, earnings)
    dates = [r.accepted for r in times]
    page = f"finance.yahoo.com/quote/{issuer.ticker}/analysis"
    captures = [c for u in (page, f"{page}?p={issuer.ticker}") for c in client.captures(u)]
    rows: list[dict[str, object]] = []
    for i, accepted in enumerate(dates):
        if accepted.year < start_year:
            continue
        end = limit(accepted)
        start = end - timedelta(days=max_age_days)
        if i:
            start = max(start, dates[i - 1] + timedelta(days=1))
        row: dict[str, object] = dict(
            company=issuer.company,
            ticker=issuer.ticker,
            filing_accepted=accepted.isoformat(),
            latest_allowed=end.isoformat(),
            **times[i].describe(),
        )
        reasons = []
        for candidate in eligible(captures, start, end)[:attempts]:
            try:
                served, text = client.page(candidate)
                if not start < served.at <= end:
                    raise PageError("served capture is outside the window")
                if f"/quote/{issuer.ticker}/" not in served.url.upper().replace(
                    "/QUOTE/", "/quote/"
                ):
                    raise PageError("served capture is for another page")
                found = upcoming(parse(text, served.at), accepted.astimezone(ET).date())
            except (PageError, HTTPError, URLError, TimeoutError) as error:
                reasons.append(f"{candidate.at:%Y-%m-%d}: {error}")
                continue
            row |= dict(
                status="found",
                captured=served.at.isoformat(),
                source_url=served.url,
                **found.model_dump(mode="json"),
            )
            break
        else:
            row |= dict(status="missing", reasons=reasons or ["no capture in window"])
        rows.append(row)
    return rows


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("issuers", type=Path, help="JSON list of company, ticker and cik")
    parser.add_argument("output", type=Path, help="JSON Lines result, rewritten on each run")
    parser.add_argument("--cache", type=Path, default=Path("data/raw/web"))
    parser.add_argument(
        "--av-cache",
        type=Path,
        default=Path("data/raw/alphavantage/cache"),
        help="cached Alpha Vantage EARNINGS responses that confirm release dates; never fetched",
    )
    parser.add_argument("--start-year", type=int, default=2018)
    parser.add_argument("--max-age-days", type=int, default=7)
    parser.add_argument("--seconds", type=float, default=50, help="stop and resume later")
    args = parser.parse_args()
    issuers = TypeAdapter(list[Issuer]).validate_json(args.issuers.read_bytes())
    client = Client(args.cache, args.seconds)
    rows: list[dict[str, object]] = []
    done = 0
    note = "complete"
    try:
        for issuer in issuers:
            earnings = cached(args.av_cache, "EARNINGS", issuer.ticker)
            rows += collect(client, issuer, args.start_year, args.max_age_days, earnings)
            done += 1
    except Stopped as stop:
        note = f"stopped early, rerun to resume: {stop}"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{note}; {done}/{len(issuers)} issuers, {client.requests} requests")
    print(dict(Counter(str(r["status"]) for r in rows)))
    print("release rules:", dict(Counter(str(r["release_rule"]) for r in rows)))


if __name__ == "__main__":
    main()
