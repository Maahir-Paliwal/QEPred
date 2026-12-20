"""Collect dated Yahoo consensus from public web captures made before each SEC-filed release."""

import json
from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError

from pydantic import Field, TypeAdapter

from .contracts import Record, Timestamp
from .timing import ET, calendar, session_close
from .wayback import Capture, Client, Stopped
from .yahoo import PageError, parse, upcoming

SEC = "https://data.sec.gov/submissions"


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


def releases(client: Client, cik: int) -> list[datetime]:
    """First 8-K item 2.02 acceptance per quarter. It can trail the actual press release."""
    accepted = sorted(
        f.accepted for _, f in filings(client, cik) if f.form == "8-K" and "2.02" in f.items
    )
    first: list[datetime] = []
    for at in accepted:
        if not first or at - first[-1] >= timedelta(days=45):
            first.append(at)
    return first


def limit(accepted: datetime, buffer_minutes: int = 5) -> datetime:
    """Previous session close, safe whether the release came before or after the open."""
    day = calendar().date_to_session(str(accepted.astimezone(ET).date()), direction="next")
    previous = calendar().previous_session(day).date()
    return session_close(previous) - timedelta(minutes=buffer_minutes)


def eligible(captures: list[Capture], start: datetime, end: datetime) -> list[Capture]:
    return sorted((c for c in captures if start < c.at <= end), key=lambda c: c.at, reverse=True)


def collect(
    client: Client, issuer: Issuer, start_year: int, max_age_days: int, attempts: int = 3
) -> list[dict[str, object]]:
    """One row per release, including every miss and its reason."""
    dates = releases(client, issuer.cik)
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
            rows += collect(client, issuer, args.start_year, args.max_age_days)
            done += 1
    except Stopped as stop:
        note = f"stopped early, rerun to resume: {stop}"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{note}; {done}/{len(issuers)} issuers, {client.requests} requests")
    print(dict(Counter(str(r["status"]) for r in rows)))


if __name__ == "__main__":
    main()
