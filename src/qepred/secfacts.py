"""Fiscal quarter boundaries and as-filed diluted GAAP EPS from SEC company facts."""

import json
from collections import Counter
from datetime import date, timedelta
from typing import Any

from pydantic import Field

from .contracts import Record, quarter_length
from .wayback import Client

FACTS = "https://data.sec.gov/api/xbrl/companyfacts"
EPS_CONCEPTS = ("EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted")
YEAR_DAYS = 365.2425


class Period(Record):
    """A fiscal quarter as first filed. `eps_diluted` is null when no standalone fact exists."""

    fiscal_year: int
    fiscal_quarter: int = Field(ge=1, le=4)
    start: date
    end: date
    accession: str
    filed: date
    eps_diluted: float | None


def company_facts(client: Client, cik: int) -> dict[str, Any]:
    facts: dict[str, Any] = json.loads(client.read(f"{FACTS}/CIK{cik:010d}.json")[1])
    return facts


def eps_facts(facts: dict[str, Any]) -> list[dict[str, Any]]:
    gaap = facts.get("facts", {}).get("us-gaap", {})
    for concept in EPS_CONCEPTS:
        rows: list[dict[str, Any]] = gaap.get(concept, {}).get("units", {}).get("USD/shares", [])
        if rows:
            return rows
    return []


def days(row: dict[str, Any]) -> int:
    return (date.fromisoformat(row["end"]) - date.fromisoformat(row["start"])).days


def ytd_quarter(ytd_days: int) -> int | None:
    """The quarter a year-to-date length implies: 13, 26 or 39 weeks, or 12, 24 or 36 for
    12-week interim quarters (PepsiCo, Costco), give or take one."""
    weeks = round(ytd_days / 7)
    spans = ((1, (12, 13)), (2, (24, 26)), (3, (36, 39)))
    return next((q for q, lengths in spans if any(abs(weeks - n) <= 1 for n in lengths)), None)


def interim_quarter(row: dict[str, Any], ytd_days: int) -> int | None:
    """The 10-Q's quarter: its tag, unless a year-to-date period longer than one quarter
    implies another (Honeywell's 2021 Q3 10-Q is tagged Q2), or the year-to-date length when
    the tag is not Q1–Q3 (Disney's FY2022 10-Qs are tagged FY)."""
    implied = ytd_quarter(ytd_days)
    if row.get("fp") in ("Q1", "Q2", "Q3"):
        tagged = int(row["fp"][1])
        return implied if implied and implied > 1 and implied != tagged else tagged
    return implied


def start(row: dict[str, Any]) -> date:
    return date.fromisoformat(row["start"])


def fiscal_years(annual: list[dict[str, Any]], ytd: list[dict[str, Any]]) -> dict[date, int]:
    """A fiscal year number for each fiscal-year start, from 10-K years and 10-Q year-to-date
    periods. Years are numbered consecutively by start date, anchored where most `fy` tags
    agree, so a minority of mis-tagged filings (NVIDIA's FY2021 10-Qs say 2020, Honeywell's
    FY2021 10-K says 2020) cannot relabel a year."""
    tags: dict[date, list[int]] = {}
    for r in annual:
        tags.setdefault(start(r), []).append(int(r["fy"]))
        tags.setdefault(date.fromisoformat(r["end"]) + timedelta(days=1), [])
    for r in ytd:
        tags.setdefault(start(r), []).append(int(r["fy"]))
    if not tags:
        return {}
    first = min(tags)
    offset = {s: round((s - first).days / YEAR_DAYS) for s in tags}
    votes = Counter(t - offset[s] for s, found in tags.items() for t in found)
    if not votes:
        return {}
    base = votes.most_common(1)[0][0]
    return {s: base + n for s, n in offset.items()}


def periods(facts: dict[str, Any]) -> list[Period]:
    """Quarters each filing reports as its own current period, ignoring comparatives.

    Q1–Q3 come from original 10-Q filings. Q4 runs from the day after Q3 to the 10-K year end,
    only when Q1 starts the same fiscal year; a 10-K's year counts whatever its `fp` tag
    (Costco's FY2019 10-K says Q4). Amended filings are ignored. Quarter numbers
    follow `interim_quarter` and fiscal years `fiscal_years`, so mis-tagged `fp` or `fy`
    values in a few filings do not drop or relabel quarters.
    """
    rows = [r for r in eps_facts(facts) if r.get("form") in ("10-Q", "10-K") and "start" in r]
    current: dict[str, str] = {}
    for r in rows:
        current[r["accn"]] = max(current.get(r["accn"], r["end"]), r["end"])
    own = sorted(
        (r for r in rows if r["end"] == current[r["accn"]]), key=lambda r: (r["filed"], r["accn"])
    )
    longest: dict[str, dict[str, Any]] = {}
    for r in own:
        if r["accn"] not in longest or days(r) > days(longest[r["accn"]]):
            longest[r["accn"]] = r
    number = {a: interim_quarter(r, days(r)) for a, r in longest.items() if r["form"] == "10-Q"}
    annual = [r for r in own if r["form"] == "10-K" and 350 <= days(r) <= 380]
    ytd = [
        r
        for a, r in longest.items()
        if r["form"] == "10-Q" and number[a] and ytd_quarter(days(r)) == number[a]
    ]
    label = fiscal_years(annual, ytd)
    starts = sorted(label)

    def year(r: dict[str, Any]) -> int:
        """The labelled fiscal year that starts last on or before the row, else its tag."""
        held = [
            s for s in starts if s <= start(r) and (date.fromisoformat(r["end"]) - s).days <= 380
        ]
        return label[held[-1]] if held else int(r["fy"])

    found: dict[tuple[int, int], Period] = {}
    years: dict[int, dict[str, Any]] = {}
    q4_eps: dict[str, float] = {}
    for r in own:
        quarter = number.get(r["accn"]) if r["form"] == "10-Q" else None
        if quarter is not None and quarter_length(days(r)):
            key = (year(r), quarter)
            found.setdefault(
                key,
                Period(
                    fiscal_year=key[0],
                    fiscal_quarter=key[1],
                    start=start(r),
                    end=date.fromisoformat(r["end"]),
                    accession=r["accn"],
                    filed=date.fromisoformat(r["filed"]),
                    eps_diluted=float(r["val"]),
                ),
            )
        elif r in annual:
            years.setdefault(year(r), r)
        elif r["form"] == "10-K" and quarter_length(days(r)):
            q4_eps.setdefault(r["accn"], float(r["val"]))
    for fy, annual_row in years.items():
        q1, q3 = found.get((fy, 1)), found.get((fy, 3))
        if q1 is None or q3 is None or q1.start != start(annual_row):
            continue
        found[(fy, 4)] = Period(
            fiscal_year=fy,
            fiscal_quarter=4,
            start=q3.end + timedelta(days=1),
            end=date.fromisoformat(annual_row["end"]),
            accession=annual_row["accn"],
            filed=date.fromisoformat(annual_row["filed"]),
            eps_diluted=q4_eps.get(annual_row["accn"]),
        )
    return sorted(found.values(), key=lambda p: p.end)
