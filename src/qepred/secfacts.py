"""Fiscal quarter boundaries and as-filed diluted GAAP EPS from SEC company facts."""

import json
from datetime import date, timedelta
from typing import Any

from pydantic import Field

from .contracts import Record, quarter_length
from .wayback import Client

FACTS = "https://data.sec.gov/api/xbrl/companyfacts"
EPS_CONCEPTS = ("EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted")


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


def interim_quarter(row: dict[str, Any], ytd_days: int) -> int | None:
    """The 10-Q's tagged quarter, or failing that the one its year-to-date length implies."""
    if row.get("fp") in ("Q1", "Q2", "Q3"):
        return int(row["fp"][1])
    weeks = round(ytd_days / 7)
    return next((q for q, span in ((1, 13), (2, 26), (3, 39)) if abs(weeks - span) <= 1), None)


def periods(facts: dict[str, Any]) -> list[Period]:
    """Quarters each filing reports as its own current period, ignoring comparatives.

    Q1–Q3 come from original 10-Q filings. Q4 runs from the day after Q3 to the 10-K year end,
    only when Q1 starts the same fiscal year. Amended filings are ignored. A 10-Q whose fiscal
    period is mis-tagged (Disney's FY2022 10-Qs say `FY`) takes its quarter from the length of
    its year-to-date period.
    """
    rows = [r for r in eps_facts(facts) if r.get("form") in ("10-Q", "10-K") and "start" in r]
    current: dict[str, str] = {}
    for r in rows:
        current[r["accn"]] = max(current.get(r["accn"], r["end"]), r["end"])
    own = sorted(
        (r for r in rows if r["end"] == current[r["accn"]]), key=lambda r: (r["filed"], r["accn"])
    )
    ytd: dict[str, int] = {}
    for r in own:
        ytd[r["accn"]] = max(ytd.get(r["accn"], 0), days(r))
    found: dict[tuple[int, int], Period] = {}
    years: dict[int, dict[str, Any]] = {}
    q4_eps: dict[str, float] = {}
    for r in own:
        number = interim_quarter(r, ytd[r["accn"]]) if r["form"] == "10-Q" else None
        if number is not None and quarter_length(days(r)):
            key = (int(r["fy"]), number)
            found.setdefault(
                key,
                Period(
                    fiscal_year=key[0],
                    fiscal_quarter=key[1],
                    start=date.fromisoformat(r["start"]),
                    end=date.fromisoformat(r["end"]),
                    accession=r["accn"],
                    filed=date.fromisoformat(r["filed"]),
                    eps_diluted=float(r["val"]),
                ),
            )
        elif r["form"] == "10-K" and 350 <= days(r) <= 380 and r.get("fp") == "FY":
            years.setdefault(int(r["fy"]), r)
        elif r["form"] == "10-K" and quarter_length(days(r)):
            q4_eps.setdefault(r["accn"], float(r["val"]))
    for fy, annual in years.items():
        q1, q3 = found.get((fy, 1)), found.get((fy, 3))
        if q1 is None or q3 is None or q1.start != date.fromisoformat(annual["start"]):
            continue
        found[(fy, 4)] = Period(
            fiscal_year=fy,
            fiscal_quarter=4,
            start=q3.end + timedelta(days=1),
            end=date.fromisoformat(annual["end"]),
            accession=annual["accn"],
            filed=date.fromisoformat(annual["filed"]),
            eps_diluted=q4_eps.get(annual["accn"]),
        )
    return sorted(found.values(), key=lambda p: p.end)
