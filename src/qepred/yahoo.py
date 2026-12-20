"""Parse quarterly consensus from one archived Yahoo Finance analysis page."""

import json
import re
from calendar import monthrange
from datetime import date, datetime
from html.parser import HTMLParser
from typing import Any, Literal

from .contracts import Count, Record, Timestamp


class PageError(ValueError):
    """The page holds no usable estimates. The message is kept as an audit reason."""


class Estimate(Record):
    """Values as displayed. Yahoo does not label the EPS basis, so none is asserted here."""

    period_end: date
    eps: float | None
    revenue: float | None
    analyst_count_eps: Count | None
    analyst_count_revenue: Count | None
    layout: Literal["json", "table"]  # tables round revenue to about four digits


class Reported(Record):
    period_end: date
    eps_actual: float | None
    eps_estimate: float | None


class Page(Record):
    captured: Timestamp
    estimates: list[Estimate]
    reported: list[Reported]


def number(value: Any) -> float | None:
    raw = value.get("raw") if isinstance(value, dict) else None
    return float(raw) if isinstance(raw, int | float) else None


def consensus(average: float | None, analysts: float | None) -> tuple[float | None, int | None]:
    """Yahoo shows 0 with 0 analysts when an estimate is missing. Never keep that zero."""
    if average is None or analysts == 0:
        return None, None
    return average, int(analysts) if analysts is not None else None


def section(text: str, name: str) -> Any:
    """Decode the embedded object, which is plain or nested inside an escaped string."""
    decoder = json.JSONDecoder()
    for marker, escaped in ((f'"{name}":{{', False), (f'\\"{name}\\":{{', True)):
        start = text.find(marker)
        if start < 0:
            continue
        body = text[start + len(marker) - 1 :]
        if escaped:
            body = body[:100_000].replace('\\"', '"')
        try:
            return decoder.raw_decode(body)[0]
        except ValueError as error:
            raise PageError(f"unreadable {name}") from error
    return None


def from_json(trend: Any, history: Any) -> tuple[list[Estimate], list[Reported]]:
    estimates = []
    for row in trend.get("trend", []):
        if row.get("period") not in ("0q", "+1q") or not row.get("endDate"):
            continue
        e, r = row.get("earningsEstimate", {}), row.get("revenueEstimate", {})
        eps, eps_count = consensus(number(e.get("avg")), number(e.get("numberOfAnalysts")))
        rev, rev_count = consensus(number(r.get("avg")), number(r.get("numberOfAnalysts")))
        estimates.append(
            Estimate(
                period_end=date.fromisoformat(row["endDate"]),
                eps=eps,
                revenue=rev,
                analyst_count_eps=eps_count,
                analyst_count_revenue=rev_count,
                layout="json",
            )
        )
    reported = [
        Reported(
            period_end=date.fromisoformat(row["quarter"]["fmt"]),
            eps_actual=number(row.get("epsActual")),
            eps_estimate=number(row.get("epsEstimate")),
        )
        for row in (history or {}).get("history", [])
        if row.get("quarter", {}).get("fmt")
    ]
    return estimates, reported


class Tables(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[str]] = []
        self.cell = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "tr":
            self.rows.append([])
        elif tag in ("td", "th") and self.rows:
            self.rows[-1].append("")
            self.cell = True

    def handle_endtag(self, tag: str) -> None:
        if tag in ("td", "th"):
            self.cell = False

    def handle_data(self, data: str) -> None:
        if self.cell:
            self.rows[-1][-1] += data


def displayed(text: str) -> float | None:
    match = re.fullmatch(r"(-?[\d,]*\.?\d+)([KMBT]?)", text.strip())
    if not match:
        return None
    scale = {"": 1.0, "K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}[match[2]]
    return float(match[1].replace(",", "")) * scale


def month_end(label: str) -> date | None:
    match = re.search(r"\(\s*([A-Z][a-z]{2})\s+(\d{4})\s*\)", label)
    if not match:
        return None
    start = datetime.strptime(f"{match[1]} {match[2]}", "%b %Y")
    return date(start.year, start.month, monthrange(start.year, start.month)[1])


def from_tables(text: str) -> tuple[list[Estimate], list[Reported]]:
    parser = Tables()
    parser.feed(text)
    found: dict[str, dict[str, list[str]]] = {}
    current: dict[str, list[str]] | None = None
    for cells in parser.rows:
        row = [" ".join(c.split()) for c in cells]
        if not row:
            continue
        if row[0] in ("Earnings Estimate", "Revenue Estimate", "Earnings History"):
            current = found.setdefault(row[0], {"header": row[1:]})
        elif row[0] in ("EPS Trend", "EPS Revisions", "Growth Estimates"):
            current = None
        elif current is not None:
            current[row[0]] = row[1:]
    if not {"Earnings Estimate", "Revenue Estimate"} <= found.keys():
        return [], []

    def pick(table: str, row: str, column: int) -> float | None:
        values = found[table].get(row, [])
        return displayed(values[column]) if column < len(values) else None

    estimates = []
    for i, label in enumerate(found["Earnings Estimate"]["header"][:2]):
        end = month_end(label)
        other = found["Revenue Estimate"]["header"]
        if end is None or i >= len(other) or month_end(other[i]) != end:
            raise PageError("unrecognized estimate periods")
        values = [
            consensus(pick(t, "Avg. Estimate", i), pick(t, "No. of Analysts", i))
            for t in ("Earnings Estimate", "Revenue Estimate")
        ]
        estimates.append(
            Estimate(
                period_end=end,
                eps=values[0][0],
                revenue=values[1][0],
                analyst_count_eps=values[0][1],
                analyst_count_revenue=values[1][1],
                layout="table",
            )
        )
    reported = []
    for i, label in enumerate(found.get("Earnings History", {}).get("header", [])):
        try:  # the rendered day can be one early, so use its month end
            day = datetime.strptime(label, "%m/%d/%Y").date()
        except ValueError:
            continue
        reported.append(
            Reported(
                period_end=date(day.year, day.month, monthrange(day.year, day.month)[1]),
                eps_actual=pick("Earnings History", "EPS Actual", i),
                eps_estimate=pick("Earnings History", "EPS Est.", i),
            )
        )
    return estimates, reported


def parse(text: str, captured: datetime) -> Page:
    trend = section(text, "earningsTrend")
    if trend and trend.get("trend"):
        estimates, reported = from_json(trend, section(text, "earningsHistory"))
    else:
        estimates, reported = from_tables(text)
    if not estimates:
        raise PageError("no estimates on page")
    return Page(captured=captured, estimates=estimates, reported=reported)


def upcoming(page: Page, release: date) -> Estimate:
    """Select the quarter about to be released, rejecting pages that already show its result."""
    ended = [e for e in page.estimates if 0 < (release - e.period_end).days <= 100]
    if not ended:
        raise PageError("no estimate for the released quarter")
    result = max(ended, key=lambda e: e.period_end)
    if any(r.eps_actual is not None and r.period_end >= result.period_end for r in page.reported):
        raise PageError("page already shows the result")
    if result.eps is None or result.revenue is None:
        raise PageError("estimate missing eps or revenue")
    return result
