"""Normalize Alpha Vantage quarterly estimates and reported EPS, with explicit quality flags.

Alpha Vantage labels a quarter by the end of the month its fiscal period ends in (or a month
end a few days before it) and gives no as-of date for estimates. Periods are mapped to SEC filings; timing is checked against SEC
8-K item 2.02 acceptance times.
"""

import math
from datetime import date, datetime, time, timedelta
from typing import Any, Literal

from .alphavantage import Response
from .contracts import Basis, Consensus, Count, Record, Timestamp, quarter_length
from .secfacts import Period
from .timing import ET, calendar, public, session_close

SOURCE = "alphavantage"
EPS_BASIS: Literal["adjusted"] = "adjusted"  # see docs/collection.md for the evidence
MAX_LABEL_GAP_DAYS = 10  # a 52/53-week quarter may end a few days after its month-end label
MAX_FILING_LAG_DAYS = 3  # 8-K acceptance after the reported date
HISTORY = (7, 30, 60, 90)


class Estimate(Record):
    """One `fiscal quarter` row. Values are provider values; flags explain every null."""

    label_end: date
    eps: float | None
    revenue: float | None
    analyst_count_eps: Count | None
    analyst_count_revenue: Count | None
    eps_days_ago: dict[str, float | None]
    flags: list[str]


class Reported(Record):
    label_end: date
    reported_date: date | None
    report_time: str | None
    reported_eps: float | None
    estimated_eps: float | None
    flags: list[str]


class Release(Record):
    """Release timing from the provider, checked against the SEC filing."""

    timing: Literal["AMC", "BMO"] | None
    earnings_timestamp: Timestamp | None
    accepted: Timestamp | None
    agreement: Literal["agree", "time_mismatch", "date_mismatch", "no_8k", "no_date"]
    cutoff: Timestamp | None  # conservative prediction cutoff; earlier when sources disagree
    flags: list[str]


def number(value: Any) -> float | None:
    if value is None or value in ("", "None", "-", "null"):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def count(value: Any, name: str, flags: list[str]) -> int | None:
    result = number(value)
    if result is None:
        return None
    if result < 0 or result != int(result):
        flags.append(f"invalid_{name}")
        return None
    return int(result)


def estimates(body: dict[str, Any]) -> list[Estimate]:
    rows: list[Estimate] = []
    quarterly = [r for r in body.get("estimates", []) if r.get("horizon") == "fiscal quarter"]
    labels = [r.get("date") for r in quarterly]
    for r in quarterly:
        flags: list[str] = []
        eps_n = count(r.get("eps_estimate_analyst_count"), "eps_count", flags)
        rev_n = count(r.get("revenue_estimate_analyst_count"), "revenue_count", flags)
        eps, revenue = (
            number(r.get("eps_estimate_average")),
            number(r.get("revenue_estimate_average")),
        )
        if eps is None:
            flags.append("missing_eps")
        elif eps == 0 and not eps_n:
            eps = None
            flags.append("zero_eps_without_analysts")
        elif eps == 0:
            flags.append("zero_eps_estimate")
        if revenue is None:
            flags.append("missing_revenue")
        elif revenue <= 0:
            revenue = None
            flags.append("nonpositive_revenue")
        if eps_n == 0 or rev_n == 0:
            flags.append("zero_analysts")
        past: dict[str, float | None] = {}
        for n in HISTORY:
            value = number(r.get(f"eps_estimate_average_{n}_days_ago"))
            if value == 0 and eps:
                value = None
                flags.append(f"zero_eps_{n}_days_ago")
            past[str(n)] = value
        if labels.count(r.get("date")) > 1:
            flags.append("duplicate_label")
        rows.append(
            Estimate(
                label_end=date.fromisoformat(r["date"]),
                eps=eps,
                revenue=revenue,
                analyst_count_eps=eps_n,
                analyst_count_revenue=rev_n,
                eps_days_ago=past,
                flags=flags,
            )
        )
    return rows


def reports(body: dict[str, Any]) -> list[Reported]:
    rows: list[Reported] = []
    quarterly = body.get("quarterlyEarnings", [])
    labels = [r.get("fiscalDateEnding") for r in quarterly]
    for r in quarterly:
        flags: list[str] = []
        when = r.get("reportedDate")
        reported = number(r.get("reportedEPS"))
        if reported is None:
            flags.append("missing_reported_eps")
        if not when:
            flags.append("missing_reported_date")
        if labels.count(r.get("fiscalDateEnding")) > 1:
            flags.append("duplicate_label")
        rows.append(
            Reported(
                label_end=date.fromisoformat(r["fiscalDateEnding"]),
                reported_date=date.fromisoformat(when) if when else None,
                report_time=r.get("reportTime") or None,
                reported_eps=reported,
                estimated_eps=number(r.get("estimatedEPS")),
                flags=flags,
            )
        )
    return rows


def period(label: date, known: list[Period]) -> tuple[Period | None, str | None]:
    """The SEC quarter ending in the label's month, or within a few days after the label.

    A 12-week interim quarter (PepsiCo, Costco) can end three weeks before its month-end label.
    """
    near = [p for p in known if labelled(p.end, label)]
    if not near:
        return None, "period_unmapped"
    if len(near) > 1:
        return None, "period_ambiguous"
    if not quarter_length((near[0].end - near[0].start).days):
        return None, "period_not_standalone_quarter"
    return near[0], None


def labelled(end: date, label: date) -> bool:
    same_month = (end.year, end.month) == (label.year, label.month) and end <= label
    return same_month or 0 < (end - label).days <= MAX_LABEL_GAP_DAYS


def window_start(day: date, timing: Literal["AMC", "BMO"] | None) -> datetime:
    """Where the release 8-K may start: the reported date, or for a pre-market release the
    previous session's close, since some issuers (PepsiCo) file the evening before."""
    if timing != "BMO":
        return datetime.combine(day, time(), ET)
    market = calendar()
    session = market.date_to_session(str(day), direction="next")
    return session_close(market.previous_session(session).date())


def prediction_cutoff(day: date, timing: Literal["AMC", "BMO"], buffer_minutes: int) -> datetime:
    """Shortly before the release day's close (AMC) or the previous session's close (BMO)."""
    market = calendar()
    session = market.date_to_session(str(day), direction="previous" if timing == "AMC" else "next")
    if timing == "BMO":
        session = market.previous_session(session)
    return session_close(session.date()) - timedelta(minutes=buffer_minutes)


def matching(
    day: date, accepted: list[datetime], timing: Literal["AMC", "BMO"] | None = None
) -> datetime | None:
    """The first item 2.02 acceptance from the window start to three days after the reported
    date."""
    start = window_start(day, timing)
    late = MAX_FILING_LAG_DAYS
    near = [a for a in accepted if a >= start and (a.astimezone(ET).date() - day).days <= late]
    return min(near) if near else None


def release(report: Reported, accepted: list[datetime], buffer_minutes: int = 5) -> Release:
    """Provider date and time category, checked against the first 8-K item 2.02 filing after it."""
    flags: list[str] = []
    timing: Literal["AMC", "BMO"] | None = None
    if report.report_time == "pre-market":
        timing = "BMO"
    elif report.report_time == "post-market":
        timing = "AMC"
    else:
        flags.append("unknown_report_time")
    day = report.reported_date
    if day is None:
        return Release(
            timing=None,
            earnings_timestamp=None,
            accepted=None,
            agreement="no_date",
            cutoff=None,
            flags=[*flags, "missing_reported_date"],
        )
    if any(
        report.label_end < a.astimezone(ET).date() and a < window_start(day, timing)
        for a in accepted
    ):
        flags.append("earlier_item_202_filing")  # possibly preliminary results; review
    filed = matching(day, accepted, timing)
    if filed is None:
        return Release(
            timing=timing,
            earnings_timestamp=None,
            accepted=None,
            agreement="no_8k",
            cutoff=prediction_cutoff(day, timing or "BMO", buffer_minutes),
            flags=[*flags, "release_unverified"],
        )
    local = filed.astimezone(ET)
    market = calendar()
    released = filed
    agreement: Literal["agree", "time_mismatch", "date_mismatch"]
    if timing == "BMO" and local.date() < day:
        # Filed the evening before (PepsiCo, ~18:00 ET). EDGAR publishes filings accepted after
        # 17:30 at 06:00 on the next business day, so the release is public before that day's
        # open. One accepted before 17:30 was public the day before the provider's date.
        released = public(filed)
        same_day = released.astimezone(ET).date() == day
        on_time = same_day and released < market.session_open(str(day))
        agreement = "agree" if on_time else "date_mismatch"
    elif local.date() != day:
        agreement = "date_mismatch"
    elif not market.is_session(str(day)):
        agreement = "time_mismatch"
    elif timing == "BMO" and filed < market.session_open(str(day)):
        agreement = "agree"
    elif timing == "AMC" and filed >= session_close(day):
        agreement = "agree"
    else:
        agreement = "time_mismatch"
    if agreement == "agree":
        assert timing is not None
        return Release(
            timing=timing,
            earnings_timestamp=released,
            accepted=filed,
            agreement=agreement,
            cutoff=prediction_cutoff(day, timing, buffer_minutes),
            flags=[
                *flags,
                "timestamp_is_8k_acceptance"
                if released == filed
                else "timestamp_is_8k_publication",
            ],
        )
    return Release(
        timing=None,
        earnings_timestamp=None,
        accepted=filed,
        agreement=agreement,
        cutoff=prediction_cutoff(min(day, local.date()), "BMO", buffer_minutes),
        flags=[*flags, "timing_conflict"],
    )


def basis(retrieved: datetime) -> Basis:
    """Provider values are restated to the share count as of retrieval, so that is the vintage."""
    return Basis(
        currency="USD",
        unit="ones",
        duration="quarter",
        eps_basis=EPS_BASIS,
        shares="diluted",
        revenue_basis="GAAP",
        split_basis=f"alphavantage-{retrieved:%Y-%m-%d}",
    )


def consensus(
    company: str, row: Estimate, quarter: Period, when: Release, source: Response
) -> Consensus:
    """Undated estimate under the approved exception: assumed effective at the cutoff."""
    if when.cutoff is None:
        raise ValueError("no prediction cutoff")
    return Consensus(
        company=company,
        source=SOURCE,
        source_id=f"EARNINGS_ESTIMATES/{source.symbol}/{row.label_end}",
        effective_timestamp=when.cutoff,
        retrieval_timestamp=source.retrieved,
        fiscal_year=quarter.fiscal_year,
        fiscal_quarter=quarter.fiscal_quarter,
        period_start=quarter.start,
        period_end=quarter.end,
        basis=basis(source.retrieved),
        eps=row.eps,
        revenue=row.revenue,
        analyst_count_eps=row.analyst_count_eps,
        analyst_count_revenue=row.analyst_count_revenue,
    )
