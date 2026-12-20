"""Financial joins, original surprises and as-of fiscal histories."""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from statistics import fmean, pstdev
from typing import Literal

from .archive import Archive, as_of
from .contracts import Consensus, Event, Financial, Quarter, Source
from .timing import Excluded, cutoff

type Target = Literal["eps", "revenue"]
TARGETS: tuple[Target, ...] = ("eps", "revenue")
type Features = dict[str, float | None]


@dataclass(frozen=True)
class Policy:
    buffer_minutes: int = 5
    max_consensus_age_days: int = 7


@dataclass
class Evidence:
    at: datetime
    sources: dict[str, list[tuple[str, str, datetime]]] = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)

    def add(self, group: str, row: Source) -> None:
        if row.effective_timestamp > self.at:
            raise Excluded(f"future {group}: {row.source_id}")
        self.sources.setdefault(group, []).append(
            (row.source, row.source_id, row.effective_timestamp)
        )


def match(event: Event, row: Quarter) -> None:
    if (event.key, event.period_start, event.period_end) != (
        row.key,
        row.period_start,
        row.period_end,
    ):
        raise Excluded("fiscal period mismatch")
    if event.basis != row.basis:
        raise Excluded("accounting or split basis mismatch")


def estimate(db: Archive, event: Event, at: datetime, policy: Policy) -> Consensus:
    row = as_of(db.consensus[event.key], at)
    if row is None or row.eps is None or row.revenue is None:
        raise Excluded("missing cutoff consensus")
    match(event, row)
    if row.revenue <= 0:
        raise Excluded("nonpositive consensus revenue")
    if at - row.effective_timestamp > timedelta(days=policy.max_consensus_age_days):
        raise Excluded("stale consensus")
    if row.analyst_count_eps == 0 or row.analyst_count_revenue == 0:
        raise Excluded("zero analysts")
    return row


def labels(event: Event, consensus: Consensus) -> dict[Target, float]:
    match(event, consensus)
    if event.earnings_timestamp is None or event.effective_timestamp < event.earnings_timestamp:
        raise Excluded("invalid actual availability")
    if event.eps is None or event.revenue is None:
        raise Excluded("missing actual")
    if consensus.eps is None or consensus.revenue is None or consensus.revenue <= 0:
        raise Excluded("invalid consensus")
    return {
        "eps": event.eps - consensus.eps,
        "revenue": (event.revenue - consensus.revenue) / consensus.revenue,
    }


def reconstruct(target: Target, consensus: float, surprise: float) -> float:
    return consensus + surprise if target == "eps" else consensus * (1 + surprise)


def growth(new: float, old: float) -> float | None:
    return (new - old) / abs(old) if old else None


def margins(reports: list[Financial], values: Features) -> None:
    for name, attr in (
        ("gross", "gross_profit"),
        ("operating", "operating_income"),
        ("net", "net_income"),
    ):
        pair = []
        for report in reports[:2]:
            income = getattr(report, attr)
            pair.append(income / report.revenue if report.revenue and income is not None else None)
        current, prior = pair
        values[f"{name}_margin_q_minus_1"] = current
        values[f"{name}_margin_change"] = (
            current - prior if current is not None and prior is not None else None
        )


def fundamentals(db: Archive, event: Event, evidence: Evidence) -> Features:
    reports: list[Financial] = []
    eps: list[float] = []
    rev: list[float] = []
    start = event.period_start
    for lag in range(1, 6):
        key = (event.company, event.key[1] - lag)
        row = as_of(db.financials[key], evidence.at)
        try:
            if row is None or row.eps is None or row.revenue is None:
                raise Excluded(f"missing financials q-{lag}")
            if row.basis != event.basis or row.period_end + timedelta(days=1) != start:
                raise Excluded(f"financial period or basis mismatch q-{lag}")
            if row.effective_timestamp.date() <= row.period_end:
                raise Excluded("financials available before period finished")
            prior = db.events.get(key)
            if prior:
                match(prior, row)
                if prior.earnings_timestamp and row.effective_timestamp < prior.earnings_timestamp:
                    raise Excluded("financials precede release")
        except Excluded as error:
            if lag <= 4:
                raise
            evidence.flags.append(str(error))
            break
        evidence.add("fundamentals", row)
        start = row.period_start
        reports.append(row)
        eps.append(row.eps)
        rev.append(row.revenue)
    recent, previous = growth(rev[0], rev[1]), growth(rev[1], rev[2])
    values: Features = {
        "revenue_qoq_growth": recent,
        "revenue_yoy_growth": growth(rev[0], rev[4]) if len(rev) > 4 else None,
        "revenue_growth_acceleration": recent - previous
        if recent is not None and previous is not None
        else None,
        "eps_qoq_change": eps[0] - eps[1],
        "eps_yoy_change": eps[0] - eps[4] if len(eps) > 4 else None,
    }
    for lag in range(4):
        values[f"eps_q_minus_{lag + 1}"] = eps[lag]
        values[f"revenue_q_minus_{lag + 1}"] = rev[lag]
    margins(reports, values)
    return values


def history(
    db: Archive, event: Event, evidence: Evidence, policy: Policy
) -> tuple[Features, datetime]:
    errors = []
    last_release = None
    newer = evidence.at
    for lag in range(1, 5):
        prior = db.events.get((event.company, event.key[1] - lag))
        try:
            if (
                prior is None
                or prior.earnings_timestamp is None
                or prior.effective_timestamp > evidence.at
            ):
                raise Excluded("missing prior actual")
            if prior.basis != event.basis or (prior.earnings_timestamp >= newer):
                raise Excluded("incompatible prior release")
            c = estimate(db, prior, cutoff(prior, policy.buffer_minutes), policy)
            errors.append(labels(prior, c))
            evidence.add("surprises", prior)
            evidence.add("surprises", c)
            newer = prior.earnings_timestamp
            if lag == 1:
                last_release = prior.earnings_timestamp
        except Excluded as error:
            if lag == 1:
                raise Excluded(f"required previous surprise: {error}") from error
            evidence.flags.append(f"incomplete surprise history q-{lag}: {error}")
            break
    assert last_release is not None
    values: Features = {}
    for target in TARGETS:
        series = [pair[target] for pair in errors]
        values[f"previous_{target}_surprise"] = series[0]
        values[f"mean_{target}_surprise_last_4q"] = fmean(series) if len(series) == 4 else None
        values[f"std_{target}_surprise_last_4q"] = pstdev(series) if len(series) == 4 else None
        values[f"{target}_beat_rate_last_4q"] = (
            fmean(v > 0 for v in series) if len(series) == 4 else None
        )
    return values, last_release
