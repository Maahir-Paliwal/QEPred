"""Outcome-free quality rules for provider consensus and EPS labels (spec §14).

Rules A and B judge a consensus snapshot from provider estimate fields and company history
visible at the cutoff. Rules C and C-switch judge a provider EPS label by its agreement with
SEC diluted GAAP EPS. None looks at surprises. Thresholds were chosen on events with a cutoff
before TEST_START and are frozen here.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from statistics import fmean

from .contracts import Key

TEST_START = datetime(2025, 1, 1, 5, tzinfo=UTC)  # calibration used only earlier cutoffs

# A: the average may not depart from its own 7-days-ago value by more than this.
WEEK_LIMIT = 0.08
WEEK_FLOOR = 0.25  # USD: deviations are relative to max(|7-day value|, this)

# B: consensus against the last HISTORY quarters visible at the cutoff.
HISTORY = 4
REVENUE_RANGE = (0.5, 2.0)  # consensus / trailing mean revenue
EPS_MULTIPLE = 3.0  # |consensus EPS| / max(trailing max |EPS|, EPS_FLOOR)
EPS_FLOOR = 0.50  # USD, so near-zero earners keep room

# C: provider EPS equal to SEC GAAP for a company whose provider EPS usually differs.
USUALLY_DIFFERS = 0.85  # share of comparable quarters before TEST_START

# C-switch: a run of equal quarters after a history of differing.
SWITCH_RUN = 4  # consecutive comparable quarters equal to GAAP
SWITCH_HISTORY = 8  # comparable quarters just before the run, all of them required
SWITCH_DIFFERS = 0.85  # share of those that differed


def self_consistency(
    eps: float | None, week_ago: float | None, scales: Iterable[float]
) -> str | None:
    """Rule A. `scales` convert the 7-day value onto this quarter's split basis: 1, and the
    ratio from the previous quarter's basis when a split falls between them."""
    if eps is None or week_ago is None:
        return None
    deviation = min(
        abs(eps - week_ago * s) / max(abs(week_ago * s), WEEK_FLOOR) for s in set(scales) | {1.0}
    )
    if deviation <= WEEK_LIMIT:
        return None
    return (
        f"consensus EPS {eps:g} departs {deviation:.1%} from its own 7-day value {week_ago:g} "
        f"(limit {WEEK_LIMIT:.0%})"
    )


def plausibility(
    eps: float | None, revenue: float | None, history: Sequence[tuple[float | None, float | None]]
) -> str | None:
    """Rule B. `history` holds (EPS on this quarter's split basis, revenue) for the last
    HISTORY quarters whose actuals were public at the cutoff."""
    recent = history[-HISTORY:]
    problems = []
    revenues = [r for _, r in recent if r]
    if revenue and revenues:
        ratio = revenue / fmean(revenues)
        low, high = REVENUE_RANGE
        if not low <= ratio <= high:
            problems.append(f"revenue {ratio:.2f}x the trailing mean (allowed {low:g}-{high:g})")
    earnings = [abs(e) for e, _ in recent if e is not None]
    if eps is not None and earnings:
        ratio = abs(eps) / max(max(earnings), EPS_FLOOR)
        if ratio > EPS_MULTIPLE:
            problems.append(f"EPS {ratio:.2f}x the trailing maximum (allowed {EPS_MULTIPLE:g})")
    return "; ".join(problems) or None


@dataclass(frozen=True)
class Comparison:
    """A provider quarter: whether its EPS equals SEC GAAP on one split basis (None when SEC
    has no standalone value, as for most Q4s) and its prediction cutoff."""

    key: Key
    period_end: date
    cutoff: datetime | None
    equal: bool | None


def gaap_labels(quarters: Iterable[Comparison]) -> dict[Key, str]:
    """Rules C and C-switch for one company: the labels to exclude, with reasons."""
    ordered = sorted(quarters, key=lambda q: q.period_end)
    comparable = [q for q in ordered if q.equal is not None]
    profile = [q.equal for q in comparable if q.cutoff is not None and q.cutoff < TEST_START]
    out: dict[Key, str] = {}
    if profile:
        share = sum(not e for e in profile) / len(profile)
        if share > USUALLY_DIFFERS:
            reason = (
                f"provider EPS equals SEC GAAP, but differed in {share:.0%} of this company's "
                f"comparable quarters before {TEST_START:%Y-%m-%d} (limit {USUALLY_DIFFERS:.0%})"
            )
            out |= {q.key: reason for q in comparable if q.equal}
    for run in switches(comparable):
        first, last = run[0].period_end, run[-1].period_end
        reason = (
            f"provider_basis_switch_gaap: provider EPS equals SEC GAAP in {len(run)} consecutive "
            f"comparable quarters, {first}..{last}, after differing in most of the "
            f"{SWITCH_HISTORY} before"
        )
        for q in ordered:
            if first <= q.period_end <= last:  # Q4s without a GAAP value inside the run too
                out.setdefault(q.key, reason)
    return out


def switches(comparable: Sequence[Comparison]) -> list[list[Comparison]]:
    """Runs of at least SWITCH_RUN equal quarters whose SWITCH_HISTORY predecessors differed
    in more than SWITCH_DIFFERS of cases. The run is judged by its later quarters too."""
    runs: list[list[Comparison]] = []
    i = 0
    while i < len(comparable):
        if not comparable[i].equal:
            i += 1
            continue
        j = i
        while j < len(comparable) and comparable[j].equal:
            j += 1
        before = comparable[max(0, i - SWITCH_HISTORY) : i]
        differed = sum(not q.equal for q in before) / len(before) if before else 0.0
        if j - i >= SWITCH_RUN and len(before) == SWITCH_HISTORY and differed > SWITCH_DIFFERS:
            runs.append(list(comparable[i:j]))
        i = j
    return runs
