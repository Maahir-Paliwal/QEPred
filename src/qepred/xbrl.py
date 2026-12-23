"""Standalone fiscal quarters from SEC XBRL company facts, one row per filing vintage.

Every value keeps the filing that first reported it. A later filing that changes a value
produces a new vintage; it never overwrites the original. See docs/collection.md.
"""

import math
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from typing import Any, Literal

from .contracts import Basis, Financial, Record, Timestamp, quarter_length
from .timing import ET, public

SOURCE = "sec_companyfacts"
DAY = timedelta(days=1)
type FactKey = tuple[str, str, date, date]
type Period = tuple[date, date]


@dataclass(frozen=True)
class Spec:
    concepts: tuple[str, ...]  # priority order within one filing
    unit: str
    additive: bool  # only additive flows may be derived by subtracting year-to-date values


FIELDS: dict[str, Spec] = {
    "revenue": Spec(
        (
            "Revenues",
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            "SalesRevenueNet",
            "RevenueFromContractWithCustomerIncludingAssessedTax",
            "SalesRevenueGoodsNet",
        ),
        "USD",
        True,
    ),
    "eps": Spec(
        ("EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted"), "USD/shares", False
    ),
    "net_income": Spec(
        ("NetIncomeLoss", "NetIncomeLossAvailableToCommonStockholdersBasic", "ProfitLoss"),
        "USD",
        True,
    ),
    "gross_profit": Spec(("GrossProfit",), "USD", True),
    "operating_income": Spec(("OperatingIncomeLoss",), "USD", True),
    "diluted_shares": Spec(("WeightedAverageNumberOfDilutedSharesOutstanding",), "shares", False),
}
SPLIT_FIELDS = ("eps", "diluted_shares")
FORMS = ("10-K", "10-Q", "8-K")  # financial statements, amendments and recasts; not proxies
YTD_TOLERANCE = (1e-3, 2e6)  # relative, absolute USD: quarters are rounded to millions
BRIDGE_TOLERANCE = 0.005  # relative: two total-revenue concepts this close are one measure
TOTAL_REVENUE = (
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
)
LISTED_TOLERANCE = timedelta(days=7)  # a listed ex-date this close to a share restatement agrees
# A year-to-date total under a concept its filing ranks below another, at another value.
MISMATCH = "ytd_concept_mismatch"


class Audit(Record):
    company: str
    kind: Literal["excluded", "missing", "derived", "flag", "restated", "split"]
    reason: str
    field: str | None = None
    period_start: date | None = None
    period_end: date | None = None
    fiscal_year: int | None = None
    fiscal_quarter: int | None = None
    accession: str | None = None


class Provenance(Record):
    company: str
    source_id: str
    effective_timestamp: Timestamp
    vintage: Literal["original", "restated"]
    accession: str
    form: str
    accepted: Timestamp
    exact_acceptance: bool
    concepts: dict[str, str]
    derived: dict[str, list[str]]  # field -> [cumulative accession, subtracted accession]
    missing: dict[str, str]
    bridged: dict[str, str] = {}  # field -> concept of the subtracted total, when it differs


@dataclass(frozen=True)
class Fact:
    field: str
    concept: str
    start: date
    end: date
    value: float
    accn: str
    form: str
    filed: date
    fy: int | None
    fp: str | None

    @property
    def days(self) -> int:
        return (self.end - self.start).days


@dataclass(frozen=True)
class Filing:
    accn: str
    form: str
    accepted: datetime
    public: datetime  # effective time: when EDGAR disseminates it
    exact: bool  # False when only the filing date was known
    fy: int | None = None  # the filing's own fiscal year and period labels
    fp: str | None = None


@dataclass(frozen=True)
class Split:
    ratio: float  # new shares per old share
    last_old: str
    first_new: str
    evidence: int  # periods whose share counts were restated; 0 for a listed split
    source: Literal["shares", "listed"] = "shares"


@dataclass(frozen=True)
class ListedSplit:
    """A split listed by the price provider: the first session its shares traded split."""

    ex_date: date
    ratio: float  # new shares per old share


@dataclass(frozen=True)
class Obs:
    value: float
    concept: str
    accn: str
    derived: tuple[str, str] | None = None
    note: str | None = None
    bridged: str | None = None  # concept of the subtracted total, with the evidence


@dataclass
class Vintage:
    accn: str
    values: dict[str, Obs]
    missing: dict[str, str]
    epoch: int


@dataclass
class Result:
    original: list[Financial] = field(default_factory=list)
    restated: list[Financial] = field(default_factory=list)
    provenance: list[Provenance] = field(default_factory=list)
    audit: list[Audit] = field(default_factory=list)
    splits: list[Split] = field(default_factory=list)
    listing: list[str] = field(default_factory=list)  # listed splits checked against shares


def extract(company: str, data: dict[str, Any]) -> tuple[list[Fact], list[Audit]]:
    """Duration facts for the selected concepts in their expected unit; the rest is audited."""
    taxonomy = data.get("facts", {}).get("us-gaap", {})
    facts: list[Fact] = []
    audit: list[Audit] = []
    for name, spec in FIELDS.items():
        for concept in spec.concepts:
            for unit, rows in taxonomy.get(concept, {}).get("units", {}).items():
                for row in rows:
                    start, end = row.get("start"), row["end"]
                    problem = (
                        f"form {row['form']} is not a financial statement filing"
                        if not row["form"].startswith(FORMS)
                        else f"unit {unit} is not {spec.unit}"
                        if unit != spec.unit
                        else "instant fact for a duration concept"
                        if start is None
                        else "nonfinite value"
                        if not math.isfinite(float(row["val"]))
                        else None
                    )
                    if problem:
                        audit.append(
                            Audit(
                                company=company,
                                kind="excluded",
                                reason=f"{concept}: {problem}",
                                field=name,
                                period_start=date.fromisoformat(start) if start else None,
                                period_end=date.fromisoformat(end),
                                accession=row["accn"],
                            )
                        )
                        continue
                    facts.append(
                        Fact(
                            name,
                            concept,
                            date.fromisoformat(start),
                            date.fromisoformat(end),
                            float(row["val"]),
                            row["accn"],
                            row["form"],
                            date.fromisoformat(row["filed"]),
                            row.get("fy"),
                            row.get("fp"),
                        )
                    )
    return facts, audit


def deduplicate(company: str, facts: list[Fact]) -> tuple[list[Fact], list[Audit]]:
    """One value per concept, period and filing. A filing that disagrees with itself is unusable."""
    groups: dict[tuple[str, str, date, date, str], list[Fact]] = defaultdict(list)
    for f in facts:
        groups[f.field, f.concept, f.start, f.end, f.accn].append(f)
    kept, audit = [], []
    for (name, concept, start, end, accn), group in groups.items():
        if len({f.value for f in group}) == 1:
            kept.append(group[0])
            continue
        audit.append(
            Audit(
                company=company,
                kind="excluded",
                reason=f"{concept}: conflicting values in one filing "
                f"{sorted({f.value for f in group})}",
                field=name,
                period_start=start,
                period_end=end,
                accession=accn,
            )
        )
    return kept, audit


def index_filings(
    facts: Iterable[Fact], accepted: dict[str, tuple[str, datetime]]
) -> dict[str, Filing]:
    """Join accessions to EDGAR acceptance times. Unknown ones get a conservative bound."""
    out: dict[str, Filing] = {}
    for f in facts:
        if f.accn in out:
            continue
        if f.accn in accepted:
            form, at = accepted[f.accn]
            out[f.accn] = Filing(f.accn, form, at, public(at), True, f.fy, f.fp)
        else:
            late = datetime.combine(f.filed, time(17, 30), ET)  # disseminated next morning at most
            out[f.accn] = Filing(f.accn, f.form, late, public(late), False, f.fy, f.fp)
    return out


@dataclass(frozen=True)
class Calendar:
    """Fiscal years from annual and year-to-date periods, which all start on a fiscal year start.

    Only annual reports define fiscal years: some 10-Qs also tag trailing twelve months, which
    end at a quarter end (Amazon).
    """

    starts: tuple[date, ...]
    ends: dict[date, date]

    @classmethod
    def of(cls, facts: Iterable[Fact]) -> "Calendar":
        starts: set[date] = set()
        ends: dict[date, date] = {}
        for f in facts:
            if 340 <= f.days <= 390:
                if not f.form.startswith("10-K"):
                    continue
                ends[f.start] = f.end
                starts |= {f.start, f.end + DAY}
            elif 150 <= f.days <= 300:
                starts.add(f.start)
        return cls(tuple(sorted(starts)), ends)

    def year_start(self, start: date) -> date | None:
        eligible = [s for s in self.starts if s <= start]
        return eligible[-1] if eligible else None

    def label(self, start: date, end: date) -> tuple[int, int] | None:
        """Fiscal year named for the calendar year it mostly falls in (ends Jan-May: prior year)."""
        first = self.year_start(start)
        if first is None or (end - first).days > 380:
            return None
        elapsed = (end - first).days
        quarter = round(elapsed / 91.3)
        if not 1 <= quarter <= 4 or abs(elapsed - quarter * 91.3) > 20:
            return None
        if (quarter == 1) != (start == first):
            return None
        year_end = self.ends.get(first, first + timedelta(days=364))
        return (year_end.year if year_end.month > 5 else year_end.year - 1), quarter


class Index:
    def __init__(self, facts: list[Fact], filings: dict[str, Filing]):
        self.filings = filings
        self.facts = facts
        self.by_key: dict[FactKey, list[Fact]] = defaultdict(list)
        for f in sorted(facts, key=lambda f: self.order(f.accn)):
            self.by_key[f.field, f.concept, f.start, f.end].append(f)

    def order(self, accn: str) -> tuple[datetime, str]:
        return self.filings[accn].accepted, accn

    def at(self, name: str, concept: str, start: date, end: date, accn: str) -> Fact | None:
        return next(
            (f for f in self.by_key.get((name, concept, start, end), []) if f.accn == accn), None
        )

    def latest(self, name: str, concept: str, start: date, end: date, accn: str) -> Fact | None:
        limit = self.order(accn)
        found = None
        for f in self.by_key.get((name, concept, start, end), []):
            if self.order(f.accn) <= limit:
                found = f
        return found


def ratio(value: float) -> float | None:
    """A plausible split ratio such as 2, 7, 1.5 or 0.1, else None."""
    if value <= 0:
        return None
    inverse = value < 1
    r = 1 / value if inverse else value
    if r > 50:  # larger factors are scale errors such as millions tagged as ones
        return None
    for d in (1, 2, 3, 4):
        n = round(r * d)
        if n > d and abs(r - n / d) / (n / d) < 0.01:
            return d / n if inverse else n / d
    return None


def detect_splits(ix: Index) -> tuple[list[Split], list[str]]:
    """Share counts restated by a plausible ratio between adjacent vintages of one period."""
    evidence: list[tuple[float, str, str]] = []
    for (name, _, _, _), rows in ix.by_key.items():
        if name != "diluted_shares":
            continue
        for before, after in zip(rows, rows[1:], strict=False):
            r = ratio(after.value / before.value) if before.value else None
            if r is not None:
                evidence.append((r, before.accn, after.accn))
    evidence.sort(key=lambda e: ix.order(e[2]))
    splits: list[Split] = []
    anomalies: list[str] = []
    for k, old, new in evidence:
        current = splits[-1] if splits else None
        if current and ix.order(old) < ix.order(current.first_new):
            if abs(current.ratio - k) > 1e-9:
                anomalies.append(
                    f"ratio {k:g} between {old} and {new} conflicts with {current.ratio:g}"
                )
                continue
            splits[-1] = Split(
                k, max(current.last_old, old, key=ix.order), current.first_new, current.evidence + 1
            )
        else:
            splits.append(Split(k, old, new, 1))
    return splits, anomalies


def listed_splits(
    ix: Index, detected: list[Split], listed: Iterable[ListedSplit], coverage: date | None
) -> tuple[list[Split], list[str]]:
    """Add the listed splits that no share-count restatement shows. Detected splits stay primary.

    A listed split agrees with a detected one of the same ratio when the ex-date falls between
    its last old-basis and first new-basis filings (give or take LISTED_TOLERANCE). An unmatched
    listed split starts its epoch at the first filing accepted on or after the ex-date: statements
    issued after a split present per-share amounts on the new basis. That filing already knew
    of the split, so the epoch uses nothing later than the filing it labels.

    Returns the splits in epoch order and notes on every agreement, addition and disagreement.
    Detected splits from before `coverage`, the start of the listing, are not checked.
    """
    by_time = sorted(ix.filings, key=ix.order)
    splits, notes = list(detected), []
    matched: set[Split] = set()
    for s in sorted(listed, key=lambda s: s.ex_date):
        k = ratio(s.ratio)
        if k is None:
            notes.append(f"listed adjustment {s.ratio:g} on {s.ex_date} is not a split ratio")
            continue
        opens = datetime.combine(s.ex_date, time(), ET)
        bracket = [
            d
            for d in detected
            if ix.filings[d.last_old].accepted - LISTED_TOLERANCE
            < opens
            <= ix.filings[d.first_new].accepted + LISTED_TOLERANCE
        ]
        same = [d for d in bracket if abs(d.ratio - k) < 1e-9]
        if same:
            matched.add(same[0])
            notes.append(
                f"listed split {k:g} on {s.ex_date} agrees with shares restated between "
                f"{same[0].last_old} and {same[0].first_new}"
            )
            continue
        if bracket:
            notes.append(
                f"listed split {k:g} on {s.ex_date} disagrees with shares restated by "
                f"{bracket[0].ratio:g} between {bracket[0].last_old} and {bracket[0].first_new}; "
                "the share restatement is used"
            )
            continue
        old = [a for a in by_time if ix.filings[a].accepted < opens]
        new = [a for a in by_time if ix.filings[a].accepted >= opens]
        if not old or not new:
            notes.append(f"listed split {k:g} on {s.ex_date} is outside the filings; no epoch")
            continue
        splits.append(Split(k, old[-1], new[0], 0, "listed"))
        notes.append(
            f"listed split {k:g} on {s.ex_date}: no share restatement shows it; "
            f"new basis from {new[0]}, the first filing on or after the ex-date"
        )
    for d in detected:
        if d not in matched and coverage and ix.filings[d.first_new].accepted.date() >= coverage:
            notes.append(
                f"shares restated by {d.ratio:g} between {d.last_old} and {d.first_new} "
                "but no split is listed"
            )
    return sorted(splits, key=lambda s: ix.order(s.first_new)), notes


def epoch(ix: Index, splits: list[Split], accn: str) -> int:
    return sum(ix.order(s.first_new) <= ix.order(accn) for s in splits)


def split_basis(company: str, splits: list[Split], n: int) -> str:
    """Shares per share of the company's earliest XBRL filings: as filed, never restated here."""
    factor = math.prod(s.ratio for s in splits[:n])
    return f"{company}:as-filed:x{factor:g}"


def quarters(
    ix: Index, cal: Calendar, company: str, reference: dict[Period, tuple[int, int]]
) -> tuple[dict[Period, tuple[int, int]], list[Audit]]:
    """Reported three-month periods and those implied by consecutive year-to-date periods.

    `reference` holds the shared convention from `secfacts.periods`: boundaries and labels from
    the filing that first reported each quarter as its own. It wins over the year-end rule.
    """
    candidates: dict[Period, int] = defaultdict(int)
    cumulative: dict[tuple[str, str, date], list[date]] = defaultdict(list)
    for f in ix.facts:
        if quarter_length(f.days):
            candidates[f.start, f.end] += 1
        if FIELDS[f.field].additive:
            cumulative[f.field, f.concept, f.start].append(f.end)
    for (_, _, start), ends in cumulative.items():
        for a in set(ends):
            for b in set(ends):
                if quarter_length((b - a).days) and (b - start).days >= 150:
                    candidates.setdefault((a + DAY, b), 0)
    for period in reference:
        candidates.setdefault(period, 0)
    audit: list[Audit] = []
    labelled: dict[tuple[int, int], list[Period]] = defaultdict(list)
    for period in candidates:
        rule = cal.label(*period)
        label = reference.get(period, rule)
        if label is not None and label != rule:
            audit.append(
                Audit(
                    company=company,
                    kind="flag",
                    reason=f"year-end rule gives {rule}; using the filing's own fiscal labels",
                    period_start=period[0],
                    period_end=period[1],
                    fiscal_year=label[0],
                    fiscal_quarter=label[1],
                )
            )
        elif label is not None and period not in reference:
            audit.append(
                Audit(
                    company=company,
                    kind="flag",
                    reason="not a secfacts.periods quarter; labelled by the year-end rule",
                    period_start=period[0],
                    period_end=period[1],
                    fiscal_year=label[0],
                    fiscal_quarter=label[1],
                )
            )
        if label is None:
            audit.append(
                Audit(
                    company=company,
                    kind="excluded",
                    reason="fiscal quarter not determinable",
                    period_start=period[0],
                    period_end=period[1],
                )
            )
        else:
            labelled[label].append(period)
    out: dict[Period, tuple[int, int]] = {}
    for label, periods in labelled.items():
        periods.sort(key=lambda p: (p not in reference, -candidates[p], p))
        out[periods[0]] = label
        for other in periods[1:]:
            audit.append(
                Audit(
                    company=company,
                    kind="excluded",
                    reason=f"conflicts with {periods[0][0]}..{periods[0][1]} for the same fiscal quarter",
                    period_start=other[0],
                    period_end=other[1],
                    fiscal_year=label[0],
                    fiscal_quarter=label[1],
                )
            )
    return out, audit


class Builder:
    """Vintages of each fiscal quarter, built filing by filing in acceptance order."""

    def __init__(
        self,
        company: str,
        cik: int,
        facts: list[Fact],
        filings: dict[str, Filing],
        reference: dict[Period, tuple[int, int]] | None = None,
        listed: Iterable[ListedSplit] = (),
        coverage: date | None = None,
    ):
        """`listed` splits from the price provider, whose listing starts at `coverage`."""
        self.company, self.cik = company, cik
        self.ix = Index(facts, filings)
        self.cal = Calendar.of(facts)
        detected, self.anomalies = detect_splits(self.ix)
        self.splits, self.listing = listed_splits(self.ix, detected, listed, coverage)
        self.periods, self.audit = quarters(self.ix, self.cal, company, reference or {})
        self.rejected: dict[Period, list[tuple[str, str, str]]] = defaultdict(list)

    def close(self, a: float, b: float) -> bool:
        relative, absolute = YTD_TOLERANCE
        return abs(a - b) <= max(relative * max(abs(a), abs(b)), absolute)

    def ytd_note(
        self, name: str, concept: str, first: date, start: date, accn: str, prior: float
    ) -> str | None:
        """Earlier standalone quarters known at this filing should add up to the subtracted total.

        When they do not, the year had a restatement whose standalone quarters were not
        retagged; the year-to-date totals are the newer basis, so the derivation stands.
        """
        inside = sorted(p for p in self.periods if p[0] >= first and p[1] < start)
        if not inside or inside[0][0] != first or inside[-1][1] != start - DAY:
            return None
        if any(b[0] != a[1] + DAY for a, b in zip(inside, inside[1:], strict=False)):
            return None
        values = [self.ix.latest(name, concept, a, b, accn) for a, b in inside]
        total = sum(v.value for v in values if v is not None)
        if any(v is None for v in values) or self.close(total, prior):
            return None
        return f"in-year restatement: earlier quarters sum to {total:g}, year-to-date is {prior:g}"

    def comparative(self, fact: Fact) -> Fact | None:
        """The prior-year period of the same length reported in the same filing."""
        before = self.cal.year_start(fact.start - DAY)
        if before is None:
            return None
        return next(
            (
                f
                for (n, c, s, _), rows in self.ix.by_key.items()
                if (n, c, s) == (fact.field, fact.concept, before)
                for f in rows
                if f.accn == fact.accn and abs(f.days - fact.days) <= 7
            ),
            None,
        )

    def revised(self, fact: Fact) -> bool:
        """Whether this vintage differs from the first one reported for the same period."""
        first = self.ix.by_key[fact.field, fact.concept, fact.start, fact.end][0]
        return not self.close(first.value, fact.value)

    def restated(self, fact: Fact) -> bool | None:
        """Whether this filing revised its prior-year comparative; None if it has none."""
        old = self.comparative(fact)
        return None if old is None else self.revised(old)

    def observe(self, name: str, period: Period, accn: str) -> Obs | str | None:
        """The highest-priority concept this filing reports or implies for the quarter.

        Returns a reason when a derivation was possible but rejected, else None.
        """
        reason: str | None = None
        for concept in FIELDS[name].concepts:
            hit = self.ix.at(name, concept, *period, accn)
            if hit is not None:
                return Obs(hit.value, concept, accn)
            if FIELDS[name].additive:
                found = self.derive(name, concept, period, accn)
                if isinstance(found, Obs):
                    return found
                if reason is None or (found or "").startswith(MISMATCH):
                    reason = found or reason
        return reason

    def agree(self, a: float, b: float) -> bool:
        return abs(a - b) <= BRIDGE_TOLERANCE * max(abs(a), abs(b))

    def equivalence(
        self, name: str, concepts: tuple[str, str], year: Period, accn: str
    ) -> str | None:
        """Evidence, known by this filing, that two total-revenue concepts measure the same thing
        for the fiscal year: a filing that reports both for one period of the year within 0.5%,
        or the prior fiscal year reported under one concept here matching the other's latest
        value. Any filing that reports both apart for a period of the year is counter-evidence.
        """
        first, end = year
        limit = self.ix.order(accn)
        both: list[tuple[Fact, Fact]] = []
        for (n, c, s, e), rows in self.ix.by_key.items():
            if (n, c) != (name, concepts[0]) or s < first or e > end:
                continue
            for f in rows:
                other = self.ix.at(name, concepts[1], s, e, f.accn)
                if other is not None and self.ix.order(f.accn) <= limit:
                    both.append((f, other))
        apart = [(a, b) for a, b in both if not self.agree(a.value, b.value)]
        if apart:
            return None
        if both:
            a, _ = both[0]
            return f"{a.accn} reports both for {a.start}..{a.end}"
        before = self.cal.year_start(first - DAY)
        if before is None:
            return None
        for here, there in (concepts, concepts[::-1]):
            mine = self.ix.at(name, here, before, first - DAY, accn)
            theirs = self.ix.latest(name, there, before, first - DAY, accn)
            if mine is not None and theirs is not None and self.agree(mine.value, theirs.value):
                return (
                    f"prior year {before}..{first - DAY} is {mine.value:g} under {here} here "
                    f"and {theirs.value:g} under {there} in {theirs.accn}"
                )
        return None

    def bridge(self, name: str, concept: str, total: Fact, start: date) -> tuple[Fact, str] | str:
        """An earlier year-to-date total under another total-revenue concept, for a Q4 only,
        when the two concepts are evidenced as one measure for this fiscal year."""
        reason = f"no earlier year-to-date {concept} to subtract"
        if name != "revenue" or concept not in TOTAL_REVENUE or total.days < 340:
            return reason
        for other in TOTAL_REVENUE:
            prior = self.ix.latest(name, other, total.start, start - DAY, total.accn)
            if other == concept or prior is None:
                continue
            year = (total.start, total.end)
            evidence = self.equivalence(name, (concept, other), year, total.accn)
            if evidence is not None:
                return prior, evidence
            reason += f"; {other} is not evidenced as the same measure this year"
        return reason

    def narrower(self, name: str, fact: Fact) -> str | None:
        """A concept ranked above `fact`'s that the same filing reports for the same period at
        another value: in that filing `fact`'s concept is a different measure, such as UNP's
        2019-2021 10-Qs tagging freight revenue under the contract-revenue concept beside total
        Revenues, while its 10-Ks tag total revenue under the contract-revenue concept."""
        ranked = FIELDS[name].concepts
        for higher in ranked[: ranked.index(fact.concept)]:
            other = self.ix.at(name, higher, fact.start, fact.end, fact.accn)
            if other is not None and not self.agree(other.value, fact.value):
                return (
                    f"{fact.accn} reports {higher} {other.value:g} beside {fact.concept} "
                    f"{fact.value:g} for {fact.start}..{fact.end}"
                )
        return None

    def same_measure(self, name: str, total: Fact, other: str) -> str | None:
        """Evidence in the total's own filing that its concept is `other`'s measure: every
        period of this or the prior fiscal year it reports under its concept, where `other` is
        known by then, matches `other`'s value within 0.5%, and at least one does."""
        lo = self.cal.year_start(total.start - DAY) or total.start
        found = None
        for (n, c, s, e), rows in self.ix.by_key.items():
            if (n, c) != (name, total.concept) or s < lo or e > total.end:
                continue
            mine = next((f for f in rows if f.accn == total.accn), None)
            theirs = self.ix.latest(name, other, s, e, total.accn)
            if mine is None or theirs is None:
                continue
            if not self.agree(mine.value, theirs.value):
                return None
            found = found or (
                f"{total.accn} reports {s}..{e} as {mine.value:g} under {c} "
                f"and {theirs.accn} as {theirs.value:g} under {other}"
            )
        return found

    def substitute(self, name: str, total: Fact, prior: Fact) -> tuple[Fact, str] | str:
        """The subtracted filing's own measure for its year-to-date period, under a concept it
        ranks above the one the total uses, when the total's filing evidences the two concepts
        as one measure."""
        ranked = FIELDS[name].concepts
        for other in ranked[: ranked.index(prior.concept)]:
            if self.ix.at(name, other, prior.start, prior.end, prior.accn) is None:
                continue
            replacement = self.ix.latest(name, other, prior.start, prior.end, total.accn)
            evidence = self.same_measure(name, total, other)
            if replacement is not None and evidence is not None:
                return replacement, evidence
        return f"{total.accn} does not evidence {total.concept} as the subtracted filing's measure"

    def derive(self, name: str, concept: str, period: Period, accn: str) -> Obs | str | None:
        """This filing's year-to-date total less the previous one, when both share a basis
        and, in each filing, the concept is the measure the filing ranks first."""
        start, end = period
        first = self.cal.year_start(start)
        total = None if first is None else self.ix.at(name, concept, first, end, accn)
        if first is None or first == start or total is None:
            return None
        prior = self.ix.latest(name, concept, first, start - DAY, accn)
        bridged = None
        if prior is None:
            found = self.bridge(name, concept, total, start)
            if isinstance(found, str):
                return found
            prior, evidence = found
            bridged = f"{prior.concept}: {evidence}"
        problem = self.narrower(name, total)
        if problem is None and bridged is not None:
            problem = self.narrower(name, prior)
        if problem is not None:
            return f"{MISMATCH}: {concept}: {problem}"
        problem = self.narrower(name, prior)
        if problem is not None:
            swapped = self.substitute(name, total, prior)
            if isinstance(swapped, str):
                return f"{MISMATCH}: {concept}: {problem}; {swapped}"
            prior, evidence = swapped
            bridged = f"{prior.concept}: {MISMATCH} ({problem}); {evidence}"
        if self.revised(total) != self.revised(prior):
            return (
                f"{concept}: only one of {total.accn} and {prior.accn} revised its total, "
                "so they are on different bases"
            )
        if self.restated(total) and self.restated(prior) is not True:
            return (
                f"{concept}: {total.accn} restated the prior year but {prior.accn} did not, "
                "so the totals may be on different bases"
            )
        value = total.value - prior.value
        if name == "revenue" and value < 0:
            return f"{concept}: derived revenue is negative ({value:g})"
        note = self.ytd_note(name, prior.concept, first, start, accn, prior.value)
        return Obs(value, concept, accn, (total.accn, prior.accn), note, bridged)

    def default_reason(self, name: str, quarter: int) -> str:
        if not FIELDS[name].additive and quarter == 4:
            return f"no three-month Q4 value reported; {name} is not additive, so it is not derived"
        return f"none of {', '.join(FIELDS[name].concepts)} reported for this quarter"

    @staticmethod
    def scale_problem(state: dict[str, Obs]) -> str | None:
        """Shares off by a factor of hundreds or more from net income / EPS are mis-scaled."""
        if "diluted_shares" in state and state["diluted_shares"].value <= 0:
            return "nonpositive diluted share count"
        if not {"eps", "net_income", "diluted_shares"} <= state.keys():
            return None
        eps, income = state["eps"].value, state["net_income"].value
        shares = state["diluted_shares"].value
        if abs(eps) < 0.05 or shares <= 0 or income * eps <= 0:
            return None
        factor = income / (eps * shares)
        if abs(math.log10(factor)) < 2.5:
            return None
        return f"diluted shares {shares:g} are {factor:.3g}x short of net income / EPS: scale error"

    def vintages(self, period: Period, quarter: int) -> tuple[list[Vintage], dict[str, str]]:
        """Each change in what was known about the quarter, and the last failure reasons."""
        start, end = period
        first = self.cal.year_start(start)
        accns = sorted(
            {f.accn for f in self.ix.facts if f.end == end and f.start in (start, first)},
            key=self.ix.order,
        )
        state: dict[str, Obs] = {}
        reasons: dict[str, str] = {}
        out: list[Vintage] = []
        last: dict[str, float] | None = None
        for accn in accns:
            n = epoch(self.ix, self.splits, accn)
            for name in FIELDS:
                seen = self.observe(name, period, accn)
                if isinstance(seen, Obs):
                    state[name] = seen
                    reasons.pop(name, None)
                elif seen is not None:
                    if seen.startswith(MISMATCH):
                        self.rejected[period].append((accn, name, seen))
                    if name not in state:
                        reasons[name] = seen
            for name in SPLIT_FIELDS:
                if name in state and epoch(self.ix, self.splits, state[name].accn) != n:
                    del state[name]
                    reasons[name] = "earlier value is on another split basis and was not restated"
            problem = self.scale_problem(state)
            if problem:
                del state["diluted_shares"]
                reasons["diluted_shares"] = problem
            if "revenue" not in state and "eps" not in state:
                continue
            snapshot = {k: round(v.value, 6) for k, v in state.items()}
            if snapshot == last:
                continue
            last = snapshot
            missing = {
                k: reasons.get(k, self.default_reason(k, quarter)) for k in FIELDS if k not in state
            }
            out.append(Vintage(accn, dict(state), missing, n))
        return out, reasons

    def record(
        self, period: Period, label: tuple[int, int], v: Vintage, retrieved: datetime
    ) -> Financial:
        values = {k: o.value for k, o in v.values.items()}
        return Financial(
            company=self.company,
            source=SOURCE,
            source_id=f"CIK{self.cik:010d}:{period[0]}:{period[1]}",
            effective_timestamp=self.ix.filings[v.accn].public,
            retrieval_timestamp=retrieved,
            fiscal_year=label[0],
            fiscal_quarter=label[1],
            period_start=period[0],
            period_end=period[1],
            basis=Basis(
                currency="USD",
                unit="ones",
                duration="quarter",
                eps_basis="GAAP",
                shares="diluted",
                revenue_basis="GAAP",
                split_basis=split_basis(self.company, self.splits, v.epoch),
            ),
            eps=values.get("eps"),
            revenue=values.get("revenue"),
            gross_profit=values.get("gross_profit"),
            operating_income=values.get("operating_income"),
            net_income=values.get("net_income"),
            diluted_shares=values.get("diluted_shares"),
        )

    def changes(self, before: Vintage, after: Vintage) -> str:
        """Classify a new vintage: split restatement, other value changes, or added fields."""
        old, new = before.values, after.values
        added = sorted(k for k in new if k not in old)
        dropped = sorted(k for k in old if k not in new)
        changed = sorted(
            k for k in new if k in old and round(old[k].value, 6) != round(new[k].value, 6)
        )
        split = before.epoch != after.epoch and any(k in changed for k in SPLIT_FIELDS)
        parts = [
            f"{label}: {', '.join(keys)}"
            for label, keys in (("changed", changed), ("added", added), ("dropped", dropped))
            if keys
        ]
        kind = "split" if split else "values" if changed else "added" if added else "dropped"
        return f"{kind}; {'; '.join(parts)}"

    def build(self, retrieved: datetime, since: date) -> Result:
        result = Result(audit=list(self.audit), splits=self.splits, listing=self.listing)
        for note in self.anomalies:
            result.audit.append(Audit(company=self.company, kind="split", reason=note))
        for s in self.splits:
            if s.source == "listed":
                continue  # described by its listing note
            result.audit.append(
                Audit(
                    company=self.company,
                    kind="split",
                    reason=f"shares restated by {s.ratio:g} between {s.last_old} and {s.first_new} "
                    f"({s.evidence} periods)",
                    accession=s.first_new,
                )
            )
        for note in self.listing:
            result.audit.append(Audit(company=self.company, kind="split", reason=note))
        for period, label in sorted(self.periods.items()):
            if period[1] < since:
                continue
            self.add(result, period, label, retrieved)
        result.audit = [a for a in result.audit if a.period_end is None or a.period_end >= since]
        return result

    def add(
        self, result: Result, period: Period, label: tuple[int, int], retrieved: datetime
    ) -> None:
        def note(
            kind: Literal["excluded", "missing", "derived", "flag", "restated"],
            reason: str,
            name: str | None = None,
            accn: str | None = None,
        ) -> None:
            result.audit.append(
                Audit(
                    company=self.company,
                    kind=kind,
                    reason=reason,
                    field=name,
                    period_start=period[0],
                    period_end=period[1],
                    fiscal_year=label[0],
                    fiscal_quarter=label[1],
                    accession=accn,
                )
            )

        found, reasons = self.vintages(period, label[1])
        for accn, name, reason in self.rejected.pop(period, []):
            if self.ix.filings[accn].public <= retrieved:
                note("flag", f"{name}_{reason}; not derived from this filing", name, accn)
        if not found:
            why = "; ".join(f"{k}: {reasons[k]}" for k in ("revenue", "eps") if k in reasons)
            note("excluded", f"no usable revenue or EPS for this quarter. {why}".strip())
            return
        previous: Vintage | None = None
        for v in found:
            filing = self.ix.filings[v.accn]
            if filing.public > retrieved:  # so are all later vintages
                note("excluded", "filing disseminated after retrieval", accn=v.accn)
                break
            original = previous is None
            row = self.record(period, label, v, retrieved)
            (result.original if original else result.restated).append(row)
            result.provenance.append(
                Provenance(
                    company=self.company,
                    source_id=row.source_id,
                    effective_timestamp=row.effective_timestamp,
                    vintage="original" if original else "restated",
                    accession=v.accn,
                    form=filing.form,
                    accepted=filing.accepted,
                    exact_acceptance=filing.exact,
                    concepts={k: o.concept for k, o in v.values.items()},
                    derived={k: list(o.derived) for k, o in v.values.items() if o.derived},
                    missing=v.missing,
                    bridged={
                        k: o.bridged.split(":", 1)[0] for k, o in v.values.items() if o.bridged
                    },
                )
            )
            if original:
                if not filing.exact:
                    note("flag", "acceptance time unknown; filing date bound used", accn=v.accn)
                for k, o in v.values.items():
                    if o.derived:
                        note(
                            "derived",
                            f"{o.concept}: year-to-date {o.derived[0]} minus {o.derived[1]}",
                            k,
                            v.accn,
                        )
                    if o.note:
                        note("flag", o.note, k, v.accn)
                    if o.bridged:
                        kind = MISMATCH if MISMATCH in o.bridged else "concept_bridged"
                        note("flag", f"{k}_{kind}: subtracted {o.bridged}", k, v.accn)
                if (
                    filing.fp in (f"Q{label[1]}", "FY" if label[1] == 4 else "")
                    and filing.fy != label[0]
                ):
                    note(
                        "flag",
                        f"filing labels its period fiscal {filing.fy} {filing.fp}",
                        accn=v.accn,
                    )
                for k, reason in v.missing.items():
                    note("missing", reason, k, v.accn)
            else:
                assert previous is not None
                note("restated", self.changes(previous, v), accn=v.accn)
            previous = v
