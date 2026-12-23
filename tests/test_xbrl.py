from datetime import UTC, date, datetime

import pytest

from qepred.xbrl import (
    Builder,
    Calendar,
    Fact,
    ListedSplit,
    Result,
    deduplicate,
    extract,
    index_filings,
    ratio,
)
from tests.fixtures.companyfacts import (
    FILINGS,
    FY,
    H1,
    M9,
    Q1,
    Q2,
    Q3,
    Q4,
    SHARES,
    M,
    base,
    facts_json,
    quarter,
    row,
)

NOW = datetime(2026, 12, 1, tzinfo=UTC)


# accession: form, acceptance (UTC). 15:00 UTC is mid-session; 23:00 UTC is after 17:30 ET.
def build(concepts, units=None, accepted=None, reference=None, listed=(), coverage=None) -> Result:
    found, audit = extract("c", facts_json(concepts, units))
    found, conflicts = deduplicate("c", found)
    filings = index_filings(found, FILINGS if accepted is None else accepted)
    builder = Builder("c", 1, found, filings, reference, listed, coverage)
    result = builder.build(NOW, date(2014, 1, 1))
    result.audit[:0] = audit + conflicts
    return result


def notes(result, kind, end=None):
    return [
        a.reason
        for a in result.audit
        if a.kind == kind and (end is None or a.period_end == date.fromisoformat(end))
    ]


def test_q4_flows_are_derived_from_year_to_date_but_eps_is_not():
    result = build(base())
    q4 = quarter(result.original, Q4[1])
    assert (q4.fiscal_year, q4.fiscal_quarter, q4.revenue) == (2019, 4, 130 * M)
    assert q4.eps is None and q4.diluted_shares is None
    # Accepted after 17:30 ET, so available from 06:00 ET on the next session.
    assert q4.effective_timestamp == datetime(2020, 2, 21, 11, tzinfo=UTC)
    assert notes(result, "derived", Q4[1]) == ["Revenues: year-to-date k1 minus q3"]
    missing = notes(result, "missing", Q4[1])
    assert any("eps is not additive" in m for m in missing)
    q2 = quarter(result.original, Q2[1])
    assert (q2.revenue, q2.eps, q2.diluted_shares) == (110 * M, 1.1, 10e6)
    assert q2.effective_timestamp == FILINGS["q2"][1]
    assert q2.retrieval_timestamp == NOW
    assert q2.basis.split_basis == "c:as-filed:x1" and q2.basis.eps_basis == "GAAP"


def test_reported_three_month_q4_eps_is_used():
    concepts = base()
    concepts["EarningsPerShareDiluted"].append(row(Q4, 1.3, "k1"))
    q4 = quarter(build(concepts).original, Q4[1])
    assert (q4.eps, q4.revenue) == (1.3, 130 * M)


def test_restatement_is_a_new_vintage_and_never_overwrites_the_original():
    concepts = base()
    concepts["Revenues"].append(row(Q1, 90 * M, "b1"))
    result = build(concepts)
    original, restated = quarter(result.original, Q1[1]), quarter(result.restated, Q1[1])
    assert (original.revenue, original.effective_timestamp) == (100 * M, FILINGS["q1"][1])
    assert (restated.revenue, restated.effective_timestamp) == (90 * M, FILINGS["b1"][1])
    assert restated.eps == 1.0  # unchanged fields carry forward from earlier filings
    assert notes(result, "restated", Q1[1]) == ["values; changed: revenue"]
    assert {p.vintage for p in result.provenance if p.source_id == original.source_id} == {
        "original",
        "restated",
    }


def test_identical_comparatives_add_no_vintage():
    concepts = base()
    concepts["Revenues"].append(row(Q1, 100 * M, "b1"))
    assert quarter(build(concepts).restated, Q1[1]) is None


def test_annual_total_revised_without_its_year_to_date_is_not_subtracted():
    concepts = base()
    concepts["Revenues"].append(row(FY, 400 * M, "k2"))
    result = build(concepts)
    assert quarter(result.restated, Q4[1]) is None
    assert quarter(result.original, Q4[1]).revenue == 130 * M


def test_annual_filing_that_restated_the_prior_year_blocks_derivation():
    concepts = base()
    concepts["Revenues"] += [
        row(("2018-01-01", "2018-09-30"), 280 * M, "q0"),
        row(("2018-01-01", "2018-09-30"), 280 * M, "q3"),
        row(("2018-01-01", "2018-12-31"), 350 * M, "k1"),  # the prior year changed in the 10-K
    ]
    accepted = {**FILINGS, "q0": ("10-Q", datetime(2018, 11, 1, 15, tzinfo=UTC))}
    result = build(concepts, accepted=accepted)
    assert quarter(result.original, Q4[1]) is None
    [reason] = notes(result, "excluded", Q4[1])
    assert "k1 restated the prior year but q3 did not" in reason


def test_in_year_restatement_is_flagged_but_derivation_uses_year_to_date():
    concepts = base()
    concepts["Revenues"] = [r for r in concepts["Revenues"] if (r["start"], r["end"]) != M9]
    concepts["Revenues"].append(row(M9, 340 * M, "q3"))  # Q1 was restated inside the year
    result = build(concepts)
    assert quarter(result.original, Q4[1]).revenue == 120 * M
    assert any("in-year restatement" in n for n in notes(result, "flag", Q4[1]))


def test_split_restates_per_share_values_in_a_new_basis():
    concepts = base()
    concepts["EarningsPerShareDiluted"].append(row(Q1, 0.25, "b1"))
    concepts[SHARES].append(row(Q1, 40e6, "b1"))
    result = build(concepts)
    original, restated = quarter(result.original, Q1[1]), quarter(result.restated, Q1[1])
    assert [s.ratio for s in result.splits] == [4]
    assert (original.eps, original.basis.split_basis) == (1.0, "c:as-filed:x1")
    assert (restated.eps, restated.diluted_shares) == (0.25, 40e6)
    assert restated.basis.split_basis == "c:as-filed:x4"
    assert notes(result, "restated", Q1[1]) == ["split; changed: diluted_shares, eps"]
    # Q2 was never restated, so it keeps its as-filed basis. Consumers must align it.
    assert quarter(result.original, Q2[1]).basis.split_basis == "c:as-filed:x1"


def test_listed_split_without_share_evidence_starts_an_epoch_at_the_next_filing():
    concepts = base()
    concepts["EarningsPerShareDiluted"].append(row(Q1, 0.25, "b1"))  # shares never restated
    listed = [
        ListedSplit(date(2018, 10, 1), 1.011),  # a spin-off adjustment, not a split
        ListedSplit(date(2020, 3, 2), 4.0),  # after the 10-K k1, before the 10-Q b1
    ]
    assert build(concepts).splits == []
    result = build(concepts, listed=listed, coverage=date(2017, 6, 1))
    [split] = result.splits
    assert (split.ratio, split.last_old, split.first_new, split.source) == (4, "k1", "b1", "listed")
    original, restated = quarter(result.original, Q1[1]), quarter(result.restated, Q1[1])
    assert (original.eps, original.basis.split_basis) == (1.0, "c:as-filed:x1")
    assert (restated.eps, restated.basis.split_basis) == (0.25, "c:as-filed:x4")
    assert notes(result, "restated", Q1[1]) == ["split; changed: eps; dropped: diluted_shares"]
    assert quarter(result.original, Q2[1]).basis.split_basis == "c:as-filed:x1"
    assert quarter(result.original, Q4[1]).basis.split_basis == "c:as-filed:x1"  # k1 is old
    assert "1.011 on 2018-10-01 is not a split ratio" in result.listing[0]
    assert "no share restatement shows it; new basis from b1" in result.listing[1]


def test_listed_split_confirms_share_evidence_and_never_overrides_it():
    concepts = base()
    concepts["EarningsPerShareDiluted"].append(row(Q1, 0.25, "b1"))
    concepts[SHARES].append(row(Q1, 40e6, "b1"))
    agree = build(concepts, listed=[ListedSplit(date(2020, 3, 2), 4.0)])
    assert [(s.ratio, s.source) for s in agree.splits] == [(4, "shares")]
    assert "agrees with shares restated between q1 and b1" in agree.listing[0]
    differ = build(concepts, listed=[ListedSplit(date(2020, 3, 2), 2.0)])
    assert [(s.ratio, s.source) for s in differ.splits] == [(4, "shares")]
    assert "disagrees with shares restated by 4" in differ.listing[0]
    unlisted = build(concepts, coverage=date(2017, 6, 1))
    assert unlisted.listing == ["shares restated by 4 between q1 and b1 but no split is listed"]
    assert build(concepts, coverage=date(2021, 1, 1)).listing == []  # before the listing


def test_old_basis_eps_is_not_carried_into_a_post_split_vintage():
    concepts = base()
    concepts[SHARES].append(row(Q1, 40e6, "b1"))  # restated shares, but no restated EPS
    restated = quarter(build(concepts).restated, Q1[1])
    assert restated.eps is None and restated.diluted_shares == 40e6


@pytest.mark.parametrize(
    ("value", "expected"),
    [(4.0, 4), (7.02, 7), (1.5, 1.5), (0.1, 0.1), (1.0, None), (1.3, None), (1e6, None)],
)
def test_split_ratio(value, expected):
    assert ratio(value) == expected


def test_unit_mismatch_is_audited_and_not_used():
    concepts = base()
    concepts["EarningsPerShareDiluted"] = [row(Q1, 1.0, "q1")]
    result = build(concepts, units={"EarningsPerShareDiluted": "pure"})
    assert quarter(result.original, Q1[1]).eps is None
    assert "unit pure is not USD/shares" in notes(result, "excluded", Q1[1])[0]


def test_mis_scaled_shares_are_dropped():
    concepts = base()
    concepts["NetIncomeLoss"] = [row(Q1, 10e6, "q1")]
    concepts[SHARES] = [row(Q1, 10, "q1")]  # millions tagged as ones
    result = build(concepts)
    q1 = quarter(result.original, Q1[1])
    assert q1.diluted_shares is None and q1.net_income == 10e6
    assert any("scale error" in m for m in notes(result, "missing", Q1[1]))


def test_conflicting_values_and_proxy_filings_are_excluded():
    concepts = base()
    concepts["Revenues"].append(row(Q1, 101 * M, "q1"))
    concepts["NetIncomeLoss"] = [row(FY, 46 * M, "p1") | {"form": "DEF 14A"}]
    result = build(concepts)
    assert quarter(result.original, Q1[1]).revenue is None
    excluded = notes(result, "excluded")
    assert any("conflicting values in one filing" in e for e in excluded)
    assert any("DEF 14A is not a financial statement" in e for e in excluded)


def test_quarter_without_revenue_or_eps_is_audited():
    concepts = base()
    concepts["NetIncomeLoss"] = [row(("2019-10-01", "2019-12-31"), 13 * M, "k1")]
    concepts["Revenues"] = [r for r in concepts["Revenues"] if r["accn"] != "k1"]
    result = build(concepts)
    assert quarter(result.original, Q4[1]) is None
    assert notes(result, "excluded", Q4[1]) == ["no usable revenue or EPS for this quarter."]


def test_unknown_acceptance_uses_a_conservative_filing_date_bound():
    accepted = {k: v for k, v in FILINGS.items() if k != "q2"}
    result = build(base(), accepted=accepted)
    q2 = quarter(result.original, Q2[1])
    assert q2.effective_timestamp == datetime(2019, 8, 2, 10, tzinfo=UTC)  # 06:00 ET next day
    assert any("acceptance time unknown" in n for n in notes(result, "flag", Q2[1]))


def test_shared_quarter_convention_overrides_the_year_end_rule():
    period = tuple(date.fromisoformat(d) for d in Q1)
    result = build(base(), reference={period: (2020, 1)})
    q1 = quarter(result.original, Q1[1])
    assert (q1.fiscal_year, q1.fiscal_quarter) == (2020, 1)
    assert "year-end rule gives (2019, 1)" in notes(result, "flag", Q1[1])[0]
    assert "not a secfacts.periods quarter" in notes(result, "flag", Q2[1])[0]


def fact(start, end):
    return Fact("revenue", "Revenues", start, end, 1.0, "a", "10-K", end, None, None)


def test_fiscal_years_follow_the_year_end_month():
    retail = Calendar.of([fact(date(2023, 1, 30), date(2024, 1, 28))])
    assert retail.label(date(2023, 1, 30), date(2023, 4, 30)) == (2023, 1)
    assert retail.label(date(2023, 10, 30), date(2024, 1, 28)) == (2023, 4)
    assert retail.label(date(2024, 1, 29), date(2024, 4, 28)) == (2024, 1)  # after the 10-K
    weeks = Calendar.of([fact(date(2016, 1, 4), date(2017, 1, 1))])  # 52/53-week year
    assert weeks.label(date(2016, 10, 3), date(2017, 1, 1)) == (2016, 4)
    september = Calendar.of([fact(date(2019, 9, 29), date(2020, 9, 26))])
    assert september.label(date(2020, 6, 28), date(2020, 9, 26)) == (2020, 4)
    assert september.label(date(2019, 11, 1), date(2020, 1, 31)) is None  # not aligned
    trailing = Fact(
        "revenue",
        "Revenues",
        date(2018, 10, 1),
        date(2019, 9, 30),
        1.0,
        "q",
        "10-Q",
        date(2019, 10, 25),
        None,
        None,
    )  # twelve months to a Q3, in a 10-Q
    calendar = Calendar.of([fact(date(2019, 1, 1), date(2019, 12, 31)), trailing])
    assert calendar.label(date(2019, 10, 1), date(2019, 12, 31)) == (2019, 4)


def test_sixteen_week_fourth_quarter_is_derived():
    # Costco-style 52-week year: three 12-week quarters, then 16 weeks.
    q1, q2, q3 = (
        ("2018-09-03", "2018-11-25"),
        ("2018-11-26", "2019-02-17"),
        ("2019-02-18", "2019-05-12"),
    )
    start, year = "2018-09-03", ("2018-09-03", "2019-09-01")
    revenue = [
        row(q1, 100 * M, "q1"),
        row(q2, 100 * M, "q2"),
        row((start, q2[1]), 200 * M, "q2"),
        row(q3, 100 * M, "q3"),
        row((start, q3[1]), 300 * M, "q3"),
        row(year, 450 * M, "k1"),
    ]
    q4 = quarter(build({"Revenues": revenue}).original, year[1])
    assert (q4.fiscal_quarter, q4.period_start, q4.revenue) == (4, date(2019, 5, 13), 150 * M)


RFC = "RevenueFromContractWithCustomerExcludingAssessedTax"


def switched(prior_year_in_k1):
    """10-Qs and the earlier 10-K tag RFC; the 10-K k1 tags Revenues, including the prior year."""
    concepts = base()
    concepts[RFC] = [r for r in concepts.pop("Revenues") if r["accn"] != "k1"]
    concepts["Revenues"] = [
        row(FY, 460 * M, "k1"),
        row(("2018-01-01", "2018-12-31"), prior_year_in_k1, "k1"),
    ]
    return concepts


def build_switched(concepts):
    # secfacts.periods supplies Q4: no single concept has both its year and nine months here.
    quarters = [tuple(date.fromisoformat(d) for d in q) for q in (Q1, Q2, Q3, Q4)]
    reference = {q: (2019, n) for n, q in enumerate(quarters, 1)}
    return build(concepts, units={RFC: "USD"}, reference=reference)


def test_q4_revenue_bridges_concepts_when_the_prior_year_matches():
    result = build_switched(switched(380 * M))  # k0 reported 2018 as 380 under RFC
    q4 = quarter(result.original, Q4[1])
    assert q4.revenue == 130 * M
    [flag] = [n for n in notes(result, "flag", Q4[1]) if "bridged" in n]
    assert flag.startswith(f"revenue_concept_bridged: subtracted {RFC}: prior year")
    [p] = [p for p in result.provenance if p.source_id == q4.source_id]
    assert p.bridged == {"revenue": RFC} and p.derived == {"revenue": ["k1", "q3"]}
    assert p.concepts["revenue"] == "Revenues"


def test_q4_revenue_bridges_concepts_when_a_filing_reports_both():
    concepts = switched(350 * M)  # the prior year differs, but q2 reports Q2 under both
    concepts["Revenues"].append(row(Q2, 110.2 * M, "q2"))  # within 0.5%
    result = build_switched(concepts)
    assert quarter(result.original, Q4[1]).revenue == 130 * M
    assert any("q2 reports both for 2019-04-01..2019-06-30" in n for n in notes(result, "flag"))


def test_q4_revenue_stays_missing_without_equivalence_evidence():
    result = build_switched(switched(350 * M))  # the 10-K recast the prior year: other measure
    assert quarter(result.original, Q4[1]) is None
    [reason] = notes(result, "excluded", Q4[1])
    assert f"no earlier year-to-date Revenues to subtract; {RFC} is not evidenced" in reason


def test_q4_revenue_bridge_ignores_later_evidence_and_disagreeing_filings():
    later = switched(350 * M)
    later["Revenues"].append(row(Q1, 100 * M, "b1"))  # both reported, but after the 10-K
    later[RFC].append(row(Q1, 100 * M, "b1"))
    assert quarter(build_switched(later).original, Q4[1]) is None
    apart = switched(380 * M)
    apart["Revenues"].append(row(Q2, 112 * M, "q2"))  # q2 reports both 1.8% apart
    assert quarter(build_switched(apart).original, Q4[1]) is None


def freight_10qs(prior_year_in_k1):
    """UNP-like: 10-Qs tag total revenue as Revenues and a narrower measure as RFC; the 10-K
    tags its total revenue, for this and the prior year, as RFC only."""
    concepts = base()
    concepts["Revenues"] = [r for r in concepts["Revenues"] if r["accn"] != "k1"]
    concepts[RFC] = [
        row(Q1, 90 * M, "q1"),
        row(Q2, 99 * M, "q2"),
        row(H1, 189 * M, "q2"),
        row(Q3, 108 * M, "q3"),
        row(M9, 297 * M, "q3"),
        row(FY, 460 * M, "k1"),
        row(("2018-01-01", "2018-12-31"), prior_year_in_k1, "k1"),
    ]
    return concepts


def test_q4_subtracts_the_10q_measure_when_its_concept_is_narrower_there():
    result = build_switched(freight_10qs(380 * M))  # k0 reported 2018 as 380 under Revenues
    q4 = quarter(result.original, Q4[1])
    assert q4.revenue == 130 * M  # 460 - 330 total, not 460 - 297 freight
    assert [quarter(result.original, q[1]).revenue for q in (Q1, Q2, Q3)] == [
        100 * M,
        110 * M,
        120 * M,
    ]
    [flag] = [n for n in notes(result, "flag", Q4[1]) if "mismatch" in n]
    assert flag.startswith("revenue_ytd_concept_mismatch: subtracted Revenues: ")
    assert "q3 reports Revenues 3.3e+08 beside" in flag and "k1 reports 2018-01-01" in flag
    [p] = [p for p in result.provenance if p.source_id == q4.source_id]
    assert p.concepts["revenue"] == RFC and p.bridged == {"revenue": "Revenues"}


def test_q4_stays_missing_when_the_10k_does_not_evidence_the_10q_measure():
    result = build_switched(freight_10qs(350 * M))  # the 10-K's prior year differs
    assert quarter(result.original, Q4[1]) is None
    [reason] = notes(result, "excluded", Q4[1])
    assert "ytd_concept_mismatch" in reason and "k1 does not evidence" in reason
    assert any(n.startswith("revenue_ytd_concept_mismatch") for n in notes(result, "flag"))


def test_q4_is_not_derived_from_a_10k_concept_narrower_than_its_total():
    concepts = freight_10qs(380 * M)
    concepts["Revenues"] = [r for r in concepts["Revenues"] if r["accn"] in ("k0", "q1", "q2")]
    concepts["Revenues"].append(row(FY, 470 * M, "k1"))  # the 10-K's own total is Revenues
    concepts[RFC] = [r for r in concepts[RFC] if r["accn"] != "q3"]
    concepts[RFC].append(row(M9, 330 * M, "q3"))  # q3 tags its total as RFC only
    result = build_switched(concepts)
    assert quarter(result.original, Q4[1]) is None  # neither 470 - 330 (bridge) nor 460 - 330
    flags = notes(result, "flag", Q4[1])
    assert any("k1 reports Revenues 4.7e+08 beside" in n for n in flags)


def test_derivation_is_unchanged_when_both_concepts_agree_in_each_filing():
    concepts = freight_10qs(380 * M)
    concepts[RFC] = [r for r in concepts[RFC] if r["accn"] == "k1"] + [
        row(Q1, 100 * M, "q1"),
        row(Q2, 110 * M, "q2"),
        row(H1, 210 * M, "q2"),
        row(Q3, 120 * M, "q3"),
        row(M9, 330.5 * M, "q3"),  # within 0.5% of Revenues
    ]
    result = build_switched(concepts)
    assert quarter(result.original, Q4[1]).revenue == 129.5 * M
    assert not [n for n in notes(result, "flag") if "mismatch" in n]
    assert notes(result, "derived", Q4[1]) == [f"{RFC}: year-to-date k1 minus q3"]
