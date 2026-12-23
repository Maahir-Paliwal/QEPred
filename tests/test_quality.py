"""Outcome-free quality rules on small hand-made cases (spec §14)."""

from datetime import UTC, date, datetime, timedelta

from qepred.quality import Comparison, gaap_labels, plausibility, self_consistency

B = 1e9


def test_pfe_like_garbage_consensus_is_implausible():
    # Pfizer 2022Q3: EPS 15.52 and revenue $231.4B against a business earning ~$1.6 on ~$25B.
    history = [(1.42, 24.1 * B), (1.62, 23.8 * B), (2.04, 25.7 * B), (1.73, 27.7 * B)]
    reason = plausibility(15.52, 231.4 * B, history)
    assert reason is not None and "revenue 9." in reason and "EPS 7." in reason


def test_near_zero_and_covid_quarters_stay_plausible():
    # Boeing-like losses, an energy company near zero and a COVID revenue drop.
    assert plausibility(-1.80, 21 * B, [(-2.33, 17 * B), (-1.7, 15 * B), (-4.79, 15 * B)]) is None
    assert plausibility(0.01, 46 * B, [(0.41, 56 * B), (0.53, 32 * B), (-0.7, 18 * B)]) is None
    assert plausibility(1.20, 8 * B, [(0.10, 8 * B), (0.30, 8 * B)]) is None  # $0.50 floor
    assert plausibility(0.40, 0.6 * 30 * B, [(1.5, 30 * B)] * 4) is None  # 0.6x trailing revenue
    assert plausibility(1.6, 30 * B, [(0.5, 30 * B)] * 4) is not None  # 3.2x, beyond the floor


def test_2023_06_like_average_below_its_own_week_ago_value_fails():
    reason = self_consistency(0.65, 0.72, [])  # Coca-Cola 2023-06-30
    assert reason is not None and "9.7%" in reason
    assert self_consistency(2.52, 2.77, []) is not None  # McDonald's
    assert self_consistency(5.33, 5.57, []) is None  # UnitedHealth: 4.3%, a normal revision
    assert self_consistency(-0.03, -0.04, []) is None  # near zero: $0.01 against the $0.25 floor


def test_week_ago_value_on_the_pre_split_basis_is_converted():
    # Alphabet 2022Q2: the 7-day value 26.25 predates the 20-for-1 split.
    assert self_consistency(1.30, 26.25, [1 / 20]) is None
    assert self_consistency(1.30, 26.25, []) is not None
    assert self_consistency(1.30, None, []) is None  # nothing to compare


T0 = datetime(2016, 1, 1, tzinfo=UTC)


def quarters(pattern: str) -> list[Comparison]:
    """One quarter per character: d differs, e equals, - has no SEC GAAP value (a Q4)."""
    equal = {"d": False, "e": True, "-": None}
    return [
        Comparison(
            ("c", 8064 + i),
            date(2016, 3, 31) + timedelta(days=91 * i),
            T0 + timedelta(days=91 * i + 30),
            equal[x],
        )
        for i, x in enumerate(pattern)
    ]


def test_walmart_like_switch_to_gaap_flags_the_whole_run_and_its_q4s():
    rows = quarters("eddde" + "dddddddd" + "eee-eeee-e")
    flagged = gaap_labels(rows)
    run = {q.key for q in rows[13:]}
    assert set(flagged) == run  # the Q4s inside the run too; earlier equal quarters are not
    assert all(r.startswith("provider_basis_switch_gaap") for r in flagged.values())


def test_no_switch_without_a_differing_history_or_a_long_enough_run():
    assert gaap_labels(quarters("eeeeeeeeeeee")) == {}  # usually equal, as for Apple
    assert gaap_labels(quarters("ddddddd" + "eeee")) == {}  # only 7 quarters of history
    assert gaap_labels(quarters("dddddddd" + "eee-d")) == {}  # a run of 3
    assert gaap_labels(quarters("ddeddedd" + "eeee")) == {}  # history differed in 6 of 8


def test_equal_label_for_a_company_that_usually_differs_is_excluded():
    rows = quarters("ddddddddd" + "e" + "dddddddddd")  # 19 of 20 differ
    assert list(gaap_labels(rows)) == [rows[9].key]
    assert gaap_labels(quarters("ddddeddde" + "dd")) == {}  # 82%: not "usually"
