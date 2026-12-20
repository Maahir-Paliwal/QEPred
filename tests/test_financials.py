from datetime import timedelta

import pytest

from qepred.archive import Archive
from qepred.financials import Evidence, Policy, estimate, fundamentals, history, labels, reconstruct
from qepred.market import completed, market_features
from qepred.timing import Excluded, cutoff
from tests.fixtures.synthetic import generate


@pytest.fixture
def sample(tmp_path):
    generate(tmp_path)
    db = Archive(tmp_path)
    e = list(db.events.values())[-1]
    return db, e, Evidence(cutoff(e))


def test_surprises_and_reconstruction(sample):
    db, e, a = sample
    c = estimate(db, e, a.at, Policy())
    assert labels(e, c)["eps"] == 0
    assert labels(e, c)["revenue"] == 0
    for t, v in labels(e.model_copy(update={"eps": -2, "revenue": 45}), c).items():
        assert reconstruct(t, getattr(c, t), v) == pytest.approx(-2 if t == "eps" else 45)
    for field, value in [
        ("split_basis", "post-split"),
        ("shares", "basic"),
        ("eps_basis", "adjusted"),
    ]:
        with pytest.raises(Excluded, match="basis"):
            labels(e, c.model_copy(update={"basis": c.basis.model_copy(update={field: value})}))
    with pytest.raises(Excluded, match="period"):
        labels(e, c.model_copy(update={"period_end": e.period_end - timedelta(days=1)}))
    with pytest.raises(Excluded, match="consensus"):
        labels(e, c.model_copy(update={"revenue": 0}))


def test_restatements_and_prior_surprises(sample):
    db, e, a = sample
    key = e.company, e.key[1] - 1
    c = db.consensus[key][0]
    db.consensus[key].append(
        c.model_copy(
            update={"eps": 100, "effective_timestamp": c.effective_timestamp + timedelta(seconds=1)}
        )
    )
    report = db.financials[key][0]
    db.financials[key].append(
        report.model_copy(update={"eps": 99, "effective_timestamp": a.at + timedelta(seconds=1)})
    )
    values = fundamentals(db, e, a)
    assert values["eps_q_minus_1"] == report.eps
    assert values["net_margin_q_minus_1"] == 10 / report.revenue
    assert values["eps_yoy_change"] == report.eps - list(db.events.values())[2].eps
    errors, _ = history(db, e, a, Policy())
    assert errors["previous_eps_surprise"] == pytest.approx(-0.05)
    db.financials[key].clear()
    with pytest.raises(Excluded, match="missing"):
        fundamentals(db, e, a)


def test_market_boundaries(sample):
    db, e, a = sample
    days = completed(a.at, 21)
    prev = list(db.events.values())[-2].earnings_timestamp
    prices = market_features(db, e.company, prev, a)
    assert days[0] < a.at.date()
    assert (
        prices["return_1d"]
        == db.prices[e.company, days[0]][0].close / db.prices[e.company, days[1]][0].close - 1
    )
    db.prices[e.company, days[1]].clear()
    missing = market_features(db, e.company, prev, a)
    assert missing["return_1d"] is missing["realized_volatility_20d"] is None
    assert missing["return_5d"] == prices["return_5d"]


def test_duplicate_source(tmp_path):
    generate(tmp_path)
    path = tmp_path / "companies.jsonl"
    path.write_bytes(path.read_bytes() * 2)
    with pytest.raises(ValueError, match="duplicate"):
        Archive(tmp_path)
