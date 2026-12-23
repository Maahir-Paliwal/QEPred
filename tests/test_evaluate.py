import json
from pathlib import Path

import numpy as np
import pytest

from qepred.evaluate import (
    COMPARISONS,
    PROBABILISTIC,
    brier_loss,
    clustered,
    comparisons,
    metrics,
    pinball,
    probabilistic,
    quantile_loss,
)
from qepred.models import Forecast
from tests.stubs import stub_results, stub_rows

# Models in the comparisons before the reference baselines, in first-use order.
ORIGINAL = [
    "consensus",
    "fundamentals",
    "full",
    "market_control",
    "sentiment_volume",
    "pooled",
    "no_early",
    "early",
    "late",
]


def test_scores_and_units():
    y = np.array([-0.1, 0.0, 0.2])
    median = np.array([0.0, 0.0, 0.1])
    f = Forecast(median, median - 0.1, median, median + 0.05, np.array([0.0, 0.5, 1.0]))
    result = metrics(y, np.array([100.0, 200.0, 50.0]), f, [0, 1, 2])
    assert result["actual_mae"] == pytest.approx(5)
    assert result["consensus_actual_mae"] == pytest.approx(20 / 3)
    assert result["brier"] == pytest.approx(0.25 / 3)
    assert result["coverage_80"] == pytest.approx(2 / 3)
    assert result["pinball_50"] == pytest.approx(0.1 / 3)
    assert result["roc_auc"] == 1
    assert result["reliability"][-1]["bin"] == 9
    assert metrics(y, y, f, [1])["roc_auc"] is None
    assert metrics(y, y, f, []) == {"n": 0}


def test_firm_balance():
    delta = np.array([1.0, 1.0, -2.0])
    report = clustered(delta, ["a", "a", "b"], 42)
    assert report["equal_weight_gain"] == -0.5
    assert report["bootstrap_95"] == [-2.0, 1.0]


def test_default_comparisons_unchanged():
    """The fixture was written by comparisons() before the `loss` argument existed."""
    names = ORIGINAL + [n for pair in COMPARISONS for n in pair if n not in ORIGINAL]
    rows = stub_rows()
    results = stub_results(list(dict.fromkeys(names)))
    fixture = Path(__file__).parent / "fixtures" / "comparisons_default.json"
    expected = json.loads(fixture.read_text())
    report = comparisons(rows, results, 42)
    assert set(expected) < set(report)
    for key, value in expected.items():
        assert json.dumps(report[key], indent=2) == json.dumps(value, indent=2)
    assert comparisons(rows, results, 42, pairs=COMPARISONS[:8]) == expected


def test_paired_probabilistic_losses():
    rows = stub_rows()
    names = list(dict.fromkeys(n for pair in PROBABILISTIC for n in pair))
    results = stub_results(names)
    report = probabilistic(rows, results, 42)
    base, candidate = PROBABILISTIC[0]
    y = np.array([r.y["eps"] for r in rows])
    gains = report["brier"][f"eps/{candidate}_vs_{base}"]
    a, b = results[base]["eps"], results[candidate]["eps"]
    assert gains["mean_gain"] == pytest.approx(
        np.mean((a.probability - (y > 0)) ** 2) - np.mean((b.probability - (y > 0)) ** 2)
    )
    assert "mae_gain" not in gains
    expected = np.mean([pinball(y, a.low, 0.1), pinball(y, a.median, 0.5), pinball(y, a.high, 0.9)])
    assert quantile_loss(y, a).mean() == pytest.approx(expected)
    assert brier_loss(y, a).shape == y.shape
    assert set(report["pinball"]) == set(report["brier"])
