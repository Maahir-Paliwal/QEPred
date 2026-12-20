import numpy as np
import pytest

from qepred.evaluate import clustered, metrics
from qepred.models import Forecast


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
