from datetime import UTC, datetime
from types import SimpleNamespace

import numpy as np
import pytest

from qepred.baselines import describe
from qepred.llmforecast import (
    LLM_MODELS,
    choose_design,
    fit_language_models,
    ranks,
    spearman,
)
from qepred.llmprompt import DESIGNS, VARIANTS, VERBALISERS, key
from tests.test_dataset import design


def rows(count: int, seed: int, signal: dict[str, float]) -> list[SimpleNamespace]:
    """Fake observations whose 'report' scores track the surprise and 'headline' scores do not."""
    rng = np.random.default_rng(seed)
    result = []
    for i in range(count):
        y = {"eps": float(rng.normal(0.05, 0.2)), "revenue": float(rng.normal(0.01, 0.02))}
        forecasts = {}
        for variant in VARIANTS:
            for d in DESIGNS:
                for t in ("eps", "revenue"):
                    strength = signal[d] if variant != "no_news" else 0.0
                    scale = 0.2 if t == "eps" else 0.02
                    pairs = [
                        strength * y[t] / scale + float(rng.normal()) for _ in VERBALISERS[d][t]
                    ]
                    for j, v in enumerate(pairs):
                        forecasts[key(variant, d, t, j)] = v
                    forecasts[key(variant, d, t)] = float(np.mean(pairs))
        surprises = {
            "previous_eps_surprise": float(rng.normal(0.05, 0.2)),
            "previous_revenue_surprise": float(rng.normal(0.01, 0.02)),
            "mean_eps_surprise_last_4q": None if i % 5 == 0 else float(rng.normal(0.05, 0.1)),
            "mean_revenue_surprise_last_4q": float(rng.normal(0.01, 0.01)),
        }
        result.append(
            SimpleNamespace(
                y=y,
                forecasts=forecasts,
                groups={"surprises": surprises},
                event=SimpleNamespace(key=("c", i), company="c"),
                at=datetime(2020, 1, 1, tzinfo=UTC),
            )
        )
    return result


SIGNAL = {"report": 2.0, "headline": 0.0}


def test_ranks_and_spearman():
    assert ranks(np.array([3.0, 1.0, 3.0, 2.0])).tolist() == [3.5, 1.0, 3.5, 2.0]
    assert spearman(np.array([1.0, 2.0, 3.0]), np.array([10.0, 20.0, 40.0])) == pytest.approx(1.0)
    assert spearman(np.ones(3), np.array([1.0, 2.0, 3.0])) is None


def test_design_is_chosen_on_training_rows():
    train = rows(200, 1, SIGNAL)
    assert choose_design(train)[0] == "report"
    assert choose_design(rows(200, 1, {"report": 0.0, "headline": 2.0}))[0] == "headline"


def test_fit_uses_training_rows_and_validation_only_for_calibration():
    train, valid = rows(200, 1, SIGNAL), rows(60, 2, SIGNAL)
    fitted = fit_language_models(train, valid, design())
    assert set(fitted) == set(LLM_MODELS)
    flipped = rows(60, 2, {"report": -2.0, "headline": 3.0})
    other = fit_language_models(train, flipped, design())
    for name, pair in fitted.items():
        for t, model in pair.items():
            again = other[name][t]
            assert model.design == again.design == "report"
            for q in model.quantiles:
                assert np.array_equal(model.quantiles[q].coef_, again.quantiles[q].coef_)
            assert model.training == again.training
    zero = fitted["llm_zero_shot"]["eps"]
    assert zero.quantiles["q50"].coef_[0] > 0  # a higher beat score raises the forecast
    assert zero.validation["roc_auc"] > 0.6
    forecast = zero.predict(valid)
    assert forecast.point.shape == (60,)
    assert np.all(forecast.low <= forecast.point) and np.all(forecast.point <= forecast.high)
    assert np.all((0 < forecast.probability) & (forecast.probability < 1))
    report = describe(fitted["llm_firm"]["revenue"], design())
    assert report["kind"] == "llm" and report["design"] == "report"
    assert set(report["coefficients"]) == {"q10", "q50", "q90", "beat"}
    assert fitted["llm_no_news"]["eps"].variant == "no_news"


def test_missing_score_fails():
    train, valid = rows(50, 1, SIGNAL), rows(20, 2, SIGNAL)
    del valid[3].forecasts[key("full", "report", "eps")]
    with pytest.raises(KeyError, match="no full/report/eps score"):
        fit_language_models(train, valid, design())
