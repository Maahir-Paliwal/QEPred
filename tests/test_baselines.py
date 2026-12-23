import pickle
import sqlite3
from dataclasses import replace

import numpy as np
import pytest

from qepred.archive import Archive
from qepred.baselines import (
    firm_grid,
    fit_firm_bias,
    mean_shift,
    median_shift,
)
from qepred.dataset import Design, Observation, build
from qepred.encoding import Encoder
from qepred.financials import TARGETS
from qepred.models import baseline, outcomes
from tests.fixtures.synthetic import generate
from tests.test_dataset import design

HISTORY = ("previous_{t}_surprise", "mean_{t}_surprise_last_4q", "{t}_beat_rate_last_4q")


@pytest.fixture(scope="module")
def splits(tmp_path_factory):
    folder = tmp_path_factory.mktemp("archive")
    generate(folder, 6, 12)
    data = build(Archive(folder), Encoder(folder, sqlite3.connect(":memory:")), design())
    return data.rows["train"], data.rows["validation"]


def configure(**grids) -> Design:
    return design().model_copy(update=grids)


def scramble(rows: list[Observation], keep_history: bool = True) -> list[Observation]:
    """Change every input except prior-release surprise history, and every label."""
    history = {k.format(t=t) for k in HISTORY for t in TARGETS}
    changed = []
    for i, r in enumerate(rows):
        groups = {
            g: {k: v if keep_history and k in history else 7.0 + i for k, v in values.items()}
            for g, values in r.groups.items()
        }
        groups["consensus"] = r.groups["consensus"]
        changed.append(replace(r, groups=groups, y={t: -3.0 - i for t in TARGETS}))
    return changed


def check_forecast(f, count: int) -> None:
    for values in (f.point, f.low, f.median, f.high, f.probability):
        assert values.shape == (count,)
        assert np.all(np.isfinite(values))
    assert np.all(f.low <= f.median) and np.all(f.median <= f.high)
    assert np.all(f.point == f.median)
    assert np.all((0 <= f.probability) & (f.probability <= 1))


def test_constant_shifts_only_move_the_point(splits):
    train, valid = splits
    for t in TARGETS:
        y = outcomes(train, t)
        reference = baseline(y).forecast(len(valid))
        for model, shift in ((median_shift(y), np.median(y)), (mean_shift(y), np.mean(y))):
            f = model.predict(valid)
            assert f.point.shape == (len(valid),)
            np.testing.assert_allclose(f.point, shift)
            for a, b in ((f.low, reference.low), (f.median, reference.median)):
                np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(f.high, reference.high)
            np.testing.assert_array_equal(f.probability, reference.probability)
        assert median_shift(y).shift == float(np.quantile(y, 0.5))


def test_firm_bias_grid_and_forecasts(splits):
    train, valid = splits
    config = configure()
    assert len(firm_grid(config)) == 13
    for t in TARGETS:
        model = fit_firm_bias(train, valid, t, config)
        assert len(model.trials) == 13
        assert model.strength in config.beat_strengths
        best = min(trial["validation_mae"] for trial in model.trials)
        chosen = [x for x in model.trials if (x["w"], x["kappa"]) == (model.w, model.kappa)]
        assert chosen[0]["validation_mae"] == best
        check_forecast(model.predict(valid), len(valid))
        assert pickle.loads(pickle.dumps(model)).predict(valid).point.tolist() == (
            model.predict(valid).point.tolist()
        )


def test_firm_bias_without_shrinkage_is_the_median_shift(splits):
    train, valid = splits
    for t in TARGETS:
        model = fit_firm_bias(train, valid, t, configure(shrinkage=[0.0]))
        assert (model.w, model.kappa) == (None, 0.0)
        naive = median_shift(outcomes(train, t)).predict(valid)
        f = model.predict(valid)
        np.testing.assert_array_equal(f.point, naive.point)
        np.testing.assert_allclose(f.low, naive.low, atol=1e-12)
        np.testing.assert_allclose(f.high, naive.high, atol=1e-12)


def test_firm_bias_persistence_and_fallback(splits):
    train, valid = splits
    config = configure(shrinkage=[1.0], persistence_weights=[1.0])
    t = "eps"
    model = fit_firm_bias(train, valid, t, config)
    previous = [r.groups["surprises"]["previous_eps_surprise"] for r in valid]
    np.testing.assert_allclose(model.predict(valid).point, previous)
    model.w = 0.0  # firm four-quarter mean, with the previous surprise on fallback
    row = valid[0]
    surprises = {**row.groups["surprises"], "mean_eps_surprise_last_4q": None}
    surprises["eps_beat_rate_last_4q"] = None
    missing = replace(row, groups={**row.groups, "surprises": surprises})
    f = model.predict([missing])
    assert f.point[0] == pytest.approx(surprises["previous_eps_surprise"])
    k = float(surprises["previous_eps_surprise"] > 0)
    expected = (k + model.strength * model.prior) / (1 + model.strength)
    assert f.probability[0] == pytest.approx(expected)
    assert "missing mean_eps_surprise_last_4q" not in row.evidence.flags
    assert fit_firm_bias(train, [missing, *valid[1:]], t, config).fallbacks["validation"] == 1


def test_firm_bias_uses_only_prior_history(splits):
    train, valid = splits
    for t in TARGETS:
        model = fit_firm_bias(train, valid, t, configure())
        f, g = model.predict(valid), model.predict(scramble(valid))
        for a, b in ((f.point, g.point), (f.low, g.low), (f.high, g.high)):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(f.probability, g.probability)
        assert not np.array_equal(f.point, model.predict(scramble(valid, False)).point) or (
            model.kappa == 0
        )


def test_firm_bias_strength_ignores_validation(splits):
    train, valid = splits
    for t in TARGETS:
        model = fit_firm_bias(train, valid, t, configure())
        other = fit_firm_bias(train, scramble(valid), t, configure(shrinkage=[0.5]))
        assert (other.prior, other.strength, other.strengths) == (
            model.prior,
            model.strength,
            model.strengths,
        )
        assert other.center == model.center


@pytest.mark.parametrize(
    "grids",
    [{"shrinkage": [0.5, 0.25]}, {"shrinkage": [0.0, 1.5]}, {"beat_strengths": [0.0, 1.0]}],
)
def test_baseline_grids_are_validated(grids):
    with pytest.raises(ValueError, match="shrinkage|beat_strengths"):
        Design.model_validate({**design().model_dump(), **grids})
