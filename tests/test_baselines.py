import pickle
import sqlite3
from dataclasses import replace

import numpy as np
import pytest

from qepred.archive import Archive
from qepred.baselines import (
    SENTIMENT,
    beat_classifier,
    decay_weights,
    firm_grid,
    fit_firm_bias,
    fit_linear,
    fit_preprocessor,
    fit_sentiment,
    linear_report,
    mean_shift,
    median_shift,
    quantile_fit,
    recency_sentiment,
    sentiment_report,
)
from qepred.dataset import Design, Observation, build
from qepred.encoding import Encoder
from qepred.financials import TARGETS
from qepred.matrix import fit_pca, transform
from qepred.models import baseline, outcomes
from tests.fixtures.synthetic import generate
from tests.test_dataset import design

HISTORY = ("previous_{t}_surprise", "mean_{t}_surprise_last_4q", "{t}_beat_rate_last_4q")


@pytest.fixture(scope="module")
def archive(tmp_path_factory):
    folder = tmp_path_factory.mktemp("archive")
    generate(folder, 6, 12)
    return Archive(folder), Encoder(folder, sqlite3.connect(":memory:"))


@pytest.fixture(scope="module")
def splits(archive):
    data = build(*archive, design())
    return data.rows["train"], data.rows["validation"]


@pytest.fixture(scope="module")
def holdout(archive):
    return build(*archive, design(), holdout=True).rows["test"]


def perturb(rows: list[Observation]) -> list[Observation]:
    """Change every feature, news value and pooled vector, keeping the labels."""

    def shift(values):
        return {k: None if v is None else 1.5 * v + 1 for k, v in values.items()}

    return [
        replace(
            r,
            groups={g: shift(v) for g, v in r.groups.items()},
            news={
                s: replace(
                    n,
                    values=shift(n.values),
                    pools={w: [x + 0.1 for x in p] for w, p in n.pools.items()},
                )
                for s, n in r.news.items()
            },
        )
        for r in rows
    ]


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


def refit_linear(model, train):
    """Recompute a linear model's training-fitted parts from training rows alone."""
    config = design()
    pca = fit_pca(train, model.name, config.seed)
    values = transform(train, model.name, pca).select(model.dimension)
    prep = fit_preprocessor(values.x, values.names, values.groups)
    z = prep.apply(values.x)
    y = outcomes(train, model.target)
    fits = {
        k: quantile_fit(z, y, q, model.alpha) for k, q in (("q10", 0.1), ("q50", 0.5), ("q90", 0.9))
    }
    return pca, prep, fits, beat_classifier(z, y, model.beat_alpha, config.seed)


def assert_same_linear(model, pca, prep, fits, classifier):
    if pca is None:
        assert model.pca is None
    else:
        np.testing.assert_array_equal(model.pca.components_, pca.components_)
        np.testing.assert_array_equal(model.pca.mean_, pca.mean_)
    for field in ("medians", "lower", "upper", "mean", "scale"):
        np.testing.assert_array_equal(getattr(model.preprocessor, field), getattr(prep, field))
    assert model.preprocessor.outputs == prep.outputs
    for k, fit in fits.items():
        np.testing.assert_array_equal(model.quantiles[k].coef_, fit.coef_)
        assert model.quantiles[k].intercept_ == fit.intercept_
    np.testing.assert_array_equal(model.classifier.coef_, classifier.coef_)
    np.testing.assert_array_equal(model.classifier.intercept_, classifier.intercept_)


@pytest.mark.parametrize("name", ["fundamentals", "full", "market_control", "no_early"])
def test_linear_forecasts_grid_and_report(splits, name):
    train, valid = splits
    config = configure()
    for model in fit_linear(name, train, valid, config).values():
        dims = {trial["dimension"] for trial in model.trials}
        assert dims == ({0} if name in ("fundamentals", "market_control") else {16, 32})
        assert len(model.trials) == len(config.alphas) * len(dims)
        best = min(model.trials, key=lambda x: (x["validation_mae"], -x["alpha"], x["dimension"]))
        assert (best["alpha"], best["dimension"]) == (model.alpha, model.dimension)
        f = model.predict(valid)
        check_forecast(f, len(valid))
        copy = pickle.loads(pickle.dumps(model))
        np.testing.assert_array_equal(copy.predict(valid).probability, f.probability)
        report = linear_report(model, config)
        assert set(report["coefficients"]) == {"q10", "q50", "q90", "beat"}
        assert report["nonzero"]["q50"] == sum(
            v != 0 for v in report["coefficients"]["q50"].values()
        )
        assert set(report["group_abs_sums"]["q50"]) <= set(model.groups)
        assert report["grid_edge"]["alpha"] == (model.alpha in (0.003, 0.3))
        model.features = model.features[::-1]
        with pytest.raises(ValueError, match="feature order"):
            model.predict(valid)


def test_linear_large_penalty_is_constant(splits):
    train, valid = splits
    for t, model in fit_linear(
        "fundamentals", train, valid, configure(alphas=[1e6], beat_alphas=[1e6])
    ).items():
        y = outcomes(train, t)
        for k, q in (("q10", 0.1), ("q50", 0.5), ("q90", 0.9)):
            assert not np.any(model.quantiles[k].coef_)
            # The unpenalized intercept is a training q-quantile (any minimizer of pinball).
            c = model.quantiles[k].intercept_
            assert np.mean(y < c) <= q + 1e-9 and np.mean(y <= c) >= q - 1e-9
        assert not np.any(model.classifier.coef_)
        f = model.predict(train)
        assert np.ptp(f.probability) == 0  # constant margin, calibrated to one value


def test_preprocessor_is_training_only_and_keeps_missing(splits):
    train, valid = splits
    x = transform(train, "full", fit_pca(train, "full", 42))
    original = x.x.copy()
    x.x[0, 0] = np.nan  # consensus_eps: missing once in training
    x.x[:, 1] = 5.0  # constant column
    stored = x.x.copy()
    prep = fit_preprocessor(x.x, x.names, x.groups)
    np.testing.assert_array_equal(x.x, stored)  # not imputed in place
    missing = np.isnan(x.x).any(axis=0)
    members = {x.names[j] for j in prep.indicators}
    assert "consensus_eps" in members and members <= {x.names[j] for j in np.flatnonzero(missing)}
    patterns = {np.isnan(x.x[:, j]).tobytes() for j in np.flatnonzero(missing)}
    assert len(prep.indicators) == len(patterns)
    assert x.names[1] in prep.dropped
    z = prep.apply(x.x)
    assert not np.isnan(z).any()
    np.testing.assert_allclose(z.mean(axis=0), 0, atol=1e-9)
    np.testing.assert_allclose(z.std(axis=0), 1, atol=1e-9)
    assert prep.medians[0] == np.median(original[1:, 0])
    assert prep.unseen(x.x) == 0
    unseen = original.copy()
    unseen[:2, 2] = np.nan
    assert prep.unseen(unseen) == 2 * (not missing[2])
    assert not np.isnan(prep.apply(unseen)).any()


@pytest.mark.parametrize("name", ["fundamentals", "full", "market_control", "no_early"])
def test_linear_fits_only_training_rows(splits, holdout, name):
    train, valid = splits
    config = configure(alphas=[0.01], beat_alphas=[0.001])
    first = fit_linear(name, train, valid, config)
    second = fit_linear(name, train, perturb(valid), config)
    for t in TARGETS:
        for model in (first[t], second[t]):
            assert_same_linear(model, *refit_linear(model, train))
        if name in ("fundamentals", "market_control"):
            assert_same_linear(
                second[t],
                first[t].pca,
                first[t].preprocessor,
                first[t].quantiles,
                first[t].classifier,
            )
        before = pickle.dumps(first[t])
        first[t].predict(holdout)
        first[t].predict(perturb(holdout))
        assert pickle.dumps(first[t]) == before


def test_recency_sentiment():
    values = {
        "early_article_count": 2,
        "early_mean_sentiment": 0.5,
        "middle_article_count": 0,
        "middle_mean_sentiment": None,
        "late_article_count": 1,
        "late_mean_sentiment": -0.4,
    }
    assert recency_sentiment(values, {"early": 1, "middle": 1, "late": 1}) == pytest.approx(
        (2 * 0.5 - 0.4) / 3
    )
    assert recency_sentiment(values, decay_weights(0.5)) == pytest.approx(
        (0.25 * 2 * 0.5 - 0.4) / (0.25 * 2 + 1)
    )
    assert recency_sentiment(values, decay_weights(0.0)) == pytest.approx(-0.4)
    assert recency_sentiment({**values, "late_article_count": 0}, decay_weights(0.0)) is None
    no_early = {k: v for k, v in values.items() if not k.startswith("early")}
    assert recency_sentiment(no_early, SENTIMENT["sentiment_no_early"][1]) == pytest.approx(-0.4)
    with pytest.raises(ValueError, match="no mean sentiment"):
        recency_sentiment({**values, "early_mean_sentiment": None}, decay_weights(1.0))


@pytest.mark.parametrize("variant", list(SENTIMENT))
def test_sentiment_forecasts_and_report(splits, variant):
    train, valid = splits
    config = configure()
    for t, model in fit_sentiment(variant, train, valid, config).items():
        assert model.subset == ("no_early" if variant == "sentiment_no_early" else "all")
        tone = [recency_sentiment(r.news[model.subset].values, model.weights) for r in valid]
        np.testing.assert_allclose(model.inputs(valid)[:, 1], tone)
        if variant == "sentiment_decay":
            assert [x["lambda"] for x in model.trials] == config.recency_lambdas
            assert model.weights == decay_weights(model.decay)
        else:
            assert model.decay is None and len(model.trials) == 1
        f = model.predict(valid)
        check_forecast(f, len(valid))
        copy = pickle.loads(pickle.dumps(model))
        np.testing.assert_array_equal(copy.predict(valid).point, f.point)
        report = sentiment_report(model, config)
        assert set(report["coefficients"]["q50"]) <= {
            "firm_mean_surprise_last_4q",
            "recency_sentiment",
        }
        assert model.target == t


@pytest.mark.parametrize("variant", list(SENTIMENT))
def test_sentiment_uses_only_prior_history_and_news(splits, variant):
    train, valid = splits
    for model in fit_sentiment(variant, train, valid, configure()).values():
        f, g = model.predict(valid), model.predict(scramble(valid))
        for a, b in ((f.point, g.point), (f.low, g.low), (f.high, g.high)):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(f.probability, g.probability)


@pytest.mark.parametrize("variant", list(SENTIMENT))
def test_sentiment_fits_only_training_rows(splits, holdout, variant):
    train, valid = splits
    config = configure(recency_lambdas=[0.5])
    first = fit_sentiment(variant, train, valid, config)
    second = fit_sentiment(variant, train, perturb(valid), config)
    for t in TARGETS:
        a, b = first[t], second[t]
        assert (a.weights, a.decay) == (b.weights, b.decay)
        for field in ("medians", "lower", "upper", "mean", "scale"):
            np.testing.assert_array_equal(
                getattr(a.preprocessor, field), getattr(b.preprocessor, field)
            )
        for k in a.quantiles:
            np.testing.assert_array_equal(a.quantiles[k].coef_, b.quantiles[k].coef_)
            assert a.quantiles[k].intercept_ == b.quantiles[k].intercept_
        np.testing.assert_array_equal(a.classifier.coef_, b.classifier.coef_)
        np.testing.assert_array_equal(a.classifier.intercept_, b.classifier.intercept_)
        before = pickle.dumps(a)
        a.predict(holdout)
        a.predict(perturb(holdout))
        assert pickle.dumps(a) == before


def test_beat_penalty_is_selected_independently(splits):
    train, valid = splits
    grid = [0.0003, 0.001, 0.003, 0.01, 0.03]
    small = fit_linear("fundamentals", train, valid, configure(alphas=[0.003], beat_alphas=grid))
    large = fit_linear("fundamentals", train, valid, configure(alphas=[1e6], beat_alphas=grid))
    for t in TARGETS:
        a, b = small[t], large[t]
        assert (a.alpha, b.alpha) == (0.003, 1e6)
        assert a.beat_alpha == b.beat_alpha and a.beat_alpha in grid
        assert a.classifier.alpha == pytest.approx(a.beat_alpha * len(train))
        np.testing.assert_array_equal(a.classifier.coef_, b.classifier.coef_)
        assert [x["beat_alpha"] for x in a.beat_trials] == grid
        assert all(x["nonzero"] == int(x["nonzero"]) >= 0 for x in a.beat_trials)
        best = min(a.beat_trials, key=lambda x: (x["validation_log_loss"], -x["beat_alpha"]))
        assert best["beat_alpha"] == a.beat_alpha
        report = linear_report(a, configure(beat_alphas=grid))
        assert report["beat_alpha"] == a.beat_alpha and report["beat_trials"] == a.beat_trials
