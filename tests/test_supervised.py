import json
import pickle
import sqlite3
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from pydantic import ValidationError
from sklearn.cross_decomposition import PLSRegression

from qepred.archive import Archive
from qepred.baselines import describe, fit_firm_bias, imputations
from qepred.dataset import Design, build, observation
from qepred.encoding import Embedding, Encoder, read_info
from qepred.financials import TARGETS, Policy
from qepred.models import outcomes
from qepred.news import OWN_WEIGHT, RELEVANCE_FLOOR, WEIGHTED, WINDOWS, news_features
from qepred.supervised import (
    LINEAR,
    MINIMUM_HISTORY,
    SOURCES,
    ResidualModel,
    ResidualSource,
    crossfit,
    fit_pls,
    fit_projection,
    fit_rows,
    fit_supervised,
    pool_history,
    scores,
    stack,
    usable,
)
from tests.fixtures.synthetic import encoder_info, generate
from tests.test_baselines import check_forecast, perturb
from tests.test_dataset import design

FULL = SOURCES["pls_full"]


def two_years() -> Design:
    """Training spans 2017 and 2018, so every training year has an out-of-fold fit."""
    return Design.model_validate(
        design().model_dump()
        | dict(
            train_start=datetime(2017, 4, 1, tzinfo=UTC),
            validation_start=datetime(2019, 1, 1, tzinfo=UTC),
            test_start=datetime(2019, 7, 1, tzinfo=UTC),
            end=datetime(2020, 1, 1, tzinfo=UTC),
        )
    )


@pytest.fixture(scope="module")
def archive(tmp_path_factory):
    folder = tmp_path_factory.mktemp("archive")
    generate(folder, 6, 20)
    return Archive(folder), Encoder(folder, sqlite3.connect(":memory:"))


@pytest.fixture(scope="module")
def splits(archive):
    data = build(*archive, two_years())
    train, valid = data.rows["train"], data.rows["validation"]
    assert {r.at.year for r in train} == {2017, 2018}
    return train, valid


@pytest.fixture(scope="module")
def fitted(splits):
    return fit_supervised(*splits, two_years())


def test_pls_matches_reference_signs_and_nesting():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(80, 12)) * rng.uniform(0.1, 5, 12)
    y = x @ rng.normal(size=12) + rng.normal(size=80)
    pls = fit_pls(x, y, 4, (-1.0, 1.0))
    t = pls.transform(x)
    standardized = (x - x.mean(axis=0)) / x.std(axis=0)
    reference = PLSRegression(4, scale=False).fit(standardized, y).x_scores_
    np.testing.assert_allclose(np.abs(t), np.abs(reference), atol=1e-8)
    assert np.all(t.T @ (y - y.mean()) > 0)  # every component covaries positively with y
    np.testing.assert_allclose(fit_pls(x, y, 2, (-1.0, 1.0)).transform(x), t[:, :2], atol=1e-10)
    with pytest.raises(ValueError, match="pairs"):
        fit_pls(x[:4], y[:4], 4, (-1.0, 1.0))
    with pytest.raises(ValueError, match="covariance"):
        fit_pls(x, np.ones(80), 1, (1.0, 1.0))


def test_crossfit_excludes_the_rows_own_year(splits):
    train, _ = splits
    y = outcomes(train, "eps")
    oof, folds = crossfit(train, y, FULL, 3)
    years = np.array([r.at.year for r in train])
    assert sorted(folds) == [2017, 2018] and not np.isnan(oof).any()
    # The 2017 rows are scored by a fit on the 2018 rows alone, and vice versa.
    later = [r for r in train if r.at.year == 2018]
    expected = scores(fit_rows(later, y[years == 2018], FULL, 3), train, FULL, 3)
    np.testing.assert_allclose(oof[years == 2017], expected[years == 2017])
    # A row's own label cannot reach its scores; other years' labels do.
    noise = 0.3 * (years == 2018) * (np.arange(len(train)) % 3)
    moved, _ = crossfit(train, y + noise, FULL, 3)
    np.testing.assert_array_equal(moved[years == 2018], oof[years == 2018])
    assert not np.allclose(moved[years == 2017], oof[years == 2017])


def test_projection_is_fitted_on_training_rows_only(splits):
    train, valid = splits
    config = two_years()
    y = outcomes(train, "revenue")
    projection, oof, grid = fit_projection(train, y, FULL, config)
    assert grid == config.pls_components and projection.components == 6
    full = fit_rows(train, y, FULL, 6)
    assert full is not None
    np.testing.assert_array_equal(projection.pls.rotations, full.rotations)
    np.testing.assert_array_equal(projection.scores(valid), scores(full, valid, FULL, 6))
    again, oof_again, _ = fit_projection(train, y, FULL, config)
    np.testing.assert_array_equal(oof, oof_again)
    # Training rows are never scored by the full fit, which saw their labels.
    assert not np.allclose(oof, projection.scores(train))
    # Validation pools change their own scores but never the fitted projection.
    assert not np.array_equal(projection.scores(perturb(valid)), projection.scores(valid))
    summary = projection.summary()
    assert summary["folds"] == {"2017": dict(rows=18, pairs=72), "2018": dict(rows=24, pairs=54)}
    assert summary["out_of_fold_missing"] == 0


def test_empty_windows_stay_missing(splits):
    train, _ = splits
    row = train[0]
    pools = {k: v for k, v in row.news["all"].pools.items() if k != "middle"}
    emptied = replace(row, news={**row.news, "all": replace(row.news["all"], pools=pools)})
    rows = [emptied, *train[1:]]
    x, owners = stack(rows, FULL)
    assert owners.count(0) == 2 and len(x) == 3 * len(train) - 1
    pls = fit_rows(rows, outcomes(rows, "eps"), FULL, 2)
    values = scores(pls, rows, FULL, 2)
    assert np.isnan(values[0, 2:4]).all()  # middle components: missing, not zero
    assert np.isfinite(values[0, [0, 1, 4, 5]]).all()
    assert np.isfinite(values[1:]).all()


def test_single_training_year_leaves_out_of_fold_scores_missing(tmp_path):
    generate(tmp_path, 6, 12)
    data = build(Archive(tmp_path), Encoder(tmp_path, sqlite3.connect(":memory:")), design())
    train, valid = data.rows["train"], data.rows["validation"]
    assert {r.at.year for r in train} == {2017}
    projection, oof, _ = fit_projection(train, outcomes(train, "eps"), FULL, design())
    assert np.isnan(oof).all()
    assert projection.folds == {2017: None}
    assert projection.out_of_fold_missing == 3 * len(train)
    assert np.isfinite(projection.scores(valid)).all()
    for pair in fit_supervised(train, valid, design()).values():
        for model in pair.values():
            check_forecast(model.predict(valid), len(valid))


def test_models_forecast_report_and_roundtrip(splits, fitted):
    train, valid = splits
    config = two_years()
    assert list(fitted) == [*SOURCES, *LINEAR, "pls_residual"]
    for name, pair in fitted.items():
        assert set(pair) == set(TARGETS)
        if name == "pls_residual":
            continue
        for model in pair.values():
            f = model.predict(valid)
            check_forecast(f, len(valid))
            copy = pickle.loads(pickle.dumps(model))
            np.testing.assert_array_equal(copy.predict(valid).point, f.point)
            report = describe(model, config)
            assert report["kind"] == ("linear_pls" if name in LINEAR else "pls_xgboost")
            features = model.features
            assert not any("_news_pc_" in k for k in features)
            assert sum("_news_pls_" in k for k in features) == model.dimension * len(
                model.projection.source.windows
            )
            assert model.dimension in config.pls_components
            trials = {int(t["dimension"]) for t in model.trials}
            assert trials == set(config.pls_components)
            assert isinstance(report["projection"], dict)
    no_early = fitted["pls_no_early"]["eps"]
    assert not any(k.startswith("early") for k in no_early.features)
    assert fitted["pls_weighted"]["eps"].projection.source.suffix == WEIGHTED
    # The linear model shares the XGBoost model's projection.
    assert fitted["linear_pls_full"]["eps"].projection is fitted["pls_full"]["eps"].projection
    assert set(imputations(fitted, valid)) == {"linear_pls_full"}


def test_models_ignore_validation_features_when_fitting(splits, fitted):
    train, valid = splits
    again = fit_supervised(train, perturb(valid), two_years())
    for name, pair in fitted.items():
        for target, model in pair.items():
            np.testing.assert_array_equal(
                again[name][target].projection.pls.rotations, model.projection.pls.rotations
            )


def test_pls_grid_is_validated():
    for grid in ([2, 1], [0, 1], [1, 1]):
        with pytest.raises(ValidationError):
            Design.model_validate(design().model_dump() | {"pls_components": grid})


class FakeEncoder:
    def __init__(self, items: dict[str, tuple[list[float], float]]):
        self.info = read_info(json.dumps(encoder_info(2)).encode())
        self.items = items

    def encode(self, article):
        vector, sentiment = self.items[article.headline]
        return Embedding(text_sha256="0" * 64, vector=vector, sentiment=sentiment)


def test_weighted_pools_keep_the_plain_means(archive):
    db, _ = archive
    company = next(iter(db.articles))
    template = db.articles[company][0]
    start = template.published - timedelta(hours=1)
    end = start + timedelta(days=30)
    items = {
        "Gdelt neutral": ([1.0, 0.0], 0.0, "gdelt"),
        "Gdelt negative": ([0.0, 1.0], -0.8, "gdelt"),
        "Company release": ([1.0, 1.0], 0.4, "prnewswire"),
    }
    articles = [
        template.model_copy(
            update=dict(
                source=source,
                source_id=str(i),
                headline=h,
                published=start + timedelta(hours=1 + 60 * i),
            )
        )
        for i, (h, (_, _, source)) in enumerate(items.items())
    ]
    encoder = FakeEncoder({h: (v, s) for h, (v, s, _) in items.items()})
    _, pools, _ = news_features(articles, start, end, encoder)
    assert set(pools) == {"early", "quarter", "early" + WEIGHTED}
    vectors = np.array([v for v, _, _ in items.values()])
    np.testing.assert_allclose(pools["early"], vectors.mean(axis=0))
    weights = np.array(
        [RELEVANCE_FLOOR, 0.8 + RELEVANCE_FLOOR, OWN_WEIGHT * (0.4 + RELEVANCE_FLOOR)]
    )
    np.testing.assert_allclose(pools["early" + WEIGHTED], weights @ vectors / weights.sum())


def test_weighted_pools_use_only_articles_before_the_cutoff(tmp_path):
    generate(tmp_path)
    db = Archive(tmp_path)
    encoder = Encoder(tmp_path, sqlite3.connect(":memory:"))
    event = list(db.events.values())[-1]
    before = observation(db, event, encoder, Policy())
    assert {"early" + WEIGHTED, "late" + WEIGHTED} <= set(before.news["all"].pools)
    assert not any(WEIGHTED in k for k in before.news["no_early"].pools)
    articles = db.articles[event.company]
    after_cutoff = before.at + timedelta(microseconds=1)
    articles.append(
        articles[-1].model_copy(
            update=dict(
                source="prnewswire",
                source_id="after",
                published=after_cutoff,
                effective_timestamp=after_cutoff,
                headline=articles[0].headline,  # cached text, so only timing can exclude it
            )
        )
    )
    after = observation(db, event, encoder, Policy())
    assert after.news == before.news


def test_residual_inputs_use_only_the_firms_earlier_pools(splits):
    train, valid = splits
    source = ResidualSource(
        "firm_bias", "all", WINDOWS, history=pool_history(train, "all", WINDOWS)
    )
    later = source.extend(valid)
    for rows, history in ((train, train), (valid, train + valid)):
        for row in rows:
            earlier = [
                r.news["all"].pools["late"]
                for r in history
                if r.event.company == row.event.company and r.at < row.at
            ]
            got = later.pool(row, "late")
            if len(earlier) < MINIMUM_HISTORY:
                assert got is None  # missing, never zero-filled
            else:
                own = np.asarray(row.news["all"].pools["late"])
                np.testing.assert_allclose(got, own - np.mean(earlier, axis=0))
    # Later rows, including the scored row itself, never enter its input.
    first = valid[0]
    assert later.pool(first, "late") == source.pool(first, "late")
    assert source.extend(valid[:1]).pool(first, "late") == source.pool(first, "late")
    assert sum(source.pool(r, "late") is None for r in train) == MINIMUM_HISTORY * 6


def test_residual_model_corrects_the_firm_bias_point(splits, fitted):
    train, valid = splits
    config = two_years()
    for target, model in fitted["pls_residual"].items():
        assert isinstance(model, ResidualModel)
        f = model.predict(valid)
        check_forecast(f, len(valid))
        firm = fit_firm_bias(train, valid, target, config)
        z = usable(model.preprocessor.apply(model.inputs(valid)))
        np.testing.assert_allclose(f.point, firm.points(valid) + model.quantiles["q50"].predict(z))
        np.testing.assert_array_equal(f.probability, firm.predict(valid).probability)
        copy = pickle.loads(pickle.dumps(model))
        np.testing.assert_array_equal(copy.predict(valid).point, f.point)
        report = describe(model, config)
        assert report["kind"] == "pls_residual" and model.dimension in config.pls_components
        assert {int(t["dimension"]) for t in model.trials} == set(config.pls_components)
        # Scoring validation rows one at a time gives the same inputs as scoring them together,
        # because the stored history already holds every earlier validation pool.
        np.testing.assert_allclose(model.inputs(valid[-1:]), model.inputs(valid)[-1:], atol=1e-12)
