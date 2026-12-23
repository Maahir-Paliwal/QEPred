import pickle
import sqlite3
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from qepred.analogues import (
    MIN_HISTORY,
    VARIANTS,
    Past,
    Scaler,
    Setting,
    candidates,
    eligible,
    firm_means,
    fit_analogues,
    fit_representation,
    fit_scaler,
    make_pool,
    query_votes,
    similarity,
    simplest,
    vote,
    weighted_median,
)
from qepred.archive import Archive
from qepred.baselines import fit_firm_biases
from qepred.dataset import Design, build, observation
from qepred.encoding import Encoder
from qepred.financials import TARGETS, Policy
from qepred.models import outcomes
from tests.fixtures.synthetic import generate
from tests.test_baselines import check_forecast, perturb
from tests.test_dataset import design

START = datetime(2020, 1, 1, tzinfo=UTC)


def config(**update):
    return design().model_copy(update=dict(analog_dimensions=[2, 3]) | update)


def fake(company, day, pools, y=0.1, delay=1.0, sector="s", fundamentals=None):
    """A stand-in observation with only the fields the analogue models read."""
    at = START + timedelta(days=day)
    pools = {k: list(map(float, v)) for k, v in pools.items()}
    history = {
        f"{k}_{t}_surprise{s}": 0.0
        for t in TARGETS
        for k, s in (("previous", ""), ("mean", "_last_4q"))
    }
    return SimpleNamespace(
        company=SimpleNamespace(company=company, sector=sector),
        at=at,
        event=SimpleNamespace(key=(company, day), effective_timestamp=at + timedelta(hours=delay)),
        news={
            "all": SimpleNamespace(pools=pools),
            "no_early": SimpleNamespace(pools={k: v for k, v in pools.items() if k != "early"}),
        },
        groups={"fundamentals": fundamentals or {"x": float(day)}, "surprises": history},
        y={t: y for t in TARGETS},
    )


def random_rows(count=48, firms=4, seed=3):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(count):
        pools = {w: rng.normal(size=6) for w in ("early", "middle", "late") if rng.random() > 0.15}
        rows.append(
            fake(
                f"f{i % firms}",
                10 * i,
                pools,
                y=float(rng.normal()),
                fundamentals={"x": float(rng.normal()), "z": float(rng.normal())},
            )
        )
    return rows


def test_firm_means_use_only_strictly_earlier_history():
    vector = {"late": np.ones(2)}
    history = [
        Past("a", START, {"late": np.zeros(2)}),
        Past("a", START + timedelta(days=1), {"late": 2 * np.ones(2), "early": np.ones(2)}),
        Past("a", START + timedelta(days=2), vector),
        Past("b", START, {"late": 9 * np.ones(2)}),
    ]
    at = START + timedelta(days=2)
    means = firm_means(history, "a", at, ("early", "late"))
    # The event at `at` itself and the other firm are excluded; early has one event only.
    assert MIN_HISTORY == 2
    assert set(means) == {"late"}
    np.testing.assert_array_equal(means["late"], np.ones(2))
    assert firm_means(history, "a", START + timedelta(days=1), ("late",)) == {}


def test_demeaning_is_point_in_time():
    rows = random_rows()
    rep = fit_representation("analog_news", rows, config())
    before = rep.demeaned(rows[:20])
    changed = rows[:30] + [
        replace_pools(r, {w: [v + 5.0 for v in p] for w, p in r.news["all"].pools.items()})
        for r in rows[30:]
    ]
    later = fit_representation("analog_news", changed, config())
    after = later.demeaned(changed[:20])
    for x, z in zip(before, after, strict=True):
        assert x.keys() == z.keys()
        for b in x:
            np.testing.assert_array_equal(x[b], z[b])
    # The first event of each firm has no history, so every block is dropped.
    assert all(v == {} for v in before[:4])


def replace_pools(row, pools):
    news = dict(row.news)
    news["all"] = SimpleNamespace(pools=pools)
    return SimpleNamespace(**{**vars(row), "news": news})


def test_eligible_excludes_self_firm_and_unpublished_labels():
    query = fake("a", 10, {"late": [1, 0]})
    rows = [
        fake("a", 0, {"late": [1, 0]}),  # same firm
        fake("b", 9, {"late": [1, 0]}, delay=24.0),  # label public exactly at the cutoff
        fake("b", 8, {"late": [1, 0]}, delay=24.0),  # label public before the cutoff
        fake("c", 12, {"late": [1, 0]}),  # later event
        query,
    ]
    pool = SimpleNamespace(
        keys=[f"{r.event.key[0]}/{r.event.key[1]}" for r in rows],
        companies=np.array([r.company.company for r in rows]),
        public=[r.event.effective_timestamp for r in rows],
    )
    allowed = eligible(pool, "a", query.at, "a/10", same_firm=False)
    assert allowed.tolist() == [False, False, True, False, False]
    within = eligible(pool, "a", query.at, "a/10", same_firm=True)
    assert within.tolist() == [True, False, False, False, False]


def test_similarity_ignores_empty_windows():
    rows = [
        fake("b", 0, {"early": [1, 0]}),
        fake("c", 0, {"early": [0, 1], "late": [1, 1]}),
        fake("d", 0, {"late": [-1, 0]}),
    ]
    blocks = ("early", "middle", "late")
    z = np.full((3, 3, 2), np.nan)
    mask = np.zeros((3, 3), dtype=bool)
    for i, r in enumerate(rows):
        for j, b in enumerate(blocks):
            if b in r.news["all"].pools:
                z[i, j], mask[i, j] = r.news["all"].pools[b], True
    pool = SimpleNamespace(keys=["b", "c", "d"], z=z, mask=mask)
    query = np.array([[np.nan, np.nan], [np.nan, np.nan], [1.0, 0.0]])
    cosine, valid = similarity(query, np.array([False, False, True]), pool, 2)
    assert valid.tolist() == [False, True, True]
    assert np.isnan(cosine[0])
    np.testing.assert_allclose(cosine[1:], [1 / np.sqrt(2), -1.0])


def test_votes_weights_and_ties():
    cosine = np.array([0.9, 0.5, 0.9, -0.2, np.nan])
    allowed = np.array([True, True, True, True, False])
    residuals = np.array([1.0, 2.0, 3.0, 4.0, 100.0])
    beats = np.array([1.0, 0.0, 1.0, 0.0, 1.0])
    uniform = vote(cosine, allowed, residuals, beats, 2, None)
    assert uniform is not None
    assert uniform.indices.tolist() == [0, 2]  # stable order among equal similarities
    assert uniform.shift == 2.0 and uniform.beat == 1.0 and uniform.effective == 2.0
    assert uniform.median == 1.0
    np.testing.assert_allclose(uniform.spread, [-0.8, 0.8])
    every = vote(cosine, allowed, residuals, beats, 40, None)
    assert every is not None and len(every.indices) == 4
    sharp = vote(cosine, allowed, residuals, beats, 4, 0.01)
    assert sharp is not None
    np.testing.assert_allclose(sharp.shift, 2.0, atol=1e-12)
    assert vote(cosine, np.zeros(5, dtype=bool), residuals, beats, 5, None) is None


def test_grid_and_tie_break():
    settings = candidates(config(analog_dimensions=[16, 32]), 20)
    assert {s.dimension for s in settings} == {16, 20}
    assert len(settings) == 2 * 4 * 3
    tied = [(1.0, s) for s in settings]
    assert min(tied, key=lambda c: simplest(*c))[1] == Setting(16, 40, None)
    for grids in (
        {"analog_neighbours": [10, 5]},
        {"analog_dimensions": [0, 16]},
        {"analog_temperatures": [0.0, 0.1]},
    ):
        with pytest.raises(ValueError, match="analog_"):
            Design.model_validate({**design().model_dump(), **grids})


def test_training_votes_exclude_firm_self_and_unpublished_labels():
    rows = random_rows()
    for variant in VARIANTS:
        rep = fit_representation(variant, rows, config())
        pool = make_pool(rows, rep)
        y = outcomes(rows, "eps")
        votes = query_votes(rows, pool.z, pool.mask, pool, y, (y > 0) * 1.0, Setting(3, 5, None))
        assert votes[0] is None  # no earlier public label
        assert sum(v is not None for v in votes) > 30
        for r, v in zip(rows, votes, strict=True):
            if v is None:
                continue
            assert np.all(pool.companies[v.indices] != r.company.company)
            assert all(pool.public[i] < r.at for i in v.indices)


@pytest.fixture(scope="module")
def archive(tmp_path_factory):
    folder = tmp_path_factory.mktemp("analogue-archive")
    generate(folder, 6, 12)
    return Archive(folder), Encoder(folder, sqlite3.connect(":memory:"))


@pytest.fixture(scope="module")
def splits(archive):
    data = build(*archive, config())
    return data.rows["train"], data.rows["validation"]


def fit(train, valid, grids=None):
    settings = config(**(grids or {}))
    return fit_analogues(train, valid, settings, fit_firm_biases(train, valid, settings)), settings


def test_analogue_forecasts_and_report(splits):
    train, valid = splits
    fitted, settings = fit(train, valid)
    assert set(fitted) == set(VARIANTS)
    for pair in fitted.values():
        for model in pair.values():
            f = model.predict(valid)
            check_forecast(f, len(valid))
            report = model.describe(settings)
            assert len(report["trials"]) == 2 * 4 * 3
            best = min(t["validation_mae"] for t in report["trials"])
            chosen = [
                t
                for t in report["trials"]
                if (t["dimension"], t["neighbours"], t["temperature"])
                == (report["dimension"], report["neighbours"], report["temperature"])
            ]
            assert chosen[0]["validation_mae"] == best
            assert "neighbour_mix" in report["diagnostics"]
            # Predictions do not depend on the other rows in the batch.
            np.testing.assert_array_equal(model.predict(valid[:3]).point, f.point[:3])
            clone = pickle.loads(pickle.dumps(model))
            np.testing.assert_array_equal(clone.predict(valid).point, f.point)


def test_analogues_fit_only_training_rows(splits):
    train, valid = splits
    grids = dict(analog_dimensions=[3], analog_neighbours=[5], analog_temperatures=[0.1])
    first, _ = fit(train, valid, grids)
    scrambled = [replace(r, y={t: -3.0 - i for t in TARGETS}) for i, r in enumerate(valid)]
    second, _ = fit(train, perturb(scrambled), grids)
    for variant in VARIANTS:
        for t in TARGETS:
            a, b = first[variant][t], second[variant][t]
            np.testing.assert_array_equal(a.pool.z, b.pool.z)
            np.testing.assert_array_equal(a.residuals, b.residuals)
            np.testing.assert_array_equal(a.offsets, b.offsets)
            np.testing.assert_array_equal(
                a.representation.pca.components_, b.representation.pca.components_
            )
            before = pickle.dumps(a)
            a.predict(perturb(valid))
            assert pickle.dumps(a) == before


def test_articles_after_the_cutoff_do_not_change_forecasts(archive, splits):
    db, encoder = archive
    train, valid = splits
    fitted, _ = fit(train, valid)
    row = valid[-1]
    event = db.events[row.event.key]
    future = row.at + timedelta(microseconds=1)
    articles = db.articles[event.company]
    articles.append(
        articles[-1].model_copy(
            update={
                "source_id": "after-cutoff",
                "published": future,
                "effective_timestamp": future,
                "headline": "Record quarter",
            }
        )
    )
    try:
        again = observation(db, event, encoder, Policy())
    finally:
        articles.pop()
    assert again.news == row.news
    for pair in fitted.values():
        for model in pair.values():
            np.testing.assert_array_equal(model.predict([again]).point, model.predict([row]).point)


def test_weighted_median():
    values = np.array([3.0, 1.0, 2.0, 100.0])
    assert weighted_median(values, np.full(4, 0.25)) == 2.0
    assert weighted_median(values, np.array([0.1, 0.1, 0.1, 0.7])) == 100.0
    assert weighted_median(values, np.array([0.6, 0.2, 0.1, 0.1])) == 3.0


def test_scale_is_point_in_time_floored_and_pooled():
    day = timedelta(days=1)
    scaler = Scaler(
        0.02,
        0.5,
        [
            ("a", START, START + day, 0.2),
            ("a", START + day, START + 2 * day, 0.4),
            ("a", START + 3 * day, START + 3 * day + timedelta(hours=1), 9.0),  # same cutoff
            ("a", START + 2 * day, START + 4 * day, 7.0),  # label public after the cutoff
            ("b", START, START + day, 0.001),
            ("b", START + day, START + 2 * day, 0.001),
        ],
    )
    at = START + 3 * day
    assert scaler.scale("a", at) == (pytest.approx(0.3), False)
    assert scaler.scale("a", START + 1.5 * day) == (0.5, True)  # one earlier event: pooled
    assert scaler.scale("c", at) == (0.5, True)
    assert scaler.scale("b", at) == (0.02, False)  # floored


def test_normalised_residuals_are_scale_free():
    rows = random_rows()
    residuals = outcomes(rows, "eps")
    bigger = np.where([r.company.company == "f1" for r in rows], 100 * residuals, residuals)
    small, _ = fit_scaler(rows, residuals, 1e-9).scales(rows)
    large, _ = fit_scaler(rows, bigger, 1e-9).scales(rows)
    firm = np.array([r.company.company == "f1" for r in rows])
    history = np.array([i >= 4 * MIN_HISTORY for i in range(len(rows))])  # two earlier events
    np.testing.assert_allclose(
        (bigger / large)[firm & history], (residuals / small)[firm & history]
    )
