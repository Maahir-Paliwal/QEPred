import json
import pickle
import sqlite3
from datetime import UTC, date, datetime, time, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from qepred.archive import Archive
from qepred.baselines import describe
from qepred.contracts import Article, Event, Price
from qepred.dataset import News, build
from qepred.encoding import Encoder, EncoderInfo
from qepred.financials import TARGETS
from qepred.return_projection import (
    RIDGE_GRID,
    Pair,
    ProjectionModel,
    StageOne,
    accumulate,
    article_sample,
    build_projection,
    cross_validate,
    fit_projection_models,
    news_starts,
    news_years,
    stage_one,
    window_scores,
)
from qepred.timing import ET, calendar, session_close
from tests.fixtures.synthetic import encoder_info, generate
from tests.test_dataset import design

SESSIONS = [d.date() for d in calendar().sessions_in_range("2017-02-01", "2017-03-31")]
BASIS = dict(
    currency="USD",
    unit="ones",
    duration="quarter",
    eps_basis="GAAP",
    shares="diluted",
    revenue_basis="GAAP",
    split_basis="original",
)


def at(day: date, hour: int, minute: int = 0) -> datetime:
    return datetime.combine(day, time(hour, minute), ET).astimezone(UTC)


def article(n: int, published: datetime, headline: str, effective: datetime | None = None):
    return Article(
        company="c",
        source="fake",
        source_id=f"a{n}",
        effective_timestamp=effective or published,
        retrieval_timestamp=datetime(2026, 1, 1, tzinfo=UTC),
        published=published,
        headline=headline,
        publisher=f"outlet{n}",
    )


def price(symbol: str, day: date, close: float, basis: str = "original") -> Price:
    return Price(
        company=symbol,
        source="fake",
        source_id=f"{symbol}-{day}",
        effective_timestamp=session_close(day),
        retrieval_timestamp=datetime(2026, 1, 1, tzinfo=UTC),
        session=day,
        close=close,
        volume=100,
        split_basis=basis,
    )


def release(released: datetime) -> Event:
    return Event(
        company="c",
        source="fake",
        source_id="e1",
        effective_timestamp=released,
        retrieval_timestamp=datetime(2026, 1, 1, tzinfo=UTC),
        fiscal_year=2016,
        fiscal_quarter=4,
        period_start=date(2016, 10, 1),
        period_end=date(2016, 12, 31),
        basis=BASIS,
        eps=1.0,
        revenue=10.0,
        earnings_timestamp=released,
        schedule_known_at=released - timedelta(days=7),
        timing="AMC",
    )


def stock(i: int) -> float:
    return 100.0 + 2 * i + (i % 3)


def market(i: int) -> float:
    return 50.0 + i


@pytest.fixture
def fake():
    d = SESSIONS
    prices = {}
    for i, day in enumerate(d):
        prices["c", day] = [price("c", day, stock(i), "split" if i == 15 else "original")]
        prices["bench", day] = [price("bench", day, market(i))]
    articles = [
        article(0, at(d[1], 15), "Intraday story"),  # window d0 -> d1
        article(1, at(d[1], 16), "Intraday story"),  # duplicate headline, merged
        article(2, session_close(d[2]), "At the close"),  # window d2 -> d3
        article(3, at(d[4], 18), "After hours"),  # window d4 -> d5
        article(4, at(d[11], 10), "Reaction day"),  # release after close d10: d11 blocked
        article(5, at(d[12], 10), "Day after reaction"),  # d12 blocked
        article(6, at(d[13], 10), "Two days after"),  # kept
        article(7, at(d[15], 10), "Split day"),  # incompatible split basis
        article(8, at(d[19], 10), "Before cutoff"),  # ends at close d19 < cutoff
        article(9, at(d[20], 10), "Ends at cutoff"),  # ends at close d20 == cutoff
        article(10, at(d[18], 10), "Late metadata", effective=session_close(d[22])),
    ]
    db = SimpleNamespace(
        articles={"c": articles},
        events={("c", 1): release(at(d[10], 16, 5))},
        prices=prices,
        info=SimpleNamespace(benchmark="bench"),
    )
    return db, session_close(d[20])


def info(threshold: float | None = None) -> EncoderInfo:
    return EncoderInfo.model_validate_json(
        json.dumps(encoder_info(4) | {"duplicate_threshold": threshold})
    )


def expected(i: int) -> float:
    return (stock(i) / stock(i - 1) - 1) - (market(i) / market(i - 1) - 1)


def test_article_sample_windows_and_exclusions(fake):
    db, cutoff = fake
    sample = article_sample(db, cutoff, info())
    returns = {p.published: p.value for p in sample.pairs}
    d = SESSIONS
    assert returns == pytest.approx(
        {
            at(d[1], 15): expected(1),
            session_close(d[2]): expected(3),
            at(d[4], 18): expected(5),
            at(d[13], 10): expected(13),
            at(d[19], 10): expected(19),
        }
    )
    assert sample.excluded == {
        "duplicate story": 1,
        "earnings reaction window": 2,
        "metadata not available before cutoff": 1,
        "missing or split-incompatible price": 1,
        "return window ends at or after cutoff": 1,
    }
    assert all(p.company == "c" and len(p.digest) == 64 for p in sample.pairs)


def test_article_sample_moves_with_the_cutoff(fake):
    db, _ = fake
    later = article_sample(db, session_close(SESSIONS[21]), info())
    assert at(SESSIONS[20], 10) in {p.published for p in later.pairs}
    assert "return window ends at or after cutoff" not in later.excluded


def test_embedding_duplicate_threshold_is_refused(fake):
    db, cutoff = fake
    with pytest.raises(ValueError, match="headline-only"):
        article_sample(db, cutoff, info(0.9))


def vectors_db(x: np.ndarray, digests: list[str]) -> sqlite3.Connection:
    db = sqlite3.connect(":memory:")
    db.execute(
        "CREATE TABLE article_vectors (encoder TEXT, digest TEXT, sentiment REAL, vector BLOB)"
    )
    for i, (row, key) in enumerate(zip(x, digests, strict=True)):
        db.execute(
            "INSERT INTO article_vectors VALUES(?,?,?,?)",
            ("enc", key, float(np.tanh(row[0] + 0.1 * i % 3)), row.astype("<f8").tobytes()),
        )
    return db


@pytest.fixture
def synthetic():
    rng = np.random.default_rng(3)
    years = np.repeat([2018, 2019, 2020, 2021], 60)
    x = rng.normal(size=(len(years), 5)) + 3.0
    beta = np.array([0.5, -0.2, 0.0, 0.1, 0.3])
    r = (x - 3.0) @ beta + rng.normal(scale=0.5, size=len(years))
    pairs = [
        Pair("c", datetime(int(y), 6, 1, tzinfo=UTC) + timedelta(hours=i), f"{i:064x}", float(v))
        for i, (y, v) in enumerate(zip(years, r, strict=True))
    ]
    db = vectors_db(x, [p.digest for p in pairs])
    shift, moments = accumulate(db, "enc", 5, pairs, (-np.inf, np.inf))
    alpha, cv, report = cross_validate(moments)
    stage = StageOne(moments, shift, alpha, cv, {"method_version": "test"})
    s = np.array(
        [
            db.execute(
                "SELECT sentiment FROM article_vectors WHERE digest=?", (p.digest,)
            ).fetchone()[0]
            for p in pairs
        ]
    )
    return stage, x, r, years, s, report


def ridge(x: np.ndarray, r: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, float]:
    mx, mr = x.mean(axis=0), r.mean()
    c = (x - mx).T @ (x - mx)
    penalty = alpha * np.trace(c) / x.shape[1]
    return np.linalg.solve(c + penalty * np.eye(x.shape[1]), (x - mx).T @ (r - mr)), mx, mr


def test_streamed_ridge_matches_direct_fit(synthetic):
    stage, x, r, years, _, _ = synthetic
    fit = stage.fit(frozenset({2019}))
    keep = years != 2019
    w, mx, mr = ridge(x[keep], r[keep], stage.alpha)
    np.testing.assert_allclose(fit.weights, w, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(fit.mean_x, mx)
    assert fit.mean_r == pytest.approx(mr)
    assert fit.years == (2018, 2020, 2021) and fit.n == keep.sum()
    np.testing.assert_allclose(fit.score(x[:3]), (x[:3] - mx) @ w)
    origin = np.full(5, 3.0)
    moved = stage.fit(frozenset({2019}), origin)
    np.testing.assert_allclose(moved.score(x[:3]), (x[:3] - origin) @ w)


def test_cross_validation_is_leave_one_year_out(synthetic):
    stage, x, r, years, s, report = synthetic
    assert stage.alpha in RIDGE_GRID
    out = np.empty_like(r)
    for year in np.unique(years):
        keep = years != year
        w, mx, mr = ridge(x[keep], r[keep], stage.alpha)
        out[~keep] = mr + (x[~keep] - mx) @ w
    chosen = next(c for c in stage.cv if c["alpha"] == stage.alpha)
    assert chosen["mse"] == pytest.approx(np.mean((r - out) ** 2))
    assert min(c["mse"] for c in stage.cv) == chosen["mse"]
    pooled = report["pooled"]
    assert pooled["projection_return_correlation"] == pytest.approx(np.corrcoef(out, r)[0, 1])
    assert pooled["sentiment_return_correlation"] == pytest.approx(np.corrcoef(s, r)[0, 1])
    assert pooled["projection_sentiment_correlation"] == pytest.approx(np.corrcoef(out, s)[0, 1])
    assert pooled["projection_return_correlation"] > 0.5  # a real direction was recovered


def test_missing_vectors_fail_loudly(synthetic):
    db = vectors_db(np.ones((1, 5)), ["0" * 64])
    pair = Pair("c", datetime(2018, 1, 1, tzinfo=UTC), "1" * 64, 0.0)
    with pytest.raises(ValueError, match="missing from the cache"):
        accumulate(db, "enc", 5, [pair], (-1.0, 1.0))


def test_one_fitting_year_cannot_be_cross_validated(synthetic):
    stage = synthetic[0]
    with pytest.raises(ValueError, match="two fitting years"):
        cross_validate({2018: stage.moments[2018]})


def row(key: int, start: datetime, cutoff: datetime, pools=None, counts=(1, 1, 1)):
    values = {
        f"{w}_article_count": c for w, c in zip(("early", "middle", "late"), counts, strict=True)
    }
    news = {"all": News(values, pools or {})}
    event = SimpleNamespace(key=("c", key), company="c")
    return SimpleNamespace(event=event, at=cutoff, news=news)


def test_news_years_cover_the_whole_interval():
    assert news_years(datetime(2019, 11, 1, tzinfo=UTC), datetime(2020, 1, 30, tzinfo=UTC)) == (
        2019,
        2020,
    )
    assert news_years(datetime(2020, 4, 1, tzinfo=UTC), datetime(2020, 7, 30, tzinfo=UTC)) == (
        2020,
    )


def test_training_rows_are_cross_fitted_without_their_own_years(synthetic):
    stage = synthetic[0]
    rows = [
        row(1, datetime(2019, 11, 1, tzinfo=UTC), datetime(2020, 1, 30, tzinfo=UTC)),
        row(2, datetime(2020, 4, 1, tzinfo=UTC), datetime(2020, 7, 30, tzinfo=UTC)),
        row(3, datetime(2020, 5, 1, tzinfo=UTC), datetime(2020, 8, 1, tzinfo=UTC)),
    ]
    starts = {
        ("c", 1): datetime(2019, 11, 1, tzinfo=UTC),
        ("c", 2): datetime(2020, 4, 1, tzinfo=UTC),
        ("c", 3): datetime(2020, 5, 1, tzinfo=UTC),
    }
    projection, chosen = build_projection(stage, rows, starts)
    assert chosen[0].years == (2018, 2021)
    assert chosen[1].years == chosen[2].years == (2018, 2019, 2021)
    assert chosen[1] is chosen[2]
    assert set(projection.folds) == {(2019, 2020), (2020,)}
    assert projection.full.years == (2018, 2019, 2020, 2021)
    np.testing.assert_array_equal(chosen[0].weights, stage.fit(frozenset({2019, 2020})).weights)
    for fold in projection.folds.values():
        np.testing.assert_array_equal(fold.origin, projection.full.mean_x)
    np.testing.assert_array_equal(projection.full.origin, projection.full.mean_x)
    assert not np.allclose(chosen[0].weights, projection.full.weights)


def test_window_scores_are_mean_story_scores(synthetic):
    stage = synthetic[0]
    fit = stage.fit()
    stories = np.arange(15.0).reshape(3, 5)
    pools = {"early": stories[:2].mean(axis=0).tolist(), "late": stories[2].tolist()}
    item = row(
        1, datetime(2019, 1, 1, tzinfo=UTC), datetime(2019, 3, 1, tzinfo=UTC), pools, (2, 0, 1)
    )
    m = window_scores([item], "all", ("early", "middle", "late"), [fit])
    values = dict(zip(m.names, m.x[0], strict=True))
    scores = fit.score(stories)
    assert values["proj_score_early"] == pytest.approx(scores[:2].mean())
    assert np.isnan(values["proj_score_middle"])
    assert values["proj_score_late"] == pytest.approx(scores[2])
    assert values["proj_score_overall"] == pytest.approx(scores.mean())
    assert [values[f"proj_count_{w}"] for w in ("early", "middle", "late", "overall")] == [
        2,
        0,
        1,
        3,
    ]
    bad = row(
        2, datetime(2019, 1, 1, tzinfo=UTC), datetime(2019, 3, 1, tzinfo=UTC), pools, (2, 1, 1)
    )
    with pytest.raises(ValueError, match="pool and count disagree"):
        window_scores([bad], "all", ("early", "middle", "late"), [fit])


@pytest.fixture(scope="module")
def fixture_run(tmp_path_factory):
    folder = tmp_path_factory.mktemp("archive")
    generate(folder, 6, 12)
    db = Archive(folder)
    encoder = Encoder(folder, sqlite3.connect(":memory:"))
    config = design()
    data = build(db, encoder, config)
    return db, encoder, config, data.rows["train"], data.rows["validation"]


def test_stage_one_uses_only_pre_validation_pairs(fixture_run):
    db, encoder, config, train, _ = fixture_run
    stage = stage_one(db, encoder, config)
    report = stage.report
    assert datetime.fromisoformat(report["last_publication"]) < config.validation_start
    assert report["encoder_identity"] == encoder.identity
    assert sum(report["pairs_by_year"].values()) == report["pairs"]
    assert set(report["pairs_by_year"]) == {"2016", "2017"}


def test_projection_models_fit_predict_and_describe(fixture_run):
    db, encoder, config, train, valid = fixture_run
    stage = stage_one(db, encoder, config)
    fitted = fit_projection_models(stage, train, valid, config, news_starts(db, train))
    assert set(fitted) == {"proj_signals", "proj_full", "proj_no_early"}
    for pair in fitted.values():
        for t in TARGETS:
            model = pair[t]
            assert isinstance(model, ProjectionModel)
            f = model.predict(valid)
            assert f.point.shape == (len(valid),) and np.all(np.isfinite(f.point))
            again = pickle.loads(pickle.dumps(model)).predict(valid)
            assert again.point.tolist() == f.point.tolist()
            report = describe(model, config)
            assert report["kind"] == "return_projection"
            assert report["projection"]["full"]["years"] == [2016, 2017]
            folds = report["projection"]["folds"]
            assert folds and all(
                not {int(y) for y in k.split(",")} & set(v["years"]) for k, v in folds.items()
            )
    assert "proj_score_early" not in fitted["proj_no_early"]["eps"].features
    assert "proj_score_middle" in fitted["proj_no_early"]["eps"].features
    assert fitted["proj_signals"]["eps"].features[0] == "firm_mean_surprise_last_4q"
