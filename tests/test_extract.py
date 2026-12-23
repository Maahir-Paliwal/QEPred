import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from qepred import extract
from qepred.archive import Archive
from qepred.contracts import Article
from qepred.dataset import build
from qepred.encoding import Encoder, article_text, text_id
from qepred.extract import (
    SCORED,
    SIGNALS,
    TAXONOMY,
    ExtractInfo,
    HeadlineOnly,
    aggregate,
    attach,
    connect,
    event_articles,
    feature_names,
    open_cache,
    relevant,
    save_method,
    save_signals,
    signal_features,
)
from qepred.extract_scoring import calibrated, length_batches
from qepred.financials import Policy
from tests.fixtures.synthetic import generate
from tests.test_dataset import design

T0 = datetime(2023, 1, 1, tzinfo=UTC)


def article(headline: str, hours: float, source: str = "gdelt") -> Article:
    at = T0 + timedelta(hours=hours)
    return Article(
        company="c",
        source=source,
        source_id=f"{source}-{headline}",
        effective_timestamp=at,
        retrieval_timestamp=at,
        published=at,
        headline=headline,
        publisher="wire",
    )


def info(end: str = "2016-01-01T00:00:00Z") -> ExtractInfo:
    return ExtractInfo.model_validate_json(
        json.dumps(
            dict(model="fake", revision="r", license="MIT", training_data_end=end, released_at=None)
        )
    )


def one_hot(signal: str) -> list[float]:
    return [float(s == signal) for s in SIGNALS]


def make_cache(path, texts: dict[str, list[float]], end: str = "2016-01-01T00:00:00Z"):
    with closing(connect(path)) as conn:
        save_method(conn, "method", dict(model=info(end).model_dump(mode="json")))
        save_signals(conn, "method", [(text_id(t), p) for t, p in texts.items()])
        conn.commit()
    return open_cache(path)


def test_prefilter_scores_own_sources_and_matching_headlines():
    assert relevant(article("Quarterly dividend declared", 0, "prnewswire"))
    assert relevant(article("8-K: Other Events", 0, "sec-8k"))
    assert relevant(article("Acme cuts its outlook", 0))
    assert relevant(article("Analyst downgrades Acme", 0))
    assert not relevant(article("Acme movie trailer released", 0))
    assert not relevant(article("Recipes for the holidays", 0))  # 'recall' needs a word match


def test_taxonomy_verbalisers_are_distinct():
    assert len({v for _, v, _ in TAXONOMY}) == len(TAXONOMY) and SIGNALS[-1] == "other"
    assert "other_share" not in feature_names("all")
    assert len(feature_names("all")) == 4 * (len(SCORED) + 1)
    assert len(feature_names("no_early")) == 3 * (len(SCORED) + 1)


def test_aggregate_shares_and_net_signal():
    values = aggregate([tuple(one_hot("guidance_up")), tuple(one_hot("cost_pressure"))])
    assert values["guidance_up_share"] == 0.5 and values["cost_pressure_share"] == 0.5
    assert values["net_signal"] == 0.0
    values = aggregate([tuple(one_hot("analyst_upgrade")), tuple(one_hot("deal"))])
    assert values["net_signal"] == 0.5
    empty = aggregate([])
    assert all(v is None for v in empty.values()) and "net_signal" in empty


def test_cache_fails_loudly_on_missing_entries_and_bad_values(tmp_path):
    cache = make_cache(tmp_path / "c.sqlite", {"Acme cuts outlook": one_hot("guidance_down")})
    assert cache.probabilities(["Acme cuts outlook"])
    with pytest.raises(KeyError, match="no extracted signals"):
        cache.probabilities(["Unscored headline"])
    with closing(connect(tmp_path / "c.sqlite")) as conn, pytest.raises(ValueError, match="sum"):
        save_signals(conn, "method", [("d", [0.5] * len(SIGNALS))])
    with closing(connect(tmp_path / "c.sqlite")) as conn:
        save_method(conn, "other-method", {})
        conn.commit()
    with pytest.raises(ValueError, match="one scoring method"):
        open_cache(tmp_path / "c.sqlite")
    with pytest.raises(FileNotFoundError):
        open_cache(tmp_path / "missing.sqlite")


def test_signal_features_use_windows_relevance_and_reclustering(tmp_path):
    start, end = T0, T0 + timedelta(hours=90)
    articles = [
        article("Acme raises outlook", 10),  # early
        article("ACME raises outlook!", 11),  # early duplicate headline, merged
        article("Acme movie premiere", 40),  # middle, not relevant
        article("Acme hit with lawsuit", 50),  # middle
        article("Analyst upgrades Acme", 80),  # late
    ]
    texts = {
        "Acme raises outlook": one_hot("guidance_up"),
        "Acme hit with lawsuit": one_hot("legal_regulatory"),
        "Analyst upgrades Acme": one_hot("analyst_upgrade"),
    }
    cache = make_cache(tmp_path / "c.sqlite", texts)
    clusterer = HeadlineOnly(Encoder(_synthetic(tmp_path), sqlite3.connect(":memory:")).info)
    every = signal_features(articles, start, end, "all", cache, clusterer)
    assert list(every) == feature_names("all")
    assert every["early_guidance_up_share"] == 1.0
    assert every["middle_legal_regulatory_share"] == 1.0  # the irrelevant story is not scored
    assert every["late_analyst_upgrade_share"] == 1.0
    assert every["overall_net_signal"] == pytest.approx(1 / 3)
    later = signal_features(articles, start, end, "no_early", cache, clusterer)
    assert list(later) == feature_names("no_early")
    assert later["overall_net_signal"] == 0.0
    assert later["overall_guidance_up_share"] == 0.0
    # An empty window has missing shares rather than zeros.
    sparse = signal_features(articles[:2], start, end, "all", cache, clusterer)
    assert sparse["late_net_signal"] is None and sparse["overall_net_signal"] == 1.0


def _synthetic(tmp_path):
    folder = tmp_path / "archive"
    if not folder.exists():
        generate(folder, 2, 12)
    return folder


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    folder = _synthetic(tmp_path)
    db, encoder = Archive(folder), Encoder(folder, sqlite3.connect(":memory:"))
    data = build(db, encoder, design())
    rows = data.rows["train"] + data.rows["validation"]
    monkeypatch.setattr(extract, "relevant", lambda a: True)  # fixture headlines lack keywords
    rng = np.random.default_rng(3)
    texts = {
        article_text(a): rng.dirichlet(np.ones(len(SIGNALS))).tolist()
        for items in db.articles.values()
        for a in items
    }
    return db, encoder, rows, texts


def test_attach_selects_the_rows_own_articles_up_to_the_cutoff(tmp_path, synthetic):
    db, encoder, rows, texts = synthetic
    config = design()
    policy = Policy(config.buffer_minutes, config.max_consensus_age_days)
    for row in rows:
        articles, start = event_articles(db, row, policy)
        assert all(start <= a.published <= row.at for a in articles)
    # Entries for articles after a row's cutoff are never read: drop every later text.
    first = rows[0]
    articles, _ = event_articles(db, first, policy)
    own = {article_text(a) for a in articles}
    cache = make_cache(tmp_path / "own.sqlite", {t: p for t, p in texts.items() if t in own})
    attach(db, [first], cache, encoder.info, config)
    assert set(first.news) >= {"extract_all", "extract_no_early"}
    with pytest.raises(KeyError):
        attach(db, rows, cache, encoder.info, config)


def test_attach_gates_on_the_scoring_models_training_data_end(tmp_path, synthetic):
    db, encoder, rows, texts = synthetic
    cache = make_cache(tmp_path / "late.sqlite", texts, end="2030-01-01T00:00:00Z")
    with pytest.raises(ValueError, match="training data does not end"):
        attach(db, rows, cache, encoder.info, design())


def test_headline_clusterer_refuses_embedding_thresholds(tmp_path):
    encoder = Encoder(_synthetic(tmp_path), sqlite3.connect(":memory:"))
    with pytest.raises(ValueError, match="real encodings"):
        HeadlineOnly(encoder.info.model_copy(update={"duplicate_threshold": 0.9}))


def test_calibration_divides_by_content_free_probabilities():
    logits = np.log(np.array([[0.2, 0.6, 0.2, 9.0]]))
    p = calibrated(logits, [0, 1, 2], np.array([0.2, 0.6, 0.2]))
    assert p.sum() == pytest.approx(1) and p[0] == pytest.approx([1 / 3] * 3)


def test_length_batches_group_equal_lengths_in_fixed_order():
    tokens = {"b": [1, 2], "a": [3, 4], "c": [5], "d": [6, 7]}
    assert length_batches(tokens, 2) == [["c"], ["a", "b"], ["d"]]
