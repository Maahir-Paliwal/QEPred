import random
import re
import sqlite3
from datetime import timedelta
from difflib import SequenceMatcher

import numpy as np
import pytest

from qepred.archive import Archive
from qepred.encoding import Embedding, Encoder, article_text
from qepred.financials import Evidence
from qepred.news import (
    Story,
    articles_as_of,
    cluster,
    cosine,
    duplicate,
    may_reach,
    news_features,
    window,
)
from qepred.timing import Excluded
from tests.fixtures.synthetic import encoder_info, generate


@pytest.fixture
def data(tmp_path):
    generate(tmp_path)
    db = Archive(tmp_path)
    conn = sqlite3.connect(":memory:")
    yield db, Encoder(tmp_path, conn), db.retrievals["id0"][0]
    conn.close()


def test_boundaries_and_dedup(data):
    db, encoder, r = data
    step = (r.end - r.start) / 3
    assert [
        window(t, r.start, r.end) for t in (r.start, r.start + step, r.start + 2 * step, r.end)
    ] == ["early", "middle", "late", "late"]
    first = db.articles[r.company][0]
    second = first.model_copy(
        update={
            "publisher": "other",
            "source_id": "syndicated",
            "published": first.published + timedelta(hours=2),
        }
    )
    features, pools, counts = news_features([first, second], r.start, r.end, encoder)
    assert features["total_article_count"] == 1
    assert features["early_syndication_count"] == 2
    assert list(counts.values()) == [2]
    assert features["late_mean_sentiment"] is None and "late" not in pools
    assert pools["early"] == pools["quarter"] == encoder.encode(first).vector
    revised = first.model_copy(update={"summary": "new"})
    assert article_text(revised) == first.headline + "\nnew"
    with pytest.raises(ValueError, match="precomputed"):
        encoder.encode(revised)


def test_news_vintages_and_failure(data):
    db, encoder, r = data
    rows = db.articles[r.company]
    first = rows[0]
    rows.append(
        first.model_copy(
            update={"effective_timestamp": r.end + timedelta(seconds=1), "headline": "leak"}
        )
    )

    def get():
        return articles_as_of(db, r.company, r.start, Evidence(r.end))

    assert get()[0] == first
    rows.pop(0)
    with pytest.raises(Excluded, match="metadata"):
        get()
    rows.clear()
    with pytest.raises(Excluded, match="count mismatch"):
        get()
    db.retrievals[r.company] = [r.model_copy(update={"error": "timeout"})]
    with pytest.raises(Excluded, match="timeout"):
        get()
    db.retrievals[r.company] = [r.model_copy(update={"article_count": 0})]
    features, pools, _ = news_features(get(), r.start, r.end, encoder)
    assert features["total_article_count"] == 0 and pools == {}


def test_local_onnx_and_cache(data, tmp_path, monkeypatch):
    """Both fixture graphs return a single row [0, 1, 2] for any input."""
    import json
    from pathlib import Path
    from shutil import copyfile

    tokens = pytest.importorskip("tokenizers")
    pytest.importorskip("onnxruntime")
    db, existing, r = data
    root = tmp_path / "local"
    for name in ("embedding", "sentiment"):
        folder = root / name
        folder.mkdir(parents=True)
        tokenizer = tokens.Tokenizer(
            tokens.models.WordLevel(vocab={"[UNK]": 0, "Fictional": 1}, unk_token="[UNK]")
        )
        tokenizer.pre_tokenizer = tokens.pre_tokenizers.Whitespace()
        tokenizer.save(str(folder / "tokenizer.json"))
        copyfile(Path(__file__).parent / "fixtures" / "constant.onnx", folder / "model.onnx")
    info = encoder_info(3, "2010-01-01T00:00Z")
    (root / "encoder.json").write_text(json.dumps(info))
    encoder = Encoder(root, existing.db)
    article = db.articles[r.company][0]
    result = encoder.encode(article)
    assert result.vector == [0.0, 1.0, 2.0]
    assert result.sentiment == pytest.approx(-0.1546979, abs=1e-6)
    monkeypatch.setattr(encoder, "compute", lambda texts: pytest.fail("cache miss"))
    assert encoder.encode(article) == result
    (root / "encoder.json").write_text(json.dumps(info | {"positive_index": 2}))
    revised = Encoder(root, existing.db)
    assert revised.identity != encoder.identity
    assert revised.encode(article).sentiment > 0


def vector(slope):
    return [1.0, slope, 0.0]


class Fixed:
    """Fake encoder with near-collinear vectors, like raw mean-pooled ChronoBERT."""

    def __init__(self, base, threshold, slopes):
        self.info = base.info.model_copy(update={"duplicate_threshold": threshold})
        self.slopes = slopes

    def encode(self, article):
        vector_ = vector(self.slopes[article.headline])
        return Embedding(text_sha256="0" * 64, vector=vector_, sentiment=0)


def variant(first, hours, headline, publisher):
    return first.model_copy(
        update={
            "source_id": f"copy{hours}",
            "headline": headline,
            "publisher": publisher,
            "published": first.published + timedelta(hours=hours),
        }
    )


@pytest.mark.parametrize("threshold", [None, 0.995])
def test_dedup_with_and_without_embedding_threshold(data, threshold):
    db, encoder, r = data
    first = db.articles[r.company][0]
    plant, officer = "Acme Corp opens new plant in Ohio", "Acme Corp names new CFO"
    beat, update = "Acme beats estimates and raises outlook", "UPDATE 1-Acme beats, raises outlook"
    third, second = "Acme reports third quarter results", "Acme reports second quarter results"
    slopes = {plant: 0.2, "acme corp OPENS new plant in ohio!": 0.2, officer: 0.25}
    slopes |= {beat: 0.5, update: 0.5, third: 0.0, second: 0.15}
    articles = [
        variant(first, 1, plant, "wire"),
        variant(first, 2, "acme corp OPENS new plant in ohio!", "other"),  # syndicated copy
        variant(first, 3, officer, "wire"),  # unrelated, raw cosine 0.9988
        variant(first, 4, beat, "wire"),
        variant(first, 5, update, "other"),  # paraphrase
        variant(first, 6, third, "wire"),
        variant(first, 7, second, "other"),  # similar headline, cosine 0.989
        variant(first, 80, plant, "third"),  # outside 48 hours
    ]
    assert cosine(vector(0.2), vector(0.25)) > 0.995  # raw cosine alone would merge these
    stories = cluster(articles, Fixed(encoder, threshold, slopes))
    counts = [(s.article.headline, s.syndication_count) for s in stories]
    merged = [(beat, 2)] if threshold else [(beat, 1), (update, 1)]
    assert counts == [(plant, 2), (officer, 1), *merged, (third, 1), (second, 1), (plant, 1)]


def test_dedup_source_criterion(data):
    db, encoder, r = data
    first = db.articles[r.company][0]
    base = "Acme Corp names new chief financial officer"
    tagged = base + " - Wire"  # normalized similarity 0.945

    def story(article):
        return cluster([article], Fixed(encoder, None, {base: 0, tagged: 0}))[0]

    original = story(variant(first, 1, base, "wire"))
    assert duplicate(story(variant(first, 2, tagged, "other")), original, None)
    assert not duplicate(story(variant(first, 2, tagged, "wire")), original, None)


def test_ratio_pruning_is_exact(data):
    """The cheap bounds never reject a pair whose exact ratio reaches the floor."""
    db, encoder, r = data
    first = db.articles[r.company][0]
    embedding = encoder.encode(first)
    rng = random.Random(0)
    words = ["acme", "beats", "raises", "outlook", "q3", "profit", "a", "shares", "update"]
    texts = ["", "a", "acme beats", "acme beats estimates", "acme beats estimate"]
    texts += [" ".join(rng.choices(words, k=rng.randint(1, 9))) for _ in range(300)]
    edited = [t[: len(t) // 2] + rng.choice(["", "x", "zz"]) + t[len(t) // 2 + 1 :] for t in texts]
    pairs = list(zip(texts, edited, strict=True))
    pairs += list(zip(texts, rng.sample(texts, len(texts)), strict=True))
    pruned = kept = 0
    for left, right in pairs:
        a, b = Story(first, embedding, left), Story(first, embedding, right)
        exact = SequenceMatcher(None, left, right).ratio()
        for floor in (0.65, 0.82, 0.9, 0.95):
            if may_reach(a, b, floor):
                kept += exact >= floor
            else:
                pruned += 1
                assert exact < floor
    assert kept > 0
    assert pruned > 0
    empty = Story(first, embedding, "")
    assert may_reach(empty, empty, 1.0)  # two empty headlines have ratio 1.0


class Random:
    """Fake encoder with a per-headline vector, so the embedding criterion can vary."""

    def __init__(self, base, threshold):
        self.info = base.info.model_copy(update={"duplicate_threshold": threshold})

    def encode(self, article):
        slope = (sum(map(ord, article.headline)) % 7) / 20
        return Embedding(text_sha256="0" * 64, vector=vector(slope), sentiment=0)


def reference_cluster(articles, encoder):
    """The pairwise scan without candidate filtering."""
    threshold = encoder.info.duplicate_threshold
    stories = []
    for article in sorted(articles, key=lambda a: (a.published, a.source, a.source_id)):
        text = " ".join(re.findall(r"\w+", article.headline.casefold()))
        story = Story(article, encoder.encode(article), text)
        for earlier in reversed(stories):
            if article.published - earlier.article.published > timedelta(hours=48):
                stories.append(story)
                break
            if duplicate(story, earlier, threshold):
                earlier.syndication_count += 1
                break
        else:
            stories.append(story)
    return stories


@pytest.mark.parametrize("threshold", [None, 0.999])
def test_filtered_cluster_matches_pairwise_scan(data, threshold):
    db, base, r = data
    first = db.articles[r.company][0]
    rng = random.Random(1)
    words = ["Acme", "beats", "raises", "outlook", "Q3", "profit", "shares", "UPDATE", "é", "-"]
    articles = []
    for i in range(400):
        headline = " ".join(rng.choices(words, k=rng.randint(0, 6)))
        if articles and rng.random() < 0.4:  # near-copy of an earlier headline
            headline = rng.choice(articles).headline + rng.choice(["", "!", " x", "s"])
        articles.append(
            first.model_copy(
                update={
                    "source_id": f"a{i}",
                    "headline": headline,
                    "publisher": rng.choice(["wire", "other", "third"]),
                    "published": first.published + timedelta(hours=rng.randint(0, 24 * 12)),
                }
            )
        )
    encoder = Random(base, threshold)

    def summary(stories):
        return [(s.article.source_id, s.syndication_count) for s in stories]

    expected = summary(reference_cluster(articles, encoder))
    assert summary(cluster(articles, encoder)) == expected
    assert any(count > 1 for _, count in expected)
    assert cluster([], encoder) == []


def test_indexed_pool_means_match_per_window_conversion():
    """Pools average rows of one converted matrix; the means must be bitwise unchanged."""
    rng = np.random.default_rng(0)
    rows = rng.normal(size=(500, 768)).tolist()
    for size in (1, 2, 7, 250, 500):
        indices = sorted(rng.choice(500, size=size, replace=False).tolist())
        direct = np.mean([rows[i] for i in indices], axis=0).tolist()
        assert np.mean(np.asarray(rows)[indices], axis=0).tolist() == direct
