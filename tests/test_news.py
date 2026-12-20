import sqlite3
from datetime import timedelta

import pytest

from qepred.archive import Archive
from qepred.encoding import Encoder, article_text
from qepred.financials import Evidence
from qepred.news import articles_as_of, news_features, window
from qepred.timing import Excluded
from tests.fixtures.synthetic import generate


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
    info = dict(model_version="constant", available_at="2010-01-01T00:00Z", dimensions=3)
    (root / "encoder.json").write_text(json.dumps(info))
    encoder = Encoder(root, existing.db)
    article = db.articles[r.company][0]
    result = encoder.encode(article)
    assert result.vector == [0.0, 1.0, 2.0]
    assert result.sentiment == pytest.approx(-0.1546979, abs=1e-6)
    monkeypatch.setattr(encoder.embedding, "predict", lambda text: pytest.fail("cache miss"))
    assert encoder.encode(article) == result
    (root / "encoder.json").write_text(json.dumps(info | {"positive_index": 2}))
    revised = Encoder(root, existing.db)
    assert revised.identity != encoder.identity
    assert revised.encode(article).sentiment > 0
