import json
import sqlite3

import numpy as np
import pytest

from qepred import encoding
from qepred.archive import Archive
from qepred.encoding import Embedding, Encoder, Encodings, article_text, text_id
from tests.fixtures.synthetic import encoder_info, generate


@pytest.fixture
def archive(tmp_path):
    generate(tmp_path)
    return tmp_path


def load(folder, info):
    (folder / "encoder.json").write_text(json.dumps(info))
    return Encoder(folder, sqlite3.connect(":memory:"))


@pytest.mark.parametrize(
    "old",
    [
        dict(model_version="v1", available_at="2015-01-01T00:00Z", dimensions=64),
        encoder_info(64) | {"available_at": "2015-01-01T00:00Z"},
    ],
)
def test_retired_metadata_rejected(archive, old):
    with pytest.raises(ValueError, match="retired.*training_data_end and released_at"):
        load(archive, old)


def test_metadata_is_strict(archive):
    info = encoder_info(64)
    missing = info | {
        "sentiment": {k: v for k, v in info["sentiment"].items() if k != "released_at"}
    }
    with pytest.raises(ValueError, match="released_at"):
        load(archive, missing)
    with pytest.raises(ValueError, match="training_data_end"):
        load(archive, info | {"embedding": info["embedding"] | {"training_data_end": "2015-01-01"}})
    with pytest.raises(ValueError, match="duplicate_threshold"):
        load(archive, info | {"duplicate_threshold": 1.5})


def test_gate_and_cache_identity(archive):
    info = encoder_info(64)
    later = info | {"sentiment": info["sentiment"] | {"training_data_end": "2018-10-11T23:59Z"}}
    base = load(archive, later)
    assert base.info.training_data_end.isoformat() == "2018-10-11T23:59:00+00:00"
    threshold = load(archive, later | {"duplicate_threshold": 0.5})
    assert threshold.identity == base.identity
    assert threshold.versions["encoder.json"] != base.versions["encoder.json"]
    revised = later | {"embedding": later["embedding"] | {"revision": "other"}}
    assert load(archive, revised).identity != base.identity


def test_float64_blobs_and_legacy_json_rows(archive):
    encoder = Encoder(archive, sqlite3.connect(":memory:"))
    expected = Embedding.model_validate_json(
        (archive / "article_embeddings.jsonl").read_text().splitlines()[0]
    )
    stored = encoder.cached(expected.text_sha256)
    assert stored == expected  # float64 blobs are lossless
    encoder.db.execute("DELETE FROM article_vectors WHERE digest=?", (expected.text_sha256,))
    assert encoder.cached(expected.text_sha256) is None
    assert expected.text_sha256 not in encoder.cached_digests()
    encoder.db.execute(
        "INSERT INTO article_embeddings VALUES(?,?,?)",
        (encoder.identity, expected.text_sha256, expected.model_dump_json()),
    )
    assert encoder.cached(expected.text_sha256) == expected
    assert expected.text_sha256 in encoder.cached_digests()


def test_bulk_lookup_matches_single_lookups(archive, monkeypatch):
    monkeypatch.setattr(encoding, "LOOKUP_BATCH", 2)  # several batches
    encoder = Encoder(archive, sqlite3.connect(":memory:"))
    articles = [a for rows in Archive(archive).articles.values() for a in rows]
    legacy = encoder.encode(articles[0])
    encoder.db.execute("DELETE FROM article_vectors WHERE digest=?", (legacy.text_sha256,))
    encoder.db.execute(
        "INSERT INTO article_embeddings VALUES(?,?,?)",
        (encoder.identity, legacy.text_sha256, legacy.model_dump_json()),
    )
    found = encoder.encode_all(articles + articles[:3])
    assert len(articles) > 5 and len(found) == len({article_text(a) for a in articles})
    encodings = Encodings(encoder, articles)
    for article in articles:
        assert encodings.encode(article) == encoder.encode(article)
    assert found[legacy.text_sha256] == legacy  # read from the legacy JSON table
    assert encoder.encode_all([]) == {}
    missing = articles[1].model_copy(update={"summary": "unseen"})
    with pytest.raises(ValueError, match="no precomputed embedding"):
        encoder.encode_all([articles[2], missing])


VOCAB = {"[UNK]": 0, "Acme": 1, "beats": 2, "misses": 3, "raises": 4, "cuts": 5, "outlook": 6}


def local_encoder(folder, tokens):
    """Token-dependent fixture graphs; [PAD] is id 7, whose row is nonzero."""
    from pathlib import Path
    from shutil import copyfile

    fixtures = Path(__file__).parent / "fixtures"
    for name, graph in (("embedding", "hidden.onnx"), ("sentiment", "logits.onnx")):
        (folder / name).mkdir(parents=True)
        tokenizer = tokens.Tokenizer(
            tokens.models.WordLevel(vocab=VOCAB | {"[PAD]": 7}, unk_token="[UNK]")
        )
        tokenizer.pre_tokenizer = tokens.pre_tokenizers.Whitespace()
        tokenizer.save(str(folder / name / "tokenizer.json"))
        copyfile(fixtures / graph, folder / name / "model.onnx")
    (folder / "encoder.json").write_text(json.dumps(encoder_info(3)))


TABLE = np.arange(1, 25).reshape(8, 3) / 10  # tests/fixtures/make_onnx.py


def reference(text):
    """Unpadded mean of token vectors; sentiment from the summed logits."""
    rows = TABLE[[VOCAB.get(word, 0) for word in text.split()]]
    logits = rows.sum(axis=0)
    probabilities = np.exp(logits - logits.max()) / np.exp(logits - logits.max()).sum()
    return rows.mean(axis=0), probabilities[0] - probabilities[1]


TEXTS = ["Acme", "Acme beats and raises outlook", "Acme misses", "Acme cuts outlook again"]


def test_batches_match_single_texts(tmp_path):
    tokens = pytest.importorskip("tokenizers")
    pytest.importorskip("onnxruntime")
    local_encoder(tmp_path, tokens)
    encoder = Encoder(tmp_path, sqlite3.connect(":memory:"), threads=1)
    assert encoder.embedding.pad == 7
    batched = encoder.compute(TEXTS)
    for text, item in zip(TEXTS, batched, strict=True):
        vector, sentiment = reference(text)
        assert item.text_sha256 == text_id(text)
        np.testing.assert_allclose(item.vector, vector, atol=1e-6)
        assert item.sentiment == pytest.approx(sentiment, abs=1e-6)
        single = encoder.compute([text])[0]
        np.testing.assert_allclose(single.vector, item.vector, atol=1e-6)
        assert single.sentiment == pytest.approx(item.sentiment, abs=1e-6)
