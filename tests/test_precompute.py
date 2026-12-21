import json
import sqlite3
from contextlib import closing

import pytest

from qepred.contracts import Article
from qepred.encoding import Encoder, text_id
from qepred.precompute import precompute, unique_texts
from tests.test_encoding import local_encoder

HEADLINES = ["Acme beats", "Acme misses", "Acme raises outlook", "Acme cuts outlook", "Acme"]


def articles(path, headlines, summary=None):
    with path.open("w") as stream:
        for number, headline in enumerate(headlines):
            at = f"2020-01-0{number + 1}T00:00:00Z"
            record = dict(
                company="id0",
                source="fixture",
                source_id=f"{path.stem}{number}",
                effective_timestamp=at,
                retrieval_timestamp=at,
                published=at,
                headline=f"  {headline} ",  # outer whitespace is stripped, as in Article
                summary=summary,
                publisher="wire",
            )
            stream.write(json.dumps(record) + "\n")
    return path


def test_unique_texts_and_invalid_lines(tmp_path):
    first = articles(tmp_path / "a.jsonl", HEADLINES[:3])
    second = articles(tmp_path / "b.jsonl", HEADLINES[1:3], summary="Details")
    texts = unique_texts([first, first, second])
    assert sorted(texts.values()) == sorted(
        HEADLINES[:3] + ["Acme misses\nDetails", "Acme raises outlook\nDetails"]
    )
    assert all(text_id(t) == d for d, t in texts.items())
    with first.open("a") as stream:
        stream.write('{"headline": "no metadata"}\n')
    with pytest.raises(ValueError, match="a.jsonl:4: invalid article"):
        unique_texts([first])


def test_precompute_resumes_and_fills_runner_cache(tmp_path, monkeypatch):
    tokens = pytest.importorskip("tokenizers")
    pytest.importorskip("onnxruntime")
    local_encoder(tmp_path / "encoder", tokens)
    cache = tmp_path / "cache.sqlite"
    first = articles(tmp_path / "a.jsonl", HEADLINES[:2])
    every = articles(tmp_path / "b.jsonl", HEADLINES + HEADLINES[:2])  # repeats
    logs: list[str] = []
    assert precompute(tmp_path / "encoder", cache, [first], log=logs.append) == 2
    # An interrupted run resumes: only texts missing from the cache are encoded.
    run = dict(batch_size=2, commit_every=2, log=logs.append)
    assert precompute(tmp_path / "encoder", cache, [first, every], **run) == 3
    assert "5 unique texts, 2 cached, 3 to encode" in logs
    assert logs[-1].startswith("3/3 encoded")
    assert precompute(tmp_path / "encoder", cache, [every], log=logs.append) == 0
    with closing(sqlite3.connect(cache)) as conn:
        encoder = Encoder(tmp_path / "encoder", conn)
        assert len(encoder.cached_digests()) == 5
        fresh = encoder.compute(HEADLINES)
        monkeypatch.setattr(encoder, "compute", lambda texts: pytest.fail("cache miss"))
        for line, expected in zip(every.read_text().splitlines(), fresh, strict=False):
            cached = encoder.encode(Article.model_validate_json(line))
            assert cached.text_sha256 == expected.text_sha256
            assert cached.vector == pytest.approx(expected.vector, abs=1e-6)
            assert cached.sentiment == pytest.approx(expected.sentiment, abs=1e-6)


def test_worker_processes_match_inline(tmp_path):
    tokens = pytest.importorskip("tokenizers")
    pytest.importorskip("onnxruntime")
    local_encoder(tmp_path / "encoder", tokens)
    every = articles(tmp_path / "a.jsonl", HEADLINES)
    stored = []
    for workers in (1, 2):
        cache = tmp_path / f"{workers}.sqlite"
        run = dict(batch_size=2, threads=1, workers=workers, log=lambda _: None)
        assert precompute(tmp_path / "encoder", cache, [every], **run) == 5
        with closing(sqlite3.connect(cache)) as conn:
            encoder = Encoder(tmp_path / "encoder", conn)
            stored.append([encoder.cached(text_id(h)) for h in HEADLINES])
    assert stored[0] == stored[1]
