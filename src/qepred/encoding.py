"""Frozen text inference or immutable externally encoded text, with persistent cache."""

import hashlib
import json
import sqlite3
from collections.abc import Sequence
from datetime import datetime
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from pydantic import Field

from .contracts import Article, Record, Timestamp

Array = np.ndarray[Any, np.dtype[np.float64]]
LOOKUP_BATCH = 500  # digests per bulk cache query, under SQLite's variable limit


def checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def article_text(article: Article) -> str:
    return article.headline + ("\n" + article.summary if article.summary else "")


def text_id(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class Embedding(Record):
    text_sha256: str = Field(pattern="^[0-9a-f]{64}$")
    vector: list[float] = Field(min_length=1)
    sentiment: float = Field(ge=-1, le=1)


class ModelInfo(Record):
    """One frozen model. Only `training_data_end` gates events; release is provenance."""

    model: str
    revision: str
    license: str
    training_data_end: Timestamp  # last instant of text the model was trained on
    released_at: Timestamp | None  # recorded for provenance, never used as availability


RETIRED = {"model_version", "available_at"}


class EncoderInfo(Record):
    embedding: ModelInfo
    sentiment: ModelInfo
    dimensions: int = Field(gt=0)
    positive_index: int = Field(ge=0, default=0)
    negative_index: int = Field(ge=0, default=1)
    # Cosine at or above which embeddings corroborate a duplicate. None disables the
    # embedding criterion. Calibrate on training-period pairs only (docs/archive.md).
    duplicate_threshold: float | None = Field(default=None, ge=-1, le=1)

    @property
    def training_data_end(self) -> datetime:
        """Events are eligible only when every model's training text ends before the cutoff."""
        return max(self.embedding.training_data_end, self.sentiment.training_data_end)


def read_info(raw: bytes) -> EncoderInfo:
    """Strictly parse encoder.json, naming the replacement fields for retired metadata."""
    data = json.loads(raw)
    if isinstance(data, dict) and RETIRED & data.keys():
        raise ValueError(
            "encoder.json uses the retired fields model_version/available_at. "
            "available_at was a release date and is not accepted as a training-data end. "
            "Supply 'embedding' and 'sentiment' objects with model, revision, license, "
            "training_data_end and released_at (see docs/archive.md)"
        )
    return EncoderInfo.model_validate_json(raw)


class Network:
    def __init__(self, path: Path, threads: int = 0):
        self.tokenizer = import_module("tokenizers").Tokenizer.from_file(
            str(path / "tokenizer.json")
        )
        self.tokenizer.no_padding()  # batches are padded explicitly and masked
        self.tokenizer.enable_truncation(max_length=256)
        self.pad = self.tokenizer.token_to_id("[PAD]") or 0
        runtime = import_module("onnxruntime")
        options = runtime.SessionOptions()
        options.intra_op_num_threads = threads  # 0 lets ONNX Runtime choose
        self.model = runtime.InferenceSession(
            str(path / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )

    def predict(self, text: str) -> np.ndarray[Any, np.dtype[np.float64]]:
        """First output for one unpadded text, without the batch axis."""
        output, _ = self.predict_batch([text])
        return np.asarray(output[0])

    def predict_batch(self, texts: Sequence[str]) -> tuple[Array, Array]:
        """First output for right-padded texts, and the attention mask that marks real tokens."""
        encodings = self.tokenizer.encode_batch(list(texts))
        shape = (len(encodings), max(len(e.ids) for e in encodings))
        inputs = {
            "input_ids": np.full(shape, self.pad, dtype=np.int64),
            "attention_mask": np.zeros(shape, dtype=np.int64),
            "token_type_ids": np.zeros(shape, dtype=np.int64),
        }
        for row, e in enumerate(encodings):
            inputs["input_ids"][row, : len(e.ids)] = e.ids
            inputs["attention_mask"][row, : len(e.ids)] = e.attention_mask
            inputs["token_type_ids"][row, : len(e.ids)] = e.type_ids
        feed = {i.name: inputs[i.name] for i in self.model.get_inputs()}
        output = np.asarray(self.model.run(None, feed)[0], dtype=np.float64)
        return output, inputs["attention_mask"].astype(np.float64)


class Encoder:
    """The cache identity covers weights, tokenizer, pooling, text and sentiment.

    Encodings are stored as float64 blobs in `article_vectors`. Rows in the older JSON
    table `article_embeddings` are still read; both hold the same values.
    """

    def __init__(self, path: Path, connection: sqlite3.Connection, threads: int = 0):
        self.info = read_info((path / "encoder.json").read_bytes())
        self.db = connection
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS article_embeddings (encoder TEXT, digest TEXT, value TEXT, PRIMARY KEY(encoder,digest))"
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS article_vectors (encoder TEXT, digest TEXT, sentiment REAL, vector BLOB, PRIMARY KEY(encoder,digest))"
        )
        file = path / "article_embeddings.jsonl"
        self.precomputed = file.exists()
        files = (
            [path / "encoder.json", file]
            if self.precomputed
            else [
                path / "encoder.json",
                *(
                    path / m / f
                    for m in ("embedding", "sentiment")
                    for f in ("model.onnx", "tokenizer.json")
                ),
            ]
        )
        self.versions = {str(p.relative_to(path)): checksum(p) for p in files}
        # Padded batches match one-at-a-time inference (masked mean), so the string is kept.
        self.versions["preprocessing"] = "headline-newline-summary-v2-unpadded-mean256"
        if not self.precomputed:
            self.versions.update({name: version(name) for name in ("onnxruntime", "tokenizers")})
        # The duplicate threshold changes clustering, not encodings, so it is left out of
        # the cache key. Every other metadata field, file and preprocessing step is in it.
        identity = {k: v for k, v in self.versions.items() if k != "encoder.json"}
        identity["metadata"] = self.info.model_dump_json(exclude={"duplicate_threshold"})
        self.identity = text_id(json.dumps(identity, sort_keys=True))
        if self.precomputed:
            seen = set()
            with file.open("rb") as stream:
                for line in stream:
                    item = Embedding.model_validate_json(line)
                    if item.text_sha256 in seen:
                        raise ValueError("duplicate embedding")
                    seen.add(item.text_sha256)
                    self.save(item)
            self.db.commit()
        else:
            self.embedding = Network(path / "embedding", threads)
            self.sentiment = Network(path / "sentiment", threads)

    def save(self, item: Embedding) -> None:
        if len(item.vector) != self.info.dimensions or not any(item.vector):
            raise ValueError(f"invalid vector {item.text_sha256}")
        self.db.execute(
            "INSERT OR REPLACE INTO article_vectors VALUES(?,?,?,?)",
            (
                self.identity,
                item.text_sha256,
                item.sentiment,
                np.asarray(item.vector, dtype="<f8").tobytes(),
            ),
        )

    def cached(self, key: str) -> Embedding | None:
        row = self.db.execute(
            "SELECT sentiment, vector FROM article_vectors WHERE encoder=? AND digest=?",
            (self.identity, key),
        ).fetchone()
        if row:
            vector = np.frombuffer(row[1], dtype="<f8").tolist()
            return Embedding(text_sha256=key, vector=vector, sentiment=row[0])
        legacy = self.db.execute(
            "SELECT value FROM article_embeddings WHERE encoder=? AND digest=?",
            (self.identity, key),
        ).fetchone()
        return Embedding.model_validate_json(legacy[0]) if legacy else None

    def encode_all(self, articles: Sequence[Article]) -> dict[str, Embedding]:
        """Encodings keyed by text digest. Blob rows are read in bulk; others use `encode`."""
        keys = list(dict.fromkeys(text_id(article_text(a)) for a in articles))
        found: dict[str, Embedding] = {}
        for start in range(0, len(keys), LOOKUP_BATCH):
            batch = keys[start : start + LOOKUP_BATCH]
            query = (
                "SELECT digest, sentiment, vector FROM article_vectors "
                f"WHERE encoder=? AND digest IN ({','.join('?' * len(batch))})"
            )
            for key, sentiment, blob in self.db.execute(query, (self.identity, *batch)):
                vector = np.frombuffer(blob, dtype="<f8").tolist()
                found[key] = Embedding(text_sha256=key, vector=vector, sentiment=sentiment)
        for article in articles:
            key = text_id(article_text(article))
            if key not in found:
                found[key] = self.encode(article)  # legacy rows, inference or missing error
        return found

    def cached_digests(self) -> set[str]:
        """Digests already encoded under this identity, in either table."""
        query = "SELECT digest FROM {} WHERE encoder=?"
        return {
            digest
            for table in ("article_vectors", "article_embeddings")
            for (digest,) in self.db.execute(query.format(table), (self.identity,))
        }

    def compute(self, texts: Sequence[str]) -> list[Embedding]:
        """Run both models on one batch. Padding is masked out of the mean and softmax."""
        if self.precomputed:
            raise ValueError("precomputed encoders cannot compute embeddings")
        if self.info.positive_index == self.info.negative_index:
            raise ValueError("invalid sentiment class map")
        hidden, mask = self.embedding.predict_batch(texts)
        if hidden.ndim == 3:
            hidden = (hidden * mask[..., None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
        logits, _ = self.sentiment.predict_batch(texts)
        if hidden.shape[0] != len(texts) or logits.ndim != 2 or logits.shape[0] != len(texts):
            raise ValueError("invalid embedding or sentiment output shape")
        probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        scores = (
            probabilities[:, self.info.positive_index] - probabilities[:, self.info.negative_index]
        )
        return [
            Embedding(text_sha256=text_id(text), vector=vector.tolist(), sentiment=float(score))
            for text, vector, score in zip(texts, hidden, scores, strict=True)
        ]

    def encode(self, article: Article) -> Embedding:
        text = article_text(article)
        key = text_id(text)
        cached = self.cached(key)
        if cached:
            return cached
        if self.precomputed:
            raise ValueError(f"no precomputed embedding for {article.source_id}, digest {key}")
        item = self.compute([text])[0]
        self.save(item)
        self.db.commit()
        return item


class TextEncoder(Protocol):
    info: EncoderInfo

    def encode(self, article: Article) -> Embedding: ...


class Encodings:
    """One event's encodings, read once and shared by each reclustering of its articles."""

    def __init__(self, encoder: Encoder, articles: Sequence[Article]):
        self.info = encoder.info
        self.items = encoder.encode_all(articles)

    def encode(self, article: Article) -> Embedding:
        return self.items[text_id(article_text(article))]
