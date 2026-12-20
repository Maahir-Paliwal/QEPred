"""Frozen text inference or immutable externally encoded text, with persistent cache."""

import hashlib
import json
import sqlite3
from datetime import datetime
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import Field

from .contracts import Article, Record, Timestamp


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
    def __init__(self, path: Path):
        self.tokenizer = import_module("tokenizers").Tokenizer.from_file(
            str(path / "tokenizer.json")
        )
        self.tokenizer.no_padding()  # one article per call, no padding in the mean
        self.tokenizer.enable_truncation(max_length=256)
        self.model = import_module("onnxruntime").InferenceSession(
            str(path / "model.onnx"), providers=["CPUExecutionProvider"]
        )

    def predict(self, text: str) -> np.ndarray[Any, np.dtype[np.float64]]:
        tokens = self.tokenizer.encode(text)
        inputs = {
            "input_ids": [tokens.ids],
            "attention_mask": [tokens.attention_mask],
            "token_type_ids": [tokens.type_ids],
        }
        feed = {i.name: np.asarray(inputs[i.name], dtype=np.int64) for i in self.model.get_inputs()}
        return np.asarray(self.model.run(None, feed)[0][0], dtype=np.float64)


class Encoder:
    """The cache identity covers weights, tokenizer, pooling, text and sentiment."""

    def __init__(self, path: Path, connection: sqlite3.Connection):
        self.info = read_info((path / "encoder.json").read_bytes())
        self.db = connection
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS article_embeddings (encoder TEXT, digest TEXT, value TEXT, PRIMARY KEY(encoder,digest))"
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
            self.embedding = Network(path / "embedding")
            self.sentiment = Network(path / "sentiment")

    def save(self, item: Embedding) -> None:
        if len(item.vector) != self.info.dimensions or not any(item.vector):
            raise ValueError(f"invalid vector {item.text_sha256}")
        self.db.execute(
            "INSERT OR REPLACE INTO article_embeddings VALUES(?,?,?)",
            (self.identity, item.text_sha256, item.model_dump_json()),
        )

    def encode(self, article: Article) -> Embedding:
        text = article_text(article)
        key = text_id(text)
        cached = self.db.execute(
            "SELECT value FROM article_embeddings WHERE encoder=? AND digest=?",
            (self.identity, key),
        ).fetchone()
        if cached:
            return Embedding.model_validate_json(cached[0])
        if self.precomputed:
            raise ValueError(f"no precomputed embedding for {article.source_id}, digest {key}")
        vector = self.embedding.predict(text)
        if vector.ndim == 2:
            vector = vector.mean(axis=0)
        logits = self.sentiment.predict(text)
        if logits.ndim != 1 or self.info.positive_index == self.info.negative_index:
            raise ValueError("invalid sentiment output or class map")
        probabilities = np.exp(logits - logits.max())
        probabilities /= probabilities.sum()
        item = Embedding(
            text_sha256=key,
            vector=vector.tolist(),
            sentiment=float(
                probabilities[self.info.positive_index] - probabilities[self.info.negative_index]
            ),
        )
        self.save(item)
        self.db.commit()
        return item
