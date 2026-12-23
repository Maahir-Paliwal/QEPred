"""Score relevant article texts with a frozen causal language model into the signal cache.

    HF_HOME=data/hf uv run --locked --extra llm python -m qepred.extract_scoring \
        data/archive/v0-2026-12-22d/news_articles.jsonl data/news-llm-extract/signals.sqlite \
        --model gpt2-xl --device mps --dtype bfloat16 --threads 4 --batch-size 32

Every relevant text in the files is scored, whatever its period, so later runs (the final
run included) find every entry. The command prints counts and timing only, never scores.
A shared few-shot prefix is encoded once. Texts are grouped by token length so no batch
needs padding, and each text costs one forward pass: every verbaliser is one token, so
the next-token distribution after "Signal:" scores all of them. Probabilities are
restricted to the verbalisers and renormalized. Contextual calibration (dividing by the
mean over content-free inputs) is optional; it lowered accuracy on hand-labelled
training-period headlines, so the default is none (docs/news/news-llm-extract.md).
"""

import time
from argparse import ArgumentParser
from collections.abc import Callable, Sequence
from contextlib import closing
from datetime import datetime
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import ValidationError

from .contracts import Article
from .encoding import article_text, text_id
from .extract import (
    CONTENT_FREE,
    MAX_TEXT_TOKENS,
    PREFILTER_VERSION,
    TAXONOMY,
    ExtractInfo,
    article_prompt_text,
    connect,
    method_identity,
    prompt_prefix,
    relevant,
    save_method,
    save_signals,
)

# Provenance of the scoring models (docs/news/news-llm-extract.md). The model card
# says WebText "cuts off at the end of 2017"; pages were fetched before training, so the
# paper's publication on 2019-02-14 is used as a conservative upper bound.
GPT2 = {
    name: ExtractInfo(
        model=f"openai-community/{name}",
        revision=revision,
        license="MIT (OpenAI modified MIT)",
        training_data_end=datetime.fromisoformat("2019-02-14T00:00:00+00:00"),
        released_at=datetime.fromisoformat(released),
    )
    for name, revision, released in (
        ("gpt2-large", "32b71b12589c2f8d625668d2335a01cac3249519", "2019-08-20T00:00:00+00:00"),
        ("gpt2-xl", "15ea56dee5df4983c59b2538573817e1667135e2", "2019-11-05T00:00:00+00:00"),
    )
}
SUFFIX = "\nSignal:"
CHUNK = 4096  # texts per date-ordered chunk; batches are formed by length within a chunk


def relevant_texts(files: Sequence[Path]) -> dict[str, tuple[str, datetime]]:
    """Digest to text and earliest publication for every relevant article.

    Any invalid line stops the run.
    """
    texts: dict[str, tuple[str, datetime]] = {}
    for file in files:
        with file.open("rb") as stream:
            for number, line in enumerate(stream, 1):
                try:
                    article = Article.model_validate_json(line)
                except ValidationError as error:
                    raise ValueError(f"{file}:{number}: invalid article: {error}") from error
                if relevant(article):
                    text = article_text(article)
                    key = text_id(text)
                    if key not in texts or article.published < texts[key][1]:
                        texts[key] = (text, article.published)
    return texts


def calibrated(logits: Any, labels: list[int], content_free: Any) -> Any:
    """Verbaliser probabilities divided by the content-free mean, renormalized."""
    p = np.exp(logits[:, labels] - logits[:, labels].max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    q = p / content_free
    return q / q.sum(axis=1, keepdims=True)


class Scorer:
    """GPT-2-style causal LM with a cached shared prefix; one forward pass per text."""

    def __init__(self, model: str, revision: str, device: str, dtype: str, threads: int):
        self.torch = import_module("torch")
        transformers = import_module("transformers")
        self.torch.set_num_threads(threads)
        self.torch.manual_seed(0)
        self.device = device
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(model, revision=revision)
        self.model = transformers.AutoModelForCausalLM.from_pretrained(
            model, revision=revision, dtype=getattr(self.torch, dtype), use_safetensors=True
        ).to(device)
        self.model.eval()
        self.labels = []
        for _, verbaliser, _ in TAXONOMY:
            ids = self.tokenizer.encode(verbaliser)
            if len(ids) != 1:
                raise ValueError(f"verbaliser {verbaliser!r} is not one token")
            self.labels.append(ids[0])
        self.prefix = self.tokenizer.encode(prompt_prefix())
        self.suffix = self.tokenizer.encode(SUFFIX)
        with self.torch.no_grad():
            ids = self.torch.tensor([self.prefix], device=device)
            self.cache = self.model(ids, use_cache=True).past_key_values
        self.content_free = np.ones(len(self.labels))
        raw = [self.raw([self.tokens(t)])[0] for t in CONTENT_FREE]
        self.content_free = np.mean(raw, axis=0)

    def tokens(self, text: str) -> list[int]:
        body: list[int] = self.tokenizer.encode(" " + article_prompt_text(text) if text else "")
        return list(body[:MAX_TEXT_TOKENS]) + list(self.suffix)

    def raw(self, batch: list[list[int]]) -> Any:
        """Verbaliser probabilities (uncalibrated) for equal-length token lists."""
        torch = self.torch
        if len({len(b) for b in batch}) != 1:
            raise ValueError("batches must have equal token lengths")
        with torch.no_grad():
            past = type(self.cache)()
            for layer, (key, value) in enumerate(self.cache_layers()):
                past.update(
                    key.expand(len(batch), -1, -1, -1).contiguous(),
                    value.expand(len(batch), -1, -1, -1).contiguous(),
                    layer,
                )
            ids = torch.tensor(batch, device=self.device)
            out = self.model(ids, past_key_values=past, use_cache=True, logits_to_keep=1)
            logits = out.logits[:, -1, :].float().cpu().numpy().astype(np.float64)
            del past, out  # the expanded prefix cache dominates memory; free it per batch
        return calibrated(logits, self.labels, np.ones(len(self.labels)))

    def release(self) -> None:
        if self.device == "mps":
            self.torch.mps.empty_cache()

    def cache_layers(self) -> list[tuple[Any, Any]]:
        return [(layer.keys, layer.values) for layer in self.cache.layers]

    def score(self, batch: list[list[int]], calibration: str) -> Any:
        raw = self.raw(batch)
        if calibration == "none":
            return raw
        if calibration != "contextual":
            raise ValueError(f"unknown calibration {calibration!r}")
        q = raw / self.content_free
        return q / q.sum(axis=1, keepdims=True)


def chunks(items: list[str], size: int) -> list[list[str]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def length_batches(tokens: dict[str, list[int]], size: int) -> list[list[str]]:
    """Digests grouped by token length, in a fixed order, at most `size` per batch."""
    groups: dict[int, list[str]] = {}
    for digest in sorted(tokens):
        groups.setdefault(len(tokens[digest]), []).append(digest)
    return [
        items[i : i + size]
        for _, items in sorted(groups.items())
        for i in range(0, len(items), size)
    ]


def precompute(
    files: Sequence[Path],
    cache: Path,
    model: ExtractInfo = GPT2["gpt2-xl"],
    device: str = "cpu",
    dtype: str = "float32",
    threads: int = 4,
    batch_size: int = 16,
    limit: int | None = None,
    calibration: str = "none",
    log: Callable[[str], None] = print,
) -> int:
    """Score relevant texts missing from the cache. Reruns resume; returns the count."""
    texts = relevant_texts(files)
    identity = method_identity(model, dtype, device, calibration)
    with closing(connect(cache)) as conn:
        done = {
            d
            for (d,) in conn.execute(
                "SELECT digest FROM article_signals WHERE identity=?", (identity,)
            )
        }
        # Oldest texts first, so earlier periods are complete before later ones start.
        todo = sorted((d for d in texts if d not in done), key=lambda d: (texts[d][1], d))
        todo = todo[:limit]
        log(f"{len(texts)} relevant texts, {len(done)} cached, {len(todo)} to score")
        scorer = Scorer(model.model, model.revision, device, dtype, threads)
        description = dict(
            model=model.model_dump(mode="json"),
            dtype=dtype,
            device=device,
            calibration=calibration,
            content_free_probabilities=scorer.content_free.tolist(),
            verbaliser_ids=scorer.labels,
            prefix_tokens=len(scorer.prefix),
            batch_size=batch_size,
            prefilter=PREFILTER_VERSION,
        )
        save_method(conn, identity, description)
        conn.commit()
        began, count, reported = time.monotonic(), 0, time.monotonic()
        batches = (
            batch
            for chunk in chunks(todo, CHUNK)
            for batch in length_batches({d: scorer.tokens(texts[d][0]) for d in chunk}, batch_size)
        )
        for batch in batches:
            p = scorer.score([scorer.tokens(texts[d][0]) for d in batch], calibration)
            save_signals(conn, identity, zip(batch, p.tolist(), strict=True))
            count += len(batch)
            if time.monotonic() - reported > 60 or count == len(todo):
                conn.commit()
                scorer.release()
                reported = time.monotonic()
                rate = count / (reported - began)
                eta = (len(todo) - count) / rate / 3600
                log(f"{count}/{len(todo)} scored, {rate:.1f} texts/s, ETA {eta:.2f} h")
        conn.commit()
    return count


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("articles", type=Path, nargs="+", help="news_articles.jsonl files")
    parser.add_argument("cache", type=Path, help="SQLite signal cache")
    parser.add_argument("--model", default="gpt2-xl", choices=sorted(GPT2))
    parser.add_argument("--calibration", default="none", choices=["none", "contextual"])
    parser.add_argument("--device", default="cpu", help="torch device: cpu or mps")
    parser.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, help="score at most this many (benchmarking)")
    args = parser.parse_args()
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    count = precompute(
        args.articles,
        args.cache,
        model=GPT2[args.model],
        device=args.device,
        dtype=args.dtype,
        threads=args.threads,
        batch_size=args.batch_size,
        limit=args.limit,
        calibration=args.calibration,
        log=lambda message: print(message, flush=True),
    )
    print(f"Scored {count} texts into {args.cache}", flush=True)


if __name__ == "__main__":
    main()
