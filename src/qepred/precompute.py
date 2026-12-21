"""Encode every article text missing from the embedding cache, in padded batches.

    uv run --locked --extra encoder python -m qepred.precompute data/models/encoder-v0 \
        data/embeddings.sqlite data/raw/gdelt/news_articles.jsonl ...

Texts and cache keys are the ones `Encoder.encode` uses, so the runner later finds every
article in the cache. Results are committed every `--commit-every` texts; rerunning skips
what is already cached, so an interrupted run resumes.
"""

import sqlite3
import time
from argparse import ArgumentParser
from collections.abc import Callable, Iterator, Sequence
from contextlib import closing
from multiprocessing import get_context
from pathlib import Path

from pydantic import ValidationError

from .contracts import Article
from .encoding import Embedding, Encoder, article_text, text_id


def unique_texts(files: Sequence[Path]) -> dict[str, str]:
    """Digest to text for every article; any invalid line stops the run."""
    texts: dict[str, str] = {}
    for file in files:
        with file.open("rb") as stream:
            for number, line in enumerate(stream, 1):
                try:
                    article = Article.model_validate_json(line)
                except ValidationError as error:
                    raise ValueError(f"{file}:{number}: invalid article: {error}") from error
                text = article_text(article)
                texts.setdefault(text_id(text), text)
    return texts


def batches(texts: Sequence[str], size: int) -> Iterator[list[str]]:
    for start in range(0, len(texts), size):
        yield list(texts[start : start + size])


worker: Encoder | None = None


def start_worker(path: Path, threads: int) -> None:
    global worker
    worker = Encoder(path, sqlite3.connect(":memory:"), threads)


def compute(batch: list[str]) -> list[Embedding]:
    assert worker is not None
    return worker.compute(batch)


def precompute(
    path: Path,
    cache: Path,
    files: Sequence[Path],
    batch_size: int = 16,
    threads: int = 0,
    workers: int = 1,
    commit_every: int = 4096,
    log: Callable[[str], None] = print,
) -> int:
    """Encode missing texts shortest first, so each batch pads little. Returns the count."""
    texts = unique_texts(files)
    with closing(sqlite3.connect(cache)) as conn:
        encoder = Encoder(path, conn, threads)
        if encoder.precomputed:
            raise ValueError(f"{path} holds precomputed embeddings; nothing to compute")
        done = encoder.cached_digests()
        todo = sorted((len(t), d) for d, t in texts.items() if d not in done)
        ordered = [texts[d] for _, d in todo]
        log(f"{len(texts)} unique texts, {len(texts) - len(todo)} cached, {len(todo)} to encode")
        context = get_context("spawn")
        pool = context.Pool(workers, start_worker, (path, threads)) if workers > 1 else None
        results = (
            pool.imap(compute, batches(ordered, batch_size))
            if pool
            else map(encoder.compute, batches(ordered, batch_size))
        )
        began, count, pending = time.monotonic(), 0, 0
        try:
            for items in results:
                for item in items:
                    encoder.save(item)
                count += len(items)
                pending += len(items)
                if pending >= commit_every or count == len(todo):
                    conn.commit()
                    pending = 0
                    rate = count / (time.monotonic() - began)
                    eta = (len(todo) - count) / rate / 3600
                    log(f"{count}/{len(todo)} encoded, {rate:.1f} texts/s, ETA {eta:.2f} h")
        finally:
            conn.commit()
            if pool:
                pool.terminate()
    return count


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("encoder", type=Path, help="local ONNX encoder directory")
    parser.add_argument("cache", type=Path, help="SQLite embedding cache")
    parser.add_argument("articles", type=Path, nargs="+", help="news_articles.jsonl files")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=0, help="ONNX intra-op threads")
    parser.add_argument("--workers", type=int, default=1, help="encoding processes")
    parser.add_argument("--commit-every", type=int, default=4096, help="texts per commit")
    args = parser.parse_args()
    count = precompute(
        args.encoder,
        args.cache,
        args.articles,
        batch_size=args.batch_size,
        threads=args.threads,
        workers=args.workers,
        commit_every=args.commit_every,
        log=lambda message: print(message, flush=True),
    )
    print(f"Encoded {count} texts into {args.cache}", flush=True)


if __name__ == "__main__":
    main()
