"""Precompute zero-shot beat and miss log-likelihoods for every event's prompts.

    HF_HOME=data/hf uv run --locked --extra encoder --extra llm python -m qepred.llmscore \
        data/archive/v0-2026-12-22d data/designs/v0_final.json \
        data/news-llm-forecast/scores.sqlite \
        --encoder data/models/encoder-v0 --cache data/embeddings.sqlite --device mps

Every event with a cutoff in the design range whose inputs pass the cohort's checks is
scored, holdout events included, so a later final run finds its inputs. Labels are never
built and no score is printed. Base-model log-likelihoods only: no sampling, so repeated
runs give the same values. Rerunning skips cached entries.
"""

import sqlite3
import time
from argparse import ArgumentParser
from collections import Counter
from collections.abc import Callable, Sequence
from contextlib import closing
from importlib import import_module
from pathlib import Path
from typing import Any, Protocol

from .archive import Archive
from .dataset import Design
from .encoding import Encoder
from .financials import Policy
from .llmprompt import LANGUAGE_MODEL, Request, ScoreCache, context_from_event, events, requests
from .timing import Excluded, cutoff

CONTEXT_TOKENS = 1024  # GPT-2 positions
END_OF_TEXT = 50256  # GPT-2 <|endoftext|>, used as the first token
# Files fetched from the pinned revision (weights as safetensors, never pickles).
FILES = ("config.json", "generation_config.json", "model.safetensors", "tokenizer.json")


class Scorer(Protocol):
    def score(
        self, prefix: str, stems: Sequence[tuple[str, Sequence[str]]]
    ) -> list[list[tuple[float, int]]]:
        """Log-likelihood and token count of each continuation given prefix + stem."""
        ...


class LanguageModel:
    """GPT-2 XL at the pinned revision, scored with a reused key-value cache."""

    def __init__(self, device: str = "cpu", threads: int = 4, dtype: str = "float16"):
        self.torch: Any = import_module("torch")
        self.torch.set_num_threads(threads)
        hub: Any = import_module("huggingface_hub")
        transformers: Any = import_module("transformers")
        tokenizers: Any = import_module("tokenizers")
        path = Path(
            hub.snapshot_download(
                LANGUAGE_MODEL.model,
                revision=LANGUAGE_MODEL.revision,
                allow_patterns=list(FILES),
                local_files_only=True,
            )
        )
        self.tokenizer = tokenizers.Tokenizer.from_file(str(path / "tokenizer.json"))
        self.device = device
        self.model = (
            transformers.AutoModelForCausalLM.from_pretrained(
                path, dtype=getattr(self.torch, dtype)
            )
            .to(device)
            .eval()
        )

    def ids(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False).ids)

    def forward(self, ids: list[int], cache: Any) -> Any:
        tensor = self.torch.tensor([ids], dtype=self.torch.long, device=self.device)
        return self.model(input_ids=tensor, cache=cache, use_cache=True)

    @staticmethod
    def truncate(cache: Any, length: int) -> None:
        """Drop cached positions beyond `length` (transformers 5 takes a negative count)."""
        extra = cache.get_seq_length() - length
        if extra:
            cache.crop(-extra)

    def score(
        self, prefix: str, stems: Sequence[tuple[str, Sequence[str]]]
    ) -> list[list[tuple[float, int]]]:
        torch = self.torch
        base = self.ids(prefix)
        results = []
        with torch.inference_mode():
            first = self.forward([END_OF_TEXT, *base], None)
            cache = first.cache
            start = cache.get_seq_length()
            for stem, continuations in stems:
                joint = self.ids(prefix + stem)
                if joint[: len(base)] != base or len(joint) == len(base):
                    raise ValueError(f"stem does not extend the prefix tokens: {stem!r}")
                out = self.forward(joint[len(base) :], cache)
                last = out.logits[0, -1:].float()
                middle = cache.get_seq_length()
                row = []
                for continuation in continuations:
                    full = self.ids(prefix + stem + continuation)
                    if full[: len(joint)] != joint or len(full) == len(joint):
                        raise ValueError(f"continuation does not extend the stem: {continuation!r}")
                    if len(full) + 1 > CONTEXT_TOKENS:
                        raise ValueError(
                            f"prompt exceeds {CONTEXT_TOKENS} tokens ({len(full) + 1})"
                        )
                    tokens = full[len(joint) :]
                    logits = last
                    if len(tokens) > 1:
                        more = self.forward(tokens[:-1], cache).logits[0].float()
                        logits = torch.cat([last, more])
                    logprobs = torch.log_softmax(logits, dim=-1)
                    picked = logprobs[torch.arange(len(tokens)), torch.tensor(tokens)]
                    row.append((float(picked.cpu().double().sum()), len(tokens)))
                    self.truncate(cache, middle)
                results.append(row)
                self.truncate(cache, start)
        return results


def grouped(items: Sequence[Request]) -> dict[str, dict[str, list[Request]]]:
    """Requests by prefix, then stem, keeping first-seen order."""
    groups: dict[str, dict[str, list[Request]]] = {}
    for r in items:
        bucket = groups.setdefault(r.prefix, {}).setdefault(r.stem, [])
        if r not in bucket:
            bucket.append(r)
    return groups


def precompute(
    db: Archive,
    encoder: Encoder,
    config: Design,
    cache: ScoreCache,
    scorer: Scorer,
    *,
    limit: int | None = None,
    log: Callable[[str], None] = print,
) -> Counter[str]:
    """Score every missing request for in-range events. Returns outcome counts, no scores."""
    policy = Policy(config.buffer_minutes, config.max_consensus_age_days)
    done = cache.digests()
    counts: Counter[str] = Counter()
    began = time.monotonic()
    building = 0.0  # seconds spent selecting articles and building prompts
    for event in events(db, config):
        if limit is not None and counts["scored events"] + counts["cached events"] >= limit:
            break
        if cache.model.training_data_end >= cutoff(event, config.buffer_minutes):
            counts["excluded: language model not available"] += 1
            continue
        start = time.monotonic()
        try:
            context = context_from_event(db, encoder, event, policy)
        except Excluded as error:
            counts[f"excluded: {error}"] += 1
            continue
        finally:
            building += time.monotonic() - start
        todo = [r for item in requests(context) for r in item[4:] if r.digest not in done]
        if not todo:
            counts["cached events"] += 1
            continue
        for prefix, stems in grouped(todo).items():
            order = list(stems.items())
            values = scorer.score(prefix, [(s, [r.continuation for r in rs]) for s, rs in order])
            for (_, rs), row in zip(order, values, strict=True):
                for r, (logprob, tokens) in zip(rs, row, strict=True):
                    cache.save(r.digest, logprob, tokens)
                    done.add(r.digest)
        cache.commit()
        counts["scored events"] += 1
        if counts["scored events"] % 10 == 0:
            rate = (time.monotonic() - began) / counts["scored events"]
            log(
                f"{counts['scored events']} events scored, {rate:.1f} s/event, "
                f"{building:.0f} s building prompts"
            )
    return counts


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("design", type=Path)
    parser.add_argument("scores", type=Path, help="SQLite log-likelihood cache to fill")
    parser.add_argument("--encoder", type=Path, required=True, help="encoder directory")
    parser.add_argument("--cache", type=Path, required=True, help="SQLite embedding cache")
    parser.add_argument("--device", default="cpu", help="torch device, e.g. cpu or mps")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--dtype", default="float16", help="weight dtype; float16 halves memory on a shared machine"
    )
    parser.add_argument("--limit", type=int, help="stop after this many events")
    args = parser.parse_args()
    config = Design.model_validate_json(args.design.read_bytes())
    db = Archive(args.archive)
    scorer = LanguageModel(args.device, args.threads, args.dtype)
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    cache = ScoreCache(args.scores)
    try:
        with closing(sqlite3.connect(args.cache)) as conn:
            encoder = Encoder(args.encoder, conn)
            counts = precompute(
                db,
                encoder,
                config,
                cache,
                scorer,
                limit=args.limit,
                log=lambda m: print(m, flush=True),
            )
    finally:
        cache.close()
    for name, count in sorted(counts.items()):
        print(f"{name}: {count}", flush=True)


if __name__ == "__main__":
    main()
