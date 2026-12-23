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
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from .archive import Archive
from .dataset import Design
from .encoding import Encoder
from .financials import Policy
from .llmprompt import LANGUAGE_MODEL, Request, ScoreCache, context_from_event, events, requests
from .timing import Excluded, cutoff

CONTEXT_TOKENS = 1024  # GPT-2 positions
METHOD = "tree-mask-v1"  # one forward pass per prefix with branch-restricted attention
END_OF_TEXT = 50256  # GPT-2 <|endoftext|>, used as the first token
# Files fetched from the pinned revision (weights as safetensors, never pickles).
FILES = ("config.json", "generation_config.json", "model.safetensors", "tokenizer.json")


class Scorer(Protocol):
    description: dict[str, str]  # device, dtype and method, recorded in the cache

    def score(
        self, prefix: str, stems: Sequence[tuple[str, Sequence[str]]]
    ) -> list[list[tuple[float, int]]]:
        """Log-likelihood and token count of each continuation given prefix + stem."""
        ...


@dataclass
class Tree:
    """One forward pass scoring every stem and continuation after a shared prefix.

    Branches reuse positions after the prefix and attend only to the prefix and their own
    earlier tokens, so each continuation is scored exactly as if it followed its stem
    alone. `targets[i][j]` lists (row whose logits predict the token, token) pairs.
    """

    ids: list[int]
    positions: list[int]
    allowed: npt.NDArray[np.bool_]
    targets: list[list[list[tuple[int, int]]]]


def tree(base: Sequence[int], stems: Sequence[tuple[list[int], list[list[int]]]]) -> Tree:
    ids, positions, ancestors = [END_OF_TEXT, *base], list(range(len(base) + 1)), []
    shared = list(range(len(ids)))
    for i in shared:
        ancestors.append(shared[: i + 1])
    targets: list[list[list[tuple[int, int]]]] = []
    for stem, continuations in stems:
        if not stem or any(not c for c in continuations):
            raise ValueError("empty stem or continuation")
        path = list(shared)
        for token in stem:
            path.append(len(ids))
            ancestors.append(list(path))
            ids.append(token)
            positions.append(len(path) - 1)
        stem_path, row = list(path), []
        for continuation in continuations:
            branch, pairs = list(stem_path), []
            for k, token in enumerate(continuation):
                pairs.append((branch[-1], token))
                if k < len(continuation) - 1:  # the last token is predicted, never input
                    branch.append(len(ids))
                    ancestors.append(list(branch))
                    ids.append(token)
                    positions.append(len(branch) - 1)
            row.append(pairs)
        targets.append(row)
    if max(positions) + 2 > CONTEXT_TOKENS:
        raise ValueError(f"prompt exceeds {CONTEXT_TOKENS} tokens ({max(positions) + 2})")
    allowed = np.zeros((len(ids), len(ids)), dtype=bool)
    for query, keys in enumerate(ancestors):
        allowed[query, keys] = True
    return Tree(ids, positions, allowed, targets)


class LanguageModel:
    """GPT-2 XL at the pinned revision; one tree-masked forward pass per prefix."""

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
        self.dtype = getattr(self.torch, dtype)
        self.model = (
            transformers.AutoModelForCausalLM.from_pretrained(path, dtype=self.dtype)
            .to(device)
            .eval()
        )
        self.description = dict(device=device, dtype=dtype, method=METHOD)

    def ids(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False).ids)

    def extension(self, head: str, tail: str) -> list[int]:
        """Tokens that `tail` adds to `head`; tokenizing the joint text must extend `head`."""
        first, joint = self.ids(head), self.ids(head + tail)
        if joint[: len(first)] != first or len(joint) == len(first):
            raise ValueError(f"{tail!r} does not extend the tokens of the text before it")
        return joint[len(first) :]

    def score(
        self, prefix: str, stems: Sequence[tuple[str, Sequence[str]]]
    ) -> list[list[tuple[float, int]]]:
        torch = self.torch
        layout = tree(
            self.ids(prefix),
            [
                (
                    self.extension(prefix, stem),
                    [self.extension(prefix + stem, c) for c in continuations],
                )
                for stem, continuations in stems
            ],
        )
        mask = torch.zeros(layout.allowed.shape, dtype=self.dtype)
        mask[~torch.from_numpy(layout.allowed)] = torch.finfo(self.dtype).min
        with torch.inference_mode():
            logits = self.model(
                input_ids=torch.tensor([layout.ids], device=self.device),
                position_ids=torch.tensor([layout.positions], device=self.device),
                attention_mask=mask[None, None].to(self.device),
                use_cache=False,
            ).logits[0]
            pairs = [p for row in layout.targets for c in row for p in c]
            rows = torch.tensor([r for r, _ in pairs], device=self.device)
            tokens = torch.tensor([t for _, t in pairs], device=self.device)
            picked = torch.log_softmax(logits[rows].float(), dim=-1)
            values = picked[torch.arange(len(pairs), device=self.device), tokens].cpu().double()
        results, offset = [], 0
        for row in layout.targets:
            scored = []
            for c in row:
                scored.append((float(values[offset : offset + len(c)].sum()), len(c)))
                offset += len(c)
            results.append(scored)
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
    cache.claim(scorer.description)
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
