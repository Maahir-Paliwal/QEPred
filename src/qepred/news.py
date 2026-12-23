"""Event-relative thirds with canonical stories and explicit retrieval coverage."""

import re
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
from difflib import SequenceMatcher
from functools import cached_property
from statistics import fmean, median, pstdev

import numpy as np

from .archive import Archive, as_of
from .contracts import Article
from .encoding import Embedding, TextEncoder
from .financials import Evidence, Features
from .timing import Excluded

WINDOWS = ("early", "middle", "late")
type Pools = dict[str, list[float]]


@dataclass
class Story:
    article: Article
    encoding: Embedding
    normalized: str
    syndication_count: int = 1

    @cached_property
    def characters(self) -> dict[str, int]:
        return dict(Counter(self.normalized))


# Minimum normalized-headline similarity to merge, keyed by same publisher. A publisher
# does not syndicate to itself, so its near-repeats need a closer match.
TEXT_ONLY = {False: 0.9, True: 0.95}
WITH_EMBEDDING = {False: 0.65, True: 0.82}  # only with a calibrated embedding threshold
WINDOW = timedelta(hours=48)
# Relevance-weighted pools, stored beside the plain means under "<window>_weighted".
# Fixed in advance and never fitted: FinBERT |sentiment| plus a floor, so a neutral
# window still pools, with company-published sources (wire releases, 8-K items) tripled.
WEIGHTED = "_weighted"
OWN_SOURCES = frozenset({"prnewswire", "sec-8k"})
OWN_WEIGHT = 3.0
RELEVANCE_FLOOR = 0.05


def cosine(a: list[float], b: list[float]) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def may_reach(a: Story, b: Story, floor: float) -> bool:
    """False only if `SequenceMatcher(None, a, b).ratio()` is provably below `floor`.

    Matching blocks pair equal characters, so their total cannot exceed the shorter
    length or the shared character multiset (difflib's real_quick_ratio and quick_ratio).
    Both bounds use ratio's own 2.0 * matches / total arithmetic, so the pruning is exact.
    """
    total = len(a.normalized) + len(b.normalized)
    if not total:
        return True  # ratio() of two empty strings is 1.0
    if 2.0 * min(len(a.normalized), len(b.normalized)) / total < floor:
        return False
    shared = 0
    counts = b.characters.get
    for char, count in a.characters.items():
        other = counts(char)
        if other:
            shared += count if count < other else other
    return 2.0 * shared / total >= floor


def duplicate(story: Story, other: Story, threshold: float | None) -> bool:
    """Headline, publisher and, when calibrated for this encoder, embedding similarity.

    Raw cosine scales differ by encoder (ChronoBERT scores unrelated headlines ~0.97),
    so embeddings count only with an encoder-specific threshold. Timing is in `cluster`.
    """
    if story.normalized and story.normalized == other.normalized:
        return True
    same_source = story.article.publisher == other.article.publisher
    floor = TEXT_ONLY[same_source]
    if threshold is not None:
        floor = min(floor, WITH_EMBEDDING[same_source])
    if not may_reach(story, other, floor):
        return False
    similarity = SequenceMatcher(None, story.normalized, other.normalized).ratio()
    if similarity >= TEXT_ONLY[same_source]:
        return True
    return (
        threshold is not None
        and similarity >= WITH_EMBEDDING[same_source]
        and cosine(story.encoding.vector, other.encoding.vector) >= threshold
    )


def lowest_floor(threshold: float | None) -> float:
    """The smallest similarity at which `duplicate` can merge, over both publisher cases."""
    floors = [*TEXT_ONLY.values()]
    if threshold is not None:
        floors += WITH_EMBEDDING.values()
    return min(floors)


def cluster(articles: list[Article], encoder: TextEncoder) -> list[Story]:
    """Merge each article into the latest earlier story within 48 hours it duplicates.

    A vectorized shared-character bound, with slack, drops only stories that
    `duplicate` would reject on its own bound. The rest are checked in the same
    newest-first order, so the stories are unchanged.
    """
    threshold = encoder.info.duplicate_threshold
    floor = lowest_floor(threshold)
    ordered = sorted(articles, key=lambda a: (a.published, a.source, a.source_id))
    normalized = [" ".join(re.findall(r"\w+", a.headline.casefold())) for a in ordered]
    alphabet = {c: i for i, c in enumerate(sorted(set("".join(normalized))))}
    counts = np.zeros((len(ordered), len(alphabet)), dtype=np.int32)
    for row, text in enumerate(normalized):
        for char, count in Counter(text).items():
            counts[row, alphabet[char]] = count
    lengths = counts.sum(axis=1)
    stories: list[Story] = []
    rows = np.empty(len(ordered), dtype=np.intp)  # article row of each story
    times: list[datetime] = []  # nondecreasing publication time of each story
    for row, (article, text) in enumerate(zip(ordered, normalized, strict=True)):
        story = Story(article, encoder.encode(article), text)
        first = bisect_left(times, article.published - WINDOW)
        candidates = rows[first : len(stories)]
        shared = np.minimum(counts[candidates], counts[row]).sum(axis=1)
        possible = 2.0 * shared + 1e-9 >= floor * (lengths[candidates] + lengths[row])
        for index in reversed(np.flatnonzero(possible).tolist()):
            earlier = stories[first + index]
            if duplicate(story, earlier, threshold):
                earlier.syndication_count += 1
                break
        else:
            rows[len(stories)] = row
            stories.append(story)
            times.append(article.published)
    return stories


def relevance(story: Story) -> float:
    factor = OWN_WEIGHT if story.article.source in OWN_SOURCES else 1.0
    return factor * (abs(story.encoding.sentiment) + RELEVANCE_FLOOR)


def articles_as_of(db: Archive, company: str, start: datetime, evidence: Evidence) -> list[Article]:
    at = evidence.at
    requests = [r for r in db.retrievals[company] if r.start == start and r.end == at]
    if len(requests) != 1:
        raise Excluded("missing or ambiguous news coverage")
    request = requests[0]
    if request.error:
        raise Excluded(f"news retrieval failed: {request.error}")
    versions: dict[tuple[str, str], list[Article]] = {}
    for a in db.articles[company]:
        if start <= a.published <= at:
            versions.setdefault((a.source, a.source_id), []).append(a)
    articles = []
    for rows in versions.values():
        article = as_of(rows, at)
        if article is None:
            raise Excluded("news metadata unavailable at cutoff")
        evidence.add("news", article)
        articles.append(article)
    if len(articles) != request.article_count:
        raise Excluded("news retrieval count mismatch")
    return articles


def window(published: datetime, start: datetime, end: datetime) -> str:
    if not start <= published <= end or end <= start:
        raise ValueError("outside news interval")
    return WINDOWS[min(2, (3 * (published - start)) // (end - start))]


def news_features(
    articles: list[Article], start: datetime, end: datetime, encoder: TextEncoder
) -> tuple[Features, Pools, dict[str, int]]:
    stories = cluster(articles, encoder)
    values: Features = {"total_article_count": len(stories)}
    pools: Pools = {}
    syndication = {}
    vectors = np.asarray([s.encoding.vector for s in stories])  # converted once, then indexed
    for name in (*WINDOWS, "quarter"):
        indices = [
            i
            for i, s in enumerate(stories)
            if name == "quarter" or window(s.article.published, start, end) == name
        ]
        selected = [stories[i] for i in indices]
        if selected:
            pools[name] = np.mean(vectors[indices], axis=0).tolist()
            if name != "quarter":
                weights = np.array([relevance(s) for s in selected])
                pools[name + WEIGHTED] = (weights @ vectors[indices] / weights.sum()).tolist()
        if name == "quarter":
            continue
        sentiments = [s.encoding.sentiment for s in selected]
        for s in selected:
            syndication[f"{s.article.source}/{s.article.source_id}"] = s.syndication_count
        stats: Features = {
            "article_count": len(selected),
            "unique_event_count": len(selected),
            "syndication_count": sum(s.syndication_count for s in selected),
            "mean_sentiment": fmean(sentiments) if sentiments else None,
            "median_sentiment": median(sentiments) if sentiments else None,
            "sentiment_std": pstdev(sentiments) if sentiments else None,
            "max_positive_sentiment": max((v for v in sentiments if v > 0), default=None),
            "max_negative_sentiment": min((v for v in sentiments if v < 0), default=None),
        }
        values.update({f"{name}_{key}": v for key, v in stats.items()})
    return values, pools, syndication
