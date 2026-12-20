"""Event-relative thirds with canonical stories and explicit retrieval coverage."""

import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from difflib import SequenceMatcher
from statistics import fmean, median, pstdev

import numpy as np

from .archive import Archive, as_of
from .contracts import Article
from .encoding import Embedding, Encoder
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


def duplicate(story: Story, other: Story) -> bool:
    same_source = story.article.publisher == other.article.publisher
    if story.normalized and story.normalized == other.normalized:
        return True
    similarity = SequenceMatcher(None, story.normalized, other.normalized).ratio()
    if similarity < 0.65:
        return False
    a, b = story.encoding.vector, other.encoding.vector
    cosine = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return bool(cosine >= (0.95 if same_source else 0.9) and (similarity >= 0.82 or cosine >= 0.98))


def cluster(articles: list[Article], encoder: Encoder) -> list[Story]:
    stories: list[Story] = []
    for article in sorted(articles, key=lambda a: (a.published, a.source, a.source_id)):
        story = Story(
            article,
            encoder.encode(article),
            " ".join(re.findall(r"\w+", article.headline.casefold())),
        )
        for earlier in reversed(stories):
            if article.published - earlier.article.published > timedelta(hours=48):
                stories.append(story)
                break
            if duplicate(story, earlier):
                earlier.syndication_count += 1
                break
        else:
            stories.append(story)
    return stories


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
    articles: list[Article], start: datetime, end: datetime, encoder: Encoder
) -> tuple[Features, Pools, dict[str, int]]:
    stories = cluster(articles, encoder)
    values: Features = {"total_article_count": len(stories)}
    pools: Pools = {}
    syndication = {}
    for name in (*WINDOWS, "quarter"):
        selected = [
            s
            for s in stories
            if name == "quarter" or window(s.article.published, start, end) == name
        ]
        if selected:
            pools[name] = np.mean([s.encoding.vector for s in selected], axis=0).tolist()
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
