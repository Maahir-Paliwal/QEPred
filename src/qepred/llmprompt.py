"""Point-in-time prompts for zero-shot surprise scoring, and their log-likelihood cache.

A frozen base language model reads the consensus, last quarter's surprise and the
event's own headlines, and we compare the likelihood of a beat and a miss continuation.
This module builds the prompts and stores log-likelihoods; it needs no language model.
`llmscore` runs the model and `llmforecast` fits the surprise scale.
"""

import hashlib
import json
import sqlite3
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

from .archive import Archive
from .contracts import Article, Event
from .dataset import Design, Observation
from .encoding import Embedding, Encoder, EncoderInfo, Encodings, ModelInfo, TextEncoder
from .financials import TARGETS, Evidence, Policy, Target, estimate, fundamentals, history
from .news import WINDOWS, articles_as_of, cluster, window
from .timing import Excluded, cutoff

# The base model. Its card (github.com/openai/gpt-2, model_card.md) gives "Model date:
# February 2019, trained on data that cuts off at the end of 2017"; WebText excludes links
# created after Dec 2017 (Radford et al. 2019, §2.2). Page text was fetched before
# training, so the gate uses the end of the model's February 2019 date, a conservative
# bound that still precedes the first training cutoff (2019-09-22).
LANGUAGE_MODEL = ModelInfo(
    model="openai-community/gpt2-xl",
    revision="15ea56dee5df4983c59b2538573817e1667135e2",
    license="Modified MIT (github.com/openai/gpt-2/blob/master/LICENSE)",
    training_data_end=datetime.fromisoformat("2019-02-28T23:59:59Z"),
    released_at=datetime.fromisoformat("2019-11-05T00:00:00Z"),
)
PROMPT_VERSION = "llm-forecast-v1"

type Variant = Literal["full", "no_news", "no_early"]
VARIANTS: tuple[Variant, ...] = ("full", "no_news", "no_early")
VARIANT_WINDOWS: dict[Variant, tuple[str, ...]] = {
    "full": WINDOWS,
    "no_news": (),
    "no_early": ("middle", "late"),
}

# Headline selection, fixed before any run. Company releases and 8-K item titles come
# first (latest first), then GDELT stories by syndication count, then recency.
OWN_SOURCES = {"prnewswire": "company release", "sec-8k": "SEC 8-K"}
MAX_HEADLINES = 24
OWN_SLOTS = 8
HEADLINE_CHARACTERS = 150  # per headline, cut at a word boundary
NEWS_CHARACTERS = 2400  # all headlines together; about 600-800 GPT-2 tokens

# Answer stems and verbaliser pairs (positive, negative), chosen on training rows only.
# Every prefix ends in one newline and every stem starts with a letter, so the tokens of
# the prefix are a prefix of the tokens of prefix + stem (GPT-2 merges runs of newlines).
type Pair = tuple[str, str]
STEMS: dict[str, dict[Target, str]] = {
    "report": {
        "eps": "When {name} reported its results for the quarter, earnings per share came in",
        "revenue": "When {name} reported its results for the quarter, revenue came in",
    },
    "headline": {
        "eps": "Headline: {name}",
        "revenue": "Headline: {name}",
    },
}
VERBALISERS: dict[str, dict[Target, list[Pair]]] = {
    "report": {
        target: [
            (" above expectations", " below expectations"),
            (" ahead of estimates", " short of estimates"),
            (" better than expected", " worse than expected"),
        ]
        for target in TARGETS
    },
    "headline": {
        "eps": [
            (" beats earnings estimates", " misses earnings estimates"),
            (" tops profit forecasts", " misses profit forecasts"),
            (" earnings beat expectations", " earnings miss expectations"),
        ],
        "revenue": [
            (" beats revenue estimates", " misses revenue estimates"),
            (" tops sales forecasts", " misses sales forecasts"),
            (" revenue beats expectations", " revenue misses expectations"),
        ],
    },
}
DESIGNS = tuple(STEMS)

# Display names for the preliminary universe; other tickers are shown as themselves.
NAMES = {
    "AAPL": "Apple",
    "AMZN": "Amazon",
    "BA": "Boeing",
    "CAT": "Caterpillar",
    "COST": "Costco",
    "CSCO": "Cisco",
    "CVX": "Chevron",
    "DIS": "Disney",
    "GOOGL": "Alphabet",
    "HD": "Home Depot",
    "HON": "Honeywell",
    "INTC": "Intel",
    "JNJ": "Johnson & Johnson",
    "KO": "Coca-Cola",
    "LLY": "Eli Lilly",
    "MCD": "McDonald's",
    "MRK": "Merck",
    "MSFT": "Microsoft",
    "NFLX": "Netflix",
    "NKE": "Nike",
    "NVDA": "Nvidia",
    "PEP": "PepsiCo",
    "PFE": "Pfizer",
    "PG": "Procter & Gamble",
    "SBUX": "Starbucks",
    "UNH": "UnitedHealth",
    "UNP": "Union Pacific",
    "VZ": "Verizon",
    "WMT": "Walmart",
    "XOM": "Exxon Mobil",
}


@dataclass(frozen=True)
class Headline:
    published: datetime
    text: str
    label: str | None  # source label for company-own items, None for GDELT
    syndication: int
    source_id: str


@dataclass(frozen=True)
class Context:
    """Everything a prompt shows. Built only from fields available at the cutoff."""

    ticker: str
    fiscal_year: int
    fiscal_quarter: int
    at: datetime
    consensus_eps: float
    consensus_revenue: float
    previous_eps_surprise: float
    previous_revenue_surprise: float
    headlines: dict[Variant, tuple[Headline, ...]]

    @property
    def name(self) -> str:
        return NAMES.get(self.ticker, self.ticker)


@dataclass(frozen=True)
class Request:
    """One continuation whose log-likelihood given `prefix + stem` is cached."""

    prefix: str
    stem: str
    continuation: str

    @property
    def digest(self) -> str:
        text = json.dumps([self.prefix, self.stem, self.continuation])
        return hashlib.sha256(text.encode()).hexdigest()


def shorten(text: str, limit: int = HEADLINE_CHARACTERS) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:-") + "..."


def priority(headline: Headline) -> tuple[int, float, float, str]:
    own = headline.label is not None
    return (
        0 if own else 1,
        -headline.syndication,
        -headline.published.timestamp(),
        headline.source_id,
    )


def select(headlines: Sequence[Headline]) -> tuple[Headline, ...]:
    """Fixed rule: up to OWN_SLOTS company items (latest first), then the most syndicated
    GDELT stories, within MAX_HEADLINES and NEWS_CHARACTERS, shown in time order."""
    own = sorted(
        (h for h in headlines if h.label is not None),
        key=lambda h: (-h.published.timestamp(), h.source_id),
    )[:OWN_SLOTS]
    rest = sorted((h for h in headlines if h.label is None), key=priority)
    chosen: list[Headline] = []
    used = 0
    for h in [*own, *rest]:
        size = len(line(h)) + 1
        if len(chosen) >= MAX_HEADLINES or used + size > NEWS_CHARACTERS:
            continue
        chosen.append(h)
        used += size
    return tuple(sorted(chosen, key=lambda h: (h.published, h.source_id)))


class TextOnly:
    """Stands in for the encoder when duplicate detection ignores embeddings.

    `news.duplicate` reads embeddings only with a calibrated `duplicate_threshold`;
    without one, the stories are the same and no vectors need to be read.
    """

    PLACEHOLDER = Embedding(text_sha256="0" * 64, vector=[1.0], sentiment=0.0)

    def __init__(self, info: EncoderInfo):
        if info.duplicate_threshold is not None:
            raise ValueError("embeddings are needed for duplicate detection")
        self.info = info

    def encode(self, article: Article) -> Embedding:
        return self.PLACEHOLDER


def clustering(encoder: Encoder, articles: list[Article]) -> TextEncoder:
    if encoder.info.duplicate_threshold is None:
        return TextOnly(encoder.info)
    return Encodings(encoder, articles)


def headlines(articles: list[Article], encodings: TextEncoder) -> list[Headline]:
    """Canonical stories (the clustering `news.py` uses) with their syndication counts."""
    return [
        Headline(
            s.article.published,
            shorten(s.article.headline),
            OWN_SOURCES.get(s.article.source),
            s.syndication_count,
            f"{s.article.source}/{s.article.source_id}",
        )
        for s in cluster(articles, encodings)
        if s.article.headline.strip()
    ]


def variant_headlines(
    articles: list[Article], previous: datetime, at: datetime, encodings: TextEncoder
) -> dict[Variant, tuple[Headline, ...]]:
    """Restricted variants are reclustered on their own articles, as `dataset` does."""
    result: dict[Variant, tuple[Headline, ...]] = {}
    for variant, windows in VARIANT_WINDOWS.items():
        allowed = [a for a in articles if window(a.published, previous, at) in windows]
        result[variant] = select(headlines(allowed, encodings)) if allowed else ()
    return result


def previous_release(db: Archive, event: Event) -> datetime:
    """The prior quarter's release, where `financials.history` starts the news interval."""
    prior = db.events.get((event.company, event.key[1] - 1))
    if prior is None or prior.earnings_timestamp is None:
        raise Excluded("required previous surprise: missing prior actual")
    return prior.earnings_timestamp


def surprise(values: dict[str, float | None], target: Target) -> float:
    value = values[f"previous_{target}_surprise"]
    if value is None:
        raise ValueError(f"previous {target} surprise is required")
    return value


def context_from_row(db: Archive, encoder: Encoder, row: Observation) -> Context:
    """The prompt inputs of a built observation; articles are reselected from the archive."""
    previous = previous_release(db, row.event)
    articles = articles_as_of(db, row.event.company, previous, Evidence(row.at))
    surprises = row.groups["surprises"]
    return Context(
        row.company.ticker,
        row.event.fiscal_year,
        row.event.fiscal_quarter,
        row.at,
        row.consensus("eps"),
        row.consensus("revenue"),
        surprise(surprises, "eps"),
        surprise(surprises, "revenue"),
        variant_headlines(articles, previous, row.at, clustering(encoder, articles)),
    )


def context_from_event(db: Archive, encoder: Encoder, event: Event, policy: Policy) -> Context:
    """Prompt inputs for an archive event without building its label.

    Applies the cohort's input checks (consensus, financials, surprise history and news
    coverage) but never reads the event's actual EPS or revenue, so it is safe for
    holdout events. The runner rebuilds the same context from the observation and fails
    if the prompt text differs.
    """
    at = cutoff(event, policy.buffer_minutes)
    evidence = Evidence(at)
    consensus = estimate(db, event, at, policy)
    assert consensus.eps is not None and consensus.revenue is not None
    fundamentals(db, event, evidence)
    surprises, previous = history(db, event, evidence, policy)
    articles = articles_as_of(db, event.company, previous, evidence)
    return Context(
        db.companies[event.company].ticker,
        event.fiscal_year,
        event.fiscal_quarter,
        at,
        consensus.eps,
        consensus.revenue,
        surprise(surprises, "eps"),
        surprise(surprises, "revenue"),
        variant_headlines(articles, previous, at, clustering(encoder, articles)),
    )


def money(value: float) -> str:
    sign = "-" if value < 0 else ""
    value = abs(value)
    if value >= 1e9:
        return f"{sign}${value / 1e9:.2f} billion"
    return f"{sign}${value / 1e6:.0f} million"


def line(h: Headline) -> str:
    date = f"{h.published:%b} {h.published.day}, {h.published.year}"
    return f"- {date}: {h.text}" + (f" ({h.label})" if h.label else "")


def prefix(context: Context, variant: Variant) -> str:
    name = context.name
    eps, revenue = context.previous_eps_surprise, context.previous_revenue_surprise
    eps_word = "beat" if eps > 0 else "missed" if eps < 0 else "matched"
    eps_gap = f" by ${abs(eps):.2f} per share" if eps else ""
    revenue_word = "above" if revenue > 0 else "below" if revenue < 0 else "in line with"
    revenue_gap = f"{abs(revenue) * 100:.1f}% " if revenue else ""
    text = (
        f"{name} ({context.ticker}) earnings preview: fiscal {context.fiscal_year} "
        f"quarter {context.fiscal_quarter}\n\n"
        f"Wall Street analysts expect {name} to report earnings of "
        f"{'-' if context.consensus_eps < 0 else ''}${abs(context.consensus_eps):.2f} per "
        f"share on revenue of {money(context.consensus_revenue)} for the quarter. "
        f"Last quarter, {name} {eps_word} the consensus earnings estimate{eps_gap}, and "
        f"revenue came in {revenue_gap}{revenue_word} the consensus estimate.\n"
    )
    news = context.headlines[variant]
    if variant != "no_news":
        text += f"\nRecent news about {name}:\n"
        text += "\n".join(line(h) for h in news) + "\n" if news else "- (no news)\n"
    return text


def requests(context: Context) -> Iterator[tuple[Variant, str, Target, int, Request, Request]]:
    """Every (variant, design, target, pair) with its positive and negative request."""
    for variant in VARIANTS:
        text = prefix(context, variant)
        for design in DESIGNS:
            for target in TARGETS:
                stem = STEMS[design][target].format(name=context.name)
                for i, (good, bad) in enumerate(VERBALISERS[design][target]):
                    yield (
                        variant,
                        design,
                        target,
                        i,
                        Request(text, stem, good),
                        Request(text, stem, bad),
                    )


def key(variant: str, design: str, target: Target, pair: int | None = None) -> str:
    return f"{variant}/{design}/{target}" + ("" if pair is None else f"/{pair}")


class ScoreCache:
    """Continuation log-likelihoods keyed by model, revision, prompt version and text hash."""

    def __init__(self, path: Path, model: ModelInfo | None = None):
        self.path = path
        self.model = model or LANGUAGE_MODEL
        self.db = sqlite3.connect(path)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS logprobs (model TEXT, revision TEXT, prompt_version "
            "TEXT, digest TEXT, logprob REAL, tokens INTEGER, "
            "PRIMARY KEY(model, revision, prompt_version, digest))"
        )
        self.db.execute("CREATE TABLE IF NOT EXISTS meta (name TEXT PRIMARY KEY, value TEXT)")
        self.identity = (self.model.model, self.model.revision, PROMPT_VERSION)

    def scorer(self) -> dict[str, str] | None:
        row = self.db.execute("SELECT value FROM meta WHERE name='scorer'").fetchone()
        return None if row is None else dict(json.loads(row[0]))

    def claim(self, description: dict[str, str]) -> None:
        """Record how entries are computed; refuse to mix scorers in one cache."""
        known = self.scorer()
        if known is not None and known != description:
            raise ValueError(f"cache was filled by scorer {known}, not {description}")
        text = json.dumps(description, sort_keys=True)
        self.db.execute("INSERT OR REPLACE INTO meta VALUES('scorer', ?)", (text,))
        self.db.commit()

    def close(self) -> None:
        self.db.close()

    def digests(self) -> set[str]:
        query = "SELECT digest FROM logprobs WHERE model=? AND revision=? AND prompt_version=?"
        return {d for (d,) in self.db.execute(query, self.identity)}

    def save(self, digest: str, logprob: float, tokens: int) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO logprobs VALUES(?,?,?,?,?,?)",
            (*self.identity, digest, logprob, tokens),
        )

    def commit(self) -> None:
        self.db.commit()

    def lookup(self, request: Request) -> float:
        row = self.db.execute(
            "SELECT logprob FROM logprobs WHERE model=? AND revision=? AND prompt_version=? "
            "AND digest=?",
            (*self.identity, request.digest),
        ).fetchone()
        if row is None:
            raise KeyError(
                f"no cached log-likelihood for {request.digest} ({self.model.model} "
                f"{self.model.revision}, {PROMPT_VERSION}); run qepred.llmscore first"
            )
        return float(row[0])

    def summary(self) -> dict[str, object]:
        query = "SELECT COUNT(*) FROM logprobs WHERE model=? AND revision=? AND prompt_version=?"
        (count,) = self.db.execute(query, self.identity).fetchone()
        return dict(
            path=str(self.path),
            model=self.model.model_dump(mode="json"),
            prompt_version=PROMPT_VERSION,
            scorer=self.scorer(),
            entries=int(count),
        )


def scores(context: Context, cache: ScoreCache) -> dict[str, float]:
    """Mean and per-pair log P(beat) - log P(miss). A missing entry raises KeyError."""
    pairs: dict[str, list[float]] = {}
    result: dict[str, float] = {}
    for variant, design, target, i, good, bad in requests(context):
        value = cache.lookup(good) - cache.lookup(bad)
        result[key(variant, design, target, i)] = value
        pairs.setdefault(key(variant, design, target), []).append(value)
    for name, values in pairs.items():
        result[name] = sum(values) / len(values)
    return result


def attach(db: Archive, encoder: Encoder, rows: list[Observation], cache: ScoreCache) -> None:
    """Store each row's scores in `row.forecasts`; any missing prompt fails the run."""
    for row in rows:
        if cache.model.training_data_end >= row.at:
            raise ValueError(f"{row.event.key}: language model not available at the cutoff")
        row.forecasts = scores(context_from_row(db, encoder, row), cache)


def events(db: Archive, config: Design) -> Iterator[Event]:
    """Archive events with cutoffs in the design range, in cutoff order."""
    dated = []
    for event in db.events.values():
        try:
            at = cutoff(event, config.buffer_minutes)
        except Excluded:
            continue
        if config.train_start <= at < config.end:
            dated.append((at, event.key, event))
    for _, _, event in sorted(dated):
        yield event
