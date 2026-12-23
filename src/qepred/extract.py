"""Interpretable earnings signals extracted from news by a point-in-time language model.

Each relevant canonical story gets probabilities over a fixed taxonomy, scored once by
`qepred.extract_scoring` and stored in an SQLite cache. This module holds the taxonomy,
the prompt, the relevance prefilter, the cache reader and the event-level aggregation.
It needs no language-model dependency, so the runner reads the cache without torch.
"""

import hashlib
import json
import re
import sqlite3
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from .archive import Archive
from .contracts import Article
from .dataset import Design, News, Observation
from .encoding import Embedding, EncoderInfo, ModelInfo, article_text, text_id
from .financials import Evidence, Features, Policy, history
from .news import WINDOWS, articles_as_of, cluster, window

# Signal name, single-token verbaliser (with its leading space) and polarity.
TAXONOMY: tuple[tuple[str, str, int], ...] = (
    ("guidance_up", " raised", 1),
    ("guidance_down", " warning", -1),
    ("demand_strong", " growth", 1),
    ("demand_weak", " slump", -1),
    ("cost_pressure", " costs", -1),
    ("legal_regulatory", " lawsuit", -1),
    ("deal", " merger", 0),
    ("management_change", " executive", 0),
    ("analyst_upgrade", " upgrade", 1),
    ("analyst_downgrade", " downgrade", -1),
    ("other", " other", 0),
)
SIGNALS = tuple(name for name, _, _ in TAXONOMY)
SCORED = SIGNALS[:-1]  # "other" is the complement of the shares, so it is not a feature
POLARITY = np.array([p for _, _, p in TAXONOMY], dtype=float)

PROMPT_VERSION = "extract-v1"
# Written for this project with fictional companies, so no example comes from any period.
INSTRUCTIONS = (
    "Classify each business news headline by its main earnings signal.\n"
    "Signals: raised (guidance or outlook raised, results ahead of plan), warning "
    "(guidance cut or profit warning), growth (strong demand or sales), slump (weak "
    "demand or sales), costs (rising costs or margin pressure), lawsuit (litigation, "
    "regulators, fines or recalls), merger (acquisition, merger or divestiture), "
    "executive (management change), upgrade (analyst upgrade), downgrade (analyst "
    "downgrade), other (none of these).\n\n"
)
EXAMPLES: tuple[tuple[str, str], ...] = (
    ("Acme Corp raises full-year profit forecast after strong quarter", "raised"),
    ("Globex shares sink after company cuts annual sales outlook", "warning"),
    ("Initech sees record orders as customers rush to upgrade servers", "growth"),
    ("Northwind sales fall as shoppers pull back on spending", "slump"),
    ("Contoso says higher freight and labor costs will squeeze margins", "costs"),
    ("Regulators open antitrust probe into Umbrella Industries", "lawsuit"),
    ("Hooli agrees to buy software maker Pied Piper for $2 billion", "merger"),
    ("Vandelay chief executive steps down; finance chief named interim CEO", "executive"),
    ("Analyst upgrades Stark Industries to buy, lifts price target", "upgrade"),
    ("Wayne Enterprises downgraded to underweight at major bank", "downgrade"),
    ("Acme opens new flagship store in downtown Chicago", "other"),
    ("Globex expects quarterly earnings above its prior guidance", "raised"),
    ("Initech warns of weaker results, blaming soft demand in Europe", "warning"),
    ("Strong holiday demand lifts Northwind same-store sales", "growth"),
    ("Contoso shipments drop as orders dry up", "slump"),
    ("Rising chip prices weigh on Umbrella Industries' profit margins", "costs"),
    ("Hooli to pay $300 million to settle shareholder lawsuit", "lawsuit"),
    ("Pied Piper sells its consumer unit to private equity firm", "merger"),
    ("Vandelay names new chief financial officer", "executive"),
    ("Broker raises Stark Industries rating to outperform", "upgrade"),
    ("Wayne Enterprises cut to sell by analysts on valuation", "downgrade"),
    ("Acme sponsors local marathon for the tenth year", "other"),
)
CONTENT_FREE = ("N/A", "", "[MASK]")  # contextual calibration inputs (Zhao et al., 2021)
MAX_TEXT_TOKENS = 80


def prompt_prefix() -> str:
    shots = "".join(f"Headline: {text}\nSignal: {label}\n\n" for text, label in EXAMPLES)
    return INSTRUCTIONS + shots + "Headline:"


def article_prompt_text(text: str) -> str:
    """The scored text on one line: the headline, then any summary."""
    return " ".join(text.split())


# Company-own sources are always scored. GDELT headlines are scored only if they match
# this fixed keyword list, which covers the taxonomy and the earnings vocabulary.
OWN_SOURCES = frozenset({"prnewswire", "sec-8k"})
KEYWORDS = re.compile(
    r"\b(guidance|outlook|forecasts?|raises|raised|lifts|cuts|lowers|lowered|slash(es|ed)?|"
    r"trims|warns?|warning|reaffirm\w*|beats?|miss(es|ed)?|tops estimates|upgrade[sd]?|"
    r"downgrade[sd]?|price target|outperform|underperform|demand|sales|revenue|profits?|"
    r"margins?|costs?|inflation|tariffs?|shortages?|layoffs?|job cuts|"
    r"lawsuits?|sues|sued|settle[sd]?|settlement|probe|investigation|antitrust|recall\w*|"
    r"fined|penalty|acquir(e|es|ed|ing)|acquisition|merger|takeover|buyout|divest\w*|"
    r"spin-?off|steps down|step down|resign\w*|appoint\w*|successor|ousted|names new|"
    r"new (ceo|cfo|chief))\b",
    re.IGNORECASE,
)
PREFILTER_VERSION = "own-sources+keywords-v2"


def relevant(article: Article) -> bool:
    return article.source in OWN_SOURCES or bool(KEYWORDS.search(article.headline))


class ExtractInfo(ModelInfo):
    """The scoring model's provenance. Only `training_data_end` gates events."""


def method_identity(model: ExtractInfo, dtype: str, device: str, calibration: str) -> str:
    """Cache key over the model revision, prompt, verbalisers, calibration and numerics."""
    payload = dict(
        model=model.model_dump(mode="json"),
        prompt_version=PROMPT_VERSION,
        prompt=prompt_prefix(),
        verbalisers=[v for _, v, _ in TAXONOMY],
        content_free=list(CONTENT_FREE),
        calibration=calibration,
        max_text_tokens=MAX_TEXT_TOKENS,
        dtype=dtype,
        device=device,
    )
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


SCHEMA = (
    "CREATE TABLE IF NOT EXISTS methods (identity TEXT PRIMARY KEY, description TEXT)",
    "CREATE TABLE IF NOT EXISTS article_signals "
    "(identity TEXT, digest TEXT, probabilities BLOB, PRIMARY KEY(identity, digest))",
)
LOOKUP_BATCH = 500


def connect(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    for statement in SCHEMA:
        conn.execute(statement)
    return conn


def encode_probabilities(values: Sequence[float]) -> bytes:
    p = np.asarray(values, dtype="<f8")
    if p.shape != (len(TAXONOMY),) or not np.all(np.isfinite(p)) or abs(p.sum() - 1) > 1e-6:
        raise ValueError("signal probabilities must be finite and sum to one")
    return p.tobytes()


def save_method(conn: sqlite3.Connection, identity: str, description: dict[str, Any]) -> None:
    conn.execute("INSERT OR IGNORE INTO methods VALUES(?,?)", (identity, json.dumps(description)))


def save_signals(
    conn: sqlite3.Connection, identity: str, items: Iterable[tuple[str, Sequence[float]]]
) -> None:
    conn.executemany(
        "INSERT OR REPLACE INTO article_signals VALUES(?,?,?)",
        [(identity, digest, encode_probabilities(p)) for digest, p in items],
    )


@dataclass
class ExtractCache:
    """Read-only view of one scoring method's cached signal probabilities."""

    path: Path
    identity: str
    description: dict[str, Any]
    table: dict[str, tuple[float, ...]]

    @property
    def model(self) -> ExtractInfo:
        return ExtractInfo.model_validate_json(json.dumps(self.description["model"]))

    def probabilities(self, texts: Iterable[str]) -> dict[str, tuple[float, ...]]:
        """Probabilities keyed by text digest. A missing entry fails loudly."""
        found = {}
        for text in texts:
            key = text_id(text)
            if key not in self.table:
                raise KeyError(f"no extracted signals for digest {key} under {self.identity}")
            found[key] = self.table[key]
        return found

    def manifest(self) -> dict[str, object]:
        return dict(path=str(self.path), identity=self.identity, entries=len(self.table))


def open_cache(path: Path) -> ExtractCache:
    """Load the cache's single scoring method; several methods in one file are refused."""
    if not path.exists():
        raise FileNotFoundError(path)
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as conn:
        methods = conn.execute("SELECT identity, description FROM methods").fetchall()
        if len(methods) != 1:
            raise ValueError(f"{path}: expected one scoring method, found {len(methods)}")
        identity, description = methods[0]
        rows = conn.execute(
            "SELECT digest, probabilities FROM article_signals WHERE identity=?", (identity,)
        ).fetchall()
    table = {d: tuple(np.frombuffer(b, dtype="<f8").tolist()) for d, b in rows}
    return ExtractCache(path, identity, json.loads(description), table)


class HeadlineOnly:
    """Clusters stories as `news.cluster` does when no embedding threshold is calibrated."""

    def __init__(self, info: EncoderInfo):
        if info.duplicate_threshold is not None:
            raise ValueError("embedding-corroborated duplicates need the real encodings")
        self.info = info

    def encode(self, article: Article) -> Embedding:
        return Embedding(text_sha256=text_id(article_text(article)), vector=[1.0], sentiment=0.0)


SUBSETS = {"all": WINDOWS, "no_early": ("middle", "late")}
KEY = "extract_{}"  # Observation.news key for each subset's signal features


def feature_names(subset: str) -> list[str]:
    names = []
    for scope in (*SUBSETS[subset], "overall"):
        names += [f"{scope}_{s}_share" for s in SCORED] + [f"{scope}_net_signal"]
    return names


def aggregate(probabilities: list[tuple[float, ...]]) -> Features:
    """Mean probability of each signal and the net positive-minus-negative score."""
    if not probabilities:
        return {**{f"{s}_share": None for s in SCORED}, "net_signal": None}
    p = np.asarray(probabilities, dtype=float)
    shares = p.mean(axis=0)
    values: Features = {f"{s}_share": float(v) for s, v in zip(SIGNALS, shares, strict=True)}
    del values["other_share"]
    values["net_signal"] = float(shares @ POLARITY)
    return values


def signal_features(
    articles: list[Article],
    start: datetime,
    end: datetime,
    subset: str,
    cache: ExtractCache,
    clusterer: HeadlineOnly,
) -> Features:
    """Shares over relevant canonical stories per window and over the subset's windows.

    The subset's articles are reclustered on their own, as `dataset.observation` does.
    """
    allowed = [a for a in articles if window(a.published, start, end) in SUBSETS[subset]]
    stories = [s.article for s in cluster(allowed, clusterer) if relevant(s.article)]
    found = cache.probabilities(article_text(a) for a in stories)
    scored = [(window(a.published, start, end), found[text_id(article_text(a))]) for a in stories]
    values: Features = {}
    for scope in (*SUBSETS[subset], "overall"):
        chosen = [p for w, p in scored if scope in ("overall", w)]
        values.update({f"{scope}_{k}": v for k, v in aggregate(chosen).items()})
    return values


def event_articles(db: Archive, row: Observation, policy: Policy) -> tuple[list[Article], datetime]:
    """The row's own articles and window start, selected exactly as the dataset did."""
    evidence = Evidence(row.at)
    _, previous = history(db, row.event, evidence, policy)
    articles = articles_as_of(db, row.event.company, previous, evidence)
    expected = sorted(row.evidence.sources.get("news", []))
    if sorted(evidence.sources.get("news", [])) != expected:
        raise ValueError(f"{row.event.key}: news selection differs from the dataset")
    return articles, previous


def attach(
    db: Archive,
    rows: list[Observation],
    cache: ExtractCache,
    info: EncoderInfo,
    config: Design,
) -> None:
    """Add each subset's signal features to every row as `news['extract_<subset>']`.

    The scoring model's training data must end before every row's cutoff. Rows are never
    dropped here, so a violation fails instead of silently shrinking the common cohort.
    """
    end = cache.model.training_data_end
    late = [r.event.key for r in rows if end >= r.at]
    if late:
        raise ValueError(f"extraction model training data does not end before {late[:3]}")
    policy = Policy(config.buffer_minutes, config.max_consensus_age_days)
    clusterer = HeadlineOnly(info)
    for row in rows:
        articles, start = event_articles(db, row, policy)
        for subset in SUBSETS:
            values = signal_features(articles, start, row.at, subset, cache, clusterer)
            row.news[KEY.format(subset)] = News(values, {})
