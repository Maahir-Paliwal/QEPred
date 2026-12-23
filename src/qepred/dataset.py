"""Construct a common evaluation cohort and an auditable, purged time split."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal, Self

from pydantic import Field, model_validator

from .archive import Archive
from .contracts import Company, Event, Record, Timestamp
from .encoding import Encoder, Encodings, ModelInfo
from .financials import Evidence, Features, Policy, Target, estimate, fundamentals, history, labels
from .market import market_features
from .news import WINDOWS, Pools, articles_as_of, news_features, window
from .timing import Excluded, cutoff

type Split = Literal["train", "validation", "test"]
SUBSETS = {"early": ("early",), "late": ("late",), "no_early": ("middle", "late")}


def grid(
    name: str, values: list[float], low: float, high: float | None, *, open_low: bool = False
) -> None:
    if values != sorted(set(values)):
        raise ValueError(f"{name} must be strictly increasing")
    if values[0] < low or (open_low and values[0] == low):
        raise ValueError(f"{name} below {low}")
    if high is not None and values[-1] > high:
        raise ValueError(f"{name} above {high}")


class Design(Record):
    train_start: Timestamp
    validation_start: Timestamp
    test_start: Timestamp
    end: Timestamp
    preliminary: bool
    prior_test_exposure: str
    buffer_minutes: int = Field(default=5, ge=1, le=120)
    max_consensus_age_days: int = Field(default=7, ge=1)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    rounds: int = Field(default=80, gt=0)
    depths: list[int] = Field(default=[2, 4], min_length=1)
    # Reference-baseline grids, fixed before any validation result is seen.
    shrinkage: list[float] = Field(default=[0.0, 0.25, 0.5, 0.75, 1.0], min_length=1)
    persistence_weights: list[float] = Field(default=[0.0, 0.5, 1.0], min_length=1)
    alphas: list[float] = Field(default=[0.003, 0.01, 0.03, 0.1, 0.3], min_length=1)
    beat_alphas: list[float] = Field(default=[0.0003, 0.001, 0.003, 0.01, 0.03], min_length=1)
    recency_lambdas: list[float] = Field(default=[0.0, 0.5, 1.0, 2.0], min_length=1)
    beat_strengths: list[float] = Field(default=[0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 64.0], min_length=1)
    # Supervised (PLS) news component counts, fixed before any validation result was seen.
    pls_components: list[int] = Field(default=[1, 2, 3, 4, 6], min_length=1)
    # Analogue (nearest-neighbour) grids; uniform weights are always a candidate.
    analog_dimensions: list[int] = Field(default=[16, 32], min_length=1)
    analog_neighbours: list[int] = Field(default=[5, 10, 20, 40], min_length=1)
    analog_temperatures: list[float] = Field(default=[0.05, 0.1], min_length=1)

    @model_validator(mode="after")
    def validate_design(self) -> Self:
        if not self.train_start < self.validation_start < self.test_start < self.end:
            raise ValueError("unordered split boundaries")
        if any(d < 1 or d > 8 for d in self.depths):
            raise ValueError("depth outside 1–8")
        grid("shrinkage", self.shrinkage, 0, 1)
        grid("persistence_weights", self.persistence_weights, 0, 1)
        grid("alphas", self.alphas, 0, None, open_low=True)
        grid("beat_alphas", self.beat_alphas, 0, None, open_low=True)
        grid("recency_lambdas", self.recency_lambdas, 0, None)
        grid("beat_strengths", self.beat_strengths, 0, None, open_low=True)
        grid("pls_components", [float(k) for k in self.pls_components], 1, None)
        grid("analog_dimensions", [float(d) for d in self.analog_dimensions], 1, None)
        grid("analog_neighbours", [float(k) for k in self.analog_neighbours], 1, None)
        grid("analog_temperatures", self.analog_temperatures, 0, None, open_low=True)
        if not self.preliminary and (
            (self.validation_start - self.train_start).days < 3 * 365
            or (self.test_start - self.validation_start).days < 365
            or (self.end - self.test_start).days < 365
        ):
            raise ValueError("short history requires preliminary mode")
        return self


@dataclass
class News:
    values: Features
    pools: Pools


@dataclass
class Observation:
    event: Event
    company: Company
    evidence: Evidence
    groups: dict[str, Features]
    news: dict[str, News]
    syndication: dict[str, int]
    y: dict[Target, float]
    # Optional precomputed text-model scores keyed by name, attached after `build`.
    forecasts: dict[str, float] = field(default_factory=dict)

    @property
    def at(self) -> datetime:
        return self.evidence.at

    def consensus(self, target: Target) -> float:
        c = self.groups["consensus"][f"consensus_{target}"]
        assert c is not None
        return c

    def identity(self) -> dict[str, object]:
        return dict(
            company=self.company.company,
            fiscal_year=self.event.fiscal_year,
            fiscal_quarter=self.event.fiscal_quarter,
            earnings_timestamp=self.event.earnings_timestamp,
            prediction_timestamp=self.at,
        )


def observation(
    db: Archive,
    event: Event,
    encoder: Encoder,
    policy: Policy,
    models: Sequence[ModelInfo] = (),
) -> Observation:
    at = cutoff(event, policy.buffer_minutes)
    evidence = Evidence(at)
    company = db.companies[event.company]
    evidence.add("company", company)
    # Owner rule: models are available once their training text ends before the cutoff.
    # Release dates are provenance only. Gate on the latest end across all models,
    # including optional extra models such as a scoring language model.
    if max([encoder.info.training_data_end, *(m.training_data_end for m in models)]) >= at:
        raise Excluded("text model training data does not end before cutoff")
    c = estimate(db, event, at, policy)
    evidence.add("consensus", c)
    y = labels(event, c)
    consensus: Features = dict(
        consensus_eps=c.eps,
        consensus_revenue=c.revenue,
        analyst_count_eps=c.analyst_count_eps,
        analyst_count_revenue=c.analyst_count_revenue,
    )
    financial = fundamentals(db, event, evidence)
    surprises, previous = history(db, event, evidence, policy)
    market = market_features(db, event.company, previous, evidence)
    groups = dict(consensus=consensus, fundamentals=financial, surprises=surprises, market=market)
    articles = articles_as_of(db, event.company, previous, evidence)
    encodings = Encodings(encoder, articles)
    values, pools, counts = news_features(articles, previous, at, encodings)
    news = {"all": News(values, pools)}
    # Recluster restricted inputs. Even a duplicate across thirds can disclose omitted news.
    for name, windows in SUBSETS.items():
        allowed = [a for a in articles if window(a.published, previous, at) in windows]
        partial, vectors, _ = news_features(allowed, previous, at, encodings)
        news[name] = News(
            {k: v for k, v in partial.items() if k.startswith(windows)},
            {k: v for k, v in vectors.items() if k in windows},
        )
    if not articles:
        evidence.flags.append("verified zero news")
    evidence.flags.extend(f"empty {w} window" for w in WINDOWS if w not in pools)
    evidence.flags.extend(
        f"missing {k}" for k, v in (consensus | financial | surprises).items() if v is None
    )
    return Observation(event, company, evidence, groups, news, counts, y)


@dataclass
class Dataset:
    rows: dict[Split, list[Observation]] = field(default_factory=dict)
    exclusions: list[dict[str, object]] = field(default_factory=list)


def build(
    db: Archive,
    encoder: Encoder,
    design: Design,
    *,
    holdout: bool = False,
    models: Sequence[ModelInfo] = (),
) -> Dataset:
    if not design.preliminary and (
        not 100 <= len(db.companies) <= 300 or all(c.megacap for c in db.companies.values())
    ):
        raise ValueError("V0 requires 100–300 issuers including non-megacaps")
    if any(c.effective_timestamp > design.train_start for c in db.companies.values()):
        raise ValueError("universe not fixed at training start")
    policy = Policy(design.buffer_minutes, design.max_consensus_age_days)
    data = Dataset({"test": []} if holdout else {"train": [], "validation": []})
    for event in db.events.values():
        at = None
        try:
            at = cutoff(event, design.buffer_minutes)
            if not design.train_start <= at < design.end:
                raise Excluded("outside experiment range")
            split: Split = (
                "train"
                if at < design.validation_start
                else "validation"
                if at < design.test_start
                else "test"
            )
            if split not in data.rows:
                continue
            boundary = {
                "train": design.validation_start,
                "validation": design.test_start,
                "test": design.end,
            }[split]
            if event.effective_timestamp >= boundary:
                raise Excluded("label not yet available at split boundary")
            data.rows[split].append(observation(db, event, encoder, policy, models))
        except Excluded as error:
            if holdout and (at is None or not design.test_start <= at < design.end):
                continue  # already audited during development
            data.exclusions.append(
                dict(
                    company=event.company,
                    fiscal_year=event.fiscal_year,
                    fiscal_quarter=event.fiscal_quarter,
                    prediction_timestamp=at,
                    source_id=event.source_id,
                    reason=str(error),
                )
            )
    for rows in data.rows.values():
        rows.sort(key=lambda row: (row.at, row.event.key))
    return data
