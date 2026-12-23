"""Weak supervision: an article-return projection of news vectors, then small event models.

Stage 1 fits a ridge direction in encoder space that predicts a company's one-session,
market-adjusted return after each de-duplicated article, using only articles whose return
window ends before validation starts and that do not touch an earnings reaction. Stage 2
summarises each event's windows by the mean projected score of their canonical stories
(a linear map of the existing window pools) and fits L1 linear quantile and logistic
models. Training events use a projection fitted without their own news years.
"""

import sqlite3
from bisect import bisect_right
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field, fields
from datetime import date, datetime, timedelta
from typing import ClassVar

import numpy as np

from .archive import Archive, as_of
from .baselines import LinearModel, Reference, firm_history, select_linear
from .contracts import Article, Key
from .dataset import Design, Observation
from .encoding import Embedding, Encoder, EncoderInfo, article_text, text_id
from .financials import TARGETS, Target
from .matrix import Array, Matrix, transform
from .models import outcomes
from .news import WINDOWS, cluster
from .timing import calendar, session_close

METHOD_VERSION = "return-projection-v1"
# Ridge penalty as a multiple of the mean eigenvalue of the centred scatter matrix, so the
# grid is scale-free. Fixed before the first development run.
RIDGE_GRID = (1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
CLIP = (0.01, 0.99)  # training quantiles at which article returns are winsorized
LOOKUP_BATCH = 500  # digests per SQLite query, under its variable limit
ROWS_PER_BLOCK = 4000  # vectors per accumulation step (about 25 MB of float64)
SCORES = (*WINDOWS, "overall")
VARIANTS: dict[str, tuple[bool, str, tuple[str, ...]]] = {
    # name: (fundamentals inputs, news subset, windows)
    "signals": (False, "all", WINDOWS),
    "full": (True, "all", WINDOWS),
    "no_early": (True, "no_early", ("middle", "late")),
}


@dataclass(frozen=True)
class Pair:
    """One canonical article with its market-adjusted next-session return."""

    company: str
    published: datetime
    digest: str
    value: float


@dataclass
class Sample:
    pairs: list[Pair]
    excluded: dict[str, int]
    cutoff: datetime
    first_close: datetime | None
    last_close: datetime | None


class Placeholder:
    """Stands in for the encoder in headline-only clustering, which never reads vectors."""

    def __init__(self, info: EncoderInfo):
        if info.duplicate_threshold is not None:
            raise ValueError("stage 1 de-duplication supports headline-only clustering only")
        self.info = info
        self.item = Embedding(text_sha256="0" * 64, vector=[1.0], sentiment=0.0)

    def encode(self, article: Article) -> Embedding:
        return self.item


def session_closes(start: date, end: date) -> list[datetime]:
    return [session_close(d.date()) for d in calendar().sessions_in_range(str(start), str(end))]


def close_price(db: Archive, symbol: str, day: date, at: datetime) -> tuple[float, str] | None:
    rows = db.prices.get((symbol, day))
    row = as_of(rows, at) if rows else None
    return (row.close, row.split_basis) if row else None


def session_return(db: Archive, symbol: str, days: tuple[date, date], at: datetime) -> float | None:
    """Close-to-close return over one session; None if a close is missing or splits differ."""
    first, last = (close_price(db, symbol, d, at) for d in days)
    if first is None or last is None or first[1] != last[1]:
        return None
    return last[0] / first[0] - 1


def article_sample(db: Archive, cutoff: datetime, info: EncoderInfo) -> Sample:
    """Canonical articles whose return window ends before `cutoff`, with exclusion counts.

    The window runs from the last completed close at or before publication to the next
    close. Windows that end in an earnings reaction session (the first close after a
    release) or the session after it are excluded, so the target is news, not earnings.
    Article versions and prices are read as of `cutoff`.
    """
    excluded: Counter[str] = Counter()
    articles = {}
    for company, rows in sorted(db.articles.items()):
        versions: dict[tuple[str, str], list[Article]] = {}
        for a in rows:
            if a.published < cutoff:
                versions.setdefault((a.source, a.source_id), []).append(a)
        available = []
        for item in versions.values():
            article = as_of(item, cutoff)
            if article is None:
                excluded["metadata not available before cutoff"] += 1
            else:
                available.append(article)
        articles[company] = available
    found = [a.published for items in articles.values() for a in items]
    if not found:
        raise ValueError("no articles before the projection cutoff")
    closes = session_closes(
        (min(found) - timedelta(days=10)).date(), (cutoff + timedelta(days=10)).date()
    )
    pairs = []
    placeholder = Placeholder(info)
    for company, available in articles.items():
        stories = cluster(available, placeholder)
        excluded["duplicate story"] += len(available) - len(stories)
        blocked: set[int] = set()
        for event in db.events.values():
            if event.company == company and event.earnings_timestamp is not None:
                reaction = bisect_right(closes, event.earnings_timestamp)  # first close after
                blocked.update((reaction, reaction + 1))
        for story in stories:
            a = story.article
            start = bisect_right(closes, a.published) - 1  # last close at or before
            if start < 0 or start + 1 >= len(closes):
                excluded["outside price calendar"] += 1
                continue
            if closes[start + 1] >= cutoff:
                excluded["return window ends at or after cutoff"] += 1
                continue
            if start + 1 in blocked:
                excluded["earnings reaction window"] += 1
                continue
            days = (closes[start].date(), closes[start + 1].date())
            stock = session_return(db, company, days, cutoff)
            market = session_return(db, db.info.benchmark, days, cutoff)
            if stock is None or market is None:
                excluded["missing or split-incompatible price"] += 1
                continue
            pairs.append(Pair(company, a.published, text_id(article_text(a)), stock - market))
    pairs.sort(key=lambda p: (p.published.year, p.company, p.published, p.digest))
    return Sample(pairs, dict(sorted(excluded.items())), cutoff, closes[0], closes[-1])


@dataclass
class Moments:
    """Sufficient statistics of (x - shift, clipped return, sentiment) for one year."""

    n: int
    sx: Array
    sr: float
    sxx: Array
    sxr: Array
    srr: float
    ss: float
    sss: float
    ssr: float
    sxs: Array

    @classmethod
    def empty(cls, d: int) -> "Moments":
        return cls(
            0, np.zeros(d), 0.0, np.zeros((d, d)), np.zeros(d), 0.0, 0.0, 0.0, 0.0, np.zeros(d)
        )

    def add(self, x: Array, r: Array, s: Array) -> None:
        self.n += len(r)
        self.sx += x.sum(axis=0)
        self.sr += float(r.sum())
        self.sxx += x.T @ x
        self.sxr += x.T @ r
        self.srr += float(r @ r)
        self.ss += float(s.sum())
        self.sss += float(s @ s)
        self.ssr += float(s @ r)
        self.sxs += x.T @ s

    def __add__(self, other: "Moments") -> "Moments":
        return Moments(*(getattr(self, f.name) + getattr(other, f.name) for f in fields(Moments)))


def lookup(
    db: sqlite3.Connection, identity: str, digests: Sequence[str]
) -> dict[str, tuple[float, Array]]:
    found: dict[str, tuple[float, Array]] = {}
    unique = list(dict.fromkeys(digests))
    for start in range(0, len(unique), LOOKUP_BATCH):
        batch = unique[start : start + LOOKUP_BATCH]
        query = (
            "SELECT digest, sentiment, vector FROM article_vectors "
            f"WHERE encoder=? AND digest IN ({','.join('?' * len(batch))})"
        )
        for key, sentiment, blob in db.execute(query, (identity, *batch)):
            found[key] = (float(sentiment), np.frombuffer(blob, dtype="<f8"))
    missing = [d for d in unique if d not in found]
    if missing:
        raise ValueError(
            f"{len(missing)} article vectors missing from the cache, e.g. {missing[0]}"
        )
    return found


def accumulate(
    db: sqlite3.Connection, identity: str, d: int, pairs: list[Pair], bounds: tuple[float, float]
) -> tuple[Array, dict[int, Moments]]:
    """Stream vectors from the cache into per-year moments, shifted by the first block's mean.

    Shifting by a fixed vector keeps the centred scatter matrix accurate in float64; the
    ridge fit adds the shift back. Pairs are processed in their sorted order, so the sums
    are reproducible.
    """
    shift: Array | None = None
    moments: dict[int, Moments] = {}
    for start in range(0, len(pairs), ROWS_PER_BLOCK):
        block = pairs[start : start + ROWS_PER_BLOCK]
        found = lookup(db, identity, [p.digest for p in block])
        x = np.vstack([found[p.digest][1] for p in block])
        if x.shape[1] != d:
            raise ValueError("cached vector width differs from the encoder dimension")
        if shift is None:
            shift = x.mean(axis=0)
        x = x - shift
        r = np.clip(np.array([p.value for p in block]), *bounds)
        s = np.array([found[p.digest][0] for p in block])
        years = np.array([p.published.year for p in block])
        for year in dict.fromkeys(years.tolist()):
            rows = years == year
            moments.setdefault(year, Moments.empty(d)).add(x[rows], r[rows], s[rows])
    if shift is None:
        raise ValueError("empty article sample")
    return shift, moments


@dataclass
class Ridge:
    """A fitted direction. The score is weights · (vector - origin).

    The fit's own intercept (mean_r) and centring (mean_x) are kept for the record, but
    scores leave out the intercept and use a common origin, the full pre-validation mean
    vector, for every fold. Otherwise each fold's average return over its years, which is
    not news, would shift the cross-fitted training scores by year.
    """

    years: tuple[int, ...]
    alpha: float
    penalty: float
    mean_x: Array
    mean_r: float
    weights: Array
    n: int
    origin: Array

    def score(self, vectors: Array) -> Array:
        return np.asarray((vectors - self.origin) @ self.weights, dtype=float)

    def summary(self) -> dict[str, object]:
        return dict(
            years=list(self.years),
            alpha=self.alpha,
            penalty=self.penalty,
            mean_return=self.mean_r,
            weight_norm=float(np.linalg.norm(self.weights)),
            n=self.n,
        )


def centred(m: Moments) -> tuple[Array, Array, float, Array]:
    mx, mr = m.sx / m.n, m.sr / m.n
    return mx, m.sxx - m.n * np.outer(mx, mx), mr, m.sxr - m.n * mx * mr


def heldout(m: Moments, mx: Array, mr: float, w: Array) -> dict[str, float]:
    """Sums of the fitted score, its square and its products with the return and sentiment
    over a block, from the block's moments alone (shifted coordinates)."""
    v = float(w @ (m.sx - m.n * mx))
    scatter = m.sxx - np.outer(m.sx, mx) - np.outer(mx, m.sx) + m.n * np.outer(mx, mx)
    vv = float(w @ scatter @ w)
    vr = float(w @ (m.sxr - mx * m.sr))
    vs = float(w @ (m.sxs - mx * m.ss))
    sum_y = m.n * mr + v
    yy = m.n * mr * mr + 2 * mr * v + vv
    yr = mr * m.sr + vr
    return dict(n=m.n, y=sum_y, yy=yy, yr=yr, ys=mr * m.ss + vs, sse=m.srr - 2 * yr + yy)


def correlation(n: float, a: float, aa: float, b: float, bb: float, ab: float) -> float | None:
    denominator = (n * aa - a * a) * (n * bb - b * b)
    return float((n * ab - a * b) / np.sqrt(denominator)) if denominator > 0 else None


def solve(m: Moments, alpha: float) -> tuple[Array, float, Array, float]:
    mx, scatter, mr, cross = centred(m)
    penalty = alpha * float(np.trace(scatter)) / len(mx)
    w = np.linalg.solve(scatter + penalty * np.eye(len(mx)), cross)
    return mx, mr, w, penalty


def total(moments: dict[int, Moments], years: Sequence[int]) -> Moments:
    chosen = [moments[y] for y in sorted(years)]
    if not chosen:
        raise ValueError("projection fold has no fitting years")
    result = chosen[0]
    for m in chosen[1:]:
        result = result + m
    return result


@dataclass
class StageOne:
    """Article-level moments and the cross-validated penalty. Not pickled with models."""

    moments: dict[int, Moments]
    shift: Array
    alpha: float
    cv: list[dict[str, float]]
    report: dict[str, object]

    def fit(self, excluded: frozenset[int] = frozenset(), origin: Array | None = None) -> Ridge:
        """Fit without the excluded years; scores are measured from `origin` (default: the
        fit's own mean vector)."""
        years = tuple(y for y in sorted(self.moments) if y not in excluded)
        mx, mr, w, penalty = solve(total(self.moments, years), self.alpha)
        n = sum(self.moments[y].n for y in years)
        mean_x = self.shift + mx
        return Ridge(
            years, self.alpha, penalty, mean_x, mr, w, n, mean_x if origin is None else origin
        )


def cross_validate(
    moments: dict[int, Moments],
) -> tuple[float, list[dict[str, float]], dict[str, object]]:
    """Leave-one-calendar-year-out MSE for each penalty; ties go to the larger penalty.

    Also returns out-of-fold article-level correlations at the chosen penalty, with
    FinBERT sentiment's correlation with the same returns for comparison.
    """
    years = sorted(moments)
    if len(years) < 2:
        raise ValueError("time-blocked cross-validation needs at least two fitting years")
    folds: dict[int, dict[float, dict[str, float]]] = {}
    held: dict[int, dict[str, float]] = {}  # the training-fold mean return, as a reference
    for year in years:
        rest = total(moments, [y for y in years if y != year])
        mx, scatter, mr, cross = centred(rest)
        values, vectors = np.linalg.eigh(scatter)
        projected = vectors.T @ cross
        mean_eigen = float(np.trace(scatter)) / len(mx)
        folds[year] = {
            alpha: heldout(
                moments[year], mx, mr, vectors @ (projected / (values + alpha * mean_eigen))
            )
            for alpha in RIDGE_GRID
        }
        held[year] = heldout(moments[year], mx, mr, np.zeros(len(mx)))
    count = sum(moments[y].n for y in years)
    constant = sum(held[y]["sse"] for y in years) / count
    cv = []
    for alpha in RIDGE_GRID:
        mse = sum(folds[y][alpha]["sse"] for y in years) / count
        cv.append(dict(alpha=alpha, mse=mse, r2=1 - mse / constant))
    alpha = min(cv, key=lambda c: (c["mse"], -c["alpha"]))["alpha"]

    def stats(chosen: Sequence[int]) -> dict[str, object]:
        n = sum(moments[y].n for y in chosen)
        r = sum(moments[y].sr for y in chosen)
        rr = sum(moments[y].srr for y in chosen)
        s = sum(moments[y].ss for y in chosen)
        ss = sum(moments[y].sss for y in chosen)
        sr = sum(moments[y].ssr for y in chosen)
        part = {k: sum(folds[y][alpha][k] for y in chosen) for k in ("y", "yy", "yr", "ys", "sse")}
        reference = sum(held[y]["sse"] for y in chosen)
        return dict(
            n=n,
            projection_std=float(np.sqrt(max(0.0, part["yy"] / n - (part["y"] / n) ** 2))),
            projection_return_correlation=correlation(n, part["y"], part["yy"], r, rr, part["yr"]),
            sentiment_return_correlation=correlation(n, s, ss, r, rr, sr),
            projection_sentiment_correlation=correlation(
                n, part["y"], part["yy"], s, ss, part["ys"]
            ),
            r2=1 - part["sse"] / reference if reference > 0 else None,
        )

    diagnostics: dict[str, object] = {"pooled": stats(years)} | {str(y): stats([y]) for y in years}
    return alpha, cv, diagnostics


def stage_one(db: Archive, encoder: Encoder, config: Design) -> StageOne:
    """Fit the article-level projection on pairs that end before validation starts."""
    cutoff = config.validation_start
    sample = article_sample(db, cutoff, encoder.info)
    if not sample.pairs:
        raise ValueError("no article-return pairs before validation")
    returns = np.array([p.value for p in sample.pairs])
    low, high = (float(v) for v in np.quantile(returns, CLIP))
    shift, moments = accumulate(
        encoder.db, encoder.identity, encoder.info.dimensions, sample.pairs, (low, high)
    )
    alpha, cv, diagnostics = cross_validate(moments)
    report: dict[str, object] = dict(
        method_version=METHOD_VERSION,
        encoder_identity=encoder.identity,
        dimensions=encoder.info.dimensions,
        fitting_cutoff=cutoff.isoformat(),
        first_publication=min(p.published for p in sample.pairs).isoformat(),
        last_publication=max(p.published for p in sample.pairs).isoformat(),
        pairs=len(sample.pairs),
        pairs_by_year={str(y): m.n for y, m in sorted(moments.items())},
        excluded=sample.excluded,
        return_clip=[low, high],
        raw_return_mean=float(returns.mean()),
        raw_return_std=float(returns.std()),
        ridge_grid=list(RIDGE_GRID),
        alpha=alpha,
        alpha_grid_edge=alpha in (min(RIDGE_GRID), max(RIDGE_GRID)),
        cross_validation=cv,
        out_of_fold=diagnostics,
    )
    return StageOne(moments, shift, alpha, cv, report)


@dataclass
class Projection:
    """Pickled stage-1 result: the full pre-validation fit and the training folds."""

    full: Ridge
    folds: dict[tuple[int, ...], Ridge]
    report: dict[str, object] = field(default_factory=dict)

    def summary(self) -> dict[str, object]:
        return self.report | dict(
            full=self.full.summary(),
            folds={",".join(map(str, k)): r.summary() for k, r in self.folds.items()},
        )


def news_years(start: datetime, at: datetime) -> tuple[int, ...]:
    """Calendar years of the event's news interval; its articles were published in them."""
    return tuple(range(start.year, at.year + 1))


def news_starts(db: Archive, rows: list[Observation]) -> dict[Key, datetime]:
    """Each event's news interval starts at the previous release (`financials.history`)."""
    starts = {}
    for r in rows:
        prior = db.events.get((r.event.company, r.event.key[1] - 1))
        if prior is None or prior.earnings_timestamp is None:
            raise ValueError(f"{r.event.key}: no previous release to bound its news")
        starts[r.event.key] = prior.earnings_timestamp
    return starts


def build_projection(
    stage: StageOne, train: list[Observation], starts: dict[Key, datetime]
) -> tuple[Projection, list[Ridge]]:
    """The full fit, plus one fit per training-row year set that excludes those years.

    Every fit scores from the full fit's mean vector, an unsupervised input statistic.
    """
    full = stage.fit()
    folds: dict[tuple[int, ...], Ridge] = {}
    chosen = []
    for r in train:
        years = news_years(starts[r.event.key], r.at)
        if years not in folds:
            folds[years] = stage.fit(frozenset(years), full.origin)
        chosen.append(folds[years])
    projection = Projection(full, dict(sorted(folds.items())), stage.report)
    return projection, chosen


def window_scores(
    rows: list[Observation], subset: str, windows: tuple[str, ...], ridges: list[Ridge]
) -> Matrix:
    """Mean projected score and canonical story count per window and over those windows.

    A window pool is the mean of its canonical story vectors, so scoring the pool gives the
    mean story score. Empty windows have a zero count and a missing score.
    """
    names, groups, values = [], [], []
    for r, ridge in zip(rows, ridges, strict=True):
        news = r.news[subset]
        row, counts, weighted = [], [], 0.0
        for w in windows:
            count = news.values[f"{w}_article_count"]
            assert isinstance(count, int | float)
            pool = news.pools.get(w)
            if (pool is None) != (count == 0):
                raise ValueError(f"{r.event.key}: {w} pool and count disagree")
            score = float(ridge.score(np.asarray([pool]))[0]) if pool is not None else np.nan
            row.append(score)
            counts.append(float(count))
            weighted += 0.0 if pool is None else count * score
        overall = weighted / sum(counts) if sum(counts) else np.nan
        values.append([*row, overall, *counts, sum(counts)])
    labels = (*windows, "overall")
    names = [f"proj_score_{w}" for w in labels] + [f"proj_count_{w}" for w in labels]
    groups = ["projection"] * len(labels) + ["volume"] * len(labels)
    return Matrix(names, groups, np.asarray(values, dtype=float).reshape(len(rows), len(names)))


def projection_matrix(
    rows: list[Observation], target: Target, variant: str, ridges: list[Ridge]
) -> Matrix:
    fundamentals, subset, windows = VARIANTS[variant]
    scores = window_scores(rows, subset, windows, ridges)
    if fundamentals:
        base = transform(rows, "fundamentals", None)
    else:
        _, average, _ = firm_history(rows, target)
        base = Matrix(["firm_mean_surprise_last_4q"], ["surprises"], average[:, None])
    return Matrix(
        base.names + scores.names, base.groups + scores.groups, np.column_stack([base.x, scores.x])
    )


@dataclass
class ProjectionModel(LinearModel):
    """A `linear_*` model on projected news scores. Inputs always use the full projection,
    since it predicts validation and holdout rows; training rows were cross-fitted."""

    kind: ClassVar[str] = "return_projection"
    variant: str
    projection: Projection

    def inputs(self, rows: list[Observation]) -> Array:
        design = projection_matrix(
            rows, self.target, self.variant, [self.projection.full] * len(rows)
        )
        if design.names != self.features:
            raise ValueError("feature order changed")
        return design.x

    def details(self) -> dict[str, object]:
        return dict(variant=self.variant, projection=self.projection.summary())


def fit_projection_models(
    stage: StageOne,
    train: list[Observation],
    valid: list[Observation],
    config: Design,
    starts: dict[Key, datetime],
) -> dict[str, dict[Target, Reference]]:
    """Fit `proj_signals`, `proj_full` and `proj_no_early` on cross-fitted training scores."""
    projection, folds = build_projection(stage, train, starts)
    full = [projection.full] * len(valid)
    fitted: dict[str, dict[Target, Reference]] = {}
    for variant in VARIANTS:
        name = f"proj_{variant}"
        fitted[name] = {}
        for t in TARGETS:
            training = projection_matrix(train, t, variant, folds)
            validation = projection_matrix(valid, t, variant, full)
            base = select_linear(
                name, t, None, training, validation, outcomes(train, t), outcomes(valid, t), config
            )
            values = {f.name: getattr(base, f.name) for f in fields(LinearModel)}
            fitted[name][t] = ProjectionModel(**values, variant=variant, projection=projection)
    return fitted
