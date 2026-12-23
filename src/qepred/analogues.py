"""Nearest-neighbour ("analogue") forecasts from news or fundamentals.

Each event is a set of block vectors: its early, middle and late news pools, or one
standardized fundamentals and surprise-history vector. A block is firm-demeaned with the
firm's earlier *training* events whose cutoff precedes the event's cutoff, then whitened by
a PCA fitted on training blocks. Neighbours are training events of other firms whose label
was public before the query's cutoff, ranked by cosine similarity over the blocks both
events have. They vote on the residual surprise left by the frozen `firm_bias` forecast, in
firm-relative units: each residual is divided by its firm's point-in-time residual scale,
clipped to fixed training quantiles, and the vote is multiplied back by the query firm's
scale.
Every learned quantity uses training rows; validation only selects (d, k, temperature).
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np
from sklearn.decomposition import PCA

from .baselines import FirmBias, Preprocessor, bounded, edge, fit_preprocessor, mae, shrunk
from .dataset import Design, Observation
from .financials import TARGETS, Target
from .matrix import Array
from .models import Forecast, outcomes
from .news import WINDOWS

MIN_HISTORY = 2  # earlier training events of the firm needed to demean a block
SHRINK = 0.5  # weight on the neighbours' residual quantiles against the training ones
BEAT_STRENGTH = 10.0  # beta-prior pseudo-count at the training beat rate
FUNDAMENTAL_GROUPS = ("fundamentals", "surprises")
# Round 2 (designed after seeing validation): residuals are voted in firm-relative units.
SCALE_FLOORS: dict[Target, float] = {"eps": 0.02, "revenue": 0.002}
CLIP = (0.05, 0.95)  # training quantiles of normalised residuals that bound each vote
# Variant: (news subset, or None for fundamentals; blocks).
VARIANTS: dict[str, tuple[str | None, tuple[str, ...]]] = {
    "analog_news": ("all", WINDOWS),
    "analog_no_early": ("no_early", ("middle", "late")),
    "analog_fundamentals": (None, ("fundamentals",)),
}
type Blocks = dict[str, Array]
type Mask = np.ndarray[Any, np.dtype[np.bool_]]
type Index = np.ndarray[Any, np.dtype[np.intp]]


def fundamental_matrix(rows: list[Observation], names: list[str] | None = None) -> Array:
    """Fundamentals and surprise history in a fixed column order; missing values are NaN."""
    found = [k for g in FUNDAMENTAL_GROUPS for k in rows[0].groups[g]]
    if names is not None and found != names:
        raise ValueError("fundamental feature order changed")
    values = []
    for r in rows:
        merged = {k: v for g in FUNDAMENTAL_GROUPS for k, v in r.groups[g].items()}
        if list(merged) != found:
            raise ValueError(f"{r.event.key}: fundamental features differ between rows")
        values.append([np.nan if v is None else v for v in merged.values()])
    return np.asarray(values, dtype=float)


def fundamental_names(rows: list[Observation]) -> tuple[list[str], list[str]]:
    names = [k for g in FUNDAMENTAL_GROUPS for k in rows[0].groups[g]]
    groups = [g for g in FUNDAMENTAL_GROUPS for _ in rows[0].groups[g]]
    return names, groups


def raw_blocks(
    rows: list[Observation],
    subset: str | None,
    blocks: tuple[str, ...],
    prep: Preprocessor | None,
) -> list[Blocks]:
    """Each row's nonempty blocks. An empty window is absent, never a zero vector."""
    if subset is None:
        if prep is None:
            raise ValueError("fundamental analogues need a training preprocessor")
        z = prep.apply(fundamental_matrix(rows, prep.names))
        return [{blocks[0]: z[i]} for i in range(len(rows))]
    return [
        {
            b: np.asarray(r.news[subset].pools[b], dtype=float)
            for b in blocks
            if b in r.news[subset].pools
        }
        for r in rows
    ]


@dataclass
class Past:
    """A training event's raw blocks, available to later events of the same firm."""

    company: str
    at: datetime
    vectors: Blocks


def firm_means(history: list[Past], company: str, at: datetime, blocks: tuple[str, ...]) -> Blocks:
    """Mean of each block over the firm's training events with a cutoff strictly before `at`."""
    earlier = [p for p in history if p.company == company and p.at < at]
    means = {}
    for b in blocks:
        found = [p.vectors[b] for p in earlier if b in p.vectors]
        if len(found) >= MIN_HISTORY:
            means[b] = np.mean(found, axis=0)
    return means


@dataclass
class Representation:
    variant: str
    subset: str | None
    blocks: tuple[str, ...]
    demean: bool
    preprocessor: Preprocessor | None
    history: list[Past]
    pca: PCA | None = None

    def demeaned(self, rows: list[Observation]) -> list[Blocks]:
        """Firm-demeaned blocks; a block without enough firm history is dropped."""
        raw = raw_blocks(rows, self.subset, self.blocks, self.preprocessor)
        if not self.demean:
            return raw
        out = []
        for r, vectors in zip(rows, raw, strict=True):
            means = firm_means(self.history, r.company.company, r.at, self.blocks)
            out.append({b: v - means[b] for b, v in vectors.items() if b in means})
        return out

    def embed(self, rows: list[Observation]) -> tuple[Array, Mask]:
        """Whitened blocks (rows, blocks, components), NaN where absent, and the mask."""
        if self.pca is None:
            raise ValueError("representation is not fitted")
        vectors = self.demeaned(rows)
        width = int(self.pca.n_components_)
        z = np.full((len(rows), len(self.blocks), width), np.nan)
        mask = np.zeros((len(rows), len(self.blocks)), dtype=bool)
        places = [
            (i, j) for i, v in enumerate(vectors) for j, b in enumerate(self.blocks) if b in v
        ]
        if places:
            stacked = np.asarray([vectors[i][self.blocks[j]] for i, j in places])
            transformed = np.asarray(self.pca.transform(stacked), dtype=float)
            for (i, j), value in zip(places, transformed, strict=True):
                z[i, j] = value
                mask[i, j] = True
        return z, mask


def fit_representation(
    variant: str, train: list[Observation], config: Design, *, demean: bool = True
) -> Representation:
    subset, blocks = VARIANTS[variant]
    prep = None
    if subset is None:
        names, groups = fundamental_names(train)
        prep = fit_preprocessor(fundamental_matrix(train, names), names, groups)
    raw = raw_blocks(train, subset, blocks, prep)
    history = [
        Past(r.company.company, r.at, v)
        for r, v in sorted(zip(train, raw, strict=True), key=lambda p: (p[0].at, p[0].event.key))
    ]
    rep = Representation(variant, subset, blocks, demean, prep, history if demean else [])
    stacked = [v[b] for v in rep.demeaned(train) for b in blocks if b in v]
    size = min(len(stacked) - 1, len(stacked[0]) if stacked else 0, max(config.analog_dimensions))
    if size < min(config.analog_dimensions):
        raise ValueError(f"{variant}: too few training blocks for the analogue PCA")
    rep.pca = PCA(n_components=size, whiten=True, svd_solver="full").fit(np.asarray(stacked))
    return rep


@dataclass
class Pool:
    """Training events that can serve as neighbours, with their whitened blocks."""

    keys: list[str]
    companies: Array
    sectors: Array
    at: list[datetime]
    public: list[datetime]  # when each event's label became available
    z: Array
    mask: Mask


def make_pool(rows: list[Observation], rep: Representation) -> Pool:
    z, mask = rep.embed(rows)
    return Pool(
        [f"{r.event.key[0]}/{r.event.key[1]}" for r in rows],
        np.array([r.company.company for r in rows]),
        np.array([r.company.sector for r in rows]),
        [r.at for r in rows],
        [r.event.effective_timestamp for r in rows],
        z,
        mask,
    )


def similarity(query: Array, present: Mask, pool: Pool, dimension: int) -> tuple[Array, Mask]:
    """Cosine over the blocks both events have, concatenated; NaN where none is shared."""
    q = np.where(present[:, None], query[:, :dimension], 0.0)
    z = np.where(pool.mask[:, :, None], pool.z[:, :, :dimension], 0.0)
    both = pool.mask & present[None, :]
    dot = (np.einsum("nbd,bd->nb", z, q) * both).sum(axis=1)
    own = np.sqrt(((q**2).sum(axis=1)[None, :] * both).sum(axis=1))
    other = np.sqrt(((z**2).sum(axis=2) * both).sum(axis=1))
    valid = both.any(axis=1) & (own > 0) & (other > 0)
    cosine = np.full(len(pool.keys), np.nan)
    cosine[valid] = dot[valid] / (own[valid] * other[valid])
    return cosine, valid


def eligible(pool: Pool, company: str, at: datetime, key: str, same_firm: bool) -> Mask:
    """Neighbours: other firms (or only the same firm, for the diagnostic), never the event
    itself, and only events whose label was public before the query's cutoff."""
    firm = pool.companies == company
    public = np.array([t < at for t in pool.public], dtype=bool)
    itself = np.array([k == key for k in pool.keys], dtype=bool)
    return np.asarray(public & ~itself & (firm if same_firm else ~firm), dtype=bool)


def weights(cosine: Array, temperature: float | None) -> Array:
    if temperature is None:
        return np.full(len(cosine), 1.0 / len(cosine))
    scaled = np.exp((cosine - cosine.max()) / temperature)
    return np.asarray(scaled / scaled.sum(), dtype=float)


@dataclass
class Vote:
    indices: Index
    weights: Array
    shift: float
    spread: Array  # q10 and q90 of the neighbours' residuals around the weighted mean
    beat: float
    effective: float
    median: float  # weighted median of the neighbours' residuals; a diagnostic only


def weighted_median(values: Array, w: Array) -> float:
    """Smallest value whose cumulative weight, in sorted order, reaches one half."""
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(w[order])
    return float(values[order][np.searchsorted(cumulative, 0.5 * cumulative[-1])])


def vote(
    cosine: Array, allowed: Mask, residuals: Array, beats: Array, k: int, temperature: float | None
) -> Vote | None:
    candidates = np.flatnonzero(allowed)
    if not len(candidates):
        return None
    chosen = candidates[np.argsort(-cosine[candidates], kind="stable")][:k]
    w = weights(cosine[chosen], temperature)
    shift = float(w @ residuals[chosen])
    spread = np.quantile(residuals[chosen] - shift, [0.1, 0.9])
    return Vote(
        chosen,
        w,
        shift,
        spread,
        float(w @ beats[chosen]),
        float(1.0 / np.sum(w**2)),
        weighted_median(residuals[chosen], w),
    )


@dataclass
class Setting:
    dimension: int
    k: int
    temperature: float | None


def query_votes(
    rows: list[Observation],
    z: Array,
    mask: Mask,
    pool: Pool,
    residuals: Array,
    beats: Array,
    setting: Setting,
    same_firm: bool = False,
) -> list[Vote | None]:
    found = []
    for i, r in enumerate(rows):
        cosine, valid = similarity(z[i], mask[i], pool, setting.dimension)
        key = f"{r.event.key[0]}/{r.event.key[1]}"
        allowed = valid & eligible(pool, r.company.company, r.at, key, same_firm)
        found.append(vote(cosine, allowed, residuals, beats, setting.k, setting.temperature))
    return found


def base_points(rows: list[Observation], base: FirmBias, center: float) -> tuple[Array, int]:
    """`firm_bias` point, or the training-median surprise without a previous surprise."""
    has = [r.groups["surprises"][f"previous_{base.target}_surprise"] is not None for r in rows]
    points = np.full(len(rows), center)
    kept = [r for r, h in zip(rows, has, strict=True) if h]
    if kept:
        points[np.array(has)] = shrunk(kept, base.target, base.center, base.w, base.kappa)
    return points, len(rows) - len(kept)


def shifts(votes: list[Vote | None]) -> Array:
    return np.array([0.0 if v is None else v.shift for v in votes])


def medians(votes: list[Vote | None]) -> Array:
    return np.array([0.0 if v is None else v.median for v in votes])


@dataclass
class Scaler:
    """Firm residual scale: the median absolute training residual of the firm's events with
    a cutoff and a public label strictly before `at`, floored. With fewer than
    `MIN_HISTORY` such events the pooled training median absolute residual is used."""

    floor: float
    pooled: float
    history: list[tuple[str, datetime, datetime, float]]  # firm, cutoff, label public, |r|

    def scale(self, company: str, at: datetime) -> tuple[float, bool]:
        found = [a for c, t, p, a in self.history if c == company and t < at and p < at]
        fallback = len(found) < MIN_HISTORY
        value = self.pooled if fallback else float(np.median(found))
        return max(value, self.floor), fallback

    def scales(self, rows: list[Observation]) -> tuple[Array, int]:
        found = [self.scale(r.company.company, r.at) for r in rows]
        return np.array([v for v, _ in found]), sum(f for _, f in found)


def fit_scaler(train: list[Observation], residuals: Array, floor: float) -> Scaler:
    history = sorted(
        (r.company.company, r.at, r.event.effective_timestamp, float(abs(e)))
        for r, e in zip(train, residuals, strict=True)
    )
    return Scaler(floor, float(np.median(np.abs(residuals))), history)


def candidates(config: Design, size: int) -> list[Setting]:
    dimensions = sorted({min(d, size) for d in config.analog_dimensions})
    temperatures: list[float | None] = [None, *config.analog_temperatures]
    return [
        Setting(d, k, t) for d in dimensions for k in config.analog_neighbours for t in temperatures
    ]


def simplest(loss: float, s: Setting) -> tuple[float, int, int, float, int]:
    """Ties go to larger k, then uniform weights (then larger temperature), then smaller d."""
    temperature = (0, 0.0) if s.temperature is None else (1, -s.temperature)
    return (loss, -s.k, temperature[0], temperature[1], s.dimension)


def neighbour_mix(rows: list[Observation], votes: list[Vote | None], pool: Pool) -> dict[str, Any]:
    """How often neighbours share the query's sector, calendar quarter or quarter of year,
    against the share expected from a random draw among the eligible pool."""

    def quarter(t: datetime) -> tuple[int, int]:
        return t.year, (t.month - 1) // 3

    pool_quarters = [quarter(t) for t in pool.at]
    shares: dict[str, list[float]] = {
        f"{kind}_{name}": []
        for kind in ("observed", "expected")
        for name in ("sector", "quarter", "season")
    }
    gaps: list[float] = []
    for r, v in zip(rows, votes, strict=True):
        if v is None:
            continue
        key = f"{r.event.key[0]}/{r.event.key[1]}"
        everyone = np.flatnonzero(eligible(pool, r.company.company, r.at, key, False))
        own = quarter(r.at)
        for kind, indices in (("observed", v.indices), ("expected", everyone)):
            shares[f"{kind}_sector"].append(
                float(np.mean(pool.sectors[indices] == r.company.sector))
            )
            shares[f"{kind}_quarter"].append(
                float(np.mean([pool_quarters[i] == own for i in indices]))
            )
            shares[f"{kind}_season"].append(
                float(np.mean([pool_quarters[i][1] == own[1] for i in indices]))
            )
        gaps.extend((r.at - pool.at[i]).days for i in v.indices)
    summary: dict[str, Any] = {k: float(np.mean(v)) if v else None for k, v in shares.items()}
    summary["median_gap_days"] = float(np.median(gaps)) if gaps else None
    summary["queries"] = sum(v is not None for v in votes)
    return summary


@dataclass
class Analogue:
    variant: str
    target: Target
    representation: Representation
    pool: Pool
    residuals: Array
    normalised: Array  # firm-relative training residuals, clipped to `clip`
    clip: Array
    scaler: Scaler
    beats: Array
    base: FirmBias
    center: float
    setting: Setting
    offsets: Array  # in firm-relative units
    prior: float
    trials: list[dict[str, float | None]]
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def votes(self, rows: list[Observation]) -> list[Vote | None]:
        z, mask = self.representation.embed(rows)
        return query_votes(rows, z, mask, self.pool, self.normalised, self.beats, self.setting)

    def predict(self, rows: list[Observation]) -> Forecast:
        base, _ = base_points(rows, self.base, self.center)
        scale, _ = self.scaler.scales(rows)
        votes = self.votes(rows)
        point = base + scale * shifts(votes)
        spread = scale[:, None] * np.array(
            [
                self.offsets if v is None else SHRINK * v.spread + (1 - SHRINK) * self.offsets
                for v in votes
            ]
        )
        probability = np.array(
            [
                self.prior
                if v is None
                else (v.effective * v.beat + BEAT_STRENGTH * self.prior)
                / (v.effective + BEAT_STRENGTH)
                for v in votes
            ]
        )
        return bounded(point, point + spread[:, 0], point + spread[:, 1], probability)

    def describe(self, config: Design) -> dict[str, object]:
        dimensions = sorted({int(t["dimension"] or 0) for t in self.trials})
        s = self.setting
        return dict(
            kind="analogue",
            variant=self.variant,
            blocks=list(self.representation.blocks),
            dimension=s.dimension,
            neighbours=s.k,
            temperature=s.temperature,
            grid_edge=dict(
                dimension=edge(s.dimension, dimensions),
                neighbours=edge(s.k, config.analog_neighbours),
                temperature=None
                if s.temperature is None
                else edge(s.temperature, config.analog_temperatures),
            ),
            min_history=MIN_HISTORY,
            shrink=SHRINK,
            beat_strength=BEAT_STRENGTH,
            prior=self.prior,
            center=self.center,
            residual_offsets=self.offsets.tolist(),
            scale_floor=self.scaler.floor,
            pooled_scale=self.scaler.pooled,
            clip=self.clip.tolist(),
            pool_size=len(self.pool.keys),
            trials=self.trials,
            diagnostics=self.diagnostics,
        )


def pool_coverage(mask: Mask) -> int:
    """Rows with no usable block (empty windows or too little firm history)."""
    return int((~mask.any(axis=1)).sum())


def fit_analogue(
    target: Target,
    rep: Representation,
    pool: Pool,
    train: list[Observation],
    valid: list[Observation],
    base: FirmBias,
    config: Design,
    within: tuple[Representation, Pool] | None,
) -> Analogue:
    y, check = outcomes(train, target), outcomes(valid, target)
    center = float(np.quantile(y, 0.5))
    train_base, train_fallbacks = base_points(train, base, center)
    valid_base, valid_fallbacks = base_points(valid, base, center)
    residuals = y - train_base
    beats = (y > 0).astype(float)
    scaler = fit_scaler(train, residuals, SCALE_FLOORS[target])
    train_scale, train_scale_fallbacks = scaler.scales(train)
    valid_scale, valid_scale_fallbacks = scaler.scales(valid)
    raw = residuals / train_scale
    clip = np.quantile(raw, CLIP)
    normalised = np.clip(raw, clip[0], clip[1])
    vz, vmask = rep.embed(valid)
    assert rep.pca is not None
    scored = []
    for s in candidates(config, int(rep.pca.n_components_)):
        votes = query_votes(valid, vz, vmask, pool, normalised, beats, s)
        scored.append((mae(valid_base + valid_scale * shifts(votes), check), s))
    _, setting = min(scored, key=lambda c: simplest(*c))
    # Leave-firm-out training scores: the row, its firm and labels not yet public are excluded.
    train_votes = query_votes(train, pool.z, pool.mask, pool, normalised, beats, setting)
    train_point = train_base + train_scale * shifts(train_votes)
    offsets = np.quantile((y - train_point) / train_scale, [0.1, 0.9])
    valid_votes = query_votes(valid, vz, vmask, pool, normalised, beats, setting)
    diagnostics: dict[str, Any] = dict(
        training_leave_firm_out_mae=mae(train_point, y),
        training_leave_firm_out_median_vote_mae=mae(
            train_base + train_scale * medians(train_votes), y
        ),
        training_base_mae=mae(train_base, y),
        validation_median_vote_mae=mae(valid_base + valid_scale * medians(valid_votes), check),
        validation_base_mae=mae(valid_base, check),
        base_fallbacks=dict(train=train_fallbacks, validation=valid_fallbacks),
        scale_fallbacks=dict(train=train_scale_fallbacks, validation=valid_scale_fallbacks),
        scale_quantiles=dict(
            train=np.quantile(train_scale, [0.1, 0.5, 0.9]).tolist(),
            validation=np.quantile(valid_scale, [0.1, 0.5, 0.9]).tolist(),
        ),
        clipped=int(np.count_nonzero(raw != normalised)),
        without_blocks=dict(train=pool_coverage(pool.mask), validation=pool_coverage(vmask)),
        without_neighbours=dict(
            train=sum(v is None for v in train_votes),
            validation=sum(v is None for v in valid_votes),
        ),
        mean_neighbours=dict(
            train=float(np.mean([len(v.indices) for v in train_votes if v] or [0])),
            validation=float(np.mean([len(v.indices) for v in valid_votes if v] or [0])),
        ),
        mean_neighbour_cosine=dict(
            validation=mean_cosine(valid, vz, vmask, pool, valid_votes, setting)
        ),
        neighbour_mix=dict(
            train=neighbour_mix(train, train_votes, pool),
            validation=neighbour_mix(valid, valid_votes, pool),
        ),
    )
    if within is not None:
        wrep, wpool = within
        wz, wmask = wrep.embed(valid)
        same = query_votes(valid, wz, wmask, wpool, normalised, beats, setting, same_firm=True)
        diagnostics["within_firm"] = dict(
            validation_mae=mae(valid_base + valid_scale * shifts(same), check),
            without_neighbours=sum(v is None for v in same),
        )
    trials: list[dict[str, float | None]] = [
        {
            "dimension": s.dimension,
            "neighbours": s.k,
            "temperature": s.temperature,
            "validation_mae": loss,
        }
        for loss, s in scored
    ]
    return Analogue(
        rep.variant,
        target,
        rep,
        pool,
        residuals,
        normalised,
        clip,
        scaler,
        beats,
        base,
        center,
        setting,
        offsets,
        float(np.mean(y > 0)),
        trials,
        diagnostics,
    )


def mean_cosine(
    rows: list[Observation],
    z: Array,
    mask: Mask,
    pool: Pool,
    votes: list[Vote | None],
    setting: Setting,
) -> float | None:
    values = []
    for i, v in enumerate(votes):
        if v is not None:
            cosine, _ = similarity(z[i], mask[i], pool, setting.dimension)
            values.extend(cosine[v.indices].tolist())
    return float(np.mean(values)) if values else None


def fit_analogues(
    train: list[Observation],
    valid: list[Observation],
    config: Design,
    firm_bias: Mapping[Target, object],
) -> dict[str, dict[Target, Analogue]]:
    """Fit every analogue variant on top of the frozen `firm_bias` forecasts."""
    bases = {}
    for t in TARGETS:
        model = firm_bias[t]
        if not isinstance(model, FirmBias):
            raise TypeError("analogues need the fitted firm_bias baseline")
        bases[t] = model
    fitted: dict[str, dict[Target, Analogue]] = {}
    for variant, (subset, _) in VARIANTS.items():
        rep = fit_representation(variant, train, config)
        pool = make_pool(train, rep)
        within = None
        if subset is not None:
            raw = fit_representation(variant, train, config, demean=False)
            within = (raw, make_pool(train, raw))
        fitted[variant] = {
            t: fit_analogue(t, rep, pool, train, valid, bases[t], config, within) for t in TARGETS
        }
    return fitted
