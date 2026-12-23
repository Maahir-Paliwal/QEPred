"""Naive and off-the-shelf reference baselines. Every learned quantity uses training rows."""

from dataclasses import dataclass

import numpy as np

from .dataset import Design, Observation
from .financials import TARGETS, Target
from .matrix import Array
from .models import Forecast, outcomes

PROBABILITY_CLIP = 1e-3


def mae(prediction: Array, y: Array) -> float:
    return float(np.mean(np.abs(prediction - y)))


def bounded(point: Array, low: Array, high: Array, probability: Array) -> Forecast:
    """Clamp crossed bounds to the median, as `Model.forecast` does, and count crossings."""
    crossings = int(np.count_nonzero((low > point) | (high < point)))
    return Forecast(
        point, np.minimum(low, point), point, np.maximum(high, point), probability, crossings
    )


@dataclass
class ConstantShift:
    """Consensus plus a constant training surprise; training quantiles and beat rate."""

    quantiles: Array
    beat_rate: float
    shift: float

    def forecast(self, count: int) -> Forecast:
        low, median, high = [np.full(count, v) for v in self.quantiles]
        return Forecast(
            np.full(count, self.shift), low, median, high, np.full(count, self.beat_rate)
        )

    def predict(self, rows: list[Observation]) -> Forecast:
        return self.forecast(len(rows))


def constant_shift(y: Array, shift: float) -> ConstantShift:
    # Same quantile and beat-rate references as `models.baseline`, so only the point differs.
    return ConstantShift(np.quantile(y, [0.1, 0.5, 0.9]), float(np.mean(y > 0)), shift)


def median_shift(y: Array) -> ConstantShift:
    return constant_shift(y, float(np.quantile(y, 0.5)))


def mean_shift(y: Array) -> ConstantShift:
    """Diagnostic only: the mean is not consistent for MAE and follows a few extreme events."""
    return constant_shift(y, float(np.mean(y)))


def firm_history(rows: list[Observation], target: Target) -> tuple[Array, Array, Array]:
    """Previous surprise, four-quarter mean (previous on fallback) and the fallback mask.

    Only prior-release fields from `financials.history` are read.
    """
    previous, average, fallback = [], [], []
    for r in rows:
        values = r.groups["surprises"]
        p = values[f"previous_{target}_surprise"]
        if p is None:
            raise ValueError(f"{r.event.key}: previous {target} surprise is required")
        a = values[f"mean_{target}_surprise_last_4q"]
        previous.append(p)
        average.append(p if a is None else a)
        fallback.append(a is None)
    return np.array(previous), np.array(average), np.array(fallback)


def firm_beats(rows: list[Observation], target: Target) -> tuple[Array, Array]:
    """Prior beats and trials: four quarters, or the previous quarter alone on fallback."""
    beats, trials = [], []
    for r in rows:
        values = r.groups["surprises"]
        rate = values[f"{target}_beat_rate_last_4q"]
        if rate is None:
            p = values[f"previous_{target}_surprise"]
            assert p is not None
            beats.append(float(p > 0))
            trials.append(1.0)
        else:
            beats.append(4 * rate)
            trials.append(4.0)
    return np.array(beats), np.array(trials)


def beta_binomial(beats: Array, trials: Array, prior: float, strength: float) -> Array:
    return np.asarray((beats + strength * prior) / (trials + strength), dtype=float)


def clipped_log_loss(p: Array, y: Array) -> float:
    """Mean log loss of beat probabilities; ties (y = 0) count as non-beats."""
    q = np.clip(p, PROBABILITY_CLIP, 1 - PROBABILITY_CLIP)
    return float(-np.mean(np.where(y > 0, np.log(q), np.log(1 - q))))


@dataclass
class FirmBias:
    target: Target
    w: float | None
    kappa: float
    center: float
    residual_quantiles: Array
    prior: float
    strength: float
    trials: list[dict[str, float | None]]
    strengths: list[dict[str, float]]
    fallbacks: dict[str, int]

    def points(self, rows: list[Observation]) -> Array:
        return shrunk(rows, self.target, self.center, self.w, self.kappa)

    def predict(self, rows: list[Observation]) -> Forecast:
        point = self.points(rows)
        low, high = point + self.residual_quantiles[0], point + self.residual_quantiles[1]
        beats, trials = firm_beats(rows, self.target)
        probability = beta_binomial(beats, trials, self.prior, self.strength)
        return bounded(point, low, high, probability)


def shrunk(
    rows: list[Observation], target: Target, center: float, w: float | None, kappa: float
) -> Array:
    """Training median plus kappa times the firm signal's departure from it."""
    if w is None:
        if kappa:
            raise ValueError("a persistence weight is required when kappa > 0")
        return np.full(len(rows), center)
    previous, average, _ = firm_history(rows, target)
    signal = w * previous + (1 - w) * average
    return np.asarray(center + kappa * (signal - center), dtype=float)


def strength_profile(
    rows: list[Observation], target: Target, prior: float, grid: list[float]
) -> list[dict[str, float]]:
    """Training log loss for each beta-binomial strength. Uses no validation labels."""
    beats, trials = firm_beats(rows, target)
    y = outcomes(rows, target)
    return [
        {
            "strength": mu,
            "training_log_loss": clipped_log_loss(beta_binomial(beats, trials, prior, mu), y),
        }
        for mu in grid
    ]


def firm_grid(config: Design) -> list[tuple[float | None, float]]:
    """Kappa = 0 ignores the firm signal, so it is a single candidate whatever the weight."""
    grid: list[tuple[float | None, float]] = []
    for kappa in config.shrinkage:
        grid.extend([(w, kappa) for w in config.persistence_weights] if kappa else [(None, 0.0)])
    return grid


def fit_firm_bias(
    train: list[Observation], valid: list[Observation], target: Target, config: Design
) -> FirmBias:
    y, check = outcomes(train, target), outcomes(valid, target)
    center = float(np.quantile(y, 0.5))
    scored = [
        (mae(shrunk(valid, target, center, w, kappa), check), kappa, w)
        for w, kappa in firm_grid(config)
    ]
    # Ties go to the simpler candidate: smaller kappa, then smaller weight.
    _, kappa, w = min(scored, key=lambda s: (s[0], s[1], s[2] or 0.0))
    residuals = y - shrunk(train, target, center, w, kappa)
    prior = float(np.mean(y > 0))
    strengths = strength_profile(train, target, prior, config.beat_strengths)
    # Ties go to the larger strength, nearer the pooled base rate.
    chosen = min(strengths, key=lambda s: (s["training_log_loss"], -s["strength"]))
    return FirmBias(
        target,
        w,
        kappa,
        center,
        np.quantile(residuals, [0.1, 0.9]),
        prior,
        chosen["strength"],
        [{"w": w, "kappa": k, "validation_mae": loss} for loss, k, w in scored],
        strengths,
        {
            "train": int(firm_history(train, target)[2].sum()),
            "validation": int(firm_history(valid, target)[2].sum()),
        },
    )


def fit_firm_biases(
    train: list[Observation], valid: list[Observation], config: Design
) -> dict[Target, FirmBias]:
    return {t: fit_firm_bias(train, valid, t, config) for t in TARGETS}
