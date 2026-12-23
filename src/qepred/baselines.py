"""Naive and off-the-shelf reference baselines. Every learned quantity uses training rows."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Protocol, runtime_checkable

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, QuantileRegressor
from sklearn.metrics import log_loss

from .dataset import Design, Observation
from .financials import TARGETS, Features, Target
from .matrix import DIMENSIONS, Array, Matrix, fit_pca, transform
from .models import Calibration, Forecast, calibrate, outcomes

if TYPE_CHECKING:
    from .analogues import Analogue

PROBABILITY_CLIP = 1e-3
CONSTANT = 1e-9  # relative standard deviation below which a column counts as constant
BEAT_TOLERANCE, BEAT_ITERATIONS = 1e-6, 100_000
QUANTILES = {"q10": 0.1, "q50": 0.5, "q90": 0.9}
LINEAR = ("fundamentals", "full", "market_control", "no_early")
# Variant: (news subset, fixed window weights, or None to choose recency weights).
SENTIMENT: dict[str, tuple[str, dict[str, float] | None]] = {
    "sentiment_all": ("all", {"early": 1.0, "middle": 1.0, "late": 1.0}),
    "sentiment_no_early": ("no_early", {"middle": 1.0, "late": 1.0}),
    "sentiment_decay": ("all", None),
}
TONE_INPUTS = ["firm_mean_surprise_last_4q", "recency_sentiment"]
TONE_GROUPS = ["surprises", "sentiment"]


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


def expand(x: Array, medians: Array, lower: Array, upper: Array, indicators: list[int]) -> Array:
    """Append missingness indicators, impute medians and clip, on a copy of the inputs."""
    flags = np.isnan(x[:, indicators]).astype(float)
    filled = np.where(np.isnan(x), medians, x)
    return np.column_stack([np.clip(filled, lower, upper), flags])


@dataclass
class Preprocessor:
    """Training-fitted missingness indicators, median imputation, clipping and scaling.

    Inputs are never modified in place, so stored features stay missing.
    """

    names: list[str]
    medians: Array
    lower: Array
    upper: Array
    complete: list[int]
    indicators: list[int]
    kept: list[int]
    mean: Array
    scale: Array
    outputs: list[str]
    groups: list[str]
    dropped: list[str]

    def apply(self, x: Array) -> Array:
        if x.shape[1] != len(self.names):
            raise ValueError("preprocessor input width changed")
        values = expand(x, self.medians, self.lower, self.upper, self.indicators)[:, self.kept]
        return np.asarray((values - self.mean) / self.scale, dtype=float)

    def unseen(self, x: Array) -> int:
        """Missing values in columns never missing in training, imputed with no indicator."""
        return int(np.isnan(x[:, self.complete]).sum())


def fit_preprocessor(x: Array, names: list[str], groups: list[str]) -> Preprocessor:
    missing = np.isnan(x)
    observed = ~missing.all(axis=0)
    medians, lower, upper = np.zeros(x.shape[1]), np.zeros(x.shape[1]), np.zeros(x.shape[1])
    if observed.any():
        medians[observed] = np.nanmedian(x[:, observed], axis=0)
        lower[observed], upper[observed] = np.nanquantile(x[:, observed], [0.01, 0.99], axis=0)
    # Columns that share a training missingness pattern (a window's components and its
    # sentiment, for example) share one indicator.
    patterns: dict[bytes, int] = {}
    for j in np.flatnonzero(missing.any(axis=0)):
        patterns.setdefault(missing[:, j].tobytes(), int(j))
    indicators = list(patterns.values())
    every = names + [f"missing:{names[j]}" for j in indicators]
    every_groups = groups + [groups[j] for j in indicators]
    expanded = expand(x, medians, lower, upper, indicators)
    # Constant columns, up to floating-point noise in derived features, carry no signal.
    spread = expanded.std(axis=0)
    varies = spread > CONSTANT * np.maximum(1.0, np.abs(expanded.mean(axis=0)))
    kept = [int(j) for j in np.flatnonzero(varies)]
    return Preprocessor(
        names,
        medians,
        lower,
        upper,
        [int(j) for j in np.flatnonzero(~missing.any(axis=0))],
        indicators,
        kept,
        expanded[:, kept].mean(axis=0),
        spread[kept],
        [every[j] for j in kept],
        [every_groups[j] for j in kept],
        [every[j] for j in np.flatnonzero(~varies)],
    )


def quantile_fit(z: Array, y: Array, quantile: float, alpha: float) -> QuantileRegressor:
    return QuantileRegressor(quantile=quantile, alpha=alpha, solver="highs").fit(z, y)


def linear_forecast(
    quantiles: dict[str, QuantileRegressor],
    classifier: LogisticRegression,
    calibration: Calibration,
    z: Array,
) -> Forecast:
    low, median, high = [np.asarray(quantiles[k].predict(z), dtype=float) for k in QUANTILES]
    margins = np.asarray(classifier.decision_function(z), dtype=float)
    return bounded(median, low, high, calibration.apply(margins))


def coefficients(
    quantiles: dict[str, QuantileRegressor], classifier: LogisticRegression
) -> dict[str, Array]:
    return {k: np.asarray(q.coef_, dtype=float) for k, q in quantiles.items()} | {
        "beat": np.asarray(classifier.coef_[0], dtype=float)
    }


@dataclass
class LinearModel:
    kind: ClassVar[str] = "linear"
    name: str
    target: Target
    pca: PCA | None
    dimension: int
    alpha: float
    features: list[str]
    groups: list[str]
    preprocessor: Preprocessor
    quantiles: dict[str, QuantileRegressor]
    beat_alpha: float
    classifier: LogisticRegression
    calibration: Calibration
    trials: list[dict[str, float]]
    beat_trials: list[dict[str, float]]

    def inputs(self, rows: list[Observation]) -> Array:
        design = transform(rows, self.name, self.pca).select(self.dimension)
        if design.names != self.features:
            raise ValueError("feature order changed")
        return design.x

    def forecast(self, x: Array) -> Forecast:
        z = self.preprocessor.apply(x)
        return linear_forecast(self.quantiles, self.classifier, self.calibration, z)

    def predict(self, rows: list[Observation]) -> Forecast:
        return self.forecast(self.inputs(rows))

    def unseen(self, rows: list[Observation]) -> int:
        return self.preprocessor.unseen(self.inputs(rows))

    def details(self) -> dict[str, object]:
        """Extra selection details for subclasses with their own inputs."""
        return {}


def beat_classifier(z: Array, y: Array, alpha: float, seed: int) -> LogisticRegression:
    """L1 logistic regression; scikit-learn divides the penalty by n, so scale it back.

    SAGA is sequential and seeded. The default Newton coordinate-descent solvers gave
    last-digit differences between identical fits on this machine. A tolerance of 1e-6
    matches their optimum to about six digits on the fixture. When every slope is zero
    SAGA stops after one epoch with an unconverged intercept, but the margin is then
    constant, so the calibrated probability is unaffected.
    """
    return LogisticRegression(
        l1_ratio=1.0,
        alpha=alpha * len(y),
        solver="saga",
        tol=BEAT_TOLERANCE,
        max_iter=BEAT_ITERATIONS,
        random_state=seed,
    ).fit(z, y > 0)


def select_beat(
    z: Array, y: Array, check: Array, valid: Array, grid: list[float], seed: int
) -> tuple[float, LogisticRegression, Calibration, list[dict[str, float]]]:
    """Choose the classifier's own L1 penalty by validation log loss after Platt scaling.

    Validation already calibrates every classifier, so this is the same use of it.
    """
    trials: list[dict[str, float]] = []
    best = None
    for alpha in grid:
        classifier = beat_classifier(z, y, alpha, seed)
        margins = np.asarray(classifier.decision_function(check), dtype=float)
        calibration = calibrate(margins, valid)
        p = calibration.apply(margins)
        loss = float(log_loss(valid > 0, p, labels=[0, 1]))
        nonzero = int(np.count_nonzero(classifier.coef_))
        trials.append(
            {
                "beat_alpha": alpha,
                "validation_log_loss": loss,
                "nonzero": nonzero,
                "iterations": int(classifier.n_iter_[0]),
                "converged": int(classifier.n_iter_[0]) < BEAT_ITERATIONS,
            }
        )
        # Ties go to the larger penalty.
        if best is None or (loss, -alpha) < (best[0], -best[1]):
            best = (loss, alpha, classifier, calibration)
    if best is None:
        raise ValueError("empty beat_alphas grid")
    _, alpha, classifier, calibration = best
    return alpha, classifier, calibration, trials


def select_linear(
    name: str,
    target: Target,
    pca: PCA | None,
    training: Matrix,
    validation: Matrix,
    y: Array,
    valid: Array,
    config: Design,
    grid: Sequence[int] | None = None,
) -> LinearModel:
    """`grid` replaces the PCA sizes with other component counts; ties go to fewer."""
    if np.unique(y > 0).size < 2:
        raise ValueError(f"{target} training needs both beat classes")
    dimensions = sorted(d for d in DIMENSIONS if d <= pca.n_components_) if pca else [0]
    if grid is not None:
        dimensions = sorted(grid)
    elif pca and not config.preliminary and len(dimensions) != len(DIMENSIONS):
        raise ValueError(f"{name}: insufficient training data for 16/32/64 comparison")
    trials: list[dict[str, float]] = []
    candidates = []
    for dimension in dimensions:
        values = training.select(dimension)
        prep = fit_preprocessor(values.x, values.names, values.groups)
        z, check = prep.apply(values.x), prep.apply(validation.select(dimension).x)
        for alpha in config.alphas:
            median = quantile_fit(z, y, 0.5, alpha)
            loss = mae(np.asarray(median.predict(check), dtype=float), valid)
            nonzero = int(np.count_nonzero(median.coef_))
            trials.append(
                {"dimension": dimension, "alpha": alpha, "validation_mae": loss, "nonzero": nonzero}
            )
            candidates.append((loss, -alpha, dimension, median, prep, values, check))
    # Ties go to the simpler candidate: larger penalty, then fewer components.
    _, negative, dimension, median, prep, values, check = min(candidates, key=lambda c: c[:3])
    alpha = -negative
    z = prep.apply(values.x)
    quantiles = {
        "q10": quantile_fit(z, y, 0.1, alpha),
        "q50": median,
        "q90": quantile_fit(z, y, 0.9, alpha),
    }
    beat_alpha, classifier, calibration, beat_trials = select_beat(
        z, y, check, valid, config.beat_alphas, config.seed
    )
    return LinearModel(
        name,
        target,
        pca,
        dimension,
        alpha,
        values.names,
        values.groups,
        prep,
        quantiles,
        beat_alpha,
        classifier,
        calibration,
        trials,
        beat_trials,
    )


def fit_linear(
    name: str, train: list[Observation], valid: list[Observation], config: Design
) -> dict[Target, LinearModel]:
    pca = fit_pca(train, name, config.seed)
    x, v = transform(train, name, pca), transform(valid, name, pca)
    return {
        t: select_linear(name, t, pca, x, v, outcomes(train, t), outcomes(valid, t), config)
        for t in TARGETS
    }


def edge(value: float, grid: Sequence[float]) -> bool:
    return value in (min(grid), max(grid))


def group_sums(values: Array, groups: list[str]) -> dict[str, float]:
    labels = np.array(groups)
    return {g: float(np.abs(values[labels == g]).sum()) for g in dict.fromkeys(groups)}


def intercepts(
    quantiles: dict[str, QuantileRegressor], classifier: LogisticRegression
) -> dict[str, float]:
    return {k: float(q.intercept_) for k, q in quantiles.items()} | {
        "beat": float(classifier.intercept_[0])
    }


def linear_report(model: LinearModel, config: Design) -> dict[str, object]:
    """Selection details: grid scores, choice, edges and standardized coefficients."""
    prep = model.preprocessor
    values = coefficients(model.quantiles, model.classifier)
    dimensions = sorted({int(t["dimension"]) for t in model.trials})
    return dict(
        feature_set=model.name,
        dimension=model.dimension,
        alpha=model.alpha,
        beat_alpha=model.beat_alpha,
        grid_edge=dict(
            alpha=edge(model.alpha, config.alphas),
            dimension=edge(model.dimension, dimensions),
            beat_alpha=edge(model.beat_alpha, config.beat_alphas),
        ),
        calibration=model.calibration.method,
        trials=model.trials,
        beat_trials=model.beat_trials,
        features=model.features,
        inputs=prep.outputs,
        indicators=[prep.names[j] for j in prep.indicators],
        dropped=prep.dropped,
        intercepts=intercepts(model.quantiles, model.classifier),
        coefficients={
            k: dict(zip(prep.outputs, v.tolist(), strict=True)) for k, v in values.items()
        },
        group_abs_sums={k: group_sums(v, prep.groups) for k, v in values.items()},
        nonzero={k: int(np.count_nonzero(v)) for k, v in values.items()},
    )


def recency_sentiment(values: Features, weights: dict[str, float]) -> float | None:
    """Count-weighted mean window sentiment. Empty or zero-weight windows drop out."""
    numerator = denominator = 0.0
    for window, weight in weights.items():
        count = values[f"{window}_article_count"]
        if not weight or not count:
            continue
        mean = values[f"{window}_mean_sentiment"]
        if mean is None:
            raise ValueError(f"{window} window has articles but no mean sentiment")
        numerator += weight * count * mean
        denominator += weight * count
    return numerator / denominator if denominator else None


def decay_weights(decay: float) -> dict[str, float]:
    """Weights (λ², λ, 1): λ = 0 is late only, 1 is equal, above 1 favours early news."""
    return {"early": decay**2, "middle": decay, "late": 1.0}


def tone_inputs(
    rows: list[Observation], target: Target, subset: str, weights: dict[str, float]
) -> Array:
    """Firm four-quarter mean surprise (previous on fallback) and recency sentiment."""
    _, average, _ = firm_history(rows, target)
    tone = [recency_sentiment(r.news[subset].values, weights) for r in rows]
    return np.column_stack([average, [np.nan if v is None else v for v in tone]])


@dataclass
class SentimentModel:
    variant: str
    target: Target
    subset: str
    weights: dict[str, float]
    decay: float | None
    preprocessor: Preprocessor
    quantiles: dict[str, QuantileRegressor]
    classifier: LogisticRegression
    calibration: Calibration
    trials: list[dict[str, float]]

    def inputs(self, rows: list[Observation]) -> Array:
        return tone_inputs(rows, self.target, self.subset, self.weights)

    def predict(self, rows: list[Observation]) -> Forecast:
        z = self.preprocessor.apply(self.inputs(rows))
        return linear_forecast(self.quantiles, self.classifier, self.calibration, z)

    def unseen(self, rows: list[Observation]) -> int:
        return self.preprocessor.unseen(self.inputs(rows))


def tone_fit(
    x: Array, y: Array
) -> tuple[Preprocessor, dict[str, QuantileRegressor], LogisticRegression]:
    """Three unpenalized parameters per quantile and a default logistic classifier."""
    prep = fit_preprocessor(x, TONE_INPUTS, TONE_GROUPS)
    z = prep.apply(x)
    quantiles = {k: quantile_fit(z, y, q, 0.0) for k, q in QUANTILES.items()}
    return prep, quantiles, LogisticRegression().fit(z, y > 0)


def simplest_decay(loss: float, decay: float | None) -> tuple[float, float, float]:
    """Ties go to equal weighting (λ = 1), the no-recency reference, then to smaller λ."""
    return (loss, 0.0, 0.0) if decay is None else (loss, abs(decay - 1), decay)


def fit_tone(
    variant: str, target: Target, train: list[Observation], valid: list[Observation], config: Design
) -> SentimentModel:
    subset, fixed = SENTIMENT[variant]
    y, check = outcomes(train, target), outcomes(valid, target)
    if np.unique(y > 0).size < 2:
        raise ValueError(f"{target} training needs both beat classes")
    decays: list[float | None] = [None] if fixed else list(config.recency_lambdas)
    trials: list[dict[str, float]] = []
    best = None
    for decay in decays:
        weights = fixed if decay is None else decay_weights(decay)
        assert weights is not None
        prep, quantiles, classifier = tone_fit(tone_inputs(train, target, subset, weights), y)
        z = prep.apply(tone_inputs(valid, target, subset, weights))
        loss = mae(np.asarray(quantiles["q50"].predict(z), dtype=float), check)
        trials.append({"validation_mae": loss} | ({} if decay is None else {"lambda": decay}))
        if best is None or simplest_decay(loss, decay) < simplest_decay(best[0], best[1]):
            best = (loss, decay, weights, prep, quantiles, classifier, z)
    assert best is not None
    _, decay, weights, prep, quantiles, classifier, z = best
    calibration = calibrate(np.asarray(classifier.decision_function(z), dtype=float), check)
    return SentimentModel(
        variant, target, subset, weights, decay, prep, quantiles, classifier, calibration, trials
    )


def fit_sentiment(
    variant: str, train: list[Observation], valid: list[Observation], config: Design
) -> dict[Target, SentimentModel]:
    return {t: fit_tone(variant, t, train, valid, config) for t in TARGETS}


def sentiment_report(model: SentimentModel, config: Design) -> dict[str, object]:
    """Selection details: weights, the λ profile, edges and standardized coefficients."""
    prep = model.preprocessor
    values = coefficients(model.quantiles, model.classifier)
    return dict(
        subset=model.subset,
        weights=model.weights,
        decay=model.decay,
        grid_edge=None if model.decay is None else edge(model.decay, config.recency_lambdas),
        calibration=model.calibration.method,
        trials=model.trials,
        inputs=prep.outputs,
        indicators=[prep.names[j] for j in prep.indicators],
        dropped=prep.dropped,
        clip=dict(lower=prep.lower.tolist(), upper=prep.upper.tolist()),
        medians=prep.medians.tolist(),
        intercepts=intercepts(model.quantiles, model.classifier),
        coefficients={
            k: dict(zip(prep.outputs, v.tolist(), strict=True)) for k, v in values.items()
        },
    )


@runtime_checkable
class Reported(Protocol):
    """A model defined outside this module that reports its own selection details."""

    def predict(self, rows: list[Observation]) -> Forecast: ...

    def report(self, config: Design) -> dict[str, object]: ...


class External(Protocol):
    """A reference model defined in another module, which describes itself."""

    def predict(self, rows: list[Observation]) -> Forecast: ...

    def describe(self, config: Design) -> dict[str, object]: ...


@runtime_checkable
class Imputed(Protocol):
    """A reference model that counts inputs it imputes outside training."""

    def unseen(self, rows: list[Observation]) -> int: ...


type Reference = (
    ConstantShift | FirmBias | LinearModel | SentimentModel | Reported | Analogue | External
)


def fit_baselines(
    train: list[Observation], valid: list[Observation], config: Design
) -> dict[str, dict[Target, Reference]]:
    """Fit every reference baseline. Call before any holdout feature is built."""
    fitted: dict[str, dict[Target, Reference]] = {
        "median_shift": {t: median_shift(outcomes(train, t)) for t in TARGETS},
        "mean_shift": {t: mean_shift(outcomes(train, t)) for t in TARGETS},
        "firm_bias": {t: fit_firm_bias(train, valid, t, config) for t in TARGETS},
    }
    for name in LINEAR:
        fitted[f"linear_{name}"] = {**fit_linear(name, train, valid, config)}
    for variant in SENTIMENT:
        fitted[variant] = {**fit_sentiment(variant, train, valid, config)}
    return fitted


def firm_report(model: FirmBias, config: Design) -> dict[str, object]:
    return dict(
        w=model.w,
        kappa=model.kappa,
        strength=model.strength,
        center=model.center,
        residual_quantiles=model.residual_quantiles.tolist(),
        prior=model.prior,
        grid_edge=dict(
            kappa=edge(model.kappa, config.shrinkage),
            w=None if model.w is None else edge(model.w, config.persistence_weights),
            strength=edge(model.strength, config.beat_strengths),
        ),
        trials=model.trials,
        strengths=model.strengths,
        fallbacks=model.fallbacks,
    )


def describe(model: Reference, config: Design) -> dict[str, object]:
    """Selection details for `selection.json`."""
    if isinstance(model, Reported):
        return model.report(config)
    if isinstance(model, ConstantShift):
        return dict(
            kind="constant_shift",
            shift=model.shift,
            quantiles=model.quantiles.tolist(),
            beat_rate=model.beat_rate,
        )
    if isinstance(model, FirmBias):
        return {"kind": "firm_bias", **firm_report(model, config)}
    if isinstance(model, LinearModel):
        return {"kind": model.kind, **linear_report(model, config), **model.details()}
    if isinstance(model, SentimentModel):
        return {"kind": "sentiment", **sentiment_report(model, config)}
    return model.describe(config)


def imputations(
    fitted: dict[str, dict[Target, Reference]], rows: list[Observation]
) -> dict[str, dict[Target, int]]:
    """Values missing only outside training, imputed with no indicator, per model."""
    counts = {}
    for name, pair in fitted.items():
        found = {
            t: m.unseen(rows)
            for t, m in pair.items()
            if isinstance(m, (LinearModel, SentimentModel, Imputed))
        }
        if found:
            counts[name] = found
    return counts
