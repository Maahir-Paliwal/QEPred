"""Per-target XGBoost quantiles, explicit beat classifiers and validation calibration."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import xgboost as xgb
from sklearn.decomposition import PCA
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from .dataset import Design, Observation
from .financials import TARGETS, Target
from .matrix import DIMENSIONS, Array, Matrix, fit_pca, transform


def outcomes(rows: list[Observation], target: Target) -> Array:
    return np.array([r.y[target] for r in rows], dtype=float)


def matrix(x: Array, y: Array | None = None) -> xgb.DMatrix:
    return xgb.DMatrix(x, label=y, nthread=1)


def predict(tree: xgb.Booster, x: Array) -> Array:
    return np.asarray(tree.inplace_predict(x), dtype=float)


def train(x: Array, y: Array, depth: int, config: Design, quantile: float | None) -> xgb.Booster:
    params: dict[str, Any] = dict(
        max_depth=depth, eta=0.06, seed=config.seed, nthread=1, tree_method="hist"
    )
    if quantile is None:
        params.update(objective="binary:logistic")
    else:
        params.update(objective="reg:quantileerror", quantile_alpha=quantile)
    return xgb.train(params, matrix(x, y), num_boost_round=config.rounds)


@dataclass
class Calibration:
    method: str
    estimator: Any

    def apply(self, margins: Array) -> Array:
        if self.method == "isotonic":
            return np.asarray(self.estimator.predict(margins), dtype=float)
        return np.asarray(self.estimator.predict_proba(margins[:, None])[:, 1], dtype=float)


def margins(tree: xgb.Booster, x: Array) -> Array:
    return np.asarray(tree.inplace_predict(x, predict_type="margin"), dtype=float)


def calibrate(scores: Array, y: Array) -> Calibration:
    classes = y > 0
    smaller = min(int(classes.sum()), int((~classes).sum()))
    if not smaller:
        raise ValueError("validation needs both beats and non-beats for calibration")
    if len(y) >= 1000 and smaller >= 100:
        return Calibration(
            "isotonic", IsotonicRegression(out_of_bounds="clip").fit(scores, classes)
        )
    return Calibration("Platt", LogisticRegression().fit(scores[:, None], classes))


@dataclass
class Forecast:
    point: Array
    low: Array
    median: Array
    high: Array
    probability: Array
    crossings: int = 0


@dataclass
class Baseline:
    quantiles: Array
    beat_rate: float

    def forecast(self, count: int) -> Forecast:
        low, median, high = [np.full(count, v) for v in self.quantiles]
        # The point forecast is consensus. Probability and interval references are empirical.
        return Forecast(np.zeros(count), low, median, high, np.full(count, self.beat_rate))


def baseline(y: Array) -> Baseline:
    return Baseline(np.quantile(y, [0.1, 0.5, 0.9]), float(np.mean(y > 0)))


@dataclass
class Model:
    name: str
    target: Target
    pca: PCA | None
    dimension: int
    depth: int
    features: list[str]
    groups: list[str]
    trials: list[dict[str, float]]
    trees: dict[str, xgb.Booster]
    calibration: Calibration

    def inputs(self, rows: list[Observation]) -> Array:
        design = transform(rows, self.name, self.pca).select(self.dimension)
        if design.names != self.features:
            raise ValueError("feature order changed")
        return design.x

    def forecast(self, x: Array) -> Forecast:
        low, median, high = [predict(self.trees[k], x) for k in ("q10", "q50", "q90")]
        crossings = int(np.count_nonzero((low > median) | (high < median)))
        p = self.calibration.apply(margins(self.trees["beat"], x))
        return Forecast(
            median, np.minimum(low, median), median, np.maximum(high, median), p, crossings
        )


def select(
    name: str,
    target: Target,
    pca: PCA | None,
    training: Matrix,
    validation: Matrix,
    y: Array,
    valid: Array,
    config: Design,
    grid: Sequence[int] | None = None,
) -> Model:
    """`grid` replaces the PCA sizes with other component counts, tried in its order."""
    if np.unique(y > 0).size < 2:
        raise ValueError(f"{target} training needs both beat classes")
    trials = []
    best = None
    dimensions = [d for d in DIMENSIONS if d <= pca.n_components_] if pca else [0]
    if grid is not None:
        dimensions = list(grid)
    elif pca and not config.preliminary and len(dimensions) != len(DIMENSIONS):
        raise ValueError(f"{name}: insufficient training data for 16/32/64 comparison")
    for dimension in dimensions:
        values = training.select(dimension)
        check = validation.select(dimension)
        for depth in config.depths:
            tree = train(values.x, y, depth, config, 0.5)
            loss = float(np.mean(np.abs(predict(tree, check.x) - valid)))
            trials.append({"dimension": dimension, "depth": depth, "validation_mae": loss})
            if best is None or loss < best[0]:
                best = (loss, tree, dimension, depth)
    if best is None:
        raise ValueError("empty candidate grid")
    _, median, dimension, depth = best
    values = training.select(dimension)
    trees = {
        "q10": train(values.x, y, depth, config, 0.1),
        "q50": median,
        "q90": train(values.x, y, depth, config, 0.9),
        "beat": train(values.x, (y > 0).astype(float), depth, config, None),
    }
    calibration = calibrate(margins(trees["beat"], validation.select(dimension).x), valid)
    return Model(
        name, target, pca, dimension, depth, values.names, values.groups, trials, trees, calibration
    )


def fit(
    name: str, training: list[Observation], validation: list[Observation], config: Design
) -> dict[Target, Model]:

    pca = fit_pca(training, name, config.seed)
    x = transform(training, name, pca)
    v = transform(validation, name, pca)
    return {
        target: select(
            name,
            target,
            pca,
            x,
            v,
            outcomes(training, target),
            outcomes(validation, target),
            config,
        )
        for target in TARGETS
    }
