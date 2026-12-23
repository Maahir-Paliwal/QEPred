"""Linear quantile and logistic models on extracted news signals (docs/news/news-llm-extract.md).

Inputs come from `Observation.news['extract_<subset>']`, which `extract.attach` adds. The
models reuse the `linear_*` machinery: training-fitted indicators, imputation, clipping
and scaling; L1 quantile regression with the penalty chosen by validation MAE; and an L1
logistic beat classifier with its own penalty grid, Platt-calibrated on validation.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression, QuantileRegressor

from .baselines import (
    Preprocessor,
    coefficients,
    edge,
    firm_history,
    fit_preprocessor,
    group_sums,
    intercepts,
    linear_forecast,
    mae,
    quantile_fit,
    select_beat,
)
from .dataset import Design, Observation
from .extract import KEY, SIGNALS, SUBSETS, feature_names
from .financials import TARGETS, Target
from .matrix import Array, Matrix, transform
from .models import Calibration, Forecast, outcomes

# Model name: (signal subset, whether the linear_fundamentals inputs are included).
EXTRACT_MODELS: dict[str, tuple[str, bool]] = {
    "extract_signals": ("all", False),
    "extract_full": ("all", True),
    "extract_no_early": ("no_early", True),
}


def signal_matrix(rows: list[Observation], subset: str) -> Matrix:
    names = feature_names(subset)
    key = KEY.format(subset)
    missing = [r.event.key for r in rows if key not in r.news]
    if missing:
        raise KeyError(f"rows lack {key} features (run with --extract-cache): {missing[:3]}")
    x = np.asarray([[r.news[key].values[k] for k in names] for r in rows], dtype=float)
    groups = [f"extract_{k.split('_', 1)[0]}" for k in names]
    return Matrix([f"extract_{k}" for k in names], groups, x)


def extract_inputs(rows: list[Observation], name: str, target: Target) -> Matrix:
    subset, fundamentals = EXTRACT_MODELS[name]
    signals = signal_matrix(rows, subset)
    if fundamentals:
        base = transform(rows, "fundamentals", None)
    else:
        _, average, _ = firm_history(rows, target)
        base = Matrix(["firm_mean_surprise_last_4q"], ["surprises"], average[:, None])
    return Matrix(
        base.names + signals.names, base.groups + signals.groups, np.hstack([base.x, signals.x])
    )


def ranks(values: Array) -> Array:
    """Average ranks, ties sharing their mean rank."""
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    result = np.empty(len(values))
    start = 0
    while start < len(values):
        stop = start
        while stop + 1 < len(values) and sorted_values[stop + 1] == sorted_values[start]:
            stop += 1
        result[order[start : stop + 1]] = (start + stop) / 2
        start = stop + 1
    return result


def rank_correlation(x: Array, y: Array) -> float | None:
    keep = ~np.isnan(x)
    if keep.sum() < 3:
        return None
    a, b = ranks(x[keep]), ranks(y[keep])
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def associations(rows: list[Observation]) -> dict[str, dict[str, float | int | None]]:
    """Descriptive only: each overall signal share's mean and its rank correlation with
    each target's surprise, plus the net score's sign agreement with the surprise."""
    m = signal_matrix(rows, "all")
    result: dict[str, dict[str, float | int | None]] = {}
    y = {t: outcomes(rows, t) for t in TARGETS}
    for j, name in enumerate(m.names):
        if not name.startswith("extract_overall_"):
            continue
        x = m.x[:, j]
        item: dict[str, float | int | None] = dict(
            observed=int((~np.isnan(x)).sum()), mean=float(np.nanmean(x))
        )
        for t in TARGETS:
            item[f"spearman_{t}"] = rank_correlation(x, y[t])
            if name.endswith("net_signal"):
                keep = ~np.isnan(x) & (x != 0) & (y[t] != 0)
                agree = np.sign(x[keep]) == np.sign(y[t][keep])
                item[f"sign_agreement_{t}"] = float(agree.mean()) if keep.any() else None
        result[name] = item
    return result


@dataclass
class ExtractModel:
    name: str
    target: Target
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
    descriptive: dict[str, object]

    def inputs(self, rows: list[Observation]) -> Array:
        design = extract_inputs(rows, self.name, self.target)
        if design.names != self.features:
            raise ValueError("feature order changed")
        return design.x

    def predict(self, rows: list[Observation]) -> Forecast:
        z = self.preprocessor.apply(self.inputs(rows))
        return linear_forecast(self.quantiles, self.classifier, self.calibration, z)

    def unseen(self, rows: list[Observation]) -> int:
        return self.preprocessor.unseen(self.inputs(rows))

    def report(self, config: Design) -> dict[str, object]:
        prep = self.preprocessor
        values = coefficients(self.quantiles, self.classifier)
        return dict(
            kind="extract",
            subset=EXTRACT_MODELS[self.name][0],
            signals=list(SIGNALS),
            alpha=self.alpha,
            beat_alpha=self.beat_alpha,
            grid_edge=dict(
                alpha=edge(self.alpha, config.alphas),
                beat_alpha=edge(self.beat_alpha, config.beat_alphas),
            ),
            calibration=self.calibration.method,
            trials=self.trials,
            beat_trials=self.beat_trials,
            features=self.features,
            inputs=prep.outputs,
            indicators=[prep.names[j] for j in prep.indicators],
            dropped=prep.dropped,
            intercepts=intercepts(self.quantiles, self.classifier),
            coefficients={
                k: dict(zip(prep.outputs, v.tolist(), strict=True)) for k, v in values.items()
            },
            group_abs_sums={k: group_sums(v, prep.groups) for k, v in values.items()},
            nonzero={k: int(np.count_nonzero(v)) for k, v in values.items()},
            descriptive=self.descriptive,
        )


def fit_extract(
    name: str,
    target: Target,
    train: list[Observation],
    valid: list[Observation],
    config: Design,
    descriptive: dict[str, object],
) -> ExtractModel:
    y, check = outcomes(train, target), outcomes(valid, target)
    if np.unique(y > 0).size < 2:
        raise ValueError(f"{target} training needs both beat classes")
    training, validation = extract_inputs(train, name, target), extract_inputs(valid, name, target)
    prep = fit_preprocessor(training.x, training.names, training.groups)
    z, held = prep.apply(training.x), prep.apply(validation.x)
    trials: list[dict[str, float]] = []
    candidates = []
    for alpha in config.alphas:
        median = quantile_fit(z, y, 0.5, alpha)
        loss = mae(np.asarray(median.predict(held), dtype=float), check)
        trials.append(
            {"alpha": alpha, "validation_mae": loss, "nonzero": int(np.count_nonzero(median.coef_))}
        )
        candidates.append((loss, -alpha, median))
    # Ties go to the larger penalty.
    _, negative, median = min(candidates, key=lambda c: c[:2])
    alpha = -negative
    quantiles = {
        "q10": quantile_fit(z, y, 0.1, alpha),
        "q50": median,
        "q90": quantile_fit(z, y, 0.9, alpha),
    }
    beat_alpha, classifier, calibration, beat_trials = select_beat(
        z, y, held, check, config.beat_alphas, config.seed
    )
    return ExtractModel(
        name,
        target,
        alpha,
        training.names,
        training.groups,
        prep,
        quantiles,
        beat_alpha,
        classifier,
        calibration,
        trials,
        beat_trials,
        descriptive,
    )


def fit_extract_models(
    train: list[Observation], valid: list[Observation], config: Design
) -> dict[str, dict[Target, ExtractModel]]:
    """Fit every extraction model. Call before any holdout feature is built."""
    if not set(SUBSETS) >= {s for s, _ in EXTRACT_MODELS.values()}:
        raise ValueError("unknown signal subset")
    descriptive: dict[str, object] = {
        "train": associations(train),
        "validation": associations(valid),
    }
    return {
        name: {t: fit_extract(name, t, train, valid, config, descriptive) for t in TARGETS}
        for name in EXTRACT_MODELS
    }
