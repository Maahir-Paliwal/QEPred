"""Zero-shot language-model surprise forecasts mapped to a surprise scale on training rows.

The language model turns text into a number: its log-likelihood margin of beat over miss
(`llmprompt`). Only the map from that score to a surprise is fitted, on training rows.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from sklearn.linear_model import LogisticRegression, QuantileRegressor
from sklearn.metrics import roc_auc_score

from .baselines import (
    QUANTILES,
    Preprocessor,
    bounded,
    coefficients,
    edge,
    firm_history,
    fit_preprocessor,
    intercepts,
    quantile_fit,
)
from .dataset import Design, Observation
from .financials import TARGETS, Target
from .llmprompt import DESIGNS, VERBALISERS, Variant, key
from .matrix import Array
from .models import Calibration, Forecast, calibrate, outcomes

type Kind = Literal["zero_shot", "firm"]
# Model name: (prompt variant, inputs). The design is chosen on training rows.
LLM_MODELS: dict[str, tuple[Variant, Kind]] = {
    "llm_zero_shot": ("full", "zero_shot"),
    "llm_firm": ("full", "firm"),
    "llm_no_news": ("no_news", "firm"),
    "llm_no_early": ("no_early", "firm"),
}


def score(rows: list[Observation], variant: str, design: str, target: Target) -> Array:
    name = key(variant, design, target)
    missing = [r.event.key for r in rows if name not in r.forecasts]
    if missing:
        raise KeyError(f"no {name} score for {len(missing)} events, first {missing[0]}")
    return np.array([r.forecasts[name] for r in rows], dtype=float)


def ranks(x: Array) -> Array:
    """Ranks from 1 with ties averaged."""
    order = np.argsort(x, kind="mergesort")
    result = np.empty(len(x))
    result[order] = np.arange(1, len(x) + 1)
    values, inverse = np.unique(x, return_inverse=True)
    sums = np.bincount(inverse, weights=result)
    counts = np.bincount(inverse)
    return np.asarray((sums / counts)[inverse], dtype=float)


def spearman(x: Array, y: Array) -> float | None:
    a, b = ranks(x), ranks(y)
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def auc(x: Array, y: Array) -> float | None:
    beats = y > 0
    return float(roc_auc_score(beats, x)) if 0 < beats.sum() < len(y) else None


def association(x: Array, y: Array) -> dict[str, float | None]:
    """Unfitted evidence: rank correlation with the surprise and beat ROC-AUC."""
    return dict(spearman=spearman(x, y), roc_auc=auc(x, y))


def sensitivity(rows: list[Observation], variant: str) -> dict[str, object]:
    """Training association of every design and verbaliser pair (prompt sensitivity)."""
    report: dict[str, object] = {}
    for design in DESIGNS:
        for target in TARGETS:
            y = outcomes(rows, target)
            pairs = [
                association(
                    np.array([r.forecasts[key(variant, design, target, i)] for r in rows]), y
                )
                for i in range(len(VERBALISERS[design][target]))
            ]
            report[f"{design}/{target}"] = dict(
                mean=association(score(rows, variant, design, target), y),
                pairs=pairs,
                verbalisers=VERBALISERS[design][target],
            )
    return report


def choose_design(rows: list[Observation]) -> tuple[str, list[dict[str, object]]]:
    """Design with the highest training rank correlation averaged over both targets.

    Training rows only; ties go to the earlier design in `DESIGNS`.
    """
    trials: list[dict[str, object]] = []
    best: tuple[float, str] | None = None
    for design in DESIGNS:
        values = []
        for target in TARGETS:
            rho = spearman(score(rows, "full", design, target), outcomes(rows, target))
            values.append(0.0 if rho is None else rho)
        mean = float(np.mean(values))
        trials.append({"design": design, "training_spearman": mean})
        if best is None or mean > best[0]:
            best = (mean, design)
    assert best is not None
    return best[1], trials


def inputs(rows: list[Observation], kind: Kind, variant: str, design: str, target: Target) -> Array:
    values = score(rows, variant, design, target)
    if kind == "zero_shot":
        return values[:, None]
    _, average, _ = firm_history(rows, target)
    return np.column_stack([average, values])


def margins(classifier: LogisticRegression | None, x: Array, z: Array) -> Array:
    """The raw score for the zero-shot model, the logistic margin otherwise."""
    if classifier is None:
        return np.asarray(x[:, 0], dtype=float)
    return np.asarray(classifier.decision_function(z), dtype=float)


NAMES = {"zero_shot": ["llm_score"], "firm": ["firm_mean_surprise_last_4q", "llm_score"]}
GROUPS = {"zero_shot": ["llm"], "firm": ["surprises", "llm"]}


@dataclass
class LanguageForecast:
    name: str
    target: Target
    variant: str
    kind: Kind
    design: str
    preprocessor: Preprocessor
    quantiles: dict[str, QuantileRegressor]
    classifier: LogisticRegression | None
    calibration: Calibration
    design_trials: list[dict[str, object]]
    training: dict[str, object]
    validation: dict[str, float | None]

    def inputs(self, rows: list[Observation]) -> Array:
        return inputs(rows, self.kind, self.variant, self.design, self.target)

    def margins(self, x: Array, z: Array) -> Array:
        return margins(self.classifier, x, z)

    def predict(self, rows: list[Observation]) -> Forecast:
        x = self.inputs(rows)
        z = self.preprocessor.apply(x)
        low, median, high = [
            np.asarray(self.quantiles[k].predict(z), dtype=float) for k in QUANTILES
        ]
        return bounded(median, low, high, self.calibration.apply(self.margins(x, z)))

    def unseen(self, rows: list[Observation]) -> int:
        return self.preprocessor.unseen(self.inputs(rows))

    def describe(self, config: Design) -> dict[str, object]:
        prep = self.preprocessor
        quantiles = {k: np.asarray(q.coef_, dtype=float) for k, q in self.quantiles.items()}
        values = coefficients(self.quantiles, self.classifier) if self.classifier else quantiles
        return dict(
            kind="llm",
            variant=self.variant,
            inputs_kind=self.kind,
            design=self.design,
            grid_edge=dict(design=edge(DESIGNS.index(self.design), range(len(DESIGNS)))),
            design_trials=self.design_trials,
            calibration=self.calibration.method,
            inputs=prep.outputs,
            dropped=prep.dropped,
            clip=dict(lower=prep.lower.tolist(), upper=prep.upper.tolist()),
            scale=dict(mean=prep.mean.tolist(), sd=prep.scale.tolist()),
            intercepts=(
                intercepts(self.quantiles, self.classifier)
                if self.classifier
                else {k: float(q.intercept_) for k, q in self.quantiles.items()}
            ),
            coefficients={
                k: dict(zip(prep.outputs, v.tolist(), strict=True)) for k, v in values.items()
            },
            training_sensitivity=self.training,
            unfitted_validation=self.validation,
        )


def fit_one(
    name: str,
    target: Target,
    design: str,
    trials: list[dict[str, object]],
    train: list[Observation],
    valid: list[Observation],
) -> LanguageForecast:
    variant, kind = LLM_MODELS[name]
    y, check = outcomes(train, target), outcomes(valid, target)
    if np.unique(y > 0).size < 2 or np.unique(check > 0).size < 2:
        raise ValueError(f"{target} training and validation need both beat classes")
    x = inputs(train, kind, variant, design, target)
    prep = fit_preprocessor(x, NAMES[kind], GROUPS[kind])
    if "llm_score" not in prep.outputs:
        raise ValueError(f"{name} {target}: the language-model score is constant on training")
    z = prep.apply(x)
    # Unpenalized: one slope (zero-shot) or two (firm) plus an intercept per quantile.
    quantiles = {k: quantile_fit(z, y, q, 0.0) for k, q in QUANTILES.items()}
    classifier = None if kind == "zero_shot" else LogisticRegression().fit(z, y > 0)
    xv = inputs(valid, kind, variant, design, target)
    calibration = calibrate(margins(classifier, xv, prep.apply(xv)), check)
    return LanguageForecast(
        name,
        target,
        variant,
        kind,
        design,
        prep,
        quantiles,
        classifier,
        calibration,
        trials,
        sensitivity(train, variant),
        association(score(valid, variant, design, target), check),
    )


def fit_language_models(
    train: list[Observation], valid: list[Observation], config: Design
) -> dict[str, dict[Target, LanguageForecast]]:
    """Fit every LLM model. Call before any holdout feature is built."""
    design, trials = choose_design(train)
    return {
        name: {t: fit_one(name, t, design, trials, train, valid) for t in TARGETS}
        for name in LLM_MODELS
    }
