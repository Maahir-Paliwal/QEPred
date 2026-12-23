"""Supervised news components: PLS on window pools, cross-fitted by calendar year.

Training PCA keeps the directions of largest variance in the window pools, which mostly
encode company and topic. Partial least squares keeps the directions most covariant
with the training surprise. For each model and target one projection is fitted on the
stacked (event, window) pairs of nonempty pools and applied to every window, as the
shared training PCA is. Empty windows have no pair, so their scores stay missing.

Training rows get out-of-fold scores from a projection fitted without their own
calendar year, so the second-stage learner never sees in-sample components. Validation
and later rows use the projection fitted on every training row.
"""

from dataclasses import dataclass, fields
from typing import Any

import numpy as np

from .baselines import LinearModel, Reference, edge, linear_report, select_linear
from .dataset import Design, Observation
from .financials import TARGETS, Target
from .matrix import Array, Matrix, tabular
from .models import Forecast, Model, outcomes, select
from .news import WEIGHTED, WINDOWS

CLIP = (0.01, 0.99)  # training surprise quantiles that bound the projection's target
TINY = 1e-12


@dataclass(frozen=True)
class Source:
    """The pools a projection reads and the model whose other inputs accompany them."""

    tabular: str
    subset: str
    windows: tuple[str, ...]
    suffix: str = ""

    def pool(self, row: Observation, window: str) -> list[float] | None:
        return row.news[self.subset].pools.get(window + self.suffix)

    def names(self, components: int) -> list[str]:
        return [f"{w}_news_pls_{i:02d}" for w in self.windows for i in range(1, components + 1)]


SOURCES = {
    "pls_full": Source("full", "all", WINDOWS),
    "pls_no_early": Source("no_early", "no_early", ("middle", "late")),
    "pls_weighted": Source("full", "all", WINDOWS, WEIGHTED),
}
LINEAR = {"linear_pls_full": "pls_full"}  # linear model: the XGBoost model it shares inputs with


@dataclass
class PLS:
    """Univariate PLS (NIPALS) on standardized inputs.

    Each score column covaries positively with the target it was fitted on, so fits on
    different folds share a sign convention. Scores are nested: the first k columns of
    a K-component fit equal a k-component fit.
    """

    mean: Array
    scale: Array
    rotations: Array  # input dimension × components
    pairs: int
    clip: tuple[float, float]

    def transform(self, x: Array) -> Array:
        return np.asarray(((x - self.mean) / self.scale) @ self.rotations, dtype=float)


def fit_pls(x: Array, y: Array, components: int, clip: tuple[float, float]) -> PLS:
    if len(x) <= components:
        raise ValueError(f"PLS needs more than {components} pairs, got {len(x)}")
    mean = x.mean(axis=0)
    spread = x.std(axis=0)
    scale = np.where(spread > TINY, spread, 1.0)
    residual = (x - mean) / scale
    target = y - y.mean()
    weights, loadings = [], []
    for _ in range(components):
        w = residual.T @ target
        norm = float(np.linalg.norm(w))
        if norm <= TINY:
            raise ValueError("PLS component has no covariance with the target")
        w = w / norm
        t = residual @ w
        tt = float(t @ t)
        p = residual.T @ t / tt
        residual = residual - np.outer(t, p)
        target = target - t * float(target @ t) / tt
        weights.append(w)
        loadings.append(p)
    w_matrix, p_matrix = np.column_stack(weights), np.column_stack(loadings)
    rotations = w_matrix @ np.linalg.inv(p_matrix.T @ w_matrix)
    return PLS(mean, scale, rotations, len(x), clip)


def stack(rows: list[Observation], source: Source) -> tuple[Array, list[int]]:
    """Nonempty window pools as rows, and the index of the event each belongs to."""
    vectors, owners = [], []
    for i, row in enumerate(rows):
        for w in source.windows:
            pool = source.pool(row, w)
            if pool is not None:
                vectors.append(pool)
                owners.append(i)
    return np.asarray(vectors, dtype=float), owners


def fit_rows(rows: list[Observation], y: Array, source: Source, components: int) -> PLS | None:
    """Fit on these rows only: clip bounds, standardization and directions. None if no pools."""
    x, owners = stack(rows, source)
    if not owners:
        return None
    low, high = np.quantile(y, CLIP)
    target = np.clip(y, low, high)[owners]
    return fit_pls(x, target, components, (float(low), float(high)))


def scores(pls: PLS | None, rows: list[Observation], source: Source, components: int) -> Array:
    """Component scores per window; missing where a window is empty or no fit exists."""
    out = np.full((len(rows), len(source.windows) * components), np.nan)
    if pls is None:
        return out
    for j, w in enumerate(source.windows):
        indices = [i for i, r in enumerate(rows) if source.pool(r, w) is not None]
        if indices:
            vectors = np.asarray([source.pool(rows[i], w) for i in indices], dtype=float)
            out[indices, j * components : (j + 1) * components] = pls.transform(vectors)[
                :, :components
            ]
    return out


def crossfit(
    rows: list[Observation], y: Array, source: Source, components: int
) -> tuple[Array, dict[int, PLS | None]]:
    """Out-of-fold scores: each calendar year is scored by a fit on the other years."""
    years = np.array([r.at.year for r in rows])
    out = np.full((len(rows), len(source.windows) * components), np.nan)
    folds: dict[int, PLS | None] = {}
    for year in sorted(set(years.tolist())):
        inside, outside = np.flatnonzero(years == year), np.flatnonzero(years != year)
        others = [rows[i] for i in outside]
        pls = fit_rows(others, y[outside], source, components) if others else None
        folds[year] = pls
        out[inside] = scores(pls, [rows[i] for i in inside], source, components)
    return out, folds


def correlations(values: Array, y: Array, windows: int, components: int) -> list[float | None]:
    """Pearson correlation of each component with y, pooled over windows with a score."""
    result: list[float | None] = []
    for k in range(components):
        columns = values[:, [j * components + k for j in range(windows)]]
        mask = ~np.isnan(columns)
        a, b = columns[mask], np.broadcast_to(y[:, None], columns.shape)[mask]
        ok = len(a) > 2 and a.std() > TINY and b.std() > TINY
        result.append(float(np.corrcoef(a, b)[0, 1]) if ok else None)
    return result


@dataclass
class Projection:
    source: Source
    components: int  # fitted count: the largest feasible grid value
    pls: PLS  # fitted on every training row; used for every later row
    folds: dict[int, PLS | None]  # by calendar year; used only for training rows
    fold_rows: dict[int, int]
    out_of_fold_missing: int  # training pools left unscored because no other year exists
    in_sample_correlation: list[float | None]
    out_of_fold_correlation: list[float | None]

    def scores(self, rows: list[Observation]) -> Array:
        return scores(self.pls, rows, self.source, self.components)

    def summary(self) -> dict[str, object]:
        return dict(
            feature_set=self.source.tabular,
            subset=self.source.subset,
            windows=list(self.source.windows),
            pool=self.source.suffix or "mean",
            fitted_components=self.components,
            training_pairs=self.pls.pairs,
            target_clip=list(self.pls.clip),
            folds={
                str(year): dict(rows=self.fold_rows[year], pairs=None if p is None else p.pairs)
                for year, p in self.folds.items()
            },
            out_of_fold_missing=self.out_of_fold_missing,
            in_sample_correlation=self.in_sample_correlation,
            out_of_fold_correlation=self.out_of_fold_correlation,
        )


def assemble(rows: list[Observation], source: Source, values: Array, components: int) -> Matrix:
    base = tabular(rows, source.tabular)
    groups = [w for w in source.windows for _ in range(components)]
    return Matrix(
        base.names + source.names(components),
        base.groups + groups,
        np.column_stack([base.x, values]),
    )


def feasible(config: Design, pairs: int, width: int) -> list[int]:
    """Grid values a fit on this many pairs supports, as PCA sizes are limited."""
    cap = min(pairs - 1, width)
    grid = [k for k in config.pls_components if k <= cap]
    if not grid or (not config.preliminary and len(grid) != len(config.pls_components)):
        raise ValueError(f"insufficient training pools for PLS components {config.pls_components}")
    return grid


def fit_projection(
    train: list[Observation], y: Array, source: Source, config: Design
) -> tuple[Projection, Array, list[int]]:
    """The full-training projection, out-of-fold training scores and the feasible grid."""
    x, owners = stack(train, source)
    if not owners:
        raise ValueError("no nonempty training pools for PLS")
    grid = feasible(config, len(owners), x.shape[1])
    components = max(grid)
    pls = fit_rows(train, y, source, components)
    assert pls is not None
    oof, folds = crossfit(train, y, source, components)
    has_pool = ~np.isnan(scores(pls, train, source, components))
    years = [r.at.year for r in train]
    clipped = np.clip(y, *pls.clip)
    projection = Projection(
        source,
        components,
        pls,
        folds,
        {year: years.count(year) for year in folds},
        int((has_pool & np.isnan(oof)).sum()) // components,
        correlations(
            scores(pls, train, source, components), clipped, len(source.windows), components
        ),
        correlations(oof, clipped, len(source.windows), components),
    )
    return projection, oof, grid


@dataclass
class PLSModel(Model):
    """`full`'s XGBoost quantile and beat models on PLS scores in place of PCA components."""

    projection: Projection
    grid: list[int]

    def inputs(self, rows: list[Observation]) -> Array:
        p = self.projection
        values = assemble(rows, p.source, p.scores(rows), p.components)
        design = values.select(self.dimension)
        if design.names != self.features:
            raise ValueError("feature order changed")
        return design.x

    def predict(self, rows: list[Observation]) -> Forecast:
        return self.forecast(self.inputs(rows))

    def report(self, config: Design) -> dict[str, object]:
        return dict(
            kind="pls_xgboost",
            components=self.dimension,
            depth=self.depth,
            grid_edge=dict(
                components=edge(self.dimension, self.grid), depth=edge(self.depth, config.depths)
            ),
            calibration=self.calibration.method,
            trials=self.trials,
            features=self.features,
            groups=self.groups,
            projection=self.projection.summary(),
        )


@dataclass
class LinearPLSModel(LinearModel):
    """The `linear_full` learner on PLS scores in place of PCA components."""

    projection: Projection
    grid: list[int]

    def inputs(self, rows: list[Observation]) -> Array:
        p = self.projection
        design = assemble(rows, p.source, p.scores(rows), p.components).select(self.dimension)
        if design.names != self.features:
            raise ValueError("feature order changed")
        return design.x

    def report(self, config: Design) -> dict[str, object]:
        details = linear_report(self, config)
        grid_edge = details["grid_edge"]
        assert isinstance(grid_edge, dict)
        grid_edge["dimension"] = edge(self.dimension, self.grid)
        return {"kind": "linear_pls", **details, "projection": self.projection.summary()}


def copy_fields(model: object, kind: type) -> dict[str, Any]:
    return {f.name: getattr(model, f.name) for f in fields(kind)}


def fit_supervised(
    train: list[Observation], valid: list[Observation], config: Design
) -> dict[str, dict[Target, Reference]]:
    """Fit every PLS model on training rows; validation selects and calibrates."""
    fitted: dict[str, dict[Target, Reference]] = {name: {} for name in (*SOURCES, *LINEAR)}
    for target in TARGETS:
        y, check = outcomes(train, target), outcomes(valid, target)
        for name, source in SOURCES.items():
            projection, oof, grid = fit_projection(train, y, source, config)
            k = projection.components
            x = assemble(train, source, oof, k)
            v = assemble(valid, source, projection.scores(valid), k)
            tree = select(name, target, None, x, v, y, check, config, grid)
            fitted[name][target] = PLSModel(
                **copy_fields(tree, Model), projection=projection, grid=grid
            )
            for linear, shared in LINEAR.items():
                if shared == name:
                    model = select_linear(linear, target, None, x, v, y, check, config, grid)
                    fitted[linear][target] = LinearPLSModel(
                        **copy_fields(model, LinearModel), projection=projection, grid=grid
                    )
    return fitted
