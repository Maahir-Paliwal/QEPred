"""Explicit model inventories and training-only shared PCA within each experiment."""

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.decomposition import PCA

from .dataset import SUBSETS, Observation
from .news import WINDOWS

type Array = np.ndarray[Any, np.dtype[np.float64]]
DIMENSIONS = (32, 16, 64)
# Name markers of numbered semantic components: training PCA, or a supervised projection.
COMPONENTS = ("_news_pc_", "_news_pls_")
MODELS = ("fundamentals", "news", "full", "market_control", "sentiment_volume", "pooled", *SUBSETS)


@dataclass
class Matrix:
    names: list[str]
    groups: list[str]
    x: Array

    def select(self, dimension: int) -> "Matrix":
        indices = [
            i
            for i, k in enumerate(self.names)
            if not any(m in k for m in COMPONENTS) or int(k.rsplit("_", 1)[1]) <= dimension
        ]
        return Matrix(
            [self.names[i] for i in indices], [self.groups[i] for i in indices], self.x[:, indices]
        )


def windows(model: str) -> tuple[str, ...]:
    if model in ("fundamentals", "market_control", "sentiment_volume"):
        return ()
    if model == "pooled":
        return ("quarter",)
    return SUBSETS.get(model, WINDOWS)


def subset(model: str) -> str:
    return model if model in SUBSETS else "all"


def fit_pca(rows: list[Observation], model: str, seed: int) -> PCA | None:
    if not windows(model):
        return None
    vectors = [
        r.news[subset(model)].pools[w]
        for r in rows
        for w in windows(model)
        if w in r.news[subset(model)].pools
    ]
    size = min(len(vectors) - 1, len(vectors[0]) if vectors else 0, max(DIMENSIONS))
    if size < min(DIMENSIONS):
        raise ValueError(
            f"{model}: need at least 17 nonempty training pools and 16 encoder dimensions"
        )
    return PCA(n_components=size, svd_solver="randomized", random_state=seed).fit(
        np.asarray(vectors)
    )


def tabular(rows: list[Observation], model: str) -> Matrix:
    """A model's inputs other than semantic components, in `transform` column order."""
    if model not in MODELS or not rows:
        raise ValueError("unknown model or empty split")
    groups = ["consensus"]
    if model != "news":
        groups += ["fundamentals", "surprises"]
    if model not in ("fundamentals", "news"):
        groups.append("market")
    names = []
    categories = []
    arrays = []
    for group in groups:
        keys = list(rows[0].groups[group])
        names.extend(keys)
        categories.extend([group] * len(keys))
        arrays.append(np.asarray([[r.groups[group][k] for k in keys] for r in rows], dtype=float))
    if model not in ("fundamentals", "market_control"):
        items = [r.news[subset(model)] for r in rows]
        news_keys = list(items[0].values)
        names.extend(news_keys)
        categories.extend("sentiment" if "sentiment" in k else "volume" for k in news_keys)
        arrays.append(np.asarray([[n.values[k] for k in news_keys] for n in items], dtype=float))
    return Matrix(names, categories, np.column_stack(arrays))


def transform(rows: list[Observation], model: str, pca: PCA | None) -> "Matrix":
    base = tabular(rows, model)
    names, categories, arrays = list(base.names), list(base.groups), [base.x]
    items = [r.news[subset(model)] for r in rows]
    for w in windows(model):
        if pca is None:
            raise ValueError("missing training PCA")
        width = pca.n_components_
        indices = [i for i, n in enumerate(items) if w in n.pools]
        components = np.full((len(rows), width), np.nan)
        if indices:
            components[indices] = pca.transform([items[i].pools[w] for i in indices])
        arrays.append(components)
        categories.extend([w] * width)
        names.extend(f"{w}_news_pc_{i:02d}" for i in range(1, width + 1))
    return Matrix(names, categories, np.column_stack(arrays))
