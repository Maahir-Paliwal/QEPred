"""Point, distributional and paired out-of-sample comparisons."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score

from .dataset import Observation
from .financials import TARGETS, Target
from .matrix import Array
from .models import Forecast, Model, margins, matrix, outcomes, predict

type Results = dict[str, dict[Target, Forecast]]
type Report = dict[str, object]


def pinball(y: Array, q: Array, alpha: float) -> float:
    return float(np.maximum(alpha * (y - q), (alpha - 1) * (y - q)).mean())


def reliability(y: Array, p: Array) -> list[Report]:
    bins = np.minimum(9, (10 * p).astype(int))
    return [
        dict(
            bin=i,
            n=int((bins == i).sum()),
            probability=float(p[bins == i].mean()),
            frequency=float(y[bins == i].mean()),
        )
        for i in range(10)
        if (bins == i).any()
    ]


def metrics(y: Array, scale: Array, f: Forecast, indices: list[int]) -> Report:
    if not indices:
        return {"n": 0}
    y, scale = y[indices], scale[indices]
    lo, mid, hi, p = [a[indices] for a in (f.low, f.median, f.high, f.probability)]
    error = f.point[indices] - y
    beat = y > 0
    return dict(
        n=len(y),
        ties=int((y == 0).sum()),
        beat_rate=float(beat.mean()),
        mae=float(abs(error).mean()),
        median_absolute_error=float(np.median(abs(error))),
        rmse=float(np.sqrt(np.mean(error**2))),
        actual_mae=float(abs(error * scale).mean()),
        consensus_actual_mae=float(abs(y * scale).mean()),
        brier=float(((beat - p) ** 2).mean()),
        log_loss=float(log_loss(beat, p, labels=[0, 1])),
        roc_auc=float(roc_auc_score(beat, p)) if 0 < beat.sum() < len(y) else None,
        reliability=reliability(beat.astype(float), p),
        pinball_10=pinball(y, lo, 0.1),
        pinball_50=pinball(y, mid, 0.5),
        pinball_90=pinball(y, hi, 0.9),
        coverage_80=float(((lo <= y) & (y <= hi)).mean()),
        mean_interval_width=float((hi - lo).mean()),
    )


def volatility(row: Observation) -> float | None:
    return row.groups["market"]["realized_volatility_20d"]


def cohorts(rows: list[Observation], vol_threshold: float | None) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {"all": list(range(len(rows))), "megacap": []}
    for i, r in enumerate(rows):
        if r.company.megacap:
            groups["megacap"].append(i)
        vol = volatility(r)
        regime = (
            "unknown"
            if vol is None or vol_threshold is None
            else "high"
            if vol > vol_threshold
            else "low"
        )
        for k in (f"year/{r.at.year}", f"sector/{r.company.sector}", f"volatility/{regime}"):
            groups.setdefault(k, []).append(i)
    return groups


def score(rows: list[Observation], results: Results, vol_threshold: float | None) -> Report:
    groups = cohorts(rows, vol_threshold)
    report: Report = {}
    for target in TARGETS:
        y = outcomes(rows, target)
        scale = np.array([r.consensus(target) if target == "revenue" else 1.0 for r in rows])
        report[target] = {
            name: {
                group: metrics(y, scale, r[target], indices) for group, indices in groups.items()
            }
            for name, r in results.items()
        }
    return report


def plot_reliability(rows: list[Observation], results: Results, path: Path) -> None:
    from matplotlib.figure import Figure

    figure = Figure(figsize=(13, 10), layout="constrained")
    axes = figure.subplots(2, 2)
    for col, target in enumerate(TARGETS):
        y = outcomes(rows, target) > 0
        for i, group in enumerate(("all", "megacap")):
            ax = axes[i, col]
            ax.plot([0, 1], [0, 1], ls="--", color="gray")
            idx = cohorts(rows, None)[group]
            for model, pair in results.items():
                bins = reliability(y[idx].astype(float), pair[target].probability[idx])
                ax.plot(
                    [b["probability"] for b in bins],
                    [b["frequency"] for b in bins],
                    marker="o",
                    label=model,
                    alpha=1 if model == "full" else 0.65,
                )
            ax.set(
                title=f"{target.upper()} · {group} (n={len(idx)})",
                xlabel="Predicted beat probability",
                ylabel="Observed frequency",
                xlim=(0, 1),
                ylim=(0, 1),
            )
    axes[0, 1].legend(loc="center left", bbox_to_anchor=(1, 0.5))
    figure.savefig(path)


def importance(model: Model, x: Array, y: Array, seed: int) -> Report:
    """TreeSHAP on native outputs and joint permutations within a feature group."""
    result: Report = {}
    dm = matrix(x)

    def loss(values: Array, kind: str) -> float:
        tree = model.trees[kind]
        if kind == "beat":
            p = model.calibration.apply(margins(tree, values))
            return float(np.mean((p - (y > 0)) ** 2))
        return pinball(y, predict(tree, values), int(kind[1:]) / 100)

    for kind, tree in model.trees.items():
        shap = tree.predict(dm, pred_contribs=True)[:, :-1]

        base = loss(x, kind)
        groups = {}
        for name in dict.fromkeys(model.groups):
            columns = np.array(model.groups) == name
            permuted = x.copy()
            rng = np.random.default_rng(seed)
            changes = []
            for _ in range(5):
                permuted[:, columns] = x[rng.permutation(len(x))][:, columns]
                changes.append(loss(permuted, kind) - base)
            groups[name] = dict(
                mean_absolute_shap_sum=float(np.abs(shap[:, columns]).sum(axis=1).mean()),
                permutation_loss_increase=float(np.mean(changes)),
                permutation_sd=float(np.std(changes)),
            )
        result[kind] = groups
    return result


def clustered(delta: Array, labels: Sequence[str], seed: int) -> Report:
    """Pairs are resampled in whole clusters, keeping within-cluster dependence."""
    keys, index = np.unique(labels, return_inverse=True)
    totals = np.bincount(index, weights=delta)
    counts = np.bincount(index)
    averages = totals / counts
    result: Report = dict(
        means=dict(zip(keys.tolist(), averages.tolist(), strict=True)),
        improved=int((averages > 0).sum()),
        clusters=len(keys),
        equal_weight_gain=float(averages.mean()),
    )
    if len(keys) > 1:
        ids = np.random.default_rng(seed).integers(len(keys), size=(2000, len(keys)))
        draws = totals[ids].sum(axis=1) / counts[ids].sum(axis=1)
        result["bootstrap_95"] = np.quantile(draws, [0.025, 0.975]).tolist()
    return result


COMPARISONS = (
    ("consensus", "fundamentals"),
    ("fundamentals", "full"),
    ("market_control", "full"),
    ("sentiment_volume", "full"),
    ("pooled", "full"),
    ("no_early", "full"),
    ("early", "full"),
    ("late", "full"),
)


def comparisons(rows: list[Observation], results: Results, seed: int) -> Report:
    gains: Report = {}
    for target in TARGETS:
        y = outcomes(rows, target)
        for base, candidate in COMPARISONS:
            diff = abs(y - results[base][target].point) - abs(y - results[candidate][target].point)
            order = np.argsort(abs(diff))
            trimmed = diff[order[: max(1, int(len(rows) * 0.99))]]
            gains[f"{target}/{candidate}_vs_{base}"] = dict(
                mae_gain=float(diff.mean()),
                trimmed_gain=float(trimmed.mean()),
                year=clustered(diff, [str(r.at.year) for r in rows], seed),
                company=clustered(diff, [r.event.company for r in rows], seed),
                quarter=clustered(
                    diff, [f"{r.at.year}Q{(r.at.month - 1) // 3 + 1}" for r in rows], seed
                ),
            )
    return gains
