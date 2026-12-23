"""Point, distributional and paired out-of-sample comparisons."""

from collections.abc import Callable, Collection, Sequence
from pathlib import Path

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score

from .dataset import Observation
from .financials import TARGETS, Target
from .matrix import Array
from .models import Forecast, Model, margins, matrix, outcomes, predict

type Results = dict[str, dict[Target, Forecast]]
type Report = dict[str, object]
type Scores = dict[Target, dict[str, dict[str, Report]]]
type Loss = Callable[[Array, Forecast], Array]
type Pairs = Sequence[tuple[str, str]]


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


def score(rows: list[Observation], results: Results, vol_threshold: float | None) -> Scores:
    groups = cohorts(rows, vol_threshold)
    report: Scores = {}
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
    figure.suptitle("Beat probability calibration", fontsize=17, fontweight="bold")
    primary = {"full", "fundamentals", "consensus", "no_early"}
    for col, target in enumerate(TARGETS):
        y = outcomes(rows, target) > 0
        for i, group in enumerate(("all", "megacap")):
            ax = axes[i, col]
            ax.plot([0, 1], [0, 1], ls="--", color="gray", label="Perfect calibration")
            ax.grid(alpha=0.15)
            ax.spines[["top", "right"]].set_visible(False)
            idx = cohorts(rows, None)[group]
            for model, pair in results.items():
                bins = reliability(y[idx].astype(float), pair[target].probability[idx])
                ax.plot(
                    [b["probability"] for b in bins],
                    [b["frequency"] for b in bins],
                    marker={"consensus": "s", "fundamentals": "D", "no_early": "^"}.get(model, "o"),
                    label=model.replace("_", " ").capitalize(),
                    alpha=1 if model in primary else 0.45,
                    lw=2.5 if model == "full" else 1.2,
                    zorder=5 if model == "full" else 4 if model in primary else 2,
                    clip_on=False,
                )
            ax.set(
                title=f"{target.upper()} · {group} (n={len(idx)})",
                xlabel="Predicted beat probability",
                ylabel="Observed frequency",
                xlim=(0, 1),
                ylim=(0, 1),
            )
    axes[0, 1].legend(loc="center left", bbox_to_anchor=(1, 0.5))
    figure.savefig(path, dpi=140)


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
    # Reference baselines (docs/baselines.md §8). The first four are primary.
    ("median_shift", "full"),
    ("linear_fundamentals", "linear_full"),
    ("linear_no_early", "linear_full"),
    ("sentiment_no_early", "sentiment_all"),
    ("consensus", "median_shift"),
    ("median_shift", "firm_bias"),
    ("median_shift", "fundamentals"),
    ("firm_bias", "fundamentals"),
    ("firm_bias", "full"),
    ("median_shift", "linear_fundamentals"),
    ("linear_market_control", "linear_full"),
    ("linear_full", "full"),
    ("firm_bias", "sentiment_all"),
    ("sentiment_all", "full"),
    # Supervised (PLS) news components (docs/news/news-supervised-pooling.md).
    ("fundamentals", "pls_full"),
    ("full", "pls_full"),
    ("pls_no_early", "pls_full"),
    ("linear_fundamentals", "linear_pls_full"),
    ("median_shift", "pls_full"),
    ("firm_bias", "pls_full"),
    ("pls_full", "pls_weighted"),
    ("firm_bias", "pls_residual"),
    ("median_shift", "pls_residual"),
    ("pls_full", "pls_residual"),
    # Weak supervision from article returns (docs/news/news-return-projection.md).
    ("firm_bias", "proj_signals"),
    ("median_shift", "proj_signals"),
    ("linear_fundamentals", "proj_full"),
    ("proj_no_early", "proj_full"),
    ("proj_full", "full"),
    # Analogue (nearest-neighbour) forecasts, docs/news/news-analogues.md.
    ("firm_bias", "analog_news"),
    ("median_shift", "analog_news"),
    ("analog_fundamentals", "analog_news"),
    ("analog_no_early", "analog_news"),
    ("analog_news", "full"),
    # Zero-shot language-model scores (docs/news/news-llm-forecast.md). Present only when
    # the run is given a forecast cache.
    ("median_shift", "llm_zero_shot"),
    ("firm_bias", "llm_firm"),
    ("median_shift", "llm_firm"),
    ("llm_no_news", "llm_firm"),
    ("llm_no_early", "llm_firm"),
    ("llm_firm", "full"),
    # Extracted news signals (docs/news/news-llm-extract.md), fitted with --extract-cache.
    ("firm_bias", "extract_signals"),
    ("median_shift", "extract_signals"),
    ("firm_bias", "extract_full"),
    ("median_shift", "extract_full"),
    ("linear_fundamentals", "extract_full"),
    ("extract_no_early", "extract_full"),
    ("extract_full", "full"),
)
# Models that exist only with optional inputs; comparisons that need them are skipped
# when they are absent. Any other missing model is an error.
OPTIONAL = frozenset(
    {"llm_zero_shot", "llm_firm", "llm_no_news", "llm_no_early"}
    | {"extract_signals", "extract_full", "extract_no_early"}
)
# Paired Brier and pinball differences for the primary baseline comparisons and firm bias.
PROBABILISTIC = (
    ("median_shift", "full"),
    ("linear_fundamentals", "linear_full"),
    ("linear_no_early", "linear_full"),
    ("sentiment_no_early", "sentiment_all"),
    ("median_shift", "firm_bias"),
    ("firm_bias", "analog_news"),
    ("median_shift", "analog_news"),
)


def available(pairs: Pairs, names: Collection[str]) -> list[tuple[str, str]]:
    """Pairs whose models all exist, skipping only pairs that need an absent optional model."""
    return [p for p in pairs if not any(n in OPTIONAL and n not in names for n in p)]


def absolute_error(y: Array, f: Forecast) -> Array:
    return np.asarray(abs(y - f.point), dtype=float)


def brier_loss(y: Array, f: Forecast) -> Array:
    return np.asarray(((y > 0) - f.probability) ** 2, dtype=float)


def quantile_loss(y: Array, f: Forecast) -> Array:
    """Per-event pinball loss averaged over q10, q50 and q90."""
    terms = [
        np.maximum(alpha * (y - q), (alpha - 1) * (y - q))
        for q, alpha in ((f.low, 0.1), (f.median, 0.5), (f.high, 0.9))
    ]
    return np.asarray(np.mean(terms, axis=0), dtype=float)


def comparisons(
    rows: list[Observation],
    results: Results,
    seed: int,
    loss: Loss | None = None,
    pairs: Pairs = COMPARISONS,
) -> Report:
    """Paired loss reductions (positive favors the candidate); absolute error by default."""
    measure = loss or absolute_error
    gains: Report = {}
    for target in TARGETS:
        y = outcomes(rows, target)
        for base, candidate in available(pairs, results):
            diff = measure(y, results[base][target]) - measure(y, results[candidate][target])
            order = np.argsort(abs(diff))
            trimmed = diff[order[: max(1, int(len(rows) * 0.99))]]
            gains[f"{target}/{candidate}_vs_{base}"] = dict(
                **{"mae_gain" if loss is None else "mean_gain": float(diff.mean())},
                trimmed_gain=float(trimmed.mean()),
                year=clustered(diff, [str(r.at.year) for r in rows], seed),
                company=clustered(diff, [r.event.company for r in rows], seed),
                quarter=clustered(
                    diff, [f"{r.at.year}Q{(r.at.month - 1) // 3 + 1}" for r in rows], seed
                ),
            )
    return gains


def probabilistic(rows: list[Observation], results: Results, seed: int) -> Report:
    return {
        "brier": comparisons(rows, results, seed, brier_loss, PROBABILISTIC),
        "pinball": comparisons(rows, results, seed, quantile_loss, PROBABILISTIC),
    }


def reference_gains(
    data: dict[str, dict[str, Report]], number: Callable[[object], str]
) -> list[str]:
    """Every model's MAE gain over consensus and over the median shift (spec §12)."""
    lines = [
        "### MAE gains over consensus and the median shift",
        "",
        "A gain over consensus that does not survive against the median shift is a bias correction, not evidence of signal.",
        "",
        "| Model | vs consensus | vs median_shift |",
        "|---|---:|---:|",
    ]
    consensus, shift = (data[ref]["all"]["mae"] for ref in ("consensus", "median_shift"))
    for name, cohort in data.items():
        mae = cohort["all"]["mae"]
        assert isinstance(mae, float) and isinstance(consensus, float) and isinstance(shift, float)
        lines.append(f"| {name} | {number(consensus - mae)} | {number(shift - mae)} |")
    return [*lines, ""]


def summary(scores: Scores, preliminary: bool, validation: bool) -> str:
    """Human-readable companion to the full per-regime exports."""
    title = "Validation" if validation else "Holdout"
    lines = [f"# {title} forecasts", ""]
    if preliminary:
        lines += ["**Preliminary run.** Use these outputs to check feasibility only.", ""]
    if validation:
        lines += [
            "Validation observations informed model selection and calibration. Use the untouched holdout to assess generalization.",
            "",
        ]
    lines += [
        "Positive MAE gains favor the model on the left. EPS errors are USD per share and revenue errors are fractions of consensus.",
        "",
    ]

    def number(value: object) -> str:
        return f"{value:.5g}" if isinstance(value, float) else "—"

    for target in TARGETS:
        data = scores[target]
        lines += [f"## {target.upper()}", ""]
        for group in ("all", "megacap"):
            count = data["full"][group]["n"]
            lines += [f"### {group.capitalize()} · {count} events", ""]
            if not count:
                continue
            lines += [
                "| Model | MAE | Actual MAE (USD) | Brier | Log loss | AUC | 80% coverage | Width |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for name, cohort in data.items():
                values = [
                    number(cohort[group][k])
                    for k in (
                        "mae",
                        "actual_mae",
                        "brier",
                        "log_loss",
                        "roc_auc",
                        "coverage_80",
                        "mean_interval_width",
                    )
                ]
                lines.append(f"| {name} | " + " | ".join(values) + " |")
            lines.append("")
        years = sorted(k for k in data["full"] if k.startswith("year/"))
        lines += [
            "### Paired MAE gains",
            "",
            "| Comparison | All | " + " | ".join(y[5:] for y in years) + " |",
            "|---|" + "---:|" * (len(years) + 1),
        ]
        for base, candidate in available(COMPARISONS, data):
            changes = []
            for k in ("all", *years):
                a, b = data[base][k]["mae"], data[candidate][k]["mae"]
                assert isinstance(a, float) and isinstance(b, float)
                changes.append(number(a - b))
            lines.append(f"| {candidate} vs {base} | " + " | ".join(changes) + " |")
        lines.append("")
        if "median_shift" in data:
            lines += reference_gains(data, number)
    lines += [
        "Consensus uses zero correction for point forecasts and training frequencies and quantiles for uncertainty.",
        "Review [firm and quarter comparisons](comparisons.json) for concentration and sensitivity to extremes.",
        "The market control holds the market inputs fixed when testing news. Early-news gains alone cannot establish recency bias.",
        "",
    ]
    if "median_shift" in scores[TARGETS[0]]:
        lines += [
            "Naive baselines (`median_shift`, `mean_shift`, `firm_bias`) take probabilities from training data. Learned classifiers are calibrated on validation, which flatters their validation Brier score and log loss. `mean_shift` is a diagnostic only.",
            "",
        ]
    lines += [
        "![Reliability across probability bins](reliability.png)",
        "",
    ]
    return "\n".join(lines)
