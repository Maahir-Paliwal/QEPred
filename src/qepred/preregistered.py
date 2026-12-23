"""Pre-registered primary tests for the one-time holdout ([preregistration](../../docs/preregistration.md)).

Usage: ``python -m qepred.preregistered <split folder> [--seed 42]``. The folder holds a run's
``event_labels.jsonl`` and ``model_predictions.jsonl``; the result goes to ``preregistered.json``.
"""

import argparse
import json
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
Key = tuple[str, int, int, str]
Item = dict[str, object]

TARGETS = ("eps", "revenue")
# (base, candidate): a positive gain favors the candidate.
PRIMARY = (
    ("fundamentals", "full"),  # H1: news adds to fundamentals
    ("no_early", "full"),  # H2: early news adds to later news
    ("median_shift", "full"),  # H3: the full model beats a constant bias correction
)
DRAWS = 2000
ALPHA = 0.05
DROPPED = 5


def key(item: Item) -> Key:
    return (
        str(item["company"]),
        int(str(item["fiscal_year"])),
        int(str(item["fiscal_quarter"])),
        str(item["earnings_timestamp"]),
    )


def read(path: Path) -> list[Item]:
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def company_draws(delta: Array, companies: Sequence[str], seed: int) -> Array:
    """Mean gains over company resamples, drawn exactly as ``evaluate.clustered`` draws them."""
    keys, index = np.unique(np.asarray(companies), return_inverse=True)
    totals = np.bincount(index, weights=delta)
    counts = np.bincount(index)
    ids = np.random.default_rng(seed).integers(len(keys), size=(DRAWS, len(keys)))
    return np.asarray(totals[ids].sum(axis=1) / counts[ids].sum(axis=1), dtype=float)


def p_value(draws: Array) -> float:
    """Two-sided bootstrap p-value for a zero mean gain, never below 2 / (draws + 1)."""
    tail = min(int((draws <= 0).sum()), int((draws >= 0).sum()))
    return min(1.0, 2 * (tail + 1) / (len(draws) + 1))


def holm(ps: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the input order."""
    m = len(ps)
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(sorted(range(m), key=lambda j: ps[j])):
        running = max(running, min(1.0, (m - rank) * ps[i]))
        adjusted[i] = running
    return adjusted


def group_means(delta: Array, labels: Sequence[str]) -> dict[str, float]:
    return {g: float(delta[[x == g for x in labels]].mean()) for g in sorted(set(labels))}


def test(delta: Array, companies: Sequence[str], years: Sequence[str], seed: int) -> Item:
    draws = company_draws(delta, companies, seed)
    firms = group_means(delta, companies)
    kept = np.sort(delta)[: max(1, len(delta) - DROPPED)]
    return dict(
        events=len(delta),
        gain=float(delta.mean()),
        company_95=np.quantile(draws, [0.025, 0.975]).tolist(),
        p=p_value(draws),
        years=group_means(delta, years),
        improved=sum(v > 0 for v in firms.values()),
        companies=len(firms),
        gain_without_top_5=float(kept.mean()),
    )


def verdict(result: Item) -> str:
    """'signal' only if every pre-registered criterion holds; 'worse' if significantly negative."""
    gain, adjusted = float(str(result["gain"])), float(str(result["holm_p"]))
    years = result["years"]
    assert isinstance(years, dict)
    if adjusted < ALPHA and gain < 0:
        return "worse"
    if (
        adjusted < ALPHA
        and gain > 0
        and len(years) >= 2
        and all(v > 0 for v in years.values())
        and int(str(result["improved"])) * 2 > int(str(result["companies"]))
        and float(str(result["gain_without_top_5"])) > 0
    ):
        return "signal"
    return "null"


def analyse(folder: Path, seed: int) -> dict[str, Item]:
    labels = read(folder / "event_labels.jsonl")
    order = [key(item) for item in labels]
    if len(set(order)) != len(order):
        raise ValueError("duplicate events in event_labels.jsonl")
    forecasts: dict[str, dict[Key, Item]] = {}
    for item in read(folder / "model_predictions.jsonl"):
        forecasts.setdefault(str(item["model"]), {})[key(item)] = item
    models = {m for pair in PRIMARY for m in pair}
    for model in sorted(models):
        if set(forecasts.get(model, {})) != set(order):
            raise ValueError(f"{model} does not forecast exactly the labelled events")
    companies = [k[0] for k in order]
    years = [str(datetime.fromisoformat(str(i["prediction_timestamp"])).year) for i in labels]
    results: dict[str, Item] = {}
    for target in TARGETS:
        y = np.array([float(i["surprises"][target]) for i in labels])  # type: ignore[index]

        def error(model: str, target: str = target, y: Array = y) -> Array:
            f = np.array([float(str(forecasts[model][k][f"{target}_surprise"])) for k in order])
            return np.asarray(abs(y - f), dtype=float)

        for base, candidate in PRIMARY:
            delta = error(base) - error(candidate)
            results[f"{target}/{candidate}_vs_{base}"] = test(delta, companies, years, seed)
    names = list(results)
    for name, adjusted in zip(
        names, holm([float(str(results[n]["p"])) for n in names]), strict=True
    ):
        results[name]["holm_p"] = adjusted
        results[name]["verdict"] = verdict(results[name])
    return results


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    results = analyse(args.folder, args.seed)
    path = args.folder / "preregistered.json"
    with path.open("x") as stream:
        json.dump(results, stream, indent=2, sort_keys=True)
    for name, r in results.items():
        interval = r["company_95"]
        assert isinstance(interval, list)
        low, high = (float(v) for v in interval)
        print(
            f"{name:36} gain {r['gain']:+.4f}  95% [{low:+.4f}, {high:+.4f}]  "
            f"p {r['p']:.4f}  Holm {r['holm_p']:.4f}  firms {r['improved']}/{r['companies']}  "
            f"years {r['years']}  -top5 {r['gain_without_top_5']:+.4f}  {r['verdict']}"
        )


if __name__ == "__main__":
    main()
