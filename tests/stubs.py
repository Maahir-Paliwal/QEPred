"""Small stand-ins for observations and forecasts in evaluation tests."""

from datetime import UTC, datetime
from types import SimpleNamespace

import numpy as np

from qepred.models import Forecast


def stub_rows(count: int = 40) -> list[SimpleNamespace]:
    rng = np.random.default_rng(7)
    return [
        SimpleNamespace(
            y={"eps": float(rng.normal(0.1, 0.5)), "revenue": float(rng.normal(0.01, 0.03))},
            at=datetime(2023 + i % 2, 1 + 3 * (i % 4), 15, tzinfo=UTC),
            event=SimpleNamespace(company="ABCDE"[i % 5]),
        )
        for i in range(count)
    ]


def stub_results(names: list[str], count: int = 40) -> dict[str, dict[str, Forecast]]:
    rng = np.random.default_rng(11)
    results = {}
    for name in names:
        results[name] = {}
        for target, scale in (("eps", 0.5), ("revenue", 0.03)):
            median = rng.normal(0, scale, count)
            spread = np.abs(rng.normal(0, scale, count))
            results[name][target] = Forecast(
                median, median - spread, median, median + spread, rng.uniform(0, 1, count)
            )
    return results
