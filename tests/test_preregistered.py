import json
from pathlib import Path

import numpy as np
import pytest

from qepred.evaluate import clustered
from qepred.preregistered import (
    DRAWS,
    PRIMARY,
    analyse,
    company_draws,
    holm,
    main,
    p_value,
    verdict,
)


def test_holm_steps_down_and_keeps_input_order() -> None:
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def test_p_value_is_two_sided_and_never_zero() -> None:
    assert p_value(np.ones(DRAWS)) == pytest.approx(2 / (DRAWS + 1))
    assert p_value(-np.ones(DRAWS)) == pytest.approx(2 / (DRAWS + 1))
    assert p_value(np.array([-1.0, 1.0, 2.0, 3.0])) == pytest.approx(0.8)


def test_company_draws_match_the_runner_bootstrap() -> None:
    rng = np.random.default_rng(0)
    delta = rng.normal(size=60)
    companies = [f"c{i % 7}" for i in range(60)]
    expected = clustered(delta, companies, 42)["bootstrap_95"]
    draws = company_draws(delta, companies, 42)
    assert np.quantile(draws, [0.025, 0.975]).tolist() == expected


def result(**changes: object) -> dict[str, object]:
    base: dict[str, object] = dict(
        gain=0.02,
        holm_p=0.01,
        years={"2025": 0.01, "2026": 0.03},
        improved=20,
        companies=28,
        gain_without_top_5=0.004,
    )
    return {**base, **changes}


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({}, "signal"),
        ({"holm_p": 0.06}, "null"),
        ({"years": {"2025": -0.01, "2026": 0.05}}, "null"),
        ({"years": {"2025": 0.02}}, "null"),
        ({"improved": 14}, "null"),
        ({"gain_without_top_5": -0.001}, "null"),
        ({"gain": -0.02}, "worse"),
    ],
)
def test_verdict_requires_every_criterion(changes: dict[str, object], expected: str) -> None:
    assert verdict(result(**changes)) == expected


def write(folder: Path, gains: dict[str, float], skip: str | None = None) -> None:
    labels, predictions = [], []
    for i in range(40):
        identity = dict(
            company=f"cik-{i % 8}",
            fiscal_year=2025 + i // 20,
            fiscal_quarter=1 + i % 4,
            earnings_timestamp=f"2025-0{1 + i % 9}-1{i % 10}T21:00:00+00:00",
            prediction_timestamp=f"{2025 + i // 20}-02-01T20:55:00+00:00",
        )
        labels.append({**identity, "surprises": {"eps": 0.1, "revenue": 0.01}})
        for model in {m for pair in PRIMARY for m in pair}:
            if model == skip and i == 0:
                continue
            error = 0.05 - gains.get(model, 0.0) + 0.001 * (i % 3)
            surprise = {"eps": 0.1 - error, "revenue": 0.01 - error / 10}
            predictions.append(
                {**identity, "model": model} | {f"{t}_surprise": v for t, v in surprise.items()}
            )
    for name, items in (("event_labels", labels), ("model_predictions", predictions)):
        (folder / f"{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in items))


def test_analyse_finds_a_consistent_gain_and_corrects_for_six_tests(tmp_path: Path) -> None:
    write(tmp_path, {"full": 0.02})
    results = analyse(tmp_path, 42)
    assert len(results) == 6
    first = results["eps/full_vs_fundamentals"]
    assert first["gain"] == pytest.approx(0.02)
    assert first["years"] == pytest.approx({"2025": 0.02, "2026": 0.02})
    assert first["holm_p"] == pytest.approx(6 * 2 / (DRAWS + 1))
    assert {r["verdict"] for r in results.values()} == {"signal"}


def test_analyse_reports_null_without_a_difference(tmp_path: Path) -> None:
    write(tmp_path, {})
    assert {r["verdict"] for r in analyse(tmp_path, 42).values()} == {"null"}


def test_analyse_refuses_a_model_missing_an_event(tmp_path: Path) -> None:
    write(tmp_path, {}, skip="no_early")
    with pytest.raises(ValueError, match="no_early"):
        analyse(tmp_path, 42)


def test_main_never_overwrites_a_result(tmp_path: Path) -> None:
    write(tmp_path, {})
    main([str(tmp_path)])
    with pytest.raises(FileExistsError):
        main([str(tmp_path)])
