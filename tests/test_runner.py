import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from qepred import llmprompt, runner
from qepred.archive import Archive
from qepred.encoding import Encoder, checksum
from qepred.evaluate import PROBABILISTIC
from qepred.llmprompt import ScoreCache
from qepred.llmscore import precompute
from qepred.matrix import MODELS
from qepred.runner import run
from tests.fixtures.synthetic import generate
from tests.test_dataset import design
from tests.test_llmprompt import FAKE, FakeScorer


def read(path: Path):
    return json.loads(path.read_text())


BASELINES = {
    "median_shift",
    "mean_shift",
    "firm_bias",
    "linear_fundamentals",
    "linear_full",
    "linear_market_control",
    "linear_no_early",
    "sentiment_all",
    "sentiment_no_early",
    "sentiment_decay",
    "pls_full",
    "pls_no_early",
    "pls_weighted",
    "linear_pls_full",
    "pls_residual",
    "proj_signals",
    "proj_full",
    "proj_no_early",
    "analog_news",
    "analog_no_early",
    "analog_fundamentals",
}


def test_frozen_holdout_and_exports(tmp_path, monkeypatch):
    archive = tmp_path / "archive"
    generate(archive, 6, 12)
    spec = tmp_path / "config.json"
    # The fixture has too few firm-demeaned training blocks for 16 analogue dimensions.
    spec.write_text(design().model_copy(update={"analog_dimensions": [2, 3]}).model_dump_json())
    cache = tmp_path / "cache"
    dev, final = tmp_path / "development", tmp_path / "final"
    builds = []
    original = runner.build

    def build(db, encoder, config, *, holdout=False, **options):
        # Record whether every model, baselines included, was pickled before this build.
        frozen = [p.exists() for p in (dev / "models.pkl", final / "models.pkl")]
        builds.append((holdout, frozen))
        return original(db, encoder, config, holdout=holdout, **options)

    monkeypatch.setattr(runner, "build", build)
    run(archive, spec, dev, cache=cache)
    assert not (dev / "holdout").exists()
    assert builds == [(False, [False, False])]
    with pytest.raises(FileExistsError):
        run(archive, spec, dev, cache=cache)
    run(archive, spec, final, cache=cache, final=True)
    assert builds[1:] == [(False, [True, False]), (True, [True, True])]
    selection = read(dev / "selection.json")
    assert selection["models"] == read(final / "selection.json")["models"]
    assert selection["baselines"] == read(final / "selection.json")["baselines"]
    assert set(selection["baselines"]) == BASELINES
    assert selection["baselines"]["firm_bias"]["eps"]["kind"] == "firm_bias"
    assert "lambda" in selection["baselines"]["sentiment_decay"]["eps"]["trials"][0]
    assert "q50" in selection["baselines"]["linear_full"]["revenue"]["group_abs_sums"]
    assert selection["baselines"]["pls_full"]["eps"]["kind"] == "pls_xgboost"
    assert selection["baselines"]["linear_pls_full"]["eps"]["kind"] == "linear_pls"
    assert selection["baselines"]["pls_residual"]["eps"]["kind"] == "pls_residual"
    assert selection["baselines"]["proj_full"]["eps"]["kind"] == "return_projection"
    for name in ("metrics.json", "model_predictions.jsonl"):
        assert checksum(dev / "validation" / name) == checksum(final / "validation" / name)
    test = final / "holdout" / "test"
    assert read(final / "completed.json")["holdout/test/metrics.json"] == checksum(
        test / "metrics.json"
    )
    assert read(test / "metrics.json")["eps"]["full"]["megacap"]["n"] == 4
    assert "early" in read(test / "importance.json")["full/eps"]["q50"]
    assert "full vs no_early" in (test / "report.md").read_text()
    assert "proj_full vs linear_fundamentals" in (test / "report.md").read_text()
    assert (test / "reliability.png").stat().st_size > 1000
    rows = [
        json.loads(line) for line in (test / "model_predictions.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 12 * (1 + len(MODELS) + len(BASELINES))
    assert BASELINES <= set(read(test / "metrics.json")["eps"])
    assert "eps/full_vs_median_shift" in read(test / "comparisons.json")
    paired = read(test / "probabilistic_comparisons.json")
    assert len(paired["brier"]) == len(paired["pinball"]) == 2 * len(PROBABILISTIC)
    assert "linear_full" in read(test / "baseline_imputation.json")
    assert "full/eps" in read(test / "importance.json")
    assert not any(k.startswith(tuple(BASELINES)) for k in read(test / "importance.json"))
    assert "MAE gains over consensus and the median shift" in (test / "report.md").read_text()
    for row in rows:
        assert row["predicted_eps"] == pytest.approx(row["consensus_eps"] + row["eps_surprise"])
        assert row["predicted_revenue"] == pytest.approx(
            row["consensus_revenue"] * (1 + row["revenue_surprise"])
        )
        if row["model"] == "consensus":
            assert row["predicted_eps"] == row["consensus_eps"]


LANGUAGE = {"llm_zero_shot", "llm_firm", "llm_no_news", "llm_no_early"}


def test_forecast_cache_adds_language_models(tmp_path, monkeypatch):
    archive = tmp_path / "archive"
    generate(archive, 6, 12)
    spec = tmp_path / "config.json"
    spec.write_text(design().model_copy(update={"analog_dimensions": [2, 3]}).model_dump_json())
    monkeypatch.setattr(llmprompt, "LANGUAGE_MODEL", FAKE)
    db = Archive(archive)
    with closing(sqlite3.connect(":memory:")) as conn:
        cache = ScoreCache(tmp_path / "scores.sqlite")
        precompute(db, Encoder(archive, conn), design(), cache, FakeScorer(), log=lambda _: None)
        cache.close()
    plain, scored = tmp_path / "plain", tmp_path / "scored"
    run(archive, spec, plain, cache=tmp_path / "cache")
    run(archive, spec, scored, cache=tmp_path / "cache", forecast_cache=tmp_path / "scores.sqlite")
    selection = read(scored / "selection.json")
    assert set(selection["baselines"]) == BASELINES | LANGUAGE
    assert selection["baselines"]["llm_firm"]["eps"]["kind"] == "llm"
    manifest = read(scored / "manifest.json")
    assert manifest["forecast_cache"]["model"]["model"] == "fake-lm"
    assert "--forecast-cache" in manifest["command"]
    comparisons = read(scored / "validation" / "comparisons.json")
    assert "eps/llm_firm_vs_llm_no_news" in comparisons
    assert "eps/llm_firm_vs_llm_no_news" not in read(plain / "validation" / "comparisons.json")

    # Existing models' predictions are unchanged by the optional models.
    def existing(folder):
        lines = (folder / "validation" / "model_predictions.jsonl").read_text().splitlines()
        return [line for line in lines if json.loads(line)["model"] not in LANGUAGE]

    assert existing(plain) == existing(scored)
    with pytest.raises(FileNotFoundError):
        run(archive, spec, tmp_path / "missing", forecast_cache=tmp_path / "absent.sqlite")
