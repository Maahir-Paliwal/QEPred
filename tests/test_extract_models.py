import json
import sqlite3
from contextlib import closing
from copy import deepcopy

import numpy as np
import pytest

from qepred import extract, runner
from qepred.archive import Archive
from qepred.baselines import describe, imputations
from qepred.dataset import News, build
from qepred.encoding import Encoder, article_text, text_id
from qepred.extract import SIGNALS, connect, feature_names, save_method, save_signals
from qepred.extract_models import (
    EXTRACT_MODELS,
    extract_inputs,
    fit_extract_models,
    rank_correlation,
    ranks,
)
from qepred.financials import TARGETS
from tests.fixtures.synthetic import generate
from tests.test_dataset import design

END = {"model": "fake", "revision": "r", "license": "MIT", "released_at": None}


def write_cache(path, archive: Archive, seed: int = 5) -> None:
    rng = np.random.default_rng(seed)
    with closing(connect(path)) as conn:
        model = END | {"training_data_end": "2016-01-01T00:00:00Z"}
        save_method(conn, "method", {"model": model})
        items = {
            text_id(article_text(a)): rng.dirichlet(np.ones(len(SIGNALS))).tolist()
            for rows in archive.articles.values()
            for a in rows
        }
        save_signals(conn, "method", items.items())
        conn.commit()


@pytest.fixture(scope="module")
def splits(tmp_path_factory):
    folder = tmp_path_factory.mktemp("archive")
    generate(folder, 6, 12)
    db, encoder = Archive(folder), Encoder(folder, sqlite3.connect(":memory:"))
    data = build(db, encoder, design())
    cache_path = folder / "signals.sqlite"
    write_cache(cache_path, db)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(extract, "relevant", lambda a: True)
        cache = extract.open_cache(cache_path)
        train, valid = data.rows["train"], data.rows["validation"]
        extract.attach(db, train + valid, cache, encoder.info, design())
    return train, valid


def test_inputs_follow_the_model_definitions(splits):
    train, _ = splits
    signals = [f"extract_{k}" for k in feature_names("all")]
    x = extract_inputs(train, "extract_signals", "eps")
    assert x.names == ["firm_mean_surprise_last_4q", *signals]
    full = extract_inputs(train, "extract_full", "eps")
    assert full.names[-len(signals) :] == signals and "consensus_eps" in full.names
    later = extract_inputs(train, "extract_no_early", "eps").names
    assert not any(n.startswith("extract_early") for n in later)
    assert [n for n in later if n.startswith("extract_")] == [
        f"extract_{k}" for k in feature_names("no_early")
    ]


def test_missing_signal_features_fail_loudly(splits):
    train, _ = splits
    bare = [deepcopy(r) for r in train[:3]]
    for r in bare:
        del r.news["extract_all"]
    with pytest.raises(KeyError, match="extract-cache"):
        extract_inputs(bare, "extract_signals", "eps")


def test_fit_uses_training_rows_and_reports_selection(splits):
    train, valid = splits
    config = design()
    fitted = fit_extract_models(train, valid, config)
    assert set(fitted) == set(EXTRACT_MODELS)
    for pair in fitted.values():
        for t in TARGETS:
            model = pair[t]
            f = model.predict(valid)
            assert f.point.shape == (len(valid),) and np.all(
                (f.low <= f.point) & (f.point <= f.high)
            )
            assert np.all((0 < f.probability) & (f.probability < 1))
            report = describe(model, config)
            assert report["kind"] == "extract" and len(report["trials"]) == len(config.alphas)
            assert set(report["descriptive"]) == {"train", "validation"}
            json.dumps(report)
    assert set(imputations(fitted, valid)) == set(EXTRACT_MODELS)
    # Changing validation inputs leaves the training-fitted preprocessing unchanged.
    changed = [deepcopy(r) for r in valid]
    for r in changed:
        values = r.news["extract_all"].values
        r.news["extract_all"] = News(
            {k: None if v is None else v + 1 for k, v in values.items()}, {}
        )
    again = fit_extract_models(train, changed, config)
    for name in EXTRACT_MODELS:
        for t in TARGETS:
            a, b = fitted[name][t].preprocessor, again[name][t].preprocessor
            assert np.array_equal(a.medians, b.medians) and np.array_equal(a.mean, b.mean)


def test_rank_correlation_handles_ties_and_missing_values():
    assert ranks(np.array([3.0, 1.0, 3.0])).tolist() == [1.5, 0.0, 1.5]
    x = np.array([1.0, np.nan, 2.0, 3.0, 4.0])
    assert rank_correlation(x, np.array([1.0, 9.0, 2.0, 3.0, 4.0])) == pytest.approx(1)
    assert rank_correlation(np.array([1.0, np.nan]), np.array([1.0, 2.0])) is None


def test_runner_fits_and_scores_extraction_models(tmp_path, monkeypatch):
    archive = tmp_path / "archive"
    generate(archive, 6, 12)
    spec = tmp_path / "config.json"
    # The analogue models need more training blocks than this fixture has at full size.
    spec.write_text(design().model_copy(update={"analog_dimensions": [2, 3]}).model_dump_json())
    cache = tmp_path / "signals.sqlite"
    write_cache(cache, Archive(archive))
    monkeypatch.setattr(extract, "relevant", lambda a: True)
    out = tmp_path / "run"
    runner.run(archive, spec, out, cache=tmp_path / "emb", extract_cache=cache)
    selection = json.loads((out / "selection.json").read_text())
    assert set(EXTRACT_MODELS) <= set(selection["baselines"])
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["extract"]["identity"] == "method" and "--extract-cache" in manifest["command"]
    models = {
        json.loads(line)["model"] for line in (out / "validation/model_predictions.jsonl").open()
    }
    assert set(EXTRACT_MODELS) <= models
    gains = json.loads((out / "validation/comparisons.json").read_text())
    assert "eps/extract_full_vs_extract_no_early" in gains
    assert "revenue/extract_signals_vs_firm_bias" in gains
    # Without the cache the extraction models and their comparisons are absent.
    plain = tmp_path / "plain"
    runner.run(archive, spec, plain, cache=tmp_path / "emb")
    gains = json.loads((plain / "validation/comparisons.json").read_text())
    assert not any("extract" in k for k in gains)
