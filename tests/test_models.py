import pickle
import sqlite3

import numpy as np
import pytest

from qepred.archive import Archive
from qepred.dataset import build
from qepred.encoding import Encoder
from qepred.matrix import fit_pca, transform
from qepred.models import baseline, calibrate, fit
from tests.fixtures.synthetic import generate
from tests.test_dataset import design


def test_training_only_and_roundtrip(tmp_path):
    generate(tmp_path, 6, 12)
    config = design()
    data = build(Archive(tmp_path), Encoder(tmp_path, sqlite3.connect(":memory:")), config)
    train, valid = data.rows["train"], data.rows["validation"]
    pca = fit_pca(train, "no_early", config.seed)
    expected = np.mean([r.news["all"].pools[w] for r in train for w in ("middle", "late")], axis=0)
    np.testing.assert_allclose(pca.mean_, expected)
    check = transform(valid, "no_early", pca)
    assert "total_article_count" not in check.names
    assert not any("early" in k for k in check.names)
    assert all("news_pc" not in k for k in transform(train, "sentiment_volume", None).names)
    models = fit("full", train, valid, config)
    for model in models.values():
        assert model.dimension in (16, 32)
        assert model.calibration.method == "Platt"
        assert {t["dimension"] for t in model.trials} == {16, 32}
        x = model.inputs(valid)
        f = model.forecast(x)
        assert np.all(f.low <= f.median) and np.all(f.median <= f.high)
        assert np.all((0 <= f.probability) & (f.probability <= 1))
        copy = pickle.loads(pickle.dumps(model))
        np.testing.assert_allclose(copy.forecast(copy.inputs(valid)).probability, f.probability)


def test_calibration_and_equal_outcomes():
    y = np.array([-1.0, 0.0, 1.0, 0.0])
    assert baseline(y).beat_rate == 0.25
    assert np.all(baseline(y).forecast(2).point == 0)
    with pytest.raises(ValueError, match="validation"):
        calibrate(y, np.zeros(4))
    assert calibrate(np.tile(y, 250), np.tile(y, 250)).method == "isotonic"
