import json
from pathlib import Path

import pytest

from qepred.encoding import checksum
from qepred.matrix import MODELS
from qepred.runner import run
from tests.fixtures.synthetic import generate
from tests.test_dataset import design


def read(path: Path):
    return json.loads(path.read_text())


def test_frozen_holdout_and_exports(tmp_path):
    archive = tmp_path / "archive"
    generate(archive, 6, 12)
    spec = tmp_path / "config.json"
    spec.write_text(design().model_dump_json())
    cache = tmp_path / "cache"
    dev, final = tmp_path / "development", tmp_path / "final"
    run(archive, spec, dev, cache=cache)
    assert not (dev / "holdout").exists()
    with pytest.raises(FileExistsError):
        run(archive, spec, dev, cache=cache)
    run(archive, spec, final, cache=cache, final=True)
    assert read(dev / "selection.json")["models"] == read(final / "selection.json")["models"]
    for name in ("metrics.json", "model_predictions.jsonl"):
        assert checksum(dev / "validation" / name) == checksum(final / "validation" / name)
    test = final / "holdout" / "test"
    assert read(final / "completed.json")["holdout/test/metrics.json"] == checksum(
        test / "metrics.json"
    )
    assert read(test / "metrics.json")["eps"]["full"]["megacap"]["n"] == 4
    assert "early" in read(test / "importance.json")["full/eps"]["q50"]
    assert "full vs no_early" in (test / "report.md").read_text()
    assert (test / "reliability.png").stat().st_size > 1000
    rows = [
        json.loads(line) for line in (test / "model_predictions.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 12 * (1 + len(MODELS))
    for row in rows:
        assert row["predicted_eps"] == pytest.approx(row["consensus_eps"] + row["eps_surprise"])
        assert row["predicted_revenue"] == pytest.approx(
            row["consensus_revenue"] * (1 + row["revenue_surprise"])
        )
        if row["model"] == "consensus":
            assert row["predicted_eps"] == row["consensus_eps"]
