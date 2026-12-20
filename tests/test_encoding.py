import json
import sqlite3

import pytest

from qepred.encoding import Encoder
from tests.fixtures.synthetic import encoder_info, generate


@pytest.fixture
def archive(tmp_path):
    generate(tmp_path)
    return tmp_path


def load(folder, info):
    (folder / "encoder.json").write_text(json.dumps(info))
    return Encoder(folder, sqlite3.connect(":memory:"))


@pytest.mark.parametrize(
    "old",
    [
        dict(model_version="v1", available_at="2015-01-01T00:00Z", dimensions=64),
        encoder_info(64) | {"available_at": "2015-01-01T00:00Z"},
    ],
)
def test_retired_metadata_rejected(archive, old):
    with pytest.raises(ValueError, match="retired.*training_data_end and released_at"):
        load(archive, old)


def test_metadata_is_strict(archive):
    info = encoder_info(64)
    missing = info | {
        "sentiment": {k: v for k, v in info["sentiment"].items() if k != "released_at"}
    }
    with pytest.raises(ValueError, match="released_at"):
        load(archive, missing)
    with pytest.raises(ValueError, match="training_data_end"):
        load(archive, info | {"embedding": info["embedding"] | {"training_data_end": "2015-01-01"}})
    with pytest.raises(ValueError, match="duplicate_threshold"):
        load(archive, info | {"duplicate_threshold": 1.5})


def test_gate_and_cache_identity(archive):
    info = encoder_info(64)
    later = info | {"sentiment": info["sentiment"] | {"training_data_end": "2018-10-11T23:59Z"}}
    base = load(archive, later)
    assert base.info.training_data_end.isoformat() == "2018-10-11T23:59:00+00:00"
    threshold = load(archive, later | {"duplicate_threshold": 0.5})
    assert threshold.identity == base.identity
    assert threshold.versions["encoder.json"] != base.versions["encoder.json"]
    revised = later | {"embedding": later["embedding"] | {"revision": "other"}}
    assert load(archive, revised).identity != base.identity
