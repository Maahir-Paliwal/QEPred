import sqlite3
from datetime import timedelta

import pytest

from qepred.archive import Archive
from qepred.dataset import Design, build
from qepred.encoding import Encoder
from tests.fixtures.synthetic import generate


def design():
    return Design.model_validate_json("""{
      "train_start":"2017-04-01T00:00Z","validation_start":"2018-01-01T00:00Z",
      "test_start":"2018-07-01T00:00Z","end":"2019-01-01T00:00Z",
      "preliminary":true,"prior_test_exposure":"synthetic","rounds":3,"depths":[2]
    }""")


def test_split_and_purge(tmp_path):
    generate(tmp_path, quarters=12)
    db = Archive(tmp_path)
    encoder = Encoder(tmp_path, sqlite3.connect(":memory:"))
    config = design()
    data = build(db, encoder, config)
    assert set(data.rows) == {"train", "validation"}
    assert len(data.rows["train"]) == 3
    assert len(data.rows["validation"]) == 2
    assert len(build(db, encoder, config, holdout=True).rows["test"]) == 2
    row = data.rows["train"][-1]
    assert all(ts <= row.at for group in row.evidence.sources.values() for _, _, ts in group)
    assert not any(k.startswith(("early", "total")) for k in row.news["no_early"].values)
    db.events[row.event.key] = row.event.model_copy(
        update={"effective_timestamp": config.validation_start}
    )
    data = build(db, encoder, config)
    assert len(data.rows["train"]) == 2
    assert any("boundary" in item["reason"] for item in data.exclusions)
    c = db.companies["id0"]
    db.companies["id0"] = c.model_copy(
        update={"effective_timestamp": config.train_start + timedelta(days=1)}
    )
    with pytest.raises(ValueError, match="universe"):
        build(db, encoder, config)
