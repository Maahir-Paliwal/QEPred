import sqlite3
from datetime import timedelta

import pytest

from qepred.archive import Archive
from qepred.dataset import Design, build
from qepred.encoding import Encoder
from qepred.timing import Excluded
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


def test_features_invariant_to_outcome_and_future_records(tmp_path):
    from qepred.dataset import observation
    from qepred.financials import Policy
    from qepred.market import completed

    generate(tmp_path)
    db = Archive(tmp_path)
    encoder = Encoder(tmp_path, sqlite3.connect(":memory:"))
    event = list(db.events.values())[-1]
    before = observation(db, event, encoder, Policy())
    future = before.at + timedelta(microseconds=1)
    estimate = db.consensus[event.key][0]
    db.consensus[event.key].append(
        estimate.model_copy(update={"eps": 999, "effective_timestamp": future})
    )
    day = completed(before.at, 1)[0]
    for symbol in (event.company, db.info.benchmark):
        prices = db.prices[symbol, day]
        prices.append(prices[0].model_copy(update={"close": 999, "effective_timestamp": future}))
    articles = db.articles[event.company]
    articles.append(
        articles[-1].model_copy(
            update={
                "source_id": "late",
                "published": future,
                "effective_timestamp": future,
                "headline": "The results",
            }
        )
    )
    changed = event.model_copy(update={"eps": 999, "revenue": 123456})
    db.events[event.key] = changed
    after = observation(db, changed, encoder, Policy())
    assert before.y != after.y
    assert before.groups == after.groups
    assert before.news == after.news
    assert before.evidence == after.evidence


@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        ("timestamp", "missing earnings"),
        ("consensus", "missing cutoff consensus"),
        ("actual", "missing actual"),
        ("stale", "stale consensus"),
        ("history", "missing financials"),
        ("news", "retrieval failed"),
        ("encoder", "training data does not end before cutoff"),
    ],
)
def test_primary_exclusions(tmp_path, failure, reason):
    generate(tmp_path, quarters=12)
    db = Archive(tmp_path)
    encoder = Encoder(tmp_path, sqlite3.connect(":memory:"))
    event = list(db.events.values())[8]
    if failure == "timestamp":
        db.events[event.key] = event.model_copy(update={"earnings_timestamp": None})
    elif failure == "actual":
        db.events[event.key] = event.model_copy(update={"eps": None})
    elif failure == "consensus":
        db.consensus[event.key] = []
    elif failure == "stale":
        c = db.consensus[event.key][0]
        db.consensus[event.key] = [
            c.model_copy(update={"effective_timestamp": c.effective_timestamp - timedelta(days=8)})
        ]
    elif failure == "history":
        db.financials[event.company, event.key[1] - 2] = []
    elif failure == "encoder":
        late = encoder.info.sentiment.model_copy(
            update={"training_data_end": event.effective_timestamp}
        )
        encoder.info = encoder.info.model_copy(update={"sentiment": late})
    else:
        checks = db.retrievals[event.company]
        checks[7] = checks[7].model_copy(update={"error": "timeout"})
    data = build(db, encoder, design())
    assert any(
        row["source_id"] == event.source_id and reason in row["reason"] for row in data.exclusions
    )
    assert all(row.event.key != event.key for split in data.rows.values() for row in split)


@pytest.mark.parametrize(
    ("embedding", "sentiment", "released", "available"),
    [
        (-timedelta(seconds=1), -timedelta(days=300), None, True),
        (-timedelta(days=300), timedelta(0), None, False),  # equal is not before
        (timedelta(seconds=1), -timedelta(days=300), -timedelta(days=365), False),
        (-timedelta(microseconds=1), -timedelta(microseconds=1), timedelta(days=365), True),
    ],
)
def test_text_model_gate(tmp_path, embedding, sentiment, released, available):
    """The latest training-data end of both models gates; release dates never do."""
    from qepred.dataset import observation
    from qepred.financials import Policy
    from qepred.timing import cutoff

    generate(tmp_path)
    db = Archive(tmp_path)
    encoder = Encoder(tmp_path, sqlite3.connect(":memory:"))
    event = list(db.events.values())[-1]
    at = cutoff(event, Policy().buffer_minutes)
    info = encoder.info

    def model(current, offset):
        return current.model_copy(
            update={
                "training_data_end": at + offset,
                "released_at": None if released is None else at + released,
            }
        )

    encoder.info = info.model_copy(
        update={
            "embedding": model(info.embedding, embedding),
            "sentiment": model(info.sentiment, sentiment),
        }
    )
    if available:
        assert observation(db, event, encoder, Policy()).at == at
    else:
        with pytest.raises(Excluded, match="training data does not end before cutoff"):
            observation(db, event, encoder, Policy())
