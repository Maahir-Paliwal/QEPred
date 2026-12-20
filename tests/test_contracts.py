from datetime import UTC, datetime, timedelta

import pytest

from qepred.archive import as_of
from qepred.contracts import Event
from qepred.timing import Excluded, cutoff


def event():
    return Event.model_validate_json("""{
    "company":"a","source":"test","source_id":"a1","effective_timestamp":"2024-11-29T18:01Z",
    "retrieval_timestamp":"2025-01-01T00:00Z","fiscal_year":2024,"fiscal_quarter":3,
    "period_start":"2024-07-01","period_end":"2024-09-30",
    "eps":0,"revenue":100,"basis":{"currency":"USD","unit":"ones","duration":"quarter",
    "eps_basis":"GAAP","shares":"diluted","revenue_basis":"GAAP","split_basis":"original"},
    "timing":"AMC","schedule_known_at":"2024-11-20T10:00Z",
    "earnings_timestamp":"2024-11-29T13:01-05:00"}""")


def test_holiday_and_half_day():
    e = event()
    assert cutoff(e) == datetime(2024, 11, 29, 17, 55, tzinfo=UTC)
    before = e.model_copy(
        update={"timing": "BMO", "earnings_timestamp": datetime(2024, 11, 29, 13, tzinfo=UTC)}
    )
    assert cutoff(before) == datetime(2024, 11, 27, 20, 55, tzinfo=UTC)
    with pytest.raises(Excluded, match="inconsistent"):
        cutoff(e.model_copy(update={"timing": "BMO"}))
    with pytest.raises(Excluded, match="schedule"):
        cutoff(e.model_copy(update={"schedule_known_at": e.earnings_timestamp}))


def test_strict_contract():
    raw = event().model_dump_json()
    for old, new in [
        ("USD", "CAD"),
        ("ones", "millions"),
        ("07-01", "01-01"),
        ("18:01:00Z", "18:01:00"),
    ]:
        assert old in raw
        with pytest.raises(ValueError):
            Event.model_validate_json(raw.replace(old, new))


def test_asof_inclusive_and_unambiguous():
    e = event()
    at = e.effective_timestamp
    future = e.model_copy(update={"effective_timestamp": at + timedelta(seconds=1)})
    assert as_of([future, e], at) == e
    assert as_of([future], at) is None
    with pytest.raises(ValueError, match="ambiguous"):
        as_of([e, e], at)
