"""US cash market sessions, with holiday and shortened-session closes."""

from datetime import UTC, date, datetime, time, timedelta
from functools import cache
from typing import Any
from zoneinfo import ZoneInfo

import exchange_calendars

from .contracts import Event

ET = ZoneInfo("America/New_York")


class Excluded(ValueError):
    """A data-quality failure to record against an event."""


@cache
def calendar() -> Any:
    return exchange_calendars.get_calendar("XNYS", start="1990-01-01", end="2040-12-31")


@cache
def session_close(day: date) -> datetime:
    value: datetime = calendar().session_close(str(day)).to_pydatetime()
    return value.astimezone(UTC)


def public(accepted: datetime) -> datetime:
    """EDGAR releases filings accepted after 17:30 ET at 06:00 on the next business day."""
    local = accepted.astimezone(ET)
    if local.time() < time(17, 30) and calendar().is_session(str(local.date())):
        return accepted
    following = calendar().date_to_session(
        str(local.date() + timedelta(days=1 if local.time() >= time(17, 30) else 0)),
        direction="next",
    )
    return datetime.combine(following.date(), time(6), ET).astimezone(UTC)


def cutoff(event: Event, buffer_minutes: int = 5) -> datetime:
    released = event.earnings_timestamp
    if released is None or not event.timing:
        raise Excluded("missing earnings timestamp or timing")
    day = released.astimezone(ET).date()
    market = calendar()
    if not market.is_session(str(day)) or event.period_end >= day:
        raise Excluded("invalid release date")
    close = session_close(day)
    if event.timing == "BMO":
        if released >= market.session_open(str(day)):
            raise Excluded("inconsistent BMO time")
        close = session_close(market.previous_session(str(day)).date())
    elif released < close:
        raise Excluded("inconsistent AMC time")
    if not 1 <= buffer_minutes <= 120:
        raise ValueError("buffer must be 1–120 minutes")
    prediction = close - timedelta(minutes=buffer_minutes)
    if event.schedule_known_at is None or event.schedule_known_at > prediction:
        raise Excluded("schedule unknown at prediction")
    return prediction
