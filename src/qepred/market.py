"""Trailing daily market features. Never roll across an absent session."""

from datetime import date, datetime
from functools import cache
from statistics import fmean, pstdev

from .archive import Archive, as_of
from .financials import Evidence, Features
from .timing import ET, calendar, session_close


@cache
def completed(at: datetime, count: int) -> list[date]:
    market = calendar()
    day = market.date_to_session(str(at.astimezone(ET).date()), direction="previous")
    if session_close(day.date()) > at:
        day = market.previous_session(day)
    index = market.sessions.get_loc(day)
    return [v.date() for v in market.sessions[index - count + 1 : index + 1][::-1]]


def market_features(db: Archive, company: str, previous: datetime, evidence: Evidence) -> Features:
    days = completed(evidence.at, 21)
    base = completed(previous, 1)[0]

    def series(symbol: str, sessions: list[date]) -> tuple[list[float | None], list[int | None]]:
        rows = [as_of(db.prices[symbol, d], evidence.at) for d in sessions]
        latest = rows[0]
        prices: list[float | None] = []
        volumes: list[int | None] = []
        for row in rows:
            if row and latest and row.split_basis == latest.split_basis:
                evidence.add("market", row)
                prices.append(row.close)
                volumes.append(row.volume)
            else:
                if row and latest:
                    evidence.flags.append(f"incompatible price split basis {symbol} {row.session}")
                prices.append(None)
                volumes.append(None)
        return prices, volumes

    def change(prices: list[float | None], lag: int) -> float | None:
        current, old = prices[0], prices[lag]
        return current / old - 1 if current and old else None

    stock, vol = series(company, [*days, base])
    benchmark, _ = series(db.info.benchmark, [days[0], days[-1]])
    raw, reference = change(stock, 20), change(benchmark, 1)
    returns = [a / b - 1 for a, b in zip(stock[:20], stock[1:21], strict=True) if a and b]
    volumes = [v for v in vol[:20] if v is not None]
    average = fmean(volumes) if len(volumes) == 20 else None
    prior_vol = [v for v in vol[1:21] if v is not None]
    previous_average = fmean(prior_vol) if len(prior_vol) == 20 else None
    values: Features = {
        "return_1d": change(stock, 1),
        "return_5d": change(stock, 5),
        "return_20d": raw,
        "return_since_previous_earnings": change(stock, -1),
        "market_adjusted_return_20d": raw - reference
        if raw is not None and reference is not None
        else None,
        "realized_volatility_20d": pstdev(returns) if len(returns) == 20 else None,
        "average_volume_20d": average,
        "current_relative_volume": vol[0] / average if average and vol[0] is not None else None,
        "relative_volume_20d": vol[0] / previous_average
        if previous_average and vol[0] is not None
        else None,
    }
    evidence.flags.extend(f"missing {k}" for k, v in values.items() if v is None)
    return values
