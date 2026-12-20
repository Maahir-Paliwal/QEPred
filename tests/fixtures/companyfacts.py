"""Tiny SEC company-facts payloads for a calendar-year issuer with three 10-Qs and a 10-K."""

from datetime import UTC, date, datetime

FILINGS = {
    "k0": ("10-K", datetime(2019, 2, 20, 15, tzinfo=UTC)),
    "q1": ("10-Q", datetime(2019, 5, 1, 15, tzinfo=UTC)),
    "q2": ("10-Q", datetime(2019, 8, 1, 15, tzinfo=UTC)),
    "q3": ("10-Q", datetime(2019, 11, 1, 15, tzinfo=UTC)),
    "k1": ("10-K", datetime(2020, 2, 20, 23, tzinfo=UTC)),
    "b1": ("10-Q", datetime(2020, 5, 1, 15, tzinfo=UTC)),
    "k2": ("10-K", datetime(2021, 2, 19, 15, tzinfo=UTC)),
}
LABELS = {  # each filing's own fiscal year and period
    "k0": (2018, "FY"),
    "q1": (2019, "Q1"),
    "q2": (2019, "Q2"),
    "q3": (2019, "Q3"),
    "k1": (2019, "FY"),
    "b1": (2020, "Q1"),
    "k2": (2020, "FY"),
}
UNITS = {"Revenues": "USD", "NetIncomeLoss": "USD", "EarningsPerShareDiluted": "USD/shares"}
SHARES = "WeightedAverageNumberOfDilutedSharesOutstanding"
Q1, Q2, Q3, Q4 = (
    ("2019-01-01", "2019-03-31"),
    ("2019-04-01", "2019-06-30"),
    ("2019-07-01", "2019-09-30"),
    ("2019-10-01", "2019-12-31"),
)
H1, M9, FY = (
    ("2019-01-01", "2019-06-30"),
    ("2019-01-01", "2019-09-30"),
    ("2019-01-01", "2019-12-31"),
)


M = 1e6  # money values are in USD; filings round them to millions


def row(period, val, accn):
    form, at = FILINGS.get(accn, ("10-Q", datetime(2019, 5, 1, tzinfo=UTC)))
    fy, fp = LABELS.get(accn, (None, None))
    return dict(
        start=period[0],
        end=period[1],
        val=val,
        accn=accn,
        form=form,
        filed=f"{at:%F}",
        fy=fy,
        fp=fp,
    )


def base():
    """Calendar-year issuer: three 10-Qs, then a 10-K with only annual totals for Q4."""
    revenue = [
        row(("2018-01-01", "2018-12-31"), 380 * M, "k0"),
        row(Q1, 100 * M, "q1"),
        row(Q2, 110 * M, "q2"),
        row(H1, 210 * M, "q2"),
        row(Q3, 120 * M, "q3"),
        row(M9, 330 * M, "q3"),
        row(FY, 460 * M, "k1"),
    ]
    eps = [row(Q1, 1.0, "q1"), row(Q2, 1.1, "q2"), row(Q3, 1.2, "q3"), row(FY, 4.6, "k1")]
    shares = [row(Q1, 10e6, "q1"), row(Q2, 10e6, "q2"), row(Q3, 10e6, "q3")]
    return {"Revenues": revenue, "EarningsPerShareDiluted": eps, SHARES: shares}


def facts_json(concepts, units=None):
    units = {**UNITS, SHARES: "shares", **(units or {})}
    return {"facts": {"us-gaap": {k: {"units": {units[k]: v}} for k, v in concepts.items()}}}


def quarter(rows, end):
    found = [r for r in rows if r.period_end == date.fromisoformat(end)]
    assert len(found) <= 1
    return found[0] if found else None
