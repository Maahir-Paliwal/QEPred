"""Normalized archive records. Timestamps describe the particular vintage supplied."""

from datetime import UTC, date, datetime
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, AwareDatetime, BaseModel, ConfigDict, Field, model_validator


def utc(value: datetime) -> datetime:
    return value.astimezone(UTC)


Timestamp = Annotated[AwareDatetime, AfterValidator(utc)]
Count = Annotated[int, Field(ge=0)]
type Key = tuple[str, int]


def quarter_length(days: int) -> bool:
    """Elapsed days of a standalone fiscal quarter: 12 to 17 weeks, or about three months.

    PepsiCo and Costco report three 12-week quarters and a 16-week fourth, 17 weeks in
    53-week years.
    """
    return 75 <= days <= 120


class Record(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        allow_inf_nan=False,
        str_strip_whitespace=True,
        str_min_length=1,
    )


class Source(Record):
    company: str  # permanent issuer/security identifier, never ticker
    source: str
    source_id: str
    effective_timestamp: Timestamp
    retrieval_timestamp: Timestamp

    @model_validator(mode="after")
    def chronology(self) -> Self:
        if self.retrieval_timestamp < self.effective_timestamp:
            raise ValueError("retrieved before effective")
        return self


class Company(Source):
    ticker: str
    sector: str
    megacap: bool


class Basis(Record):
    currency: Literal["USD"]
    unit: Literal["ones"]
    duration: Literal["quarter"]
    eps_basis: Literal["GAAP", "adjusted"]
    shares: Literal["basic", "diluted"]
    revenue_basis: Literal["GAAP", "adjusted"]
    split_basis: str


class Quarter(Source):
    fiscal_year: int
    fiscal_quarter: int = Field(ge=1, le=4)
    period_start: date
    period_end: date
    basis: Basis
    eps: float | None
    revenue: float | None

    @property
    def key(self) -> Key:
        return self.company, self.fiscal_year * 4 + self.fiscal_quarter

    @model_validator(mode="after")
    def duration(self) -> Self:
        if not quarter_length((self.period_end - self.period_start).days):
            raise ValueError("expected a standalone fiscal quarter")
        return self


class Event(Quarter):
    earnings_timestamp: Timestamp | None
    schedule_known_at: Timestamp | None
    timing: Literal["AMC", "BMO"] | None


class Consensus(Quarter):
    analyst_count_eps: Count | None = None
    analyst_count_revenue: Count | None = None


class Financial(Quarter):
    gross_profit: float | None = None
    operating_income: float | None = None
    net_income: float | None = None
    diluted_shares: float | None = Field(default=None, gt=0)


class Price(Source):
    session: date
    close: float = Field(gt=0)
    volume: Count | None = None
    split_basis: str


class Article(Source):
    published: Timestamp
    headline: str
    summary: str | None = None
    publisher: str

    @model_validator(mode="after")
    def publication(self) -> Self:
        if self.effective_timestamp < self.published:
            raise ValueError("metadata available before publication")
        return self


class Retrieval(Source):
    start: Timestamp
    end: Timestamp
    error: str | None
    article_count: Count | None

    @model_validator(mode="after")
    def coverage(self) -> Self:
        if self.end <= self.start or self.end > self.retrieval_timestamp:
            raise ValueError("invalid retrieval interval")
        return self
