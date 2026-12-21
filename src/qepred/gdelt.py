"""Company headlines from the GDELT 2 GKG on BigQuery: one extraction scan, offline cleaning.

GDELT records page titles from 2019-09-22 14:30 UTC. Its record time (`DATE`) is when GDELT
saw the page, so it is both the publication and the availability time, unless the URL shows
a later date. Rules here are deliberately simple: this feeds a preliminary backtest.
"""

import gzip
import hashlib
import json
import re
import subprocess
from argparse import ArgumentParser
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from datetime import UTC, date, datetime, time, timedelta
from html import unescape
from pathlib import Path
from statistics import median
from typing import Literal, NamedTuple
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .contracts import Article, Retrieval
from .newswire import ENGLISH, OTHER

SOURCE = "gdelt"
TABLE = "gdelt-bq.gdeltv2.gkg_partitioned"
TITLES_FROM = datetime(2019, 9, 22, 14, 30, tzinfo=UTC)


class Alias(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    company: str
    ticker: str
    names: list[str] = Field(min_length=1)
    ambiguous: list[str] = []  # count only with a context word in the same title
    context: list[str] = []
    url: list[str] = []  # lowercase tokens for the last URL path segment
    exclude: list[str] = []

    @field_validator("names", "ambiguous")
    @classmethod
    def bounded(cls, names: list[str]) -> list[str]:
        # SQL `\b` and Python lookarounds agree only when a name starts and ends with \w.
        for name in names:
            if not re.fullmatch(r"\w(.*\w)?", name) or "'" in name.replace("'s", ""):
                raise ValueError(f"name must start and end with a word character: {name!r}")
        return names

    @field_validator("url")
    @classmethod
    def lower(cls, tokens: list[str]) -> list[str]:
        for token in tokens:
            if not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", token):
                raise ValueError(f"url token must be lowercase words joined by hyphens: {token!r}")
        return tokens


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version: str
    notes: list[str] = []
    publishers: list[str] = Field(min_length=1)  # source domains whose headlines are kept
    companies: list[Alias]


class Row(NamedTuple):
    """One extracted GKG record. A tuple, since a full extraction has millions of rows."""

    DATE: int  # GDELT record time, YYYYMMDDHHMMSS in UTC
    url: str
    domain: str | None
    title: str | None  # raw page title, HTML entities intact


class Rejected(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    company: str | None  # None when the row was rejected before company matching
    url: str
    date: int
    domain: str | None
    title: str | None
    reason: str


# --- SQL -----------------------------------------------------------------------------------

SQL_SPECIAL = re.compile(r"([\\.^$|?*+()\[\]{}])")


def sql_literal(name: str) -> str:
    """A lowercase RE2 literal. Apostrophes become '.', which also covers HTML entities."""
    return SQL_SPECIAL.sub(r"\\\1", name.casefold()).replace("'", ".").replace("’", ".")


def prefilter(config: Config) -> tuple[str, str]:
    """Title and URL RE2 patterns that accept a superset of what `match` accepts."""
    names = sorted({sql_literal(n) for a in config.companies for n in a.names + a.ambiguous})
    tickers = sorted({a.ticker.casefold() for a in config.companies})
    title = rf"\b({'|'.join(names)})\b|\b(nyse|nasdaq) ?: ?({'|'.join(tickers)})\b"
    tokens = sorted({t for a in config.companies for t in a.url})
    return title, rf"(^|[^a-z0-9])({'|'.join(tokens)})([^a-z0-9]|$)"


def extraction_sql(config: Config, start: datetime, end: date) -> str:
    """Matching GKG rows with DATE >= start and partitions before `end` (exclusive day)."""
    title, url = prefilter(config)
    for pattern in (title, url):
        if "'''" in pattern or not pattern:
            raise ValueError("unusable prefilter")
    return f"""SELECT DATE, url, domain, title FROM (
  SELECT DATE, DocumentIdentifier AS url, SourceCommonName AS domain,
    REPLACE(REGEXP_EXTRACT(Extras, r'<PAGE_TITLE>(.*?)</PAGE_TITLE>'), '&amp;', '&') AS title
  FROM `{TABLE}`
  WHERE _PARTITIONTIME >= TIMESTAMP('{start:%Y-%m-%d}') AND _PARTITIONTIME < TIMESTAMP('{end:%Y-%m-%d}')
    AND DATE >= {start:%Y%m%d%H%M%S}
)
WHERE REGEXP_CONTAINS(LOWER(IFNULL(title, '')), r'''{title}''')
   OR REGEXP_CONTAINS(LOWER(IFNULL(url, '')), r'''{url}''')"""


# --- Cleaning ------------------------------------------------------------------------------

# Extra function words of languages GDELT often returns, on top of the newswire lists.
FOREIGN = OTHER | set(
    "di il per con sur pour au aux une est sont pas het een van voor niet och att och som "
    "por se una al lo su más nos não com uma ao pela pelo ve ile bir için ve na za się".split()
)
HOLDINGS = re.compile(
    r"shares? (sold|bought|purchased|acquired) by|(buys|sells|acquires|purchases) [\d,]+ shares"
    r"|(stake|position|holdings) in\b|stock (holdings|position)|"
    r"(raises|lowers|trims|cuts|boosts|lifts|grows|increases|decreases|reduces) (its |her |his )?"
    r"(stake|position|holdings)|consensus (target|rating|recommendation)|short interest"
    r"|price target|(rating|coverage) (reiterated|initiated|lowered|raised|upgraded|downgraded)"
    r"|^shares of\b|has \$[\d.]+ (million|billion|thousand) (stake|position|holdings)",
    re.IGNORECASE,
)
MARKET_REPORT = re.compile(
    r"\bmarket\b.*\b(key players|forecast|cagr|size|share|growth|analysis|report|trends|outlook)\b"
    r".*\b(20[1-3]\d|players|manufacturers|vendors)\b",
    re.IGNORECASE,
)
# Auto-generated stock-holding and press-release spam networks seen in the samples.
SPAM_DOMAINS = frozenset(
    "tickerreport.com themarketsdaily.com dailypolitical.com wkrb13.com etfdailynews.com "
    "americanbankingnews.com thelincolnianonline.com theenterpriseleader.com modernreaders.com "
    "mayfieldrecorder.com thecerbatgem.com zolmax.com com-unik.info baseballnewssource.com "
    "financial-market-news.com tradecalls.org marketbeat.com openpr.com newsheater.com "
    "thestockobserver.com stocknewstimes.com tickerreport.com dailycommercial.com "
    "transcriptdaily.com theolympiareport.com sportsperspectives.com chaffeybreeze.com "
    "rivertonroll.com wallstreetpr.com friscofastball.com"
    "".split()
)


def headline(raw: str | None) -> str | None:
    if not raw:
        return None
    text = " ".join(unescape(raw).replace("’", "'").split())
    return text or None


def english(title: str) -> bool:
    """Mostly ASCII letters, and no foreign function words unless English ones outnumber them."""
    letters = [c for c in title if c.isalpha()]
    if not letters or sum(c.isascii() for c in letters) / len(letters) < 0.97:
        return False
    words = re.findall(r"\w+", title.casefold())
    foreign = sum(w in FOREIGN for w in words)
    return foreign == 0 or sum(w in ENGLISH for w in words) > foreign


def spam(title: str, domain: str | None) -> str | None:
    if domain and domain.casefold().removeprefix("www.") in SPAM_DOMAINS:
        return "spam domain"
    if HOLDINGS.search(title):
        return "stock holdings or rating bot"
    if MARKET_REPORT.search(title):
        return "market research listing"
    return None


# --- Matching ------------------------------------------------------------------------------


def words(names: Iterable[str]) -> re.Pattern[str] | None:
    names = sorted(names, key=len, reverse=True)
    if not names:
        return None
    return re.compile(rf"(?<!\w)({'|'.join(map(re.escape, names))})(?!\w)", re.ASCII)


class Matcher:
    def __init__(self, alias: Alias):
        self.alias = alias
        self.names = words(alias.names)
        self.ticker = re.compile(rf"\b(NYSE|NASDAQ|Nasdaq) ?: ?{re.escape(alias.ticker)}\b")
        self.ambiguous = words(alias.ambiguous)
        self.context = (
            re.compile(rf"\b({'|'.join(map(re.escape, alias.context))})", re.IGNORECASE)
            if alias.context
            else None
        )
        self.url = (
            re.compile(rf"(?<![a-z0-9])({'|'.join(map(re.escape, alias.url))})(?![a-z0-9])")
            if alias.url
            else None
        )
        self.exclude = [re.compile(p, re.IGNORECASE) for p in alias.exclude]

    def title(self, title: str) -> bool:
        if (self.names and self.names.search(title)) or self.ticker.search(title):
            return True
        return bool(
            self.ambiguous
            and self.context
            and self.ambiguous.search(title)
            and self.context.search(title)
        )

    def match(self, title: str, url: str) -> Literal["title", "url", "excluded"] | None:
        """How the record names the company, or `excluded` for a known false-positive phrase."""
        found: Literal["title", "url"] | None = None
        if self.title(title):
            found = "title"
        elif self.url and self.url.search(last_segment(url)):
            found = "url"
        if found and any(p.search(title) for p in self.exclude):
            return "excluded"
        return found


def last_segment(url: str) -> str:
    path = urlsplit(url).path.rstrip("/").casefold()
    return path.rsplit("/", 1)[-1]


# --- Timing --------------------------------------------------------------------------------

URL_DATES = (
    re.compile(r"/(20[1-3]\d)/(0[1-9]|1[0-2])/([0-2]\d|3[01])/"),
    re.compile(r"[/_-](20[1-3]\d)-(0[1-9]|1[0-2])-([0-2]\d|3[01])(?:[/_.-]|$)"),
    re.compile(r"/(20[1-3]\d)(0[1-9]|1[0-2])([0-2]\d|3[01])/"),
)
MAX_URL_LEAD = timedelta(days=1)  # tolerated URL date after the record time (time zones)


def record_time(value: int) -> datetime:
    return datetime.strptime(f"{value:014d}", "%Y%m%d%H%M%S").replace(tzinfo=UTC)


def url_date(url: str) -> date | None:
    for pattern in URL_DATES:
        if m := pattern.search(url):
            try:
                return date(int(m[1]), int(m[2]), int(m[3]))
            except ValueError:
                return None
    return None


def available(row: Row) -> datetime | str:
    """Availability time, or a rejection reason when the URL dates the page much later.

    A URL date can only move the time later (to its midnight UTC), never earlier.
    """
    seen = record_time(row.DATE)
    day = url_date(row.url)
    if day is None:
        return seen
    start = datetime.combine(day, time(), UTC)
    if start - seen > MAX_URL_LEAD:
        return "URL date more than a day after GDELT record"
    return max(seen, start)


# --- Records -------------------------------------------------------------------------------


def publisher(row: Row) -> str | None:
    domain = row.domain or urlsplit(row.url).hostname or ""
    return domain.casefold().removeprefix("www.") or None


def listed(rows: Iterable[Row], publishers: frozenset[str], stats: Counter[str]) -> Iterator[Row]:
    """Rows from listed publishers. Counts every row in `stats`, including the English share."""
    for row in rows:
        stats["rows"] += 1
        title = headline(row.title)
        if title:
            stats["titled"] += 1
            stats["titled_english"] += english(title)
        if publisher(row) in publishers:
            stats["listed"] += 1
            yield row
        else:
            stats["unlisted publisher"] += 1


def source_id(url: str, company: str) -> str:
    return hashlib.sha256(f"{company}\n{url}".encode()).hexdigest()[:32]


def reject(row: Row, company: str | None, reason: str) -> Rejected:
    return Rejected(
        company=company,
        url=row.url,
        date=row.DATE,
        domain=row.domain,
        title=row.title,
        reason=reason,
    )


def first_per_url(rows: Iterable[Row]) -> tuple[list[Row], list[Rejected]]:
    """GDELT can record a URL more than once. Keep the earliest record; reject the rest."""
    best: dict[str, Row] = {}
    rejected = []
    for row in sorted(rows, key=lambda r: (r.url, r.DATE, r.title or "", r.domain or "")):
        if row.url in best:
            rejected.append(reject(row, None, "repeat record of a URL"))
        else:
            best[row.url] = row
    return list(best.values()), rejected


def screen(row: Row) -> tuple[str, datetime] | str:
    """The cleaned headline and availability time, or why the row is unusable."""
    title = headline(row.title)
    if title is None:
        return "no page title"
    if not english(title):
        return "not English"
    if reason := spam(title, row.domain):
        return reason
    at = available(row)
    return at if isinstance(at, str) else (title, at)


def clean(
    rows: Iterable[Row], config: Config, retrieved: datetime
) -> tuple[list[Article], list[Rejected]]:
    """One article per company and URL; every other row is rejected with a reason."""
    matchers = [Matcher(a) for a in config.companies]
    unique, rejected = first_per_url(rows)
    articles = []
    for row in sorted(unique, key=lambda r: (r.DATE, r.url)):
        screened = screen(row)
        name = publisher(row)
        if isinstance(screened, str) or name is None:
            rejected.append(
                reject(row, None, screened if isinstance(screened, str) else "no publisher")
            )
            continue
        title, at = screened
        named = False
        for m in matchers:
            how = m.match(title, row.url)
            if how is None:
                continue
            named = True
            if how == "excluded":
                rejected.append(reject(row, m.alias.company, "excluded phrase"))
                continue
            articles.append(
                Article(
                    company=m.alias.company,
                    source=SOURCE,
                    source_id=source_id(row.url, m.alias.company),
                    effective_timestamp=at,
                    retrieval_timestamp=retrieved,
                    published=at,
                    headline=title,
                    summary=None,
                    publisher=name,
                )
            )
        if not named:
            rejected.append(reject(row, None, "no company match"))
    return articles, rejected


def retrievals(
    config: Config, articles: list[Article], end: datetime, retrieved: datetime
) -> list[Retrieval]:
    """One extraction interval per company, from the first titled record to the last covered."""
    counts = Counter(a.company for a in articles if TITLES_FROM <= a.published <= end)
    return [
        Retrieval(
            company=a.company,
            source=SOURCE,
            source_id=f"{SOURCE}-{a.company}-{TITLES_FROM:%Y%m%d%H%M}-{end:%Y%m%d%H%M%S}",
            effective_timestamp=end,
            retrieval_timestamp=retrieved,
            start=TITLES_FROM,
            end=end,
            error=None,
            article_count=counts[a.company],
        )
        for a in config.companies
    ]


def quarterly(
    articles: list[Article], config: Config, end: datetime
) -> dict[str, dict[str, object]]:
    """Articles per complete calendar quarter: median and minimum per company, for review."""
    quarters = []
    at = date(2019, 10, 1)
    while (following := date(at.year + at.month // 10, (at.month + 2) % 12 + 1, 1)) <= end.date():
        quarters.append(f"{at.year}Q{(at.month - 1) // 3 + 1}")
        at = following
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for a in articles:
        counts[a.company][f"{a.published.year}Q{(a.published.month - 1) // 3 + 1}"] += 1
    out: dict[str, dict[str, object]] = {}
    for alias in config.companies:
        c = counts[alias.company]
        values = [c[q] for q in quarters]
        out[alias.ticker] = dict(
            total=sum(c.values()),
            quarters=len(quarters),
            median=median(values) if values else 0,
            min=min(values) if values else 0,
            min_quarter=min(quarters, key=lambda q: c[q]) if quarters else None,
        )
    return out


# --- BigQuery ------------------------------------------------------------------------------


def project(env_file: Path = Path(".env")) -> str:
    """The only project queries may run in. The shell is ignored so it cannot redirect them."""
    for line in env_file.read_text().splitlines() if env_file.exists() else []:
        name, _, value = line.partition("=")
        if name.strip().removeprefix("export ").strip() == "GOOGLE_CLOUD_PROJECT":
            if found := value.strip().strip("'\""):
                return found
    raise RuntimeError(f"no GOOGLE_CLOUD_PROJECT in {env_file}; no query was sent")


def bq(*args: str) -> str:
    """Run the bq CLI in the configured project only."""
    command = ["bq", f"--project_id={project()}", "--format=json", *args]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode:
        raise RuntimeError(f"bq {args[0]} failed: {done.stdout[-2000:]} {done.stderr[-2000:]}")
    return done.stdout


def dry_run(sql: str) -> int:
    stats = json.loads(bq("query", "--use_legacy_sql=false", "--dry_run", sql))
    return int(stats["statistics"]["totalBytesProcessed"])


def ledger_total(ledger: Path) -> int:
    if not ledger.exists():
        return 0
    return sum(json.loads(line)["billed_bytes"] for line in ledger.read_text().splitlines())


def query(sql: str, label: str, ledger: Path, budget: int, destination: str | None = None) -> str:
    """Dry-run, check the task budget, run with a byte cap and log the bytes billed."""
    estimate = dry_run(sql)
    used = ledger_total(ledger)
    if used + estimate > budget:
        raise RuntimeError(f"{label}: {estimate} bytes would pass the budget ({used} used)")
    cap = int(estimate * 1.05) + 100_000_000
    args = ["query", "--use_legacy_sql=false", f"--maximum_bytes_billed={cap}", "--nouse_cache"]
    if destination:
        args += [f"--destination_table={project()}:{destination}", "--replace", "--max_rows=0"]
    job = f"qepred_{label}_{datetime.now(UTC):%Y%m%d%H%M%S}"
    out = bq(*args, f"--job_id={job}", sql)
    stats = json.loads(bq("show", "-j", job))["statistics"]
    entry = dict(
        label=label,
        job=job,
        at=datetime.now(UTC).isoformat(),
        estimate_bytes=estimate,
        processed_bytes=int(stats["query"]["totalBytesProcessed"]),
        billed_bytes=int(stats["query"].get("totalBytesBilled", 0)),
        cap_bytes=cap,
        destination=destination,
    )
    with ledger.open("a") as stream:
        stream.write(json.dumps(entry) + "\n")
    return out


# --- Command line --------------------------------------------------------------------------


def read_pages(folder: Path) -> Iterator[Row]:
    """Rows from gzipped JSON pages written by `bq head --format=json`."""
    pages = sorted(folder.glob("page_*.json.gz"))
    if not pages:
        raise ValueError(f"no pages in {folder}")
    for page in pages:
        with gzip.open(page, "rt") as stream:
            for item in json.load(stream):
                yield Row(int(item["DATE"]), item["url"], item.get("domain"), item.get("title"))


def uncovered(config: Config, sql: str) -> list[str]:
    """Config names the extraction query could not have found. Narrowing a config is fine."""
    found = {alt for group in re.findall(r"\(([^()]*)\)", sql) for alt in group.split("|")}
    wanted = {sql_literal(n) for a in config.companies for n in a.names + a.ambiguous}
    wanted |= {a.ticker.casefold() for a in config.companies}
    wanted |= {t for a in config.companies for t in a.url}
    return sorted(wanted - found)


def extract(config: Config, output: Path, end: date, table: str, budget: int) -> None:
    """The one wide scan: matching rows go to a small table in the configured project."""
    output.mkdir(parents=True, exist_ok=True)
    sql = extraction_sql(config, TITLES_FROM, end)
    (output / "extraction.sql").write_text(sql)
    ledger = output / "ledger.jsonl"
    query(sql, "extract", ledger, budget, destination=table)
    entry = json.loads(ledger.read_text().splitlines()[-1])
    (output / "extraction.json").write_text(json.dumps(entry, indent=2) + "\n")


def download(output: Path, table: str, page: int = 200_000) -> None:
    """Page the extraction table into `rows/` with `bq head`, which bills no query bytes."""
    total = int(json.loads(bq("show", f"{project()}:{table}"))["numRows"])
    folder = output / "rows"
    folder.mkdir(parents=True, exist_ok=True)
    for start in range(0, total, page):
        path = folder / f"page_{start:08d}.json.gz"
        if path.exists():
            continue
        body = bq("head", f"--start_row={start}", f"--max_rows={page}", f"{project()}:{table}")
        if len(json.loads(body)) != min(page, total - start):
            raise RuntimeError(f"short page at row {start}")
        with gzip.open(path.with_suffix(".tmp"), "wt") as stream:
            stream.write(body)
        path.with_suffix(".tmp").rename(path)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="company matching config")
    parser.add_argument("output", type=Path, help="output directory, e.g. data/raw/gdelt")
    parser.add_argument(
        "--table", default="gdelt.titles_v1", help="dataset.table in the configured project"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    scan = sub.add_parser("extract", help="run the extraction scan into --table")
    scan.add_argument("--end", type=date.fromisoformat, required=True, help="exclusive day")
    scan.add_argument("--budget-gb", type=float, default=550, help="cap on this ledger's total")
    sub.add_parser("download", help="copy --table into rows/")
    sub.add_parser("build", help="clean rows/ into archive records")
    args = parser.parse_args()
    config = Config.model_validate_json(args.config.read_bytes())
    if args.command == "extract":
        extract(config, args.output, args.end, args.table, int(args.budget_gb * 1e9))
    elif args.command == "download":
        download(args.output, args.table)
    else:
        write(config, args.config, args.output)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(config: Config, config_path: Path, output: Path) -> None:
    """Rebuild the outputs from the extraction files and the pages under `rows/` in `output`."""
    sql = (output / "extraction.sql").read_text()
    job = json.loads((output / "extraction.json").read_text())
    retrieved = datetime.fromisoformat(job["at"]).astimezone(UTC)
    if missing := uncovered(config, sql):
        raise ValueError(f"config matches more than the extraction query: {missing}")
    stats: Counter[str] = Counter()
    rows = list(listed(read_pages(output / "rows"), frozenset(config.publishers), stats))
    end = max(record_time(r.DATE) for r in rows)
    articles, rejected = clean(rows, config, retrieved)
    requests = retrievals(config, articles, end, retrieved)
    for name, records in (
        ("news_articles", articles),
        ("news_retrievals", requests),
        ("rejected", rejected),
    ):
        (output / f"{name}.jsonl").write_text("".join(r.model_dump_json() + "\n" for r in records))
    run = dict(
        source=SOURCE,
        table=TABLE,
        config=config_path.name,
        config_version=config.version,
        config_sha256=digest(config_path),
        extraction_sql_sha256=digest(output / "extraction.sql"),
        extraction_job=job["job"],
        pages={p.name: digest(p) for p in sorted((output / "rows").glob("page_*.json.gz"))},
        retrieved=retrieved.isoformat(),
        start=TITLES_FROM.isoformat(),
        end=end.isoformat(),
        rows=stats["rows"],
        english_share_all_titled=stats["titled_english"] / max(1, stats["titled"]),
        unlisted_publisher_rows=stats["unlisted publisher"],
        listed_rows=stats["listed"],
        articles=len(articles),
        articles_by_company=dict(Counter(a.company for a in articles)),
        rejected=dict(Counter(r.reason for r in rejected)),
        per_quarter=quarterly(articles, config, end),
    )
    (output / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(json.dumps({k: run[k] for k in ("rows", "listed_rows", "articles", "rejected")}))


if __name__ == "__main__":
    main()
