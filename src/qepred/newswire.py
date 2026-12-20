"""Read public PR Newswire sitemaps and the metadata in release page heads."""

import re
from datetime import date, datetime
from html import unescape
from html.parser import HTMLParser

from .contracts import Record, Timestamp
from .wayback import download

INDEX = "https://www.prnewswire.com/sitemap-gz.xml"
ENGLISH = set(
    "the of and to in for with on its at from by is has will a an new as are today".split()
)
OTHER = set(
    "de la el que en para los las del da do em os und der die das le les des et du "
    "von mit ein eine gibt zu im auf ist".split()
)


class ReleaseError(ValueError):
    """The page lacks metadata needed to use it as a timed article."""


class Release(Record):
    headline: str
    summary: str | None
    author: str
    published: Timestamp
    modified: Timestamp


def fetch(url: str) -> tuple[str, bytes]:
    """Keep only the head of a release page, so release bodies are never stored."""
    final, body = download(url)
    if "/news-releases/" in url:
        body = body.partition(b"</head>")[0]
    return final, body


def months(index: str, start: date, end: date) -> list[str]:
    """Monthly archive URLs covering start to end. A missing month is an error, not a gap."""
    found = {
        datetime.strptime(f"{m[2]} {m[3]}", "%b %Y").date(): m[1]
        for m in re.finditer(r"<loc>\s*(\S+?_([A-Z][a-z]{2})_(\d{4})\.xml\.gz)\s*</loc>", index)
    }
    wanted = []
    at = start.replace(day=1)
    while at <= end:
        wanted.append(at)
        at = date(at.year + at.month // 12, at.month % 12 + 1, 1)
    if missing := [f"{m:%Y-%m}" for m in wanted if m not in found]:
        raise ValueError(f"archive index lacks {', '.join(missing)}")
    return [found[m] for m in wanted]


def links(sitemap: str) -> list[str]:
    urls = re.findall(
        r"<loc>\s*(https://www\.prnewswire\.com/news-releases/\S+?)\s*</loc>", sitemap
    )
    if not urls:
        raise ValueError("archive month lists no releases")
    return [unescape(u) for u in urls]


def slug(text: str) -> str:
    """The form names take in release URLs: 'Johnson & Johnson' becomes 'johnson--johnson'."""
    return re.sub(r"\s", "-", re.sub(r"[^\w\s-]", "", text.casefold()))


def titled(url: str, names: list[str]) -> bool:
    """Whether the release title starts with one of the names as whole words."""
    title = url.rsplit("/", 1)[-1].removeprefix("the-")
    return any(title.startswith(slug(n).removeprefix("the-") + "-") for n in names)


def normalize(author: str) -> str:
    return " ".join(re.findall(r"\w+", author.casefold())).removeprefix("the ")


def english(text: str) -> bool:
    words = re.findall(r"\w+", text.casefold())
    return sum(w in ENGLISH for w in words) > sum(w in OTHER for w in words)


class _Meta(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.values: dict[str, str] = {}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = dict(attrs)
        key, content = a.get("name") or a.get("property"), a.get("content")
        if tag == "meta" and key and content and content.strip():
            self.values.setdefault(key.casefold(), " ".join(content.split()))


def parse(page: str) -> Release:
    reader = _Meta()
    reader.feed(page)
    meta = reader.values
    changed = re.search(r'"dateModified"\s*:\s*"([^"]+)"', page)
    if missing := [k for k in ("og:title", "author", "date") if k not in meta]:
        raise ReleaseError(f"page lacks {', '.join(missing)}")
    if not changed:
        raise ReleaseError("page lacks a modification time")
    try:
        published, modified = (datetime.fromisoformat(v) for v in (meta["date"], changed[1]))
    except ValueError as error:
        raise ReleaseError("unreadable time") from error
    if published.tzinfo is None or modified.tzinfo is None:
        raise ReleaseError("time lacks a zone")
    summary = re.sub(r"^.{0,80}?/[^/]*Newswire[^/]*/\s*--\s*", "", meta.get("description", ""))
    return Release(
        headline=meta["og:title"],
        summary=summary or None,
        author=meta["author"],
        published=published,
        modified=max(published, modified),
    )
