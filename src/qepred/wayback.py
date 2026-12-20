"""Serial, cached, rate-limited access to public archives. Capture times are evidence."""

import gzip
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

ROOT = "https://web.archive.org"


class Stopped(RuntimeError):
    """The time budget ended or the archive asked us to stop. Rerun to resume."""


@dataclass(frozen=True)
class Capture:
    at: datetime
    url: str


def stamp(value: str) -> datetime:
    return datetime.strptime(value, "%Y%m%d%H%M%S").replace(tzinfo=UTC)


def ascii_url(url: str) -> str:
    """Percent-encode characters such as accents that HTTP request lines cannot carry."""
    return quote(url, safe="%/:=&?~#+!$,;'@()*[]")


def download(url: str) -> tuple[str, bytes]:
    with urlopen(
        Request(ascii_url(url), headers={"User-Agent": "research-archive-client/0.1"}), timeout=30
    ) as r:
        body: bytes = r.read()
        return r.url, gzip.decompress(body) if body[:2] == b"\x1f\x8b" else body


class Client:
    """One request at a time. Any throttling response ends the run instead of retrying hard."""

    def __init__(
        self,
        cache: Path,
        seconds: float,
        pause: float = 5,
        get: Callable[[str], tuple[str, bytes]] = download,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if pause < 1:
            raise ValueError("pause must be at least one second")
        self.cache, self.pause, self.get, self.sleep = cache, pause, get, sleep
        self.deadline = time.monotonic() + seconds
        self.requests = 0
        cache.mkdir(parents=True, exist_ok=True)

    def path(self, url: str) -> Path:
        return self.cache / f"{sha256(url.encode()).hexdigest()}.gz"

    def retrieved(self, url: str) -> datetime:
        """When the cached copy was downloaded."""
        head = gzip.decompress(self.path(url).read_bytes()).split(b"\n", 1)[0]
        return datetime.fromisoformat(json.loads(head)["retrieved"])

    def read(self, url: str) -> tuple[str, bytes]:
        path = self.path(url)
        if path.exists():
            head, body = gzip.decompress(path.read_bytes()).split(b"\n", 1)
            return json.loads(head)["final_url"], body
        if time.monotonic() > self.deadline:
            raise Stopped("time budget reached")
        if self.requests:
            self.sleep(self.pause)
        self.requests += 1
        try:
            final, body = self.get(url)
        except HTTPError as error:
            if error.code in (429, 503):
                raise Stopped(f"source is throttling requests ({error.code})") from error
            raise
        meta = json.dumps(
            {"url": url, "final_url": final, "retrieved": datetime.now(UTC).isoformat()}
        )
        partial = path.with_suffix(".part")
        partial.write_bytes(gzip.compress(meta.encode() + b"\n" + body))
        partial.replace(path)
        return final, body

    def captures(self, url: str) -> list[Capture]:
        query = (
            f"{ROOT}/cdx/search/cdx?url={quote(url, safe='/')}&fl=timestamp,original"
            "&filter=statuscode:200&collapse=timestamp:10&limit=8000"
        )
        _, body = self.read(query)
        rows = [line.split(" ") for line in body.decode().splitlines() if line]
        if any(len(r) != 2 or not re.fullmatch(r"\d{14}", r[0]) for r in rows):
            raise ValueError("unexpected capture index response")
        return [Capture(stamp(at), original) for at, original in rows]

    def page(self, capture: Capture) -> tuple[Capture, str]:
        """The archive may redirect to another capture, so report the one actually served."""
        final, body = self.read(f"{ROOT}/web/{capture.at:%Y%m%d%H%M%S}id_/{capture.url}")
        match = re.match(rf"{re.escape(ROOT)}/web/(\d{{14}})(?:id_)?/(.+)", final)
        if not match:
            raise ValueError("response is not an archived page")
        return Capture(stamp(match[1]), match[2]), body.decode(errors="replace")
