import hashlib
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from urllib.parse import urlsplit, urlunsplit


def normalize_url(url: str) -> str:
    """Strip tracking params, fragments, and trailing slashes so the same post from two sources dedupes."""
    parts = urlsplit(url.strip())
    query = "&".join(p for p in parts.query.split("&") if p and not p.startswith(("utm_", "ref=", "source=")))
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower().removeprefix("www."),
                       parts.path.rstrip("/"), query, ""))


@dataclass
class Item:
    title: str
    url: str
    source: str
    published: datetime
    summary: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def id(self) -> str:
        return hashlib.sha1(normalize_url(self.url).encode()).hexdigest()[:12]

    @property
    def text(self) -> str:
        clean = re.sub(r"<[^>]+>", " ", self.summary)
        return f"{self.title}. {clean}"[:1500]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["published"] = self.published.isoformat()
        d["id"] = self.id
        return d
