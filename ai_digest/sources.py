"""Where candidate links come from: RSS/Atom feeds (blogs, Substacks), Hacker News, and arXiv.

Every fetcher returns Items published after `since` and swallows its own network
errors, so one dead feed never kills the daily run. Failures are reported back so
they show up in the run log.
"""

import calendar
import re
from datetime import datetime, timezone

import feedparser
import requests

from ai_digest.models import Item

UA = {"User-Agent": "ai-digest/1.0 (personal reading digest)"}
TIMEOUT = 20

AI_TERMS = re.compile(
    r"\b(ai|llm|llms|gpt|claude|gemini|llama|transformer|agent|agents|rag|embedding|fine-?tun|"
    r"diffusion|neural|machine learning|deep learning|inference|eval|benchmark|openai|anthropic|"
    r"hugging ?face|multimodal|vision model|reinforcement learning)\w*\b",
    re.IGNORECASE,
)


def _entry_time(e) -> datetime | None:
    t = e.get("published_parsed") or e.get("updated_parsed")
    return datetime.fromtimestamp(calendar.timegm(t), tz=timezone.utc) if t else None


def parse_feed(content: bytes, source: str, since: datetime) -> list[Item]:
    items = []
    for e in feedparser.parse(content).entries:
        ts = _entry_time(e)
        if not ts or ts < since or not e.get("link"):
            continue
        items.append(Item(title=e.get("title", "").strip(), url=e["link"], source=source,
                          published=ts, summary=e.get("summary", "")[:2000]))
    return items


def fetch_feeds(feeds: list[dict], since: datetime) -> tuple[list[Item], list[str]]:
    items, errors = [], []
    for f in feeds:
        try:
            r = requests.get(f["url"], headers=UA, timeout=TIMEOUT)
            r.raise_for_status()
            items += parse_feed(r.content, f["name"], since)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{f['name']}: {type(e).__name__}: {e}"[:200])
    return items, errors


def parse_hn(hits: list[dict], since: datetime, min_points: int) -> list[Item]:
    items = []
    for h in hits:
        title, url = h.get("title") or "", h.get("url")
        ts = datetime.fromtimestamp(h["created_at_i"], tz=timezone.utc)
        if not url or ts < since or (h.get("points") or 0) < min_points or not AI_TERMS.search(title):
            continue
        items.append(Item(title=title, url=url, source="Hacker News", published=ts,
                          extra={"points": h.get("points"), "comments": h.get("num_comments"),
                                 "discussion": f"https://news.ycombinator.com/item?id={h['objectID']}"}))
    return items


def fetch_hn(since: datetime, min_points: int = 40) -> tuple[list[Item], list[str]]:
    url = "https://hn.algolia.com/api/v1/search_by_date"
    params = {"tags": "story", "hitsPerPage": 300,
              "numericFilters": f"created_at_i>{int(since.timestamp())},points>={min_points}"}
    try:
        r = requests.get(url, params=params, headers=UA, timeout=TIMEOUT)
        r.raise_for_status()
        return parse_hn(r.json()["hits"], since, min_points), []
    except Exception as e:  # noqa: BLE001
        return [], [f"Hacker News: {type(e).__name__}: {e}"[:200]]


def fetch_arxiv(categories: list[str], since: datetime, max_results: int = 150) -> tuple[list[Item], list[str]]:
    query = " OR ".join(f"cat:{c}" for c in categories)
    params = {"search_query": query, "sortBy": "submittedDate", "sortOrder": "descending",
              "max_results": max_results}
    try:
        r = requests.get("https://export.arxiv.org/api/query", params=params, headers=UA, timeout=TIMEOUT)
        r.raise_for_status()
        return parse_feed(r.content, "arXiv", since), []
    except Exception as e:  # noqa: BLE001
        return [], [f"arXiv: {type(e).__name__}: {e}"[:200]]
