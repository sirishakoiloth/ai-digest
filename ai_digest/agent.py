"""The picking agent: a tool-use loop around the model, written directly on the Anthropic SDK.

The one-shot rerank in rank.py judges items from a title and a 300-character
summary. That's often not enough: a vague title can hide a great post, and a
catchy one can hide a thin one. Here the model can look closer before it decides:

  read_article(id)       fetch the page and read the actual text
  get_discussion(id)     read the top Hacker News comments, if the item was on HN
  check_history(query)   see what's already been sent on a topic and how it was rated
  submit_picks(picks)    final answer, validated in code before it's accepted

The harness around the loop:
  - step cap (MAX_AGENT_STEPS) and a separate cap on article reads (MAX_ARTICLE_READS)
  - the run's token budget, enforced before every model call
  - submit_picks is checked in code (real ids, no repeats, source limit, right count);
    a bad submission goes back to the model as a tool error to fix, not into the email
  - every step is recorded in a trace that's saved in the run log
  - anything that goes wrong raises, and the runner falls back to the one-shot rerank,
    then to the keyword prefilter
"""

import json
import re
from collections.abc import Callable
from html.parser import HTMLParser

import requests

from ai_digest import config
from ai_digest.models import Item
from ai_digest.rank import MAX_PER_SOURCE

UA = {"User-Agent": "ai-digest/1.0 (personal reading digest)"}


class AgentIncomplete(RuntimeError):
    pass


SYSTEM = """You choose one person's daily AI reading list. You'll get their interest profile and about 30
candidate posts and papers, each with an id, source, title, and short summary.

Your job: submit the {n} items most worth their time, each with one plain sentence on why it matters to them.

You have tools to look closer before deciding:
- read_article: read the full text. Use it when a title or summary is too thin to judge. You can read at most {reads}.
- get_discussion: read Hacker News comments, for items that were on HN. Useful to tell a real result from hype.
- check_history: see what they've already been sent on a topic, and whether they liked it.

You have at most {steps} turns, so don't read everything. Spend reads on the close calls.
Favor new techniques, results, tools, and solid deep dives. Avoid hype, marketing, and near-duplicates.
At most {max_per_source} picks from any one source. Finish by calling submit_picks."""

TOOLS = [
    {"name": "read_article", "description": "Fetch a candidate's page and return its main text (truncated).",
     "input_schema": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}},
    {"name": "get_discussion", "description": "Top Hacker News comments and points for a candidate, if it was posted on HN.",
     "input_schema": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}},
    {"name": "check_history", "description": "Past digest picks matching a keyword, with the reader's rating if any.",
     "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
    {"name": "submit_picks", "description": "Submit the final picks. Ends the task.",
     "input_schema": {"type": "object", "required": ["picks"], "properties": {"picks": {
         "type": "array", "items": {"type": "object", "required": ["id", "why"],
                                    "properties": {"id": {"type": "string"}, "why": {"type": "string"}}}}}}},
]


class _TextExtractor(HTMLParser):
    SKIP = {"script", "style", "nav", "header", "footer", "aside", "noscript", "svg", "form"}

    def __init__(self):
        super().__init__()
        self.parts, self._skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip and data.strip():
            self.parts.append(data.strip())


def html_to_text(html: str, limit: int = 3500) -> str:
    p = _TextExtractor()
    p.feed(html)
    return re.sub(r"\s+", " ", " ".join(p.parts))[:limit]


def fetch_article(url: str) -> str:
    r = requests.get(url, headers=UA, timeout=15)
    r.raise_for_status()
    if "html" not in r.headers.get("content-type", "html"):
        return f"(not an HTML page: {r.headers.get('content-type')})"
    return html_to_text(r.text)


def fetch_discussion(hn_url: str) -> str:
    story_id = hn_url.rsplit("=", 1)[-1]
    r = requests.get(f"https://hn.algolia.com/api/v1/items/{story_id}", headers=UA, timeout=15)
    r.raise_for_status()
    data = r.json()
    comments = [html_to_text(c.get("text") or "", 300) for c in data.get("children", [])[:6] if c.get("text")]
    return json.dumps({"points": data.get("points"), "top_comments": comments})


def history_lookup(query: str, limit: int = 8) -> str:
    runs_dir, labels_path = config.STATE / "runs", config.STATE / "labels.json"
    labels = json.loads(labels_path.read_text()) if labels_path.exists() else {}
    q, hits = query.lower(), []
    for path in sorted(runs_dir.glob("*.json"), reverse=True) if runs_dir.exists() else []:
        run = json.loads(path.read_text())
        titles = {c["id"]: c["title"] for c in run.get("candidates", [])}
        for p in run.get("picks", []):
            title = titles.get(p["id"], "")
            if q in title.lower():
                rating = {1: "liked", 0: "not useful"}.get(labels.get(p["id"]), "unrated")
                hits.append(f"{run['date']}: {title} ({rating})")
    return "\n".join(hits[:limit]) or "Nothing sent on that topic yet."


def validate_picks(picks: list, by_id: dict[str, Item], n: int) -> tuple[list[tuple[Item, str]], list[str]]:
    out, problems, counts, seen = [], [], {}, set()
    for p in picks:
        pid = str(p.get("id", "")).strip()
        it = by_id.get(pid)
        if not it:
            problems.append(f"id {pid!r} is not a candidate")
        elif pid in seen:
            problems.append(f"id {pid} is repeated")
        elif counts.get(it.source, 0) >= MAX_PER_SOURCE:
            problems.append(f"more than {MAX_PER_SOURCE} picks from {it.source}")
        else:
            out.append((it, str(p.get("why", "")).strip()))
            seen.add(pid)
            counts[it.source] = counts.get(it.source, 0) + 1
    want = min(n, len(by_id))
    if len(out) != want:
        problems.append(f"need exactly {want} valid picks, got {len(out)}")
    return out, problems


class PickingAgent:
    def __init__(self, llm, n: int = 5, max_steps: int | None = None, max_reads: int | None = None,
                 article_fn: Callable[[str], str] = fetch_article,
                 discussion_fn: Callable[[str], str] = fetch_discussion,
                 history_fn: Callable[[str], str] = history_lookup):
        self.llm, self.n = llm, n
        self.max_steps = max_steps or config.MAX_AGENT_STEPS
        self.max_reads = max_reads or config.MAX_ARTICLE_READS
        self.article_fn, self.discussion_fn, self.history_fn = article_fn, discussion_fn, history_fn
        self.trace: list[dict] = []
        self.reads = 0

    def _tool(self, name: str, args: dict, by_id: dict[str, Item]) -> tuple[str, bool, list | None]:
        """Run one tool call. Returns (result text, is_error, accepted picks or None)."""
        if name == "submit_picks":
            picks, problems = validate_picks(args.get("picks", []), by_id, self.n)
            if problems:
                return "Not accepted: " + "; ".join(problems) + ". Fix and call submit_picks again.", True, None
            return "Accepted.", False, picks
        if name == "check_history":
            return self.history_fn(str(args.get("query", ""))), False, None

        it = by_id.get(str(args.get("id", "")).strip())
        if not it:
            return f"Unknown id {args.get('id')!r}.", True, None
        if name == "read_article":
            if self.reads >= self.max_reads:
                return f"Read limit ({self.max_reads}) reached. Decide with what you have.", True, None
            self.reads += 1
            try:
                return self.article_fn(it.url), False, None
            except Exception as e:  # noqa: BLE001
                return f"Could not fetch the page ({type(e).__name__}). Judge from the summary.", True, None
        if name == "get_discussion":
            if not it.extra.get("discussion"):
                return "This item wasn't posted on Hacker News.", True, None
            try:
                return self.discussion_fn(it.extra["discussion"]), False, None
            except Exception as e:  # noqa: BLE001
                return f"Could not fetch the discussion ({type(e).__name__}).", True, None
        return f"Unknown tool {name}.", True, None

    def run(self, candidates: list[Item], profile: dict) -> list[tuple[Item, str]]:
        by_id = {it.id: it for it in candidates}
        topics = "; ".join(f"{t['name']} ({t.get('weight', 1):.1f})" for t in profile["topics"])
        listing = "\n".join(f"- id={it.id} | {it.source}{' | on HN' if it.extra.get('discussion') else ''} | "
                            f"{it.title} | {it.text[len(it.title) + 2:][:300]}" for it in candidates)
        system = SYSTEM.format(n=self.n, reads=self.max_reads, steps=self.max_steps, max_per_source=MAX_PER_SOURCE)
        messages = [{"role": "user", "content": (
            f"Profile: {profile.get('summary', '')}\nTopics (weight): {topics}\n"
            f"Avoid: {', '.join(profile.get('avoid', [])) or 'none'}\n\nCandidates:\n{listing}")}]

        for step in range(1, self.max_steps + 1):
            resp = self.llm.raw(system, messages, TOOLS)
            messages.append({"role": "assistant", "content": resp.content})
            calls = [b for b in resp.content if b.type == "tool_use"]
            note = " ".join(b.text for b in resp.content if b.type == "text").strip()

            if not calls:
                self.trace.append({"step": step, "note": note[:300], "tool": None})
                messages.append({"role": "user", "content": "Call submit_picks with your final picks now."})
                continue

            results, accepted = [], None
            for call in calls:
                text, is_error, picks = self._tool(call.name, dict(call.input), by_id)
                self.trace.append({"step": step, "tool": call.name, "input": dict(call.input),
                                   "result": text[:200], "error": is_error, "note": note[:300]})
                results.append({"type": "tool_result", "tool_use_id": call.id, "content": text, "is_error": is_error})
                if picks is not None:
                    accepted = picks
            if accepted is not None:
                return accepted
            messages.append({"role": "user", "content": results})

        raise AgentIncomplete(f"no accepted picks after {self.max_steps} steps")
