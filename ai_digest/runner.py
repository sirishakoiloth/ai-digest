"""One daily run: fetch, dedupe, rank, send, log."""

import json
import time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import yaml

from ai_digest import config, deliver, rank, sources
from ai_digest.agent import PickingAgent
from ai_digest.llm import BudgetExceeded
from ai_digest.models import Item
from ai_digest.profile import load_profile

HISTORY_DAYS = 120
LOOKBACK_HOURS = 26
# arXiv dates papers by submission but only lists them once announced, a day or more later (longer over
# a weekend). Repeats aren't a problem: anything already sent is dropped.
ARXIV_LOOKBACK_HOURS = 96


def load_sources_config() -> dict:
    return yaml.safe_load(config.FEEDS_FILE.read_text())


def collect(now: datetime) -> tuple[list[Item], list[str], dict]:
    cfg = load_sources_config()
    since = now - timedelta(hours=LOOKBACK_HOURS)
    items, errors = sources.fetch_feeds(cfg.get("feeds", []), since)
    if cfg.get("hacker_news", {}).get("enabled", True):
        hn, err = sources.fetch_hn(since, cfg.get("hacker_news", {}).get("min_points", 40))
        items, errors = items + hn, errors + err
    if cfg.get("arxiv", {}).get("categories"):
        ax_since = now - timedelta(hours=cfg["arxiv"].get("lookback_hours", ARXIV_LOOKBACK_HOURS))
        ax, err = sources.fetch_arxiv(cfg["arxiv"]["categories"], ax_since, cfg["arxiv"].get("max_results", 2000))
        items, errors = items + ax, errors + err
    return items, errors, cfg


def dedupe(items: list[Item]) -> list[Item]:
    """Same article from two places (e.g. a blog feed and Hacker News) becomes one item,
    keeping the blog's summary and the HN discussion link."""
    out: dict[str, Item] = {}
    for it in items:
        if it.id in out:
            out[it.id].extra = {**it.extra, **out[it.id].extra}
            if len(it.summary) > len(out[it.id].summary):
                out[it.id].summary = it.summary
        else:
            out[it.id] = it
    return list(out.values())


def load_history() -> dict:
    p = config.STATE / "sent.json"
    return json.loads(p.read_text()) if p.exists() else {}


def save_history(history: dict, today: str) -> None:
    cutoff = (datetime.fromisoformat(today) - timedelta(days=HISTORY_DAYS)).date().isoformat()
    kept = {k: v for k, v in history.items() if v >= cutoff}
    (config.STATE / "sent.json").write_text(json.dumps(kept, indent=1, sort_keys=True))


def run(now: datetime | None = None, dry_run: bool = False, not_before: int | None = None,
        force: bool = False, items: list[Item] | None = None, llm=None, n: int = 5,
        use_agent: bool | None = None) -> dict | None:
    now = now or datetime.now(timezone.utc)
    local = now.astimezone(ZoneInfo(config.TIMEZONE))
    today = local.date().isoformat()

    # The scheduler fires at two UTC times so one of them lands on 8 a.m. local in both
    # standard and daylight time. A run that's too early exits here; a second one is stopped by the
    # day's run log below. Late runs still send, since GitHub's scheduler can be an hour or more behind.
    if not_before is not None and local.hour < not_before:
        print(f"local time is {local:%H:%M} {config.TIMEZONE}, before {not_before}:00, skipping")
        return None

    runs_dir = config.STATE / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    log_path = runs_dir / f"{today}.json"
    if log_path.exists() and not force and not dry_run:
        print(f"already sent a digest for {today}, skipping (use --force to resend)")
        return None

    t0 = time.perf_counter()
    errors: list[str] = []
    if items is None:
        items, errors, _ = collect(now)
    fetched = len(items)
    items = dedupe(items)
    history = load_history()
    fresh = [it for it in items if it.id not in history]
    profile = load_profile()
    if not profile["topics"]:
        raise RuntimeError("No interest topics. Add some to interests.yaml or run `python -m ai_digest profile`.")

    shortlist = rank.prefilter(fresh, profile, k=30)
    candidates = [it for it, _ in shortlist]
    # Fallback chain: agent -> one-shot rerank -> keyword prefilter. Each step down is logged.
    use_agent = config.AGENT_ENABLED if use_agent is None else use_agent
    fallback_reason, trace, mode, picks = None, [], "prefilter", []
    if candidates:
        try:
            if llm is None:
                from ai_digest.llm import LLM
                llm = LLM()
            if use_agent:
                agent = PickingAgent(llm, n=n)
                try:
                    picks, mode = agent.run(candidates, profile), "agent"
                finally:
                    trace = agent.trace
            else:
                picks, mode = rank.rerank(llm, candidates, profile, n=n), "rerank"
        except Exception as e:  # noqa: BLE001
            fallback_reason = f"{'agent' if use_agent else 'rerank'}: {type(e).__name__}: {e}"[:300]
            if use_agent and llm is not None and not isinstance(e, BudgetExceeded):
                try:
                    picks, mode = rank.rerank(llm, candidates, profile, n=n), "rerank"
                except Exception as e2:  # noqa: BLE001
                    fallback_reason += f" | rerank: {type(e2).__name__}: {e2}"[:200]
            if not picks:
                picks, mode = [(it, "") for it in rank.diversify(candidates, n)], "prefilter"

    sources_count: dict[str, int] = {}
    for it in fresh:
        sources_count[it.source] = sources_count.get(it.source, 0) + 1
    usage = llm.usage() if hasattr(llm, "usage") else {}
    footer = (f"Picked from {len(fresh)} new items across {len(sources_count)} sources. "
              f"{usage.get('input_tokens', 0) + usage.get('output_tokens', 0)} tokens.")
    subject, text, body_html = deliver.render(picks, local.strftime("%A, %B %-d"), footer)

    if dry_run:
        print(text)
    elif picks:
        deliver.send(subject, text, body_html)
        for it, _ in picks:
            history[it.id] = today
        save_history(history, today)

    log = {
        "date": today, "sent": bool(picks) and not dry_run, "dry_run": dry_run,
        "fetched": fetched, "after_dedupe": len(items), "fresh": len(fresh), "by_source": sources_count,
        "source_errors": errors, "mode": mode, "fallback": fallback_reason, "llm": usage,
        "seconds": round(time.perf_counter() - t0, 2),
        "candidates": [{**it.to_dict(), "prefilter_score": round(s, 4), "summary": it.summary[:300]}
                       for it, s in shortlist],
        "picks": [{"id": it.id, "why": why} for it, why in picks],
        "trace": trace,
    }
    if not dry_run:
        log_path.write_text(json.dumps(log, indent=1))
    return log
