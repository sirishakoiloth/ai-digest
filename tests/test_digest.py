import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ai_digest import config, deliver, evals, rank, runner, sources
from ai_digest.models import Item, normalize_url
from ai_digest.profile import load_profile
from tests.conftest import NOW, FakeLLM, make_items

FIX = Path(__file__).parent / "fixtures"


def test_normalize_url_strips_tracking():
    assert normalize_url("https://www.Example.com/post/?utm_source=x&id=3#top") == "https://example.com/post?id=3"


def test_parse_feed_keeps_only_recent_entries():
    since = datetime(2026, 12, 17, tzinfo=timezone.utc)
    items = sources.parse_feed((FIX / "feed.xml").read_bytes(), "Example", since)
    assert [i.title for i in items] == ["Evaluating LLM agents with tool-call traces"]


def test_hn_filters_non_ai_and_low_points():
    since = datetime(2026, 12, 17, tzinfo=timezone.utc)
    ts = int(datetime(2026, 12, 18, tzinfo=timezone.utc).timestamp())
    hits = [{"title": "New LLM eval benchmark", "url": "https://a.com", "points": 120, "num_comments": 40, "created_at_i": ts, "objectID": "1"},
            {"title": "Show HN: my bakery website", "url": "https://b.com", "points": 300, "num_comments": 5, "created_at_i": ts, "objectID": "2"},
            {"title": "Claude agent tricks", "url": "https://c.com", "points": 10, "num_comments": 1, "created_at_i": ts, "objectID": "3"}]
    items = sources.parse_hn(hits, since, min_points=40)
    assert [i.url for i in items] == ["https://a.com"]
    assert items[0].extra["discussion"].endswith("id=1")


def test_prefilter_ranks_relevant_above_irrelevant():
    ranked = [it.title for it, _ in rank.prefilter(make_items(), load_profile(), k=10)]
    assert ranked.index("Building an eval harness for LangGraph agents") < ranked.index("Best sourdough recipes of the year")
    assert ranked.index("Chest X-ray foundation model beats radiologists on triage") < ranked.index("Gardening tips for winter")


def test_avoid_terms_are_downranked():
    ranked = [it.title for it, _ in rank.prefilter(make_items(), load_profile(), k=10)]
    assert ranked.index("Startup raises $200M funding round for crypto AI agents") > 3


def test_rerank_drops_hallucinated_ids_and_enforces_source_limit():
    items = make_items()
    simon = [it.id for it in items if it.source == "Simon Willison"]
    llm = FakeLLM(pick_ids=["notreal", *simon, items[2].id])
    picks = rank.rerank(llm, items, load_profile(), n=5)
    assert len(picks) == 5
    assert sum(1 for it, _ in picks if it.source == "Simon Willison") == 2
    assert all(it.id != "notreal" for it, _ in picks)


def test_dedupe_merges_hn_discussion_into_blog_item():
    t = datetime(2026, 12, 18, tzinfo=timezone.utc)
    blog = Item("Post", "https://ex.com/p", "Blog", t, summary="long summary here")
    hn = Item("Post", "https://www.ex.com/p/?utm_source=hn", "Hacker News", t, extra={"discussion": "https://news.ycombinator.com/item?id=9"})
    out = runner.dedupe([blog, hn])
    assert len(out) == 1 and out[0].extra["discussion"].endswith("9") and out[0].summary == "long summary here"


def test_run_sends_once_and_never_repeats_links(monkeypatch, tmp_state):
    sent = []
    monkeypatch.setattr(deliver, "send", lambda *a, **k: sent.append(a))
    log = runner.run(now=NOW, items=make_items(), llm=FakeLLM(), use_agent=False)
    assert log["sent"] and len(log["picks"]) == 5 and len(sent) == 1
    first = {p["id"] for p in log["picks"]}

    assert runner.run(now=NOW, items=make_items(), llm=FakeLLM(), use_agent=False) is None  # same day: skipped
    log2 = runner.run(now=NOW, items=make_items(), llm=FakeLLM(), force=True, use_agent=False)
    assert first.isdisjoint({p["id"] for p in log2["picks"]})  # nothing sent twice
    assert json.loads((tmp_state / "runs" / "2026-12-18.json").read_text())["candidates"]


def test_time_gate_handles_daylight_saving():
    winter_13utc = datetime(2026, 12, 18, 13, 0, tzinfo=timezone.utc)  # 7 a.m. CST
    assert runner.run(now=winter_13utc, items=make_items(), llm=FakeLLM(), not_before=8, dry_run=True, use_agent=False) is None
    summer_13utc = datetime(2026, 7, 1, 13, 0, tzinfo=timezone.utc)    # 8 a.m. CDT
    assert runner.run(now=summer_13utc, items=make_items(), llm=FakeLLM(), not_before=8, dry_run=True, use_agent=False) is not None


def test_llm_failure_falls_back_to_prefilter(monkeypatch):
    monkeypatch.setattr(deliver, "send", lambda *a, **k: None)
    log = runner.run(now=NOW, items=make_items(), llm=FakeLLM(fail=True), use_agent=False)
    assert log["fallback"].startswith("rerank: RuntimeError") and log["mode"] == "prefilter"
    assert len(log["picks"]) == 5


def test_render_escapes_html():
    it = Item("<script>x</script>", "https://ex.com/a", "Blog", NOW, extra={"points": 50})
    _, text, body = deliver.render([(it, "why & how")], "Friday")
    assert "<script>" not in body and "&lt;script&gt;" in body and "why &amp; how" in body
    assert "50 points" in text


def test_eval_compares_llm_and_prefilter():
    run = {"mode": "agent", "candidates": [{"id": str(i), "source": f"s{i}"} for i in range(10)],
           "picks": [{"id": i} for i in ["5", "6", "7", "8", "9"]]}
    labels = {**{str(i): 0 for i in range(5)}, **{str(i): 1 for i in range(5, 10)}}
    rerank_run = {**run, "mode": "rerank", "picks": [{"id": i} for i in ["0", "5"]]}
    r = evals.evaluate([run, rerank_run, {**run, "mode": "prefilter"}], labels)
    assert r["agent"] == {"days": 1, "precision_at_5": 1.0, "prefilter_precision_at_5": 0.0}
    assert r["rerank"] == {"days": 1, "precision_at_5": 0.5, "prefilter_precision_at_5": 0.0}
    assert r["prefilter_fallback_days"] == 1


def test_late_run_sends_once(monkeypatch):
    monkeypatch.setattr(deliver, "send", lambda *a, **k: None)
    late = datetime(2026, 12, 18, 16, 30, tzinfo=timezone.utc)  # 10:30 a.m. CST
    assert runner.run(now=late, items=make_items(), llm=FakeLLM(), not_before=8, use_agent=False)["sent"]
    assert runner.run(now=late, items=make_items(), llm=FakeLLM(), not_before=8, use_agent=False) is None


def test_arxiv_gets_a_longer_window(monkeypatch):
    seen = {}
    monkeypatch.setattr(sources, "fetch_feeds", lambda feeds, since: seen.update(feeds=since) or ([], []))
    monkeypatch.setattr(sources, "fetch_hn", lambda since, pts: ([], []))
    monkeypatch.setattr(sources, "fetch_arxiv", lambda cats, since, n: seen.update(arxiv=since) or ([], []))
    runner.collect(NOW)
    assert NOW - seen["feeds"] == timedelta(hours=26) and NOW - seen["arxiv"] == timedelta(hours=96)


def test_one_source_cannot_fill_the_shortlist():
    papers = [Item(f"LLM agents evaluation paper {i}", f"https://arxiv.org/{i}", "arXiv", NOW) for i in range(60)]
    shortlist = [it for it, _ in rank.prefilter(papers + make_items(), load_profile(), k=30)]
    assert sum(it.source == "arXiv" for it in shortlist) == rank.SHORTLIST_MAX_PER_SOURCE
    assert len(rank.diversify(shortlist, 5)) == 5


def test_label_asks_once_per_item(monkeypatch, tmp_state):
    (tmp_state / "runs").mkdir()
    for day in ("2026-12-10", "2026-12-11"):
        (tmp_state / "runs" / f"{day}.json").write_text(json.dumps(
            {"candidates": [{"id": "a1", "title": "Paper", "source": "arXiv", "url": "https://x.com"}]}))
    answers = iter(["y"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    evals.label()
    assert evals.load_labels() == {"a1": 1}
