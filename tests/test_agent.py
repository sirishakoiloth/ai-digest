import json
from types import SimpleNamespace

import pytest

from ai_digest import agent, deliver, runner
from ai_digest.agent import AgentIncomplete, PickingAgent, html_to_text, history_lookup
from ai_digest.profile import load_profile
from tests.conftest import NOW, FakeLLM, make_items


def tool(name, **inp):
    return SimpleNamespace(type="tool_use", id=f"tu_{name}_{len(inp)}_{id(inp)}", name=name, input=inp)


def text(t):
    return SimpleNamespace(type="text", text=t)


class ScriptedLLM(FakeLLM):
    """Replays a fixed list of assistant turns through the tool-use interface."""

    def __init__(self, turns, **kw):
        super().__init__(**kw)
        self.turns, self.seen = list(turns), []

    def raw(self, system, messages, tools, max_tokens=0):
        self.calls += 1
        self.seen.append(messages[-1])
        if not self.turns:
            return SimpleNamespace(content=[text("thinking...")], usage=SimpleNamespace(input_tokens=1, output_tokens=1))
        return SimpleNamespace(content=self.turns.pop(0), usage=SimpleNamespace(input_tokens=500, output_tokens=50))


def good_picks(items):
    chosen = [items[i] for i in (0, 1, 2, 3, 4)]
    return [{"id": it.id, "why": f"why {it.title}"} for it in chosen]


def test_agent_uses_tools_then_submits():
    items = make_items()
    items[5].extra["discussion"] = "https://news.ycombinator.com/item?id=42"
    reads = []
    llm = ScriptedLLM([
        [text("The X-ray one looks thin, let me read it."), tool("read_article", id=items[2].id)],
        [tool("get_discussion", id=items[5].id), tool("check_history", query="LangGraph")],
        [tool("submit_picks", picks=good_picks(items))],
    ])
    a = PickingAgent(llm, article_fn=lambda u: reads.append(u) or "full article text",
                     discussion_fn=lambda u: '{"points": 120}', history_fn=lambda q: "nothing yet")
    picks = a.run(items, load_profile())
    assert [it.id for it, _ in picks] == [p["id"] for p in good_picks(items)]
    assert reads == [items[2].url]
    assert [t["tool"] for t in a.trace] == ["read_article", "get_discussion", "check_history", "submit_picks"]
    assert a.trace[0]["note"].startswith("The X-ray one")


def test_bad_submission_goes_back_to_the_model():
    items = make_items()
    simon = [it for it in items if it.source == "Simon Willison"]
    bad = [{"id": "made-up", "why": "x"}] + [{"id": it.id, "why": "x"} for it in simon]
    llm = ScriptedLLM([[tool("submit_picks", picks=bad)], [tool("submit_picks", picks=good_picks(items))]])
    a = PickingAgent(llm, history_fn=lambda q: "")
    picks = a.run(items, load_profile())
    assert len(picks) == 5
    err = a.trace[0]
    assert err["error"] and "not a candidate" in err["result"] and "more than 2 picks" in err["result"]
    assert llm.seen[1]["content"][0]["is_error"]  # the model saw the rejection


def test_read_limit_is_enforced():
    items = make_items()
    reads = []
    llm = ScriptedLLM([[tool("read_article", id=items[i].id) for i in range(3)],
                       [tool("submit_picks", picks=good_picks(items))]])
    a = PickingAgent(llm, max_reads=2, article_fn=lambda u: reads.append(u) or "text", history_fn=lambda q: "")
    a.run(items, load_profile())
    assert len(reads) == 2
    assert "Read limit" in a.trace[2]["result"]


def test_fetch_failure_is_reported_not_raised():
    items = make_items()

    def boom(url):
        raise TimeoutError("slow site")

    llm = ScriptedLLM([[tool("read_article", id=items[0].id)], [tool("submit_picks", picks=good_picks(items))]])
    a = PickingAgent(llm, article_fn=boom, history_fn=lambda q: "")
    assert len(a.run(items, load_profile())) == 5
    assert "Could not fetch" in a.trace[0]["result"]


def test_step_cap_raises():
    llm = ScriptedLLM([[tool("check_history", query="agents")]] * 10)
    a = PickingAgent(llm, max_steps=3, history_fn=lambda q: "")
    with pytest.raises(AgentIncomplete):
        a.run(make_items(), load_profile())
    assert llm.calls == 3


def test_text_only_turn_gets_a_nudge():
    items = make_items()
    llm = ScriptedLLM([[text("Let me think about this.")], [tool("submit_picks", picks=good_picks(items))]])
    PickingAgent(llm, history_fn=lambda q: "").run(items, load_profile())
    assert "submit_picks" in llm.seen[1]["content"]


def test_runner_uses_agent_and_saves_trace(monkeypatch, tmp_state):
    monkeypatch.setattr(deliver, "send", lambda *a, **k: None)
    # The runner's candidate order comes from the prefilter, so submit whatever ids the agent is shown.
    class SubmitFirstFive(ScriptedLLM):
        def raw(self, system, messages, tools, max_tokens=0):
            import re
            self.calls += 1
            ids, picks, counts = re.findall(r"id=(\w+) \| ([^|]+?) ?\|", messages[0]["content"]), [], {}
            for i, src in ids:
                if counts.get(src, 0) < 2 and len(picks) < 5:
                    picks.append({"id": i, "why": "relevant"})
                    counts[src] = counts.get(src, 0) + 1
            return SimpleNamespace(content=[tool("submit_picks", picks=picks)],
                                   usage=SimpleNamespace(input_tokens=900, output_tokens=80))

    log = runner.run(now=NOW, items=make_items(), llm=SubmitFirstFive([]), use_agent=True)
    assert log["mode"] == "agent" and log["fallback"] is None and len(log["picks"]) == 5
    saved = json.loads((tmp_state / "runs" / "2026-12-18.json").read_text())
    assert saved["trace"][0]["tool"] == "submit_picks"


def test_runner_falls_back_from_agent_to_rerank(monkeypatch):
    monkeypatch.setattr(deliver, "send", lambda *a, **k: None)
    monkeypatch.setattr(agent.config, "MAX_AGENT_STEPS", 2)
    llm = ScriptedLLM([])  # never submits; FakeLLM.json still serves the one-shot rerank
    log = runner.run(now=NOW, items=make_items(), llm=llm, use_agent=True)
    assert log["mode"] == "rerank" and log["fallback"].startswith("agent: AgentIncomplete")
    assert len(log["picks"]) == 5 and log["trace"]


def test_history_lookup_reports_ratings(tmp_state):
    (tmp_state / "runs").mkdir()
    (tmp_state / "runs" / "2026-12-10.json").write_text(json.dumps({
        "date": "2026-12-10", "candidates": [{"id": "a1", "title": "LangGraph agents in production"}],
        "picks": [{"id": "a1", "why": ""}]}))
    (tmp_state / "labels.json").write_text(json.dumps({"a1": 1}))
    assert "LangGraph agents in production (liked)" in history_lookup("langgraph")
    assert history_lookup("sourdough") == "Nothing sent on that topic yet."


def test_html_to_text_drops_scripts_and_nav():
    html = "<nav>Menu Home</nav><script>var x=1</script><article><h1>Title</h1><p>Body text.</p></article>"
    assert html_to_text(html) == "Title Body text."
