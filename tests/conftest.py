from datetime import datetime, timezone

import pytest

from ai_digest import config
from ai_digest.models import Item

NOW = datetime(2026, 12, 18, 14, 0, tzinfo=timezone.utc)  # 8:00 a.m. in Chicago


@pytest.fixture(autouse=True)
def tmp_state(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "STATE", tmp_path)
    monkeypatch.delenv("PROFILE_JSON", raising=False)
    return tmp_path


def make_items() -> list[Item]:
    t = datetime(2026, 12, 18, 3, 0, tzinfo=timezone.utc)
    rows = [
        ("Building an eval harness for LangGraph agents", "Simon Willison", "tool calling traces, LLM-as-judge, regression evals"),
        ("Guardrails that catch hallucinated claim amounts", "Latent Space", "grounding checks for LLM outputs in healthcare"),
        ("Chest X-ray foundation model beats radiologists on triage", "arXiv", "medical imaging radiology deep learning"),
        ("RAG reranking with cross-encoders, a practical guide", "Hugging Face Blog", "retrieval embeddings reranking"),
        ("QLoRA fine-tuning on a single GPU", "Ahead of AI", "LoRA quantization fine-tuning"),
        ("Startup raises $200M funding round for crypto AI agents", "Hacker News", "funding round crypto"),
        ("Best sourdough recipes of the year", "Food Blog", "bread baking flour"),
        ("Gardening tips for winter", "Garden Weekly", "plants soil"),
        ("A second LangGraph post from Simon", "Simon Willison", "agents tool calling LangGraph"),
        ("A third Simon post about agents", "Simon Willison", "agents evals"),
    ]
    return [Item(title=a, url=f"https://ex.com/{i}", source=b, published=t, summary=c) for i, (a, b, c) in enumerate(rows)]


class FakeLLM:
    """Stands in for the API. Picks the given ids in order, and counts calls."""

    def __init__(self, pick_ids=None, fail=False):
        self.pick_ids, self.fail, self.calls = pick_ids, fail, 0

    def json(self, system, user, max_tokens=0):
        self.calls += 1
        if self.fail:
            raise RuntimeError("API down")
        import re
        ids = self.pick_ids or re.findall(r"id=(\w+)", user)[:5]
        return {"picks": [{"id": i, "why": f"because {i}"} for i in ids]}

    def usage(self):
        return {"calls": self.calls, "input_tokens": 100 * self.calls, "output_tokens": 20 * self.calls}
