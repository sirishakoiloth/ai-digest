"""The interest profile: topics with weights and keywords.

Two inputs get merged:
  interests.yaml   topics you write yourself (always included, full weight)
  profile.json     topics an LLM infers from recent email (built locally, refreshed when you want)
"""

import json
import os

import yaml

from ai_digest import config

PROFILE_SYSTEM = """You build a reading-interest profile for a software engineer who works on AI.
You get a list of recent emails (sender domain, subject, preview). Most are newsletters, notifications,
and messages the person sent. Infer what AI and technology topics they care about professionally.

Rules:
- Only professional and technical interests. Ignore anything personal, financial, medical, or about other people.
- Prefer specific topics ("LLM evaluation and guardrails") over broad ones ("AI").
- Weight each topic from 0.1 to 1.0 by how strongly the emails point to it.
- Give 3 to 6 search keywords per topic.

Reply with JSON only:
{"summary": "<two sentences>", "topics": [{"name": "...", "weight": 0.0, "keywords": ["..."]}]}"""


def load_interests() -> dict:
    if config.INTERESTS_FILE.exists():
        return yaml.safe_load(config.INTERESTS_FILE.read_text()) or {}
    return {}


def build_profile(llm, signals: list[dict]) -> dict:
    lines = [f"[{'sent' if s['sent'] else s['from']}] {s['subject']} | {s['snippet']}" for s in signals]
    profile = llm.json(PROFILE_SYSTEM, "Emails:\n" + "\n".join(lines)[:40000], max_tokens=1500)
    topics = [t for t in profile.get("topics", []) if t.get("name") and t.get("keywords")]
    for t in topics:
        t["weight"] = float(min(max(t.get("weight", 0.5), 0.1), 1.0))
    return {"summary": profile.get("summary", ""), "topics": topics, "source": "gmail",
            "emails_used": len(signals)}


def save_profile(profile: dict) -> None:
    config.STATE.mkdir(exist_ok=True)
    (config.STATE / "profile.json").write_text(json.dumps(profile, indent=2))


def load_profile() -> dict:
    """Seed topics from interests.yaml plus the learned profile, from state/profile.json or the
    PROFILE_JSON environment variable (how the scheduled job gets it without touching your inbox)."""
    learned = {}
    if os.getenv("PROFILE_JSON"):
        learned = json.loads(os.environ["PROFILE_JSON"])
    elif (config.STATE / "profile.json").exists():
        learned = json.loads((config.STATE / "profile.json").read_text())

    seed = load_interests()
    topics = {t["name"].lower(): {**t, "weight": float(t.get("weight", 1.0))} for t in seed.get("topics", [])}
    for t in learned.get("topics", []):
        topics.setdefault(t["name"].lower(), t)
    return {"summary": learned.get("summary", seed.get("summary", "")), "topics": list(topics.values()),
            "avoid": seed.get("avoid", [])}


def as_query(profile: dict) -> str:
    """Flatten the profile into weighted text for TF-IDF: higher-weight topics repeat more."""
    parts = []
    for t in profile["topics"]:
        reps = max(1, round(3 * t.get("weight", 1.0)))
        parts += [" ".join([t["name"], *t.get("keywords", [])])] * reps
    return " ".join(parts)
