"""Measure whether the picks are actually good.

`label` walks you through past candidates (the ~30 shortlisted each day) and
records yes/no on each. `eval` then scores, over every labeled day:

  precision@5 of the LLM picks, separately for the agent and the one-shot rerank
  precision@5 of the prefilter alone (TF-IDF top 5, same source limit)

If the LLM doesn't beat the prefilter, it isn't worth its token cost,
and this is how you'd find out.
"""

import json
from statistics import mean

from ai_digest import config


def _runs() -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((config.STATE / "runs").glob("*.json"))]


def load_labels() -> dict:
    p = config.STATE / "labels.json"
    return json.loads(p.read_text()) if p.exists() else {}


def label(limit: int = 50) -> None:
    labels, done = load_labels(), 0
    # Keyed by id: the same paper can be a candidate several days running.
    todo = list({c["id"]: c for r in _runs() for c in r["candidates"] if c["id"] not in labels}.values())
    print(f"{len(todo)} unlabeled candidates. y = worth reading, n = not, s = skip, q = quit\n")
    for c in todo[:limit]:
        print(f"[{c['source']}] {c['title']}\n  {c['url']}")
        ans = input("  > ").strip().lower()
        if ans == "q":
            break
        if ans in ("y", "n"):
            labels[c["id"]] = 1 if ans == "y" else 0
            done += 1
    (config.STATE / "labels.json").write_text(json.dumps(labels, indent=1))
    print(f"\nSaved {done} labels ({len(labels)} total). Commit and push state/labels.json so the daily agent sees them.")


def _precision(ids: list[str], labels: dict) -> float | None:
    judged = [labels[i] for i in ids if i in labels]
    return sum(judged) / len(judged) if judged else None


def prefilter_top(run: dict, n: int = 5, max_per_source: int = 2) -> list[str]:
    out, counts = [], {}
    for c in run["candidates"]:  # already in prefilter order
        if counts.get(c["source"], 0) < max_per_source:
            out.append(c["id"])
            counts[c["source"]] = counts.get(c["source"], 0) + 1
        if len(out) == n:
            break
    return out


def evaluate(runs: list[dict] | None = None, labels: dict | None = None) -> dict:
    """Score each LLM mode separately, against the prefilter on the same days. Days where the prefilter
    itself shipped the email are only counted, since they say nothing about the LLM."""
    runs, labels = runs if runs is not None else _runs(), labels if labels is not None else load_labels()
    scores: dict[str, list[tuple[float, float]]] = {"agent": [], "rerank": []}
    prefilter_days = 0
    for r in runs:
        if r["mode"] not in scores:
            prefilter_days += 1
            continue
        a = _precision([p["id"] for p in r["picks"]], labels)
        b = _precision(prefilter_top(r), labels)
        if a is not None and b is not None:
            scores[r["mode"]].append((a, b))
    result: dict = {"labels": len(labels), "prefilter_fallback_days": prefilter_days}
    for mode, days in scores.items():
        result[mode] = {"days": len(days),
                        "precision_at_5": round(mean(a for a, _ in days), 3) if days else None,
                        "prefilter_precision_at_5": round(mean(b for _, b in days), 3) if days else None}
    return result
