"""Two-stage ranking.

Stage 1, prefilter: TF-IDF cosine similarity between each item and the profile.
Cheap, deterministic, no API calls. Cuts a few hundred candidates to ~30.

Stage 2, rerank: an LLM reads the 30 and picks the 5 most worth this person's
time, with a one-line reason each. It sees the profile, so it can tell a real
advance in "LLM evals" from a listicle that happens to share the keywords.

If the LLM call fails or the token budget is hit, stage 1's top 5 ship instead.
A digest with weaker picks beats no digest.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ai_digest.models import Item
from ai_digest.profile import as_query

MAX_PER_SOURCE = 2
# arXiv alone can match hundreds of items. Without a cap it fills the shortlist, and then there
# aren't enough other sources to make a full digest at MAX_PER_SOURCE each.
SHORTLIST_MAX_PER_SOURCE = 10

RERANK_SYSTEM = """You pick the daily reading list for one person. You get their interest profile and a
numbered list of new posts and papers. Choose the {n} items most worth their time.

Favor: new techniques, results, tools, and solid deep dives that match their topics.
Avoid: hype, product marketing, near-duplicates of another pick, and anything in their "avoid" list.
Pick at most {max_per_source} items from any one source.

For each pick, write one plain sentence on why it matters to this person specifically. No hype words.

Reply with JSON only: {{"picks": [{{"id": "<item id>", "why": "<one sentence>"}}]}}"""


def prefilter(items: list[Item], profile: dict, k: int = 30) -> list[tuple[Item, float]]:
    if not items:
        return []
    docs = [as_query(profile)] + [it.text for it in items]
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True, min_df=1)
    m = vec.fit_transform(docs)
    scores = cosine_similarity(m[0], m[1:]).ravel()
    for i, it in enumerate(items):
        if any(a.lower() in it.text.lower() for a in profile.get("avoid", [])):
            scores[i] *= 0.3
    score = {items[i].id: float(scores[i]) for i in range(len(items))}
    ranked = [items[i] for i in np.argsort(-scores)]
    return [(it, score[it.id]) for it in diversify(ranked, k, SHORTLIST_MAX_PER_SOURCE)]


def diversify(ranked: list[Item], n: int, max_per_source: int = MAX_PER_SOURCE) -> list[Item]:
    out, counts = [], {}
    for it in ranked:
        if counts.get(it.source, 0) < max_per_source:
            out.append(it)
            counts[it.source] = counts.get(it.source, 0) + 1
        if len(out) == n:
            break
    return out


def rerank(llm, candidates: list[Item], profile: dict, n: int = 5) -> list[tuple[Item, str]]:
    by_id = {it.id: it for it in candidates}
    topics = "; ".join(f"{t['name']} ({t.get('weight', 1):.1f})" for t in profile["topics"])
    listing = "\n".join(f"- id={it.id} | {it.source} | {it.title} | {it.text[len(it.title) + 2:][:300]}"
                        for it in candidates)
    user = (f"Profile summary: {profile.get('summary', '')}\nTopics (weight): {topics}\n"
            f"Avoid: {', '.join(profile.get('avoid', [])) or 'none'}\n\nItems:\n{listing}")
    reply = llm.json(RERANK_SYSTEM.format(n=n, max_per_source=MAX_PER_SOURCE), user)

    picks, counts, seen = [], {}, set()
    for p in reply.get("picks", []):
        it = by_id.get(str(p.get("id", "")).strip())
        if not it or it.id in seen or counts.get(it.source, 0) >= MAX_PER_SOURCE:
            continue  # ignore hallucinated ids, repeats, and source limit violations
        picks.append((it, str(p.get("why", "")).strip()))
        seen.add(it.id)
        counts[it.source] = counts.get(it.source, 0) + 1
        if len(picks) == n:
            break
    # Top up from the prefilter order if the model returned fewer valid picks than asked for.
    for it in diversify([c for c in candidates if c.id not in seen], n):
        if len(picks) == n:
            break
        if counts.get(it.source, 0) < MAX_PER_SOURCE:
            picks.append((it, ""))
            counts[it.source] = counts.get(it.source, 0) + 1
    return picks
