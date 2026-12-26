# AI reading digest

Every morning at 8, an email with the five AI posts and papers most worth my time, each with one line on why it's relevant to me. It learns what I care about from my email, reads about a dozen blogs and Substacks plus Hacker News and arXiv, and ranks everything against that profile.

## How it works

```mermaid
flowchart LR
    subgraph local[On my laptop, occasionally]
      G[Gmail<br/>read-only] --> P[LLM builds<br/>interest profile]
    end
    subgraph daily[GitHub Actions, 8 a.m. daily]
      S[Blogs + Substacks<br/>Hacker News<br/>arXiv] --> D[Dedupe +<br/>drop already-sent]
      D --> F[Prefilter<br/>TF-IDF top 30]
      F --> R[Picking agent<br/>reads, checks HN,<br/>checks history,<br/>submits top 5]
      R --> E[Email]
      R --> L[Run log<br/>committed to repo]
    end
    P -. profile as a secret .-> F
    I[interests.yaml] --> F
```

1. **Profile.** `python -m ai_digest profile` reads recent newsletters, sent mail, and starred mail through the Gmail API, and an LLM turns them into weighted topics with keywords. It merges with `interests.yaml`, a short list of topics I wrote by hand.
2. **Collect.** Each morning it pulls the last 26 hours from the feeds in `feeds.yaml`, Hacker News stories with 40+ points that mention AI, and arXiv papers from the last 4 days in cs.CL, cs.LG, cs.AI, and eess.IV. arXiv gets a longer window because papers are listed a day or more after their submission date.
3. **Dedupe.** URLs are normalized (tracking params, `www.`, trailing slashes stripped), so a post that shows up on a blog and on Hacker News becomes one item that keeps both the summary and the discussion link. Anything already sent is dropped.
4. **Prefilter.** TF-IDF similarity against the profile cuts the pool to 30, at most 10 per source so arXiv can't crowd out everything else. No API calls.
5. **Pick.** An agent works through the 30 with tools: it can open the full article when a summary is too thin to judge, read the Hacker News comments, and check what I've already been sent on a topic. It submits 5 picks, at most 2 per source, each with a reason.
6. **Send and log.** The email goes out over SMTP, and the run log (candidates, scores, picks, token usage, source errors) is committed back to `state/runs/`.

## The agent and its harness

The picking step is a tool-use loop written directly on the Anthropic SDK (`ai_digest/agent.py`), with no framework in between.

| Tool | What it does |
|---|---|
| `read_article(id)` | Fetches the page and returns its main text, with navigation and scripts stripped |
| `get_discussion(id)` | Top Hacker News comments and points, for items that were on HN |
| `check_history(query)` | Past picks on a topic, with my rating if I've labeled them |
| `submit_picks(picks)` | The final answer. Checked in code before it's accepted |

What the harness around the loop enforces:

- **Step and read limits.** At most 10 model turns and 6 article reads per run (`MAX_AGENT_STEPS`, `MAX_ARTICLE_READS`). Past the read limit, the tool tells the model to decide with what it has.
- **A token budget,** checked before every model call.
- **Validated output.** `submit_picks` rejects made-up ids, repeats, more than 2 per source, and the wrong count. A rejected submission goes back to the model as a tool error listing exactly what's wrong, so it can fix it. Nothing unchecked reaches the email.
- **Tool failures don't crash the run.** A page that times out comes back as a tool error, and the model judges from the summary instead.
- **A trace of every step,** saved in the day's run log: which tool, with what input, what came back, and the model's note on why.
- **A fallback chain.** If the agent fails or never submits, the one-shot rerank runs instead. If that fails too, the keyword prefilter's top 5 go out. The run log records which mode produced the email.

Set `AGENT_ENABLED=off` to use the one-shot rerank only. In GitHub Actions, set it as a repository variable. Run some days each way and `eval` scores the two separately.

## Design decisions

**My inbox never leaves my laptop.** The profile is built locally, and only the resulting topic list goes to the scheduled job, as a GitHub secret. The daily run has no Gmail access at all. When building the profile, only subjects, sender domains, and short previews go to the LLM, and senders matching `exclude_senders` (banks, doctors, verification codes) are dropped first.

**Cheap stage first, LLM second.** Sending a few hundred items to an LLM every day is slow and costs more than it's worth. TF-IDF narrows the pool for free. The LLM only sees 30 items, and it's doing the part keywords can't: telling a real advance in LLM evals from a listicle that shares the vocabulary.

**The LLM can't break the email.** Every pick is validated in code, and every failure has a fallback: agent, then one-shot rerank, then keyword prefilter. A weaker digest beats no digest.

**Daylight saving.** GitHub's cron runs in UTC, so 8 a.m. Central is 14:00 UTC in winter and 13:00 UTC in summer. The workflow fires at both, and a run before 8 a.m. in Chicago exits. The per-day run log stops the second one, or a manual rerun, from sending twice. A run that starts late still sends.

**Is the LLM actually worth it?** `label` and `eval` answer that. I mark past candidates as worth reading or not, and `eval` compares precision@5 of the model's picks against the prefilter's top 5 on the same days, with agent days and one-shot rerank days scored separately. If the agent doesn't beat TF-IDF, it isn't earning its tokens.

## Setup

### 1. Install

```bash
git clone https://github.com/<you>/ai-digest.git && cd ai-digest
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Put your Anthropic API key in `.env`.

### 2. Email sending (Gmail app password)

1. Turn on 2-Step Verification for your Google account if it isn't already.
2. Go to myaccount.google.com/apppasswords and create an app password named "ai-digest".
3. In `.env`, set `SMTP_USER` and `DIGEST_TO` to your Gmail address and `SMTP_PASSWORD` to the 16-character app password.

### 3. Gmail read access (for the profile)

1. In the Google Cloud Console, create a project and enable the **Gmail API**.
2. Under **OAuth consent screen**, choose External and add your own Gmail as a test user.
3. Under **Credentials**, create an **OAuth client ID** of type **Desktop app**, download it, and save it in the repo folder as `credentials.json`. It's in `.gitignore`.

While the app is in testing mode, Google expires the login after 7 days. That's fine here, since the profile only gets rebuilt now and then on your laptop. It just asks you to sign in again.

### 4. Build your profile and try a dry run

```bash
python -m ai_digest profile          # opens a browser to sign in, then prints your topics
python -m ai_digest run --dry-run    # prints today's digest instead of emailing it
python -m ai_digest run --force      # sends it for real
```

Edit `interests.yaml` and `feeds.yaml` to taste.

### 5. Schedule it

In the GitHub repo, under **Settings > Secrets and variables > Actions**, add these secrets:

| Secret | Value |
|---|---|
| `ANTHROPIC_API_KEY` | your API key |
| `PROFILE_JSON` | run `gh secret set PROFILE_JSON < state/profile.json` |
| `SMTP_USER`, `SMTP_PASSWORD`, `DIGEST_TO` | same as `.env` |

Optional repository variables: `DIGEST_MODEL`, `AGENT_ENABLED`, `PRICE_INPUT_PER_MTOK`, `PRICE_OUTPUT_PER_MTOK` (from Anthropic's pricing page, for cost tracking).

Then go to the **Actions** tab, open **daily digest**, and click **Run workflow** with "force" checked to test it. After that it runs every morning on its own. GitHub's scheduler can run a few minutes late under load.

### 6. Measure it

```bash
python -m ai_digest label    # y/n on past candidates
python -m ai_digest eval     # precision@5: agent and rerank vs. prefilter alone
```

Commit and push `state/labels.json` after labeling. The daily run reads it from the repo, so the agent can see what you liked. It holds only item ids and 0/1.

## Tests

```bash
pytest -q
```

The tests cover feed parsing, Hacker News filtering, URL dedupe, ranking, the never-send-twice history, daylight saving, HTML escaping, and the eval math, plus the agent harness: tool calls, rejected submissions going back to the model, the read limit, fetch failures, the step cap, and the full fallback chain. They replay scripted model turns, so they need no network or API key.

## Layout

```
ai_digest/
  sources.py    RSS/Atom, Hacker News, arXiv fetchers
  gmail.py      Read-only Gmail access, local only
  profile.py    Interest profile: build, merge with interests.yaml, load
  agent.py      Picking agent: tool-use loop, tools, and harness
  rank.py       TF-IDF prefilter and one-shot rerank (fallback)
  llm.py        Anthropic client with token accounting and a run budget
  runner.py     The daily run: fetch, dedupe, rank, send, log
  deliver.py    Email rendering and SMTP
  evals.py      Labeling and precision@5
feeds.yaml      Sources
interests.yaml  Hand-written topics, avoid list, sender exclusions
state/          Sent-links history and daily run logs (committed by the workflow), labels (committed by you)
```

## Next

## Next steps

- **Thumbs up/down links in the email that feed straight into labels**
  - Give each item a stable ID and add two links next to it, up and down.
  - Start with `mailto:` links that prefill a subject like `label:<item_id>:up`. The harness already uses the Gmail API, so the next run can read those messages and save the labels. No server needed.
  - Store item ID, label, timestamp, and rank shown in SQLite. If I vote twice, the latest vote wins.
  - If I move to one-click web links later, use a small FastAPI endpoint with signed tokens. Save the vote only after a confirm button (POST), since email scanners can open links on their own.

- **Embeddings instead of TF-IDF for the prefilter, compared with the same eval**
  - Put both prefilters behind one interface, `score(items, profile)`, so I can switch with a config flag.
  - Embed each item's title and abstract, embed the profile, and rank by cosine similarity. Cache vectors by item ID.
  - Run both on the same labeled items with the same cutoff. Keep the Claude ranking step fixed.
  - Use recall@k as the main metric, since a good item dropped here never reaches the ranker. Track runtime too.
  - Try a blend of both scores. TF-IDF may still win on exact terms like model names.
  - Switch only if embeddings beat TF-IDF on recall@k. Write down the result either way.

- **Weekly profile refresh that weights recent labels over old email**
  - Run it as a separate weekly cron job so a bad refresh can't break the daily email.
  - Weight each signal by source and age: `weight = source_weight * 0.5 ** (age_days / half_life)`.
  - Start with labels at 3x email and a 30-day half-life, then tune both on the eval.
  - Use thumbs down as a negative signal, not just missing data.
  - Build the profile from older labels and test on the newest ones, so the eval doesn't leak.
  - Save each profile with a date. Keep the old one if the new one scores worse.
  - Add one or two random items to each email so the profile doesn't only learn from what it already picks.
