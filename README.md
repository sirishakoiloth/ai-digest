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
      F --> R[LLM rerank<br/>top 5 + reasons]
      R --> E[Email]
      R --> L[Run log<br/>committed to repo]
    end
    P -. profile as a secret .-> F
    I[interests.yaml] --> F
```

1. **Profile.** `python -m ai_digest profile` reads recent newsletters, sent mail, and starred mail through the Gmail API, and an LLM turns them into weighted topics with keywords. It merges with `interests.yaml`, a short list of topics I wrote by hand.
2. **Collect.** Each morning it pulls the last 26 hours from the feeds in `feeds.yaml`, Hacker News stories with 40+ points that mention AI, and new arXiv papers in cs.CL, cs.LG, cs.AI, and eess.IV.
3. **Dedupe.** URLs are normalized (tracking params, `www.`, trailing slashes stripped), so a post that shows up on a blog and on Hacker News becomes one item that keeps both the summary and the discussion link. Anything already sent is dropped.
4. **Prefilter.** TF-IDF similarity against the profile cuts a few hundred items to 30. No API calls.
5. **Rerank.** An LLM reads the 30 and picks 5, with at most 2 from any one source, and writes why each one matters to me.
6. **Send and log.** The email goes out over SMTP, and the run log (candidates, scores, picks, token usage, source errors) is committed back to `state/runs/`.

## Design decisions

**My inbox never leaves my laptop.** The profile is built locally, and only the resulting topic list goes to the scheduled job, as a GitHub secret. The daily run has no Gmail access at all. When building the profile, only subjects, sender domains, and short previews go to the LLM, and senders matching `exclude_senders` (banks, doctors, verification codes) are dropped first.

**Cheap stage first, LLM second.** Sending a few hundred items to an LLM every day is slow and costs more than it's worth. TF-IDF narrows the pool for free. The LLM only sees 30 items, and it's doing the part keywords can't: telling a real advance in LLM evals from a listicle that shares the vocabulary.

**The LLM can't break the email.** Picks with ids that weren't in the candidate list are dropped, the per-source limit is enforced in code, and if the model returns fewer than 5 valid picks, the rest come from the prefilter. If the API call fails or the run would go over `MAX_TOKENS_PER_RUN`, the prefilter's top 5 go out instead. A weaker digest beats no digest.

**Daylight saving.** GitHub's cron runs in UTC, so 8 a.m. Central is 14:00 UTC in winter and 13:00 UTC in summer. The workflow fires at both, and the run exits unless it's 8 a.m. in Chicago. A per-day run log also keeps a manual rerun from sending twice.

**Is the LLM actually worth it?** `label` and `eval` answer that. I mark past candidates as worth reading or not, and `eval` compares precision@5 of the LLM's picks against the prefilter's top 5 on the same days. If the rerank doesn't beat TF-IDF, it isn't earning its tokens.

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

Optional repository variables: `DIGEST_MODEL`, `PRICE_INPUT_PER_MTOK`, `PRICE_OUTPUT_PER_MTOK` (from Anthropic's pricing page, for cost tracking).

Then go to the **Actions** tab, open **daily digest**, and click **Run workflow** with "force" checked to test it. After that it runs every morning on its own. GitHub's scheduler can run a few minutes late under load.

### 6. Measure it

```bash
python -m ai_digest label    # y/n on past candidates
python -m ai_digest eval     # precision@5: LLM picks vs. prefilter alone
```

## Tests

```bash
pytest -q
```

The tests cover feed parsing, Hacker News filtering, URL dedupe, ranking, the rerank's handling of made-up ids and source limits, the API-failure fallback, the never-send-twice history, daylight saving, HTML escaping, and the eval math. They use a fake LLM and need no network or API key.

## Layout

```
ai_digest/
  sources.py    RSS/Atom, Hacker News, arXiv fetchers
  gmail.py      Read-only Gmail access, local only
  profile.py    Interest profile: build, merge with interests.yaml, load
  rank.py       TF-IDF prefilter and LLM rerank
  llm.py        Anthropic client with token accounting and a run budget
  runner.py     The daily run: fetch, dedupe, rank, send, log
  deliver.py    Email rendering and SMTP
  evals.py      Labeling and precision@5
feeds.yaml      Sources
interests.yaml  Hand-written topics, avoid list, sender exclusions
state/          Sent-links history and daily run logs (committed by the workflow)
```

## Next

- Thumbs up/down links in the email that feed straight into labels
- Embeddings instead of TF-IDF for the prefilter, compared with the same eval
- Weekly profile refresh that weights recent labels over old email
