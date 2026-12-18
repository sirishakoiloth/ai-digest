import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
STATE = Path(os.getenv("DIGEST_STATE_DIR", ROOT / "state"))
FEEDS_FILE = ROOT / "feeds.yaml"
INTERESTS_FILE = ROOT / "interests.yaml"

MODEL = os.getenv("DIGEST_MODEL", "claude-haiku-5-5")
# USD per million tokens. Left at 0 so the repo never ships made-up prices; set from your provider's pricing page.
PRICE_IN = float(os.getenv("PRICE_INPUT_PER_MTOK", "0"))
PRICE_OUT = float(os.getenv("PRICE_OUTPUT_PER_MTOK", "0"))
# Hard token ceiling per run. A run that would go over stops calling the LLM and falls back to the
# non-LLM ranking, so a bad day of feeds can't turn into a surprise bill.
MAX_TOKENS_PER_RUN = int(os.getenv("MAX_TOKENS_PER_RUN", "150000"))

# Agent loop limits. Each step is one model call; reads are full-article fetches, the expensive tool.
AGENT_ENABLED = os.getenv("AGENT_ENABLED", "on").lower() != "off"
MAX_AGENT_STEPS = int(os.getenv("MAX_AGENT_STEPS", "10"))
MAX_ARTICLE_READS = int(os.getenv("MAX_ARTICLE_READS", "6"))

TIMEZONE = os.getenv("DIGEST_TZ", "America/Chicago")
DIGEST_TO = os.getenv("DIGEST_TO", "")
SMTP_HOST = os.getenv("SMTP_HOST", "smtp.gmail.com")
SMTP_PORT = int(os.getenv("SMTP_PORT", "465"))
SMTP_USER = os.getenv("SMTP_USER", "")
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "")  # a Gmail app password, not your account password
