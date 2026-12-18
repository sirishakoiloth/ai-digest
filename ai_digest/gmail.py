"""Read-only Gmail access, used only on your own machine to build the interest profile.

What leaves your inbox: the subject, the sender's domain, and the first 200
characters of the preview for recent newsletters, sent mail, and starred mail.
Nothing is stored except the resulting topic profile. Senders matching the
exclude list in interests.yaml (banks, doctors, anything personal) are dropped
before anything reaches the LLM.
"""

import re

from ai_digest import config

SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]
DEFAULT_QUERY = "newer_than:60d (category:updates OR in:sent OR is:starred) -category:social"


def get_service():
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build

    token, secrets = config.STATE / "gmail_token.json", config.ROOT / "credentials.json"
    creds = Credentials.from_authorized_user_file(str(token), SCOPES) if token.exists() else None
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not secrets.exists():
                raise FileNotFoundError("credentials.json not found. See 'Gmail setup' in the README.")
            creds = InstalledAppFlow.from_client_secrets_file(str(secrets), SCOPES).run_local_server(port=0)
        config.STATE.mkdir(exist_ok=True)
        token.write_text(creds.to_json())
    return build("gmail", "v1", credentials=creds, cache_discovery=False)


def _header(msg: dict, name: str) -> str:
    return next((h["value"] for h in msg["payload"].get("headers", []) if h["name"].lower() == name), "")


def sender_domain(from_header: str) -> str:
    m = re.search(r"@([\w.-]+)", from_header)
    return m.group(1).lower() if m else ""


def fetch_signals(query: str = DEFAULT_QUERY, limit: int = 250, exclude: list[str] | None = None) -> list[dict]:
    svc = get_service()
    exclude = [e.lower() for e in (exclude or [])]
    ids, page = [], None
    while len(ids) < limit:
        resp = svc.users().messages().list(userId="me", q=query, maxResults=min(100, limit - len(ids)),
                                           pageToken=page).execute()
        ids += [m["id"] for m in resp.get("messages", [])]
        page = resp.get("nextPageToken")
        if not page:
            break
    out = []
    for mid in ids:
        msg = svc.users().messages().get(userId="me", id=mid, format="metadata",
                                         metadataHeaders=["Subject", "From"]).execute()
        frm, subject = _header(msg, "from"), _header(msg, "subject")
        if any(x in (frm + " " + subject).lower() for x in exclude):
            continue
        out.append({"from": sender_domain(frm), "subject": subject[:150],
                    "snippet": msg.get("snippet", "")[:200], "sent": "SENT" in msg.get("labelIds", [])})
    return out
