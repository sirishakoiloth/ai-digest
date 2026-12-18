"""Render the digest and send it over SMTP."""

import html
import smtplib
import ssl
from email.message import EmailMessage

from ai_digest import config
from ai_digest.models import Item


def render(picks: list[tuple[Item, str]], date_label: str, footer: str = "") -> tuple[str, str, str]:
    subject = f"Your AI reading for {date_label}"
    text_lines, rows = [subject, ""], []
    for n, (it, why) in enumerate(picks, 1):
        meta = it.source + (f" · {it.extra['points']} points" if it.extra.get("points") else "")
        text_lines += [f"{n}. {it.title}", f"   {meta}", f"   {why}" if why else "", f"   {it.url}", ""]
        discussion = (f' · <a href="{html.escape(it.extra["discussion"])}" style="color:#6b7385">discussion</a>'
                      if it.extra.get("discussion") else "")
        rows.append(
            f'<tr><td style="padding:14px 0;border-bottom:1px solid #eceef2">'
            f'<div style="font-size:12px;color:#6b7385">{n} · {html.escape(meta)}{discussion}</div>'
            f'<a href="{html.escape(it.url)}" style="font-size:16px;font-weight:600;color:#1c2330;'
            f'text-decoration:none">{html.escape(it.title)}</a>'
            + (f'<div style="font-size:14px;color:#3a4252;margin-top:4px">{html.escape(why)}</div>' if why else "")
            + "</td></tr>"
        )
    body_html = (
        '<div style="font-family:-apple-system,Segoe UI,Roboto,sans-serif;max-width:600px;margin:0 auto">'
        f'<h2 style="font-size:18px;color:#1c2330">{html.escape(subject)}</h2>'
        f'<table style="width:100%;border-collapse:collapse">{"".join(rows)}</table>'
        f'<p style="font-size:12px;color:#8a92a3;margin-top:16px">{html.escape(footer)}</p></div>'
    )
    if footer:
        text_lines.append(footer)
    return subject, "\n".join(text_lines), body_html


def send(subject: str, text: str, body_html: str, to: str = config.DIGEST_TO) -> None:
    if not (config.SMTP_USER and config.SMTP_PASSWORD and to):
        raise RuntimeError("SMTP_USER, SMTP_PASSWORD, and DIGEST_TO must be set to send email")
    msg = EmailMessage()
    msg["Subject"], msg["From"], msg["To"] = subject, config.SMTP_USER, to
    msg.set_content(text)
    msg.add_alternative(body_html, subtype="html")
    with smtplib.SMTP_SSL(config.SMTP_HOST, config.SMTP_PORT, context=ssl.create_default_context()) as s:
        s.login(config.SMTP_USER, config.SMTP_PASSWORD)
        s.send_message(msg)
