"""Standalone digest reporter for RESONA x Renaiss /v1/admin/summary."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

_API_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _API_DIR.parent
if str(_API_DIR) not in sys.path:
    sys.path.insert(0, str(_API_DIR))

import storage

load_dotenv(_API_DIR / ".env")
load_dotenv(_ROOT_DIR / ".env", override=True)


def fetch_summary(api_url: str, admin_key: str, use_local: bool = False) -> dict[str, Any]:
    if not use_local:
        try:
            resp = requests.get(
                f"{api_url.rstrip('/')}/v1/admin/summary",
                headers={"X-Admin-Key": admin_key},
                timeout=10,
            )
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            print(f"[warn] Could not fetch {api_url}/v1/admin/summary ({exc}); reading local SQLite DB.")
    return storage.get_admin_summary()


def format_digest(summary: dict[str, Any]) -> tuple[str, str, str]:
    """Return (subject, plain_text, html_body)."""
    collectors = summary.get("totalCollectors", 0)
    pulls = summary.get("totalPulls", 0)
    clicks = summary.get("totalRenaissClicks", 0)
    svp = summary.get("saveVsPass") or {}
    likes = svp.get("likes", 0)
    passes = svp.get("passes", 0)
    save_rate = svp.get("saveRatePct", 0.0)
    top_moods = summary.get("topMoods") or []
    top_cards = summary.get("topSavedCards") or []

    subject = f"RESONA x Renaiss Digest — {collectors} Collectors · {pulls} Pulls · {clicks} Renaiss Clicks"

    mood_lines = (
        "\n".join(f"  - {m['mood']}: {m['count']}" for m in top_moods)
        if top_moods
        else "  - (none yet)"
    )
    card_lines = (
        "\n".join(
            f"  {i}. {c['tokenId']} ({c.get('game') or 'unknown'}) — {c['saves']} saves"
            for i, c in enumerate(top_cards, start=1)
        )
        if top_cards
        else "  (none yet)"
    )

    text_body = (
        f"{subject}\n"
        f"{'=' * len(subject)}\n"
        f"Total Unique Collectors : {collectors}\n"
        f"Total Pulls             : {pulls}\n"
        f"Save vs Pass            : {likes} saves / {passes} passes ({save_rate}% save rate)\n"
        f"Total Renaiss Clicks    : {clicks}\n\n"
        f"Top Moods:\n{mood_lines}\n\n"
        f"Top 5 Saved Cards:\n{card_lines}\n"
    )

    mood_html = "".join(
        f"<li><strong>{m['mood']}</strong>: {m['count']}</li>" for m in top_moods
    ) or "<li>None yet</li>"
    card_html = "".join(
        f"<li><code>{c['tokenId']}</code> ({c.get('game') or 'unknown'}) — {c['saves']} saves</li>"
        for c in top_cards
    ) or "<li>None yet</li>"

    html_body = f"""
    <div style="font-family:system-ui,sans-serif;background:#0D0E10;color:#F5F4F0;padding:24px;border-radius:16px;">
      <h2 style="margin-top:0;color:#D6A8DE;">RESŌNA × Renaiss Performance Digest</h2>
      <p><strong>Collectors:</strong> {collectors} &nbsp;|&nbsp;
         <strong>Pulls:</strong> {pulls} &nbsp;|&nbsp;
         <strong>Save Rate:</strong> {save_rate}% ({likes}/{passes}) &nbsp;|&nbsp;
         <strong>Renaiss Clicks:</strong> {clicks}</p>
      <h3 style="color:#45C486;">Top Moods</h3>
      <ul>{mood_html}</ul>
      <h3 style="color:#F2B857;">Top 5 Saved Cards</h3>
      <ol>{card_html}</ol>
    </div>
    """.strip()

    return subject, text_body, html_body


def send_via_resend(
    resend_key: str,
    admin_email: str,
    subject: str,
    text_body: str,
    html_body: str,
) -> dict[str, Any]:
    resp = requests.post(
        "https://api.resend.com/emails",
        headers={
            "Authorization": f"Bearer {resend_key}",
            "Content-Type": "application/json",
        },
        json={
            "from": os.environ.get("RESEND_FROM_EMAIL", "RESONA <onboarding@resend.dev>"),
            "to": [admin_email],
            "subject": subject,
            "text": text_body,
            "html": html_body,
        },
        timeout=15,
    )
    resp.raise_for_status()
    return resp.json()


def main() -> None:
    parser = argparse.ArgumentParser(description="Send or preview RESONA admin digest.")
    parser.add_argument("--api-url", default=os.environ.get("RESONA_API_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--local", action="store_true", help="Read directly from SQLite DB.")
    parser.add_argument("--dry-run", action="store_true", help="Print digest without sending email.")
    args = parser.parse_args()

    admin_key = os.environ.get("ADMIN_KEY", "dev-admin-key").strip()
    summary = fetch_summary(args.api_url, admin_key, use_local=args.local)
    subject, text_body, html_body = format_digest(summary)

    resend_key = os.environ.get("RESEND_API_KEY", "").strip()
    admin_email = os.environ.get("ADMIN_EMAIL", "").strip()

    if args.dry_run or not resend_key or not admin_email or resend_key == "REPLACE_ME":
        print("[DRY-RUN PREVIEW] (Set RESEND_API_KEY and ADMIN_EMAIL in .env to send via Resend)\n")
        print(text_body)
        return

    result = send_via_resend(resend_key, admin_email, subject, text_body, html_body)
    print(f"Sent digest email to {admin_email}: {result}")


if __name__ == "__main__":
    main()
