"""Send a single WhatsApp Cloud API test message using credentials from .env."""

import argparse
from pathlib import Path
import sys

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Send a test message via Meta WhatsApp Cloud API.")
    parser.add_argument("to_phone", help="Recipient phone with country code (digits only, e.g. 919876543210).")
    parser.add_argument(
        "--text",
        default="",
        help="Optional plain text message (only delivered within 24h customer window). Omit to send hello_world template.",
    )
    args = parser.parse_args()

    settings = get_settings()
    if not settings.whatsapp_access_token or not settings.whatsapp_phone_number_id:
        print("ERROR: WHATSAPP_ACCESS_TOKEN or WHATSAPP_PHONE_NUMBER_ID is missing in .env", file=sys.stderr)
        sys.exit(1)

    to_digits = args.to_phone.strip().lstrip("+").replace(" ", "")
    url = f"https://graph.facebook.com/v21.0/{settings.whatsapp_phone_number_id}/messages"
    headers = {
        "Authorization": f"Bearer {settings.whatsapp_access_token}",
        "Content-Type": "application/json",
    }

    if args.text:
        payload = {
            "messaging_product": "whatsapp",
            "to": to_digits,
            "type": "text",
            "text": {"body": args.text},
        }
    else:
        payload = {
            "messaging_product": "whatsapp",
            "to": to_digits,
            "type": "template",
            "template": {
                "name": "hello_world",
                "language": {"code": "en_US"},
            },
        }

    resp = httpx.post(url, headers=headers, json=payload, timeout=20.0)
    print(f"HTTP {resp.status_code}")
    print(resp.text)
    if resp.status_code >= 400:
        sys.exit(1)


if __name__ == "__main__":
    main()
