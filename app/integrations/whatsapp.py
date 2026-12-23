import hashlib
import hmac
from typing import Any

import httpx
from pydantic import BaseModel


MAX_TEXT_LENGTH = 4096


def _chunk_text(text: str, limit: int = MAX_TEXT_LENGTH) -> list[str]:
    """Split outgoing text into chunks of at most `limit` characters, preferring newline boundaries."""
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    remaining = text
    while len(remaining) > limit:
        split_at = remaining.rfind("\n", 0, limit + 1)
        if split_at > 0:
            chunks.append(remaining[:split_at])
            remaining = remaining[split_at + 1 :]
        else:
            chunks.append(remaining[:limit])
            remaining = remaining[limit:]
    if remaining:
        chunks.append(remaining)
    return chunks


class WhatsAppError(RuntimeError):
    """Base error raised for WhatsApp Cloud API failures."""


class IncomingWhatsAppMessage(BaseModel):
    """Normalized incoming message extracted from a Meta WhatsApp webhook payload."""

    message_id: str
    from_phone: str
    text: str = ""
    patient_name: str | None = None
    media_id: str | None = None
    media_mime: str | None = None
    media_filename: str | None = None
    message_type: str = "text"


def verify_webhook_signature(
    raw_body: bytes,
    signature_header: str | None,
    app_secret: str,
) -> bool:
    """Verify Meta's X-Hub-Signature-256 HMAC-SHA256 header using constant-time compare."""
    if not app_secret or not signature_header:
        return False
    if not signature_header.startswith("sha256="):
        return False
    provided_sig = signature_header.removeprefix("sha256=").strip().lower()
    if not provided_sig:
        return False
    expected_sig = hmac.new(
        app_secret.encode("utf-8"),
        raw_body,
        hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(expected_sig, provided_sig)


def parse_incoming_messages(payload: dict[str, Any]) -> list[IncomingWhatsAppMessage]:
    """Extract normalized text, image, and document messages from a Meta webhook payload."""
    messages: list[IncomingWhatsAppMessage] = []
    if not isinstance(payload, dict):
        return messages

    for entry in payload.get("entry") or []:
        if not isinstance(entry, dict):
            continue
        for change in entry.get("changes") or []:
            if not isinstance(change, dict):
                continue
            value = change.get("value") or {}
            if not isinstance(value, dict):
                continue

            contacts_by_wa_id: dict[str, str] = {}
            for contact in value.get("contacts") or []:
                if not isinstance(contact, dict):
                    continue
                wa_id = contact.get("wa_id")
                profile = contact.get("profile") or {}
                name = profile.get("name") if isinstance(profile, dict) else None
                if wa_id and name:
                    contacts_by_wa_id[str(wa_id)] = str(name)

            for raw_msg in value.get("messages") or []:
                if not isinstance(raw_msg, dict):
                    continue
                message_id = raw_msg.get("id")
                from_phone = raw_msg.get("from")
                msg_type = raw_msg.get("type")
                if not message_id or not from_phone or msg_type not in {"text", "image", "document", "interactive"}:
                    continue

                patient_name = contacts_by_wa_id.get(str(from_phone))

                if msg_type == "text":
                    text_obj = raw_msg.get("text") or {}
                    text_body = text_obj.get("body", "") if isinstance(text_obj, dict) else ""
                    messages.append(
                        IncomingWhatsAppMessage(
                            message_id=str(message_id),
                            from_phone=str(from_phone),
                            text=str(text_body),
                            patient_name=patient_name,
                            message_type="text",
                        )
                    )
                elif msg_type == "interactive":
                    inter_obj = raw_msg.get("interactive") or {}
                    if not isinstance(inter_obj, dict):
                        continue
                    reply_obj = (
                        inter_obj.get("button_reply")
                        if inter_obj.get("type") == "button_reply"
                        else inter_obj.get("list_reply")
                    )
                    if not isinstance(reply_obj, dict):
                        continue
                    reply_text = str(reply_obj.get("title") or reply_obj.get("id") or "").strip()
                    if not reply_text:
                        continue
                    messages.append(
                        IncomingWhatsAppMessage(
                            message_id=str(message_id),
                            from_phone=str(from_phone),
                            text=reply_text,
                            patient_name=patient_name,
                            message_type="interactive",
                        )
                    )
                elif msg_type == "image":
                    image_obj = raw_msg.get("image") or {}
                    if not isinstance(image_obj, dict) or not image_obj.get("id"):
                        continue
                    messages.append(
                        IncomingWhatsAppMessage(
                            message_id=str(message_id),
                            from_phone=str(from_phone),
                            text=str(image_obj.get("caption") or ""),
                            patient_name=patient_name,
                            media_id=str(image_obj["id"]),
                            media_mime=image_obj.get("mime_type"),
                            message_type="image",
                        )
                    )
                elif msg_type == "document":
                    doc_obj = raw_msg.get("document") or {}
                    if not isinstance(doc_obj, dict) or not doc_obj.get("id"):
                        continue
                    messages.append(
                        IncomingWhatsAppMessage(
                            message_id=str(message_id),
                            from_phone=str(from_phone),
                            text=str(doc_obj.get("caption") or ""),
                            patient_name=patient_name,
                            media_id=str(doc_obj["id"]),
                            media_mime=doc_obj.get("mime_type"),
                            media_filename=doc_obj.get("filename"),
                            message_type="document",
                        )
                    )

    return messages


class WhatsAppClient:
    """Async client for Meta WhatsApp Cloud API Graph endpoints."""

    BASE_URL = "https://graph.facebook.com"

    def __init__(
        self,
        access_token: str,
        phone_number_id: str,
        transport: httpx.AsyncBaseTransport | None = None,
        api_version: str = "v21.0",
        timeout: float = 15.0,
    ) -> None:
        self.access_token = access_token
        self.phone_number_id = phone_number_id
        self._transport = transport
        self.api_version = api_version.strip("/")
        self._timeout = timeout

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.BASE_URL,
            headers={
                "Authorization": f"Bearer {self.access_token}",
            },
            transport=self._transport,
            timeout=self._timeout,
        )

    async def send_text_message(self, to_phone: str, text: str) -> dict[str, Any]:
        """Send a plain-text WhatsApp message via the Cloud API."""
        if not self.access_token or not self.phone_number_id:
            raise WhatsAppError("WhatsApp credentials are not configured.")
        to_digits = to_phone.strip().lstrip("+").replace(" ", "")
        chunks = _chunk_text(text, MAX_TEXT_LENGTH)
        last_result: dict[str, Any] = {}
        async with self._client() as client:
            for chunk in chunks:
                payload = {
                    "messaging_product": "whatsapp",
                    "to": to_digits,
                    "type": "text",
                    "text": {"body": chunk},
                }
                resp = await client.post(
                    f"/{self.api_version}/{self.phone_number_id}/messages",
                    json=payload,
                )
                if resp.status_code >= 400:
                    raise WhatsAppError(
                        f"WhatsApp send_text_message failed ({resp.status_code}): {resp.text}"
                    )
                last_result = resp.json()
        return last_result

    async def send_interactive_message(
        self,
        to_phone: str,
        body_text: str,
        interactive: dict[str, Any],
    ) -> dict[str, Any]:
        """Send a Meta WhatsApp interactive button or list message (falls back to text if invalid/long)."""
        if not self.access_token or not self.phone_number_id:
            raise WhatsAppError("WhatsApp credentials are not configured.")
        inter_type = interactive.get("type")
        if len(body_text) > 1024 or inter_type not in {"button", "list"}:
            return await self.send_text_message(to_phone, body_text)

        if inter_type == "button":
            buttons = interactive.get("buttons") or []
            if not (1 <= len(buttons) <= 3):
                return await self.send_text_message(to_phone, body_text)
            wa_interactive: dict[str, Any] = {
                "type": "button",
                "body": {"text": body_text},
                "action": {
                    "buttons": [
                        {
                            "type": "reply",
                            "reply": {"id": str(b["id"])[:256], "title": str(b["title"])[:20]},
                        }
                        for b in buttons
                    ]
                },
            }
        else:
            sections = interactive.get("sections") or []
            if not sections:
                return await self.send_text_message(to_phone, body_text)
            wa_interactive = {
                "type": "list",
                "body": {"text": body_text},
                "action": {
                    "button": str(interactive.get("button_label") or "View options")[:20],
                    "sections": [
                        {
                            "title": str(sec.get("title") or "Options")[:24],
                            "rows": [
                                {
                                    "id": str(r["id"])[:200],
                                    "title": str(r["title"])[:24],
                                    **(
                                        {"description": str(r["description"])[:72]}
                                        if r.get("description")
                                        else {}
                                    ),
                                }
                                for r in sec.get("rows") or []
                            ],
                        }
                        for sec in sections
                    ],
                },
            }

        to_digits = to_phone.strip().lstrip("+").replace(" ", "")
        payload = {
            "messaging_product": "whatsapp",
            "to": to_digits,
            "type": "interactive",
            "interactive": wa_interactive,
        }
        async with self._client() as client:
            resp = await client.post(
                f"/{self.api_version}/{self.phone_number_id}/messages",
                json=payload,
            )
        if resp.status_code >= 400:
            raise WhatsAppError(
                f"WhatsApp send_interactive_message failed ({resp.status_code}): {resp.text}"
            )
        return resp.json()

    async def download_media(self, media_id: str) -> tuple[bytes, str]:
        """Look up a media object's download URL via Graph API and fetch its bytes."""
        if not self.access_token:
            raise WhatsAppError("WhatsApp access token is not configured.")
        if not media_id:
            raise WhatsAppError("Media ID is required.")

        async with self._client() as client:
            meta_resp = await client.get(f"/{self.api_version}/{media_id}")
            if meta_resp.status_code >= 400:
                raise WhatsAppError(
                    f"WhatsApp media lookup failed ({meta_resp.status_code}): {meta_resp.text}"
                )
            meta = meta_resp.json()
            media_url = meta.get("url")
            if not media_url:
                raise WhatsAppError(f"WhatsApp media metadata missing download URL for {media_id}.")

            file_resp = await client.get(media_url)
            if file_resp.status_code >= 400:
                raise WhatsAppError(
                    f"WhatsApp media download failed ({file_resp.status_code}): {file_resp.text}"
                )

        mime_type = (
            meta.get("mime_type")
            or file_resp.headers.get("content-type", "application/octet-stream").split(";", 1)[0]
        ).strip()
        return file_resp.content, mime_type
