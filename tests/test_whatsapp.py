import hashlib
import hmac
import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import httpx
import pytest

from app.agent.gemini_agent import BaseAgent
from app.config import Settings
from app.integrations.whatsapp import (
    IncomingWhatsAppMessage,
    WhatsAppClient,
    WhatsAppError,
    parse_incoming_messages,
    verify_webhook_signature,
)
from app.main import create_app


class _EchoAgent(BaseAgent):
    def __init__(self, reply: str = "Hello from clinic assistant.") -> None:
        self.reply = reply
        self.calls: list[dict[str, Any]] = []

    async def generate_reply(
        self,
        toolkit,
        business_settings,
        history,
        patient_phone,
        conversation_id,
        prescription_attachment=None,
    ) -> str:
        self.calls.append(
            {
                "patient_phone": patient_phone,
                "conversation_id": conversation_id,
                "history": history,
                "has_prescription": prescription_attachment is not None,
            }
        )
        return self.reply


def _sign(body: bytes, secret: str) -> str:
    digest = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def _wa_settings(tmp_path: Path, **overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "app_env": "test",
        "database_path": str(tmp_path / "wa_test.db"),
        "prescription_dir": str(tmp_path / "prescriptions"),
        "allow_mock_integrations": True,
        "admin_username": "admin",
        "admin_password": "test-password-123",
        "session_secret": "test-session-secret-key",
        "gemini_api_key": "",
        "calendly_api_token": "",
        "calendly_video_event_type_uri": "https://api.calendly.com/event_types/TEST_VIDEO",
        "whatsapp_verify_token": "verify-token-xyz",
        "whatsapp_app_secret": "app-secret-abc",
        "whatsapp_access_token": "wa-access-token",
        "whatsapp_phone_number_id": "1234567890",
    }
    defaults.update(overrides)
    return Settings(**defaults)


def _text_webhook_payload(
    message_id: str = "wamid.TEXT1",
    from_phone: str = "919876543210",
    body: str = "Need to book a doctor",
    name: str = "Asha Rao",
) -> dict[str, Any]:
    return {
        "object": "whatsapp_business_account",
        "entry": [
            {
                "id": "BIZ1",
                "changes": [
                    {
                        "field": "messages",
                        "value": {
                            "messaging_product": "whatsapp",
                            "contacts": [
                                {"profile": {"name": name}, "wa_id": from_phone}
                            ],
                            "messages": [
                                {
                                    "from": from_phone,
                                    "id": message_id,
                                    "timestamp": "1766000000",
                                    "type": "text",
                                    "text": {"body": body},
                                }
                            ],
                        },
                    }
                ],
            }
        ],
    }


# ---------------------------------------------------------------------------
# Signature verification
# ---------------------------------------------------------------------------


def test_verify_webhook_signature_valid():
    body = b'{"hello":"world"}'
    secret = "my-secret"
    header = _sign(body, secret)
    assert verify_webhook_signature(body, header, secret) is True


def test_verify_webhook_signature_invalid_cases():
    body = b'{"hello":"world"}'
    secret = "my-secret"
    assert verify_webhook_signature(body, None, secret) is False
    assert verify_webhook_signature(body, "", secret) is False
    assert verify_webhook_signature(body, "sha1=abcdef", secret) is False
    assert verify_webhook_signature(body, "sha256=", secret) is False
    assert verify_webhook_signature(body, "sha256=deadbeef", secret) is False
    assert verify_webhook_signature(body, _sign(body, "other-secret"), secret) is False
    assert verify_webhook_signature(body, _sign(body, secret), "") is False


def test_verify_webhook_signature_uppercase_hex():
    body = b'{"ok":true}'
    secret = "s3cr3t"
    header = "sha256=" + hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest().upper()
    assert verify_webhook_signature(body, header, secret) is True


# ---------------------------------------------------------------------------
# Payload parsing
# ---------------------------------------------------------------------------


def test_parse_incoming_messages_text_image_document():
    payload = {
        "entry": [
            {
                "changes": [
                    {
                        "value": {
                            "contacts": [
                                {"wa_id": "919876543210", "profile": {"name": "Asha Rao"}}
                            ],
                            "statuses": [{"id": "wamid.STATUS", "status": "delivered"}],
                            "messages": [
                                {
                                    "id": "wamid.1",
                                    "from": "919876543210",
                                    "type": "text",
                                    "text": {"body": "Hi clinic"},
                                },
                                {
                                    "id": "wamid.2",
                                    "from": "919876543210",
                                    "type": "image",
                                    "image": {
                                        "id": "MEDIA_IMG_1",
                                        "mime_type": "image/jpeg",
                                        "caption": "My prescription photo",
                                    },
                                },
                                {
                                    "id": "wamid.3",
                                    "from": "919876543210",
                                    "type": "document",
                                    "document": {
                                        "id": "MEDIA_DOC_1",
                                        "mime_type": "application/pdf",
                                        "filename": "rx.pdf",
                                    },
                                },
                                {
                                    "id": "wamid.4",
                                    "from": "919876543210",
                                    "type": "sticker",
                                    "sticker": {"id": "STICKER_1"},
                                },
                            ],
                        }
                    }
                ]
            }
        ]
    }

    parsed = parse_incoming_messages(payload)
    assert len(parsed) == 3
    assert parsed[0] == IncomingWhatsAppMessage(
        message_id="wamid.1",
        from_phone="919876543210",
        text="Hi clinic",
        patient_name="Asha Rao",
        message_type="text",
    )
    assert parsed[1] == IncomingWhatsAppMessage(
        message_id="wamid.2",
        from_phone="919876543210",
        text="My prescription photo",
        patient_name="Asha Rao",
        media_id="MEDIA_IMG_1",
        media_mime="image/jpeg",
        message_type="image",
    )
    assert parsed[2] == IncomingWhatsAppMessage(
        message_id="wamid.3",
        from_phone="919876543210",
        text="",
        patient_name="Asha Rao",
        media_id="MEDIA_DOC_1",
        media_mime="application/pdf",
        media_filename="rx.pdf",
        message_type="document",
    )


def test_parse_incoming_messages_empty_or_malformed():
    assert parse_incoming_messages({}) == []
    assert parse_incoming_messages({"entry": None}) == []
    assert parse_incoming_messages({"entry": [{"changes": [{"value": {"statuses": []}}]}]}) == []


# ---------------------------------------------------------------------------
# WhatsAppClient (httpx.MockTransport)
# ---------------------------------------------------------------------------


async def test_whatsapp_client_send_text_message():
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json={"messages": [{"id": "wamid.OUT1"}]})

    client = WhatsAppClient(
        access_token="tok-123",
        phone_number_id="PHONE_42",
        transport=httpx.MockTransport(handler),
    )
    result = await client.send_text_message("919876543210", "Confirmed!")
    assert result["messages"][0]["id"] == "wamid.OUT1"
    assert len(captured) == 1
    req = captured[0]
    assert req.method == "POST"
    assert req.url.path == "/v21.0/PHONE_42/messages"
    assert req.headers["authorization"] == "Bearer tok-123"
    body = json.loads(req.content.decode("utf-8"))
    assert body == {
        "messaging_product": "whatsapp",
        "to": "919876543210",
        "type": "text",
        "text": {"body": "Confirmed!"},
    }


async def test_whatsapp_client_send_text_message_error():
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "Invalid OAuth token"}})

    client = WhatsAppClient(
        access_token="bad",
        phone_number_id="PHONE_42",
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(WhatsAppError, match="401"):
        await client.send_text_message("919876543210", "Hello")


async def test_whatsapp_client_download_media():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer tok-123"
        if request.url.path == "/v21.0/MEDIA_99":
            return httpx.Response(
                200,
                json={
                    "url": "https://lookaside.fbsbx.com/whatsapp_business/attachments/?mid=99",
                    "mime_type": "image/png",
                },
            )
        if request.url.host == "lookaside.fbsbx.com":
            return httpx.Response(200, content=b"\x89PNGfakebytes", headers={"content-type": "image/png"})
        return httpx.Response(404)

    client = WhatsAppClient(
        access_token="tok-123",
        phone_number_id="PHONE_42",
        transport=httpx.MockTransport(handler),
    )
    data, mime = await client.download_media("MEDIA_99")
    assert data == b"\x89PNGfakebytes"
    assert mime == "image/png"


async def test_whatsapp_client_download_media_missing_url():
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"mime_type": "image/jpeg"})

    client = WhatsAppClient(
        access_token="tok-123",
        phone_number_id="PHONE_42",
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(WhatsAppError, match="missing download URL"):
        await client.download_media("MEDIA_NO_URL")


# ---------------------------------------------------------------------------
# FastAPI Webhook endpoints
# ---------------------------------------------------------------------------


def test_webhook_get_verification_success_and_failures(tmp_path: Path):
    settings = _wa_settings(tmp_path)
    app = create_app(settings=settings, agent=_EchoAgent())
    client = TestClient(app)

    ok = client.get(
        "/webhook/whatsapp",
        params={
            "hub.mode": "subscribe",
            "hub.verify_token": "verify-token-xyz",
            "hub.challenge": "123456789",
        },
    )
    assert ok.status_code == 200
    assert ok.text == "123456789"
    assert ok.headers["content-type"].startswith("text/plain")

    bad_token = client.get(
        "/webhook/whatsapp",
        params={
            "hub.mode": "subscribe",
            "hub.verify_token": "wrong",
            "hub.challenge": "123456789",
        },
    )
    assert bad_token.status_code == 403

    bad_mode = client.get(
        "/webhook/whatsapp",
        params={
            "hub.mode": "unsubscribe",
            "hub.verify_token": "verify-token-xyz",
            "hub.challenge": "123456789",
        },
    )
    assert bad_mode.status_code == 403


def test_webhook_post_rejects_bad_or_missing_signature(tmp_path: Path):
    settings = _wa_settings(tmp_path, whatsapp_app_secret="top-secret")
    app = create_app(settings=settings, agent=_EchoAgent())
    client = TestClient(app)

    raw_body = json.dumps(_text_webhook_payload()).encode("utf-8")

    missing = client.post(
        "/webhook/whatsapp",
        content=raw_body,
        headers={"Content-Type": "application/json"},
    )
    assert missing.status_code == 403

    invalid = client.post(
        "/webhook/whatsapp",
        content=raw_body,
        headers={
            "Content-Type": "application/json",
            "X-Hub-Signature-256": "sha256=badhex",
        },
    )
    assert invalid.status_code == 403


def test_webhook_post_processes_text_and_deduplicates(tmp_path: Path):
    sent_messages: list[dict[str, Any]] = []

    def wa_handler(request: httpx.Request) -> httpx.Response:
        sent_messages.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"messages": [{"id": "wamid.OUT"}]})

    wa_client = WhatsAppClient(
        access_token="wa-access-token",
        phone_number_id="1234567890",
        transport=httpx.MockTransport(wa_handler),
    )
    agent = _EchoAgent(reply="We can book your appointment.")
    settings = _wa_settings(tmp_path)
    app = create_app(settings=settings, agent=agent, whatsapp_client=wa_client)
    client = TestClient(app)

    raw_body = json.dumps(_text_webhook_payload(message_id="wamid.DUP1")).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "X-Hub-Signature-256": _sign(raw_body, settings.whatsapp_app_secret),
    }

    r1 = client.post("/webhook/whatsapp", content=raw_body, headers=headers)
    assert r1.status_code == 200
    assert r1.json() == {"status": "accepted"}
    assert len(agent.calls) == 1
    assert len(sent_messages) == 1
    assert sent_messages[0]["to"] == "919876543210"
    assert sent_messages[0]["text"]["body"] == "We can book your appointment."

    # Duplicate delivery with same message_id must not trigger a second reply
    r2 = client.post("/webhook/whatsapp", content=raw_body, headers=headers)
    assert r2.status_code == 200
    assert r2.json() == {"status": "accepted"}
    assert len(agent.calls) == 1
    assert len(sent_messages) == 1


def test_webhook_post_downloads_media_and_attaches_prescription(tmp_path: Path):
    sent_messages: list[dict[str, Any]] = []

    def wa_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/v21.0/MEDIA_RX_1":
            return httpx.Response(
                200,
                json={
                    "url": "https://lookaside.fbsbx.com/rx/1",
                    "mime_type": "application/pdf",
                },
            )
        if request.method == "GET" and request.url.host == "lookaside.fbsbx.com":
            return httpx.Response(
                200,
                content=b"%PDF-1.4 fake prescription content",
                headers={"content-type": "application/pdf"},
            )
        if request.method == "POST" and request.url.path == "/v21.0/1234567890/messages":
            sent_messages.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"messages": [{"id": "wamid.OUT_RX"}]})
        return httpx.Response(404)

    wa_client = WhatsAppClient(
        access_token="wa-access-token",
        phone_number_id="1234567890",
        transport=httpx.MockTransport(wa_handler),
    )
    agent = _EchoAgent(reply="Thanks, I received your prescription.")
    settings = _wa_settings(tmp_path)
    app = create_app(settings=settings, agent=agent, whatsapp_client=wa_client)
    client = TestClient(app)

    payload = {
        "entry": [
            {
                "changes": [
                    {
                        "value": {
                            "contacts": [{"wa_id": "919876543210", "profile": {"name": "Asha"}}],
                            "messages": [
                                {
                                    "id": "wamid.RX1",
                                    "from": "919876543210",
                                    "type": "document",
                                    "document": {
                                        "id": "MEDIA_RX_1",
                                        "mime_type": "application/pdf",
                                        "filename": "rx.pdf",
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        ]
    }
    raw_body = json.dumps(payload).encode("utf-8")
    resp = client.post(
        "/webhook/whatsapp",
        content=raw_body,
        headers={
            "Content-Type": "application/json",
            "X-Hub-Signature-256": _sign(raw_body, settings.whatsapp_app_secret),
        },
    )
    assert resp.status_code == 200
    assert resp.json() == {"status": "accepted"}
    assert len(agent.calls) == 1
    assert agent.calls[0]["has_prescription"] is True
    assert len(sent_messages) == 1
    assert sent_messages[0]["text"]["body"] == "Thanks, I received your prescription."

    # Confirm prescription file was actually persisted
    saved_files = list(Path(settings.prescription_dir).glob("*.pdf"))
    assert len(saved_files) == 1


def test_webhook_post_invalid_json_returns_400(tmp_path: Path):
    settings = _wa_settings(tmp_path, whatsapp_app_secret="")
    app = create_app(settings=settings, agent=_EchoAgent())
    client = TestClient(app)

    resp = client.post(
        "/webhook/whatsapp",
        content=b"{not-valid-json",
        headers={"Content-Type": "application/json"},
    )
    assert resp.status_code == 400
