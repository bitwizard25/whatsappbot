import hashlib
import hmac
import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import httpx

from app.config import Settings
from app.integrations.whatsapp import WhatsAppClient
from app.main import create_app
from app.services.prescriptions import PrescriptionService


def _sign(body: bytes, secret: str) -> str:
    return "sha256=" + hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()


def _login(client: TestClient) -> None:
    resp = client.post(
        "/login",
        data={"username": "admin", "password": "test-password-123"},
        follow_redirects=False,
    )
    assert resp.status_code == 303


def test_admin_staff_reply_delivers_to_whatsapp_and_handles_failure(test_settings):
    sent: list[dict[str, Any]] = []
    should_fail = False

    def handler(request: httpx.Request) -> httpx.Response:
        if should_fail:
            return httpx.Response(500, json={"error": {"message": "Graph API outage"}})
        sent.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"messages": [{"id": "wamid.STAFF1"}]})

    wa_client = WhatsAppClient(
        access_token="tok",
        phone_number_id="PHONE_1",
        transport=httpx.MockTransport(handler),
    )
    app = create_app(settings=test_settings, whatsapp_client=wa_client)
    client = TestClient(app)
    _login(client)

    msg = client.post(
        "/api/simulator/message",
        json={"phone": "+91 98765 43210", "patient_name": "Asha", "text": "What dose should I take?"},
    )
    conv_id = msg.json()["conversation_id"]
    assert app.state.services.db.get_conversation(conv_id)["escalated"] == 1

    # Successful WhatsApp delivery (normalizes leading '+' and spaces)
    ok_reply = client.post(
        f"/api/admin/conversations/{conv_id}/reply",
        json={"text": "Our doctor will call you shortly."},
    )
    assert ok_reply.status_code == 200
    body = ok_reply.json()
    assert body["whatsapp_sent"] is True
    assert body["whatsapp_error"] is None
    assert sent[0]["to"] == "919876543210"
    assert sent[0]["text"]["body"] == "Our doctor will call you shortly."

    # Failure still saves staff reply in DB and returns whatsapp_error
    should_fail = True
    fail_reply = client.post(
        f"/api/admin/conversations/{conv_id}/reply",
        json={"text": "Follow-up message"},
    )
    assert fail_reply.status_code == 200
    fail_body = fail_reply.json()
    assert fail_body["whatsapp_sent"] is False
    assert "500" in fail_body["whatsapp_error"]
    assert fail_body["message"]["sender"] == "staff"

    # Resolve & resume clears escalated and ai_paused
    resolved = client.post(
        f"/api/admin/conversations/{conv_id}/pause",
        json={"ai_paused": False, "escalated": False},
    )
    assert resolved.status_code == 200
    assert resolved.json()["conversation"]["ai_paused"] == 0
    assert resolved.json()["conversation"]["escalated"] == 0


def test_admin_status_validation_prescription_headers_and_simulator_idor(test_settings):
    app = create_app(settings=test_settings)
    client = TestClient(app)
    _login(client)

    rx = client.post(
        "/api/simulator/prescription",
        data={"phone": "+919800001111", "notes": "Owner Rx"},
        files={"file": ("rx.png", b"\x89PNG\r\n\x1a\ncontent", "image/png")},
    )
    assert rx.status_code == 200
    rx_id = rx.json()["prescription"]["id"]

    # Prescriptions list includes patient_phone
    rx_list = client.get("/api/admin/prescriptions").json()["prescriptions"]
    assert rx_list[0]["patient_phone"] == "+919800001111"

    # Safe headers on prescription file response
    rx_file = client.get(f"/api/admin/prescriptions/{rx_id}/file")
    assert rx_file.status_code == 200
    assert rx_file.headers["x-content-type-options"] == "nosniff"
    assert "inline;" in rx_file.headers["content-disposition"]

    # Cross-patient prescription via simulator returns 400 (not 500)
    idor = client.post(
        "/api/simulator/message",
        json={"phone": "+919800002222", "text": "Order this", "prescription_id": rx_id},
    )
    assert idor.status_code == 400

    # Invalid status values rejected with 400
    appt = app.state.services.clinic.book_in_clinic("Owner", "+919800001111", "2026-12-25T10:00", "Checkup")
    order = app.state.services.pharmacy.create_online_order(
        "Owner", "+919800001111", [{"name": "Dolo", "quantity": "1"}], "pickup"
    )
    assert client.patch(f"/api/admin/appointments/{appt['id']}", json={"status": "bogus"}).status_code == 400
    assert client.patch(f"/api/admin/orders/{order['id']}", json={"status": "bogus"}).status_code == 400


def test_prescription_mime_params_and_path_traversal_guard(tmp_path: Path):
    from app.db.connection import init_db
    from app.db.repositories import Database

    db_path = str(tmp_path / "rx.db")
    init_db(db_path)
    db = Database(db_path)
    storage = tmp_path / "prescriptions"
    svc = PrescriptionService(db, storage)

    saved = svc.save_prescription(
        phone="+919800003333",
        filename="rx.jpg",
        content=b"\xff\xd8\xff\xe0fakejpeg",
        mime_type="image/jpeg; charset=utf-8",
    )
    assert saved["mime_type"] == "image/jpeg"

    outside = tmp_path / "secret.txt"
    outside.write_text("top-secret", encoding="utf-8")
    patient = db.upsert_patient("+919800003333")
    evil = db.create_prescription(patient["id"], str(outside), "image/png", "traversal")
    try:
        svc.read_prescription_bytes(evil["id"])
        raise AssertionError("Expected FileNotFoundError for path traversal")
    except FileNotFoundError:
        pass


def test_whatsapp_webhook_rejects_unsupported_media_politely(tmp_path: Path):
    sent: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/v21.0/MEDIA_BAD":
            return httpx.Response(
                200,
                json={"url": "https://lookaside.fbsbx.com/bad", "mime_type": "text/plain"},
            )
        if request.method == "GET" and request.url.host == "lookaside.fbsbx.com":
            return httpx.Response(200, content=b"not an image", headers={"content-type": "text/plain"})
        if request.method == "POST":
            sent.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"messages": [{"id": "wamid.ERR1"}]})
        return httpx.Response(404)

    settings = Settings(
        app_env="test",
        database_path=str(tmp_path / "wa.db"),
        prescription_dir=str(tmp_path / "rx"),
        allow_mock_integrations=True,
        admin_username="admin",
        admin_password="test-password-123",
        session_secret="test-secret",
        whatsapp_app_secret="secret-xyz",
        whatsapp_access_token="tok",
        whatsapp_phone_number_id="12345",
    )
    wa_client = WhatsAppClient("tok", "12345", transport=httpx.MockTransport(handler))
    app = create_app(settings=settings, whatsapp_client=wa_client)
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
                                    "id": "wamid.BAD1",
                                    "from": "919876543210",
                                    "type": "document",
                                    "document": {
                                        "id": "MEDIA_BAD",
                                        "mime_type": "text/plain",
                                        "filename": "notes.txt",
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        ]
    }
    raw = json.dumps(payload).encode("utf-8")
    resp = client.post(
        "/webhook/whatsapp",
        content=raw,
        headers={"Content-Type": "application/json", "X-Hub-Signature-256": _sign(raw, "secret-xyz")},
    )
    assert resp.status_code == 200
    assert len(sent) == 1
    assert "JPEG, PNG, WEBP" in sent[0]["text"]["body"]
    assert app.state.services.db.list_prescriptions() == []


def test_session_cookie_secure_flag_in_production(tmp_path: Path):
    prod_settings = Settings(
        app_env="prod",
        database_path=str(tmp_path / "prod.db"),
        prescription_dir=str(tmp_path / "rx"),
        allow_mock_integrations=True,
        admin_username="admin",
        admin_password="test-password-123",
        session_secret="super-strong-prod-secret",
        whatsapp_app_secret="prod-wa-app-secret",
    )
    app = create_app(settings=prod_settings)
    client = TestClient(app)
    resp = client.post(
        "/login",
        data={"username": "admin", "password": "test-password-123"},
        follow_redirects=False,
    )
    assert resp.status_code == 303
    set_cookie = resp.headers.get("set-cookie", "").lower()
    assert "secure" in set_cookie
    assert "httponly" in set_cookie
