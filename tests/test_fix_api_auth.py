import hashlib
import hmac
import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import httpx
import pytest

from app.config import Settings
from app.integrations.whatsapp import WhatsAppClient
from app.main import create_app


def _sign(body: bytes, secret: str) -> str:
    digest = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def _make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "app_env": "test",
        "database_path": str(tmp_path / "test.db"),
        "prescription_dir": str(tmp_path / "rx"),
        "allow_mock_integrations": True,
        "admin_username": "admin",
        "admin_password": "test-password-123",
        "admin_password_hash": "",
        "session_secret": "strong-test-session-secret-1234",
        "whatsapp_app_secret": "wa-secret-123",
        "whatsapp_verify_token": "verify-123",
        "whatsapp_access_token": "",
        "whatsapp_phone_number_id": "",
    }
    defaults.update(overrides)
    return Settings(**defaults)


def _login(client: TestClient, password: str = "test-password-123") -> None:
    resp = client.post(
        "/login",
        data={"username": "admin", "password": password},
        follow_redirects=False,
    )
    assert resp.status_code == 303


# ---------------------------------------------------------------------------
# 1. Production startup guards (app/main.py)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_secret",
    [
        "dev-insecure-session-secret-change-me",
        "change-this-to-something-else",
        "short-secret",
    ],
)
def test_prod_startup_rejects_weak_session_secret(tmp_path: Path, bad_secret: str):
    settings = _make_settings(tmp_path, app_env="production", session_secret=bad_secret)
    with pytest.raises(RuntimeError, match="SESSION_SECRET"):
        create_app(settings=settings)


def test_prod_startup_rejects_default_admin_password_without_hash(tmp_path: Path):
    settings = _make_settings(
        tmp_path,
        app_env="prod",
        admin_password="change-me-in-production",
        admin_password_hash="",
    )
    with pytest.raises(RuntimeError, match="ADMIN_PASSWORD"):
        create_app(settings=settings)


def test_prod_startup_allows_default_admin_password_when_hash_is_set(tmp_path: Path):
    from app.config import hash_password

    settings = _make_settings(
        tmp_path,
        app_env="production",
        admin_password="change-me-in-production",
        admin_password_hash=hash_password("real-prod-password"),
    )
    app = create_app(settings=settings)
    assert app is not None


def test_non_prod_startup_allows_defaults(tmp_path: Path):
    settings = _make_settings(
        tmp_path,
        app_env="dev",
        session_secret="dev-insecure-session-secret-change-me",
        admin_password="change-me-in-production",
        admin_password_hash="",
        whatsapp_app_secret="",
    )
    app = create_app(settings=settings)
    assert app is not None


# ---------------------------------------------------------------------------
# 2. WhatsApp webhook fail-closed & rejected media dedup (app/api/whatsapp.py)
# ---------------------------------------------------------------------------


def test_prod_startup_rejects_empty_whatsapp_app_secret(tmp_path: Path):
    settings = _make_settings(
        tmp_path,
        app_env="production",
        whatsapp_app_secret="",
    )
    with pytest.raises(RuntimeError, match="WHATSAPP_APP_SECRET"):
        create_app(settings=settings)


def test_webhook_fails_closed_in_prod_without_app_secret(tmp_path: Path):
    settings = _make_settings(tmp_path, app_env="production", whatsapp_app_secret="initial-secret")
    app = create_app(settings=settings)
    app.state.settings.whatsapp_app_secret = ""
    client = TestClient(app)

    resp = client.post(
        "/webhook/whatsapp",
        content=b'{"entry":[]}',
        headers={"Content-Type": "application/json"},
    )
    assert resp.status_code in (403, 503)


def test_webhook_rejected_media_deduplicates_retries(tmp_path: Path):
    sent: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/v21.0/MEDIA_BAD":
            return httpx.Response(
                200,
                json={"url": "https://lookaside.fbsbx.com/bad", "mime_type": "text/plain"},
            )
        if request.method == "GET" and request.url.host == "lookaside.fbsbx.com":
            return httpx.Response(200, content=b"not an image", headers={"content-type": "text/plain"})
        if request.method == "POST" and request.url.path == "/v21.0/12345/messages":
            sent.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"messages": [{"id": "wamid.ERR1"}]})
        return httpx.Response(404)

    settings = _make_settings(
        tmp_path,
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
                                    "id": "wamid.BAD_RETRY",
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
    headers = {"Content-Type": "application/json", "X-Hub-Signature-256": _sign(raw, "secret-xyz")}

    r1 = client.post("/webhook/whatsapp", content=raw, headers=headers)
    r2 = client.post("/webhook/whatsapp", content=raw, headers=headers)

    assert r1.status_code == 200
    assert r2.status_code == 200
    assert len(sent) == 1
    assert "JPEG, PNG, WEBP" in sent[0]["text"]["body"]

    convs = app.state.services.db.list_conversations()
    assert len(convs) == 1
    msgs = app.state.services.db.list_messages(convs[0]["id"])
    assert len(msgs) == 1
    assert msgs[0]["external_message_id"] == "wamid.BAD_RETRY"
    assert msgs[0]["text"] == "[Unsupported media rejected]"


# ---------------------------------------------------------------------------
# 3. Auth verify_password offloaded to threadpool (app/api/auth.py)
# ---------------------------------------------------------------------------


def test_login_runs_verify_password_in_threadpool(tmp_path: Path, monkeypatch):
    import app.api.auth as auth_mod

    called: list[bool] = []
    real_run_in_threadpool = auth_mod.run_in_threadpool

    async def spy_threadpool(func, *args, **kwargs):
        if func is auth_mod.verify_password:
            called.append(True)
        return await real_run_in_threadpool(func, *args, **kwargs)

    monkeypatch.setattr(auth_mod, "run_in_threadpool", spy_threadpool)

    app = create_app(settings=_make_settings(tmp_path))
    client = TestClient(app)

    bad = client.post("/login", data={"username": "admin", "password": "wrong"})
    assert bad.status_code == 401
    ok = client.post("/login", data={"username": "admin", "password": "test-password-123"}, follow_redirects=False)
    assert ok.status_code == 303
    assert len(called) == 2


# ---------------------------------------------------------------------------
# 4. Simulator chunked upload cap (app/api/simulator.py)
# ---------------------------------------------------------------------------


def test_simulator_upload_caps_read_at_max_bytes_plus_one(tmp_path: Path):
    app = create_app(settings=_make_settings(tmp_path))
    app.state.services.prescriptions.max_bytes = 128
    client = TestClient(app)
    _login(client)

    oversized = b"\x89PNG\r\n\x1a\n" + b"A" * 200
    resp = client.post(
        "/api/simulator/prescription",
        data={"phone": "+919876500099", "notes": "too big"},
        files={"file": ("big.png", oversized, "image/png")},
    )
    assert resp.status_code == 400
    assert "exceeds maximum size" in resp.json()["detail"]
    assert app.state.services.db.list_prescriptions() == []

    # Exactly max_bytes succeeds
    exact = b"\x89PNG\r\n\x1a\n" + b"B" * (128 - 8)
    ok = client.post(
        "/api/simulator/prescription",
        data={"phone": "+919876500099", "notes": "exact fit"},
        files={"file": ("fit.png", exact, "image/png")},
    )
    assert ok.status_code == 200


# ---------------------------------------------------------------------------
# 5. Admin input validation (app/api/admin.py)
# ---------------------------------------------------------------------------


def test_admin_appointment_video_join_url_validation(tmp_path: Path):
    app = create_app(settings=_make_settings(tmp_path))
    appt = app.state.services.clinic.book_in_clinic(
        name="Asha",
        phone="+919876500001",
        scheduled_at="2026-12-21T10:00:00+05:30",
        reason="Checkup",
    )
    client = TestClient(app)
    _login(client)

    for bad_url in [
        "javascript:alert(1)",
        "JAVASCRIPT:alert(1)",
        "data:text/html,<script>alert(1)</script>",
        "ftp://example.com/file",
        "https://",
        "not-a-url",
        "   ",
    ]:
        resp = client.patch(
            f"/api/admin/appointments/{appt['id']}",
            json={"video_join_url": bad_url},
        )
        assert resp.status_code == 400, f"Expected 400 for {bad_url!r}, got {resp.status_code}"

    for good_url in ["", "https://meet.example.com/room", "http://localhost:8000/room", None]:
        resp = client.patch(
            f"/api/admin/appointments/{appt['id']}",
            json={"video_join_url": good_url},
        )
        assert resp.status_code == 200, f"Expected 200 for {good_url!r}, got {resp.status_code}"


@pytest.mark.parametrize(
    "bad_date",
    ["not-a-date", "2026-13-01", "2026-02-30", "20261219", "2026-1-5", "2026-12-19T10:00:00", ""],
)
def test_admin_due_monthly_as_of_date_validation(tmp_path: Path, bad_date: str):
    app = create_app(settings=_make_settings(tmp_path))
    client = TestClient(app)
    _login(client)

    resp = client.get("/api/admin/orders/due-monthly", params={"as_of_date": bad_date})
    assert resp.status_code == 400


def test_admin_due_monthly_valid_date(tmp_path: Path):
    app = create_app(settings=_make_settings(tmp_path))
    client = TestClient(app)
    _login(client)

    resp = client.get("/api/admin/orders/due-monthly", params={"as_of_date": "2026-12-19"})
    assert resp.status_code == 200
    assert resp.json() == {"orders": []}


def test_admin_settings_validation(tmp_path: Path):
    app = create_app(settings=_make_settings(tmp_path))
    client = TestClient(app)
    _login(client)

    unknown = client.put("/api/admin/settings", json={"clinic_hours": "9-5", "evil_key": "x"})
    assert unknown.status_code == 400
    assert "evil_key" in unknown.json()["detail"]
    # Ensure atomic rejection: clinic_hours was not modified
    assert client.get("/api/admin/settings").json()["settings"]["clinic_hours"] != "9-5"

    bad_doctors = client.put("/api/admin/settings", json={"doctors": {"not": "a list"}})
    assert bad_doctors.status_code == 400
    assert "doctors" in bad_doctors.json()["detail"]

    bad_faqs = client.put("/api/admin/settings", json={"faqs": "not a list"})
    assert bad_faqs.status_code == 400
    assert "faqs" in bad_faqs.json()["detail"]

    ok = client.put(
        "/api/admin/settings",
        json={
            "clinic_name": "Updated Clinic",
            "doctors": [{"name": "Dr. A"}],
            "faqs": [{"q": "Q?", "a": "A."}],
        },
    )
    assert ok.status_code == 200
    assert ok.json()["settings"]["clinic_name"] == "Updated Clinic"
