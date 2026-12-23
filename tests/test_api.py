from fastapi.testclient import TestClient

from app.main import create_app


def test_health_and_auth_protection(test_settings):
    app = create_app(settings=test_settings)
    client = TestClient(app)

    assert client.get("/health").json()["status"] == "ok"
    assert client.head("/health").status_code == 200
    assert client.get("/admin", follow_redirects=False).status_code == 303
    assert client.get("/api/admin/appointments").status_code == 401
    assert client.post("/api/simulator/message", json={"phone": "+919800001111", "text": "hi"}).status_code == 401

    bad = client.post("/login", data={"username": "admin", "password": "wrong"})
    assert bad.status_code == 401

    ok = client.post("/login", data={"username": "admin", "password": "test-password-123"}, follow_redirects=False)
    assert ok.status_code == 303
    assert "clinic_session" in ok.cookies


def test_simulator_prescription_chat_and_admin_management_flows(test_settings):
    app = create_app(settings=test_settings)
    client = TestClient(app)

    login = client.post("/login", data={"username": "admin", "password": "test-password-123"}, follow_redirects=False)
    assert login.status_code == 303

    # Upload prescription via simulator
    rx_resp = client.post(
        "/api/simulator/prescription",
        data={"phone": "+919876500001", "notes": "Monthly BP meds"},
        files={"file": ("rx.png", b"\x89PNG\r\n\x1a\nfake", "image/png")},
    )
    assert rx_resp.status_code == 200
    rx_id = rx_resp.json()["prescription"]["id"]

    # Send simulated chat message mentioning video slots
    msg_resp = client.post(
        "/api/simulator/message",
        json={
            "phone": "+919876500001",
            "patient_name": "Meera",
            "text": "I want an online video consultation",
            "prescription_id": rx_id,
        },
    )
    assert msg_resp.status_code == 200
    body = msg_resp.json()
    assert body["status"] == "replied"
    assert "Calendly" in body["reply_text"]
    conv_id = body["conversation_id"]

    # Create direct clinic appointment & monthly order via service container to verify admin APIs
    services = app.state.services
    appt = services.clinic.book_in_clinic(
        name="Meera",
        phone="+919876500001",
        scheduled_at="2026-12-21T10:00:00+05:30",
        reason="BP check",
        prescription_id=rx_id,
    )
    monthly = services.pharmacy.create_monthly_order(
        name="Meera",
        phone="+919876500001",
        items=[{"name": "Amlodipine 5mg", "quantity": "30 tabs"}],
        delivery_mode="delivery",
        delivery_address="12 Park Lane",
        start_date="2026-11-15",
        refill_interval_days=30,
        prescription_id=rx_id,
    )

    # Admin appointments list + patch
    appts = client.get("/api/admin/appointments").json()["appointments"]
    assert len(appts) == 1
    patch_appt = client.patch(
        f"/api/admin/appointments/{appt['id']}",
        json={"status": "completed", "video_join_url": "https://meet.example.com/manual"},
    )
    assert patch_appt.status_code == 200
    assert patch_appt.json()["appointment"]["status"] == "completed"

    # Admin due monthly orders + status update
    due = client.get("/api/admin/orders/due-monthly?as_of_date=2026-12-19").json()["orders"]
    assert [o["id"] for o in due] == [monthly["id"]]
    patch_order = client.patch(f"/api/admin/orders/{monthly['id']}", json={"status": "dispatched"})
    assert patch_order.status_code == 200
    assert patch_order.json()["order"]["status"] == "dispatched"

    # Admin prescription file download
    rx_file = client.get(f"/api/admin/prescriptions/{rx_id}/file")
    assert rx_file.status_code == 200
    assert rx_file.headers["content-type"].startswith("image/png")
    assert rx_file.content.startswith(b"\x89PNG")

    # Admin conversation pause + manual staff reply
    pause = client.post(f"/api/admin/conversations/{conv_id}/pause", json={"ai_paused": True})
    assert pause.status_code == 200
    assert pause.json()["conversation"]["ai_paused"] == 1

    staff_reply = client.post(
        f"/api/admin/conversations/{conv_id}/reply",
        json={"text": "Doctor will join at 10:30 AM."},
    )
    assert staff_reply.status_code == 200
    assert staff_reply.json()["message"]["sender"] == "staff"

    # Admin business settings read/update
    upd = client.put("/api/admin/settings", json={"clinic_hours": "Mon-Sun 8 AM - 9 PM"})
    assert upd.status_code == 200
    assert client.get("/api/admin/settings").json()["settings"]["clinic_hours"] == "Mon-Sun 8 AM - 9 PM"

    # Admin & simulator HTML pages render
    assert client.get("/admin").status_code == 200
    assert client.get("/simulator").status_code == 200
