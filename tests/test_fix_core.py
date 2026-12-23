from __future__ import annotations

import json
from pathlib import Path
import sqlite3
from typing import Any

import httpx
import pytest

from app.agent.tools import AgentToolkit
from app.db.connection import get_connection, init_db
from app.db.repositories import Database
from app.integrations.calendly import (
    CalendlyClient,
    CalendlySlotUnavailableError,
    LocalMockCalendlyClient,
)
from app.integrations.whatsapp import WhatsAppClient, parse_incoming_messages
from app.services.chat import FALLBACK_ERROR_REPLY, ChatService
from app.services.clinic import ClinicService, ClinicValidationError
from app.services.pharmacy import PharmacyService, PharmacyValidationError
from app.services.prescriptions import PrescriptionService, PrescriptionValidationError


# ---------------------------------------------------------------------------
# 1. app/db/connection.py
# ---------------------------------------------------------------------------


def test_connection_sets_busy_timeout_and_init_db_enables_wal(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "wal_test.db"
    init_db(str(db_file))

    conn_check = sqlite3.connect(str(db_file))
    try:
        mode = conn_check.execute("PRAGMA journal_mode").fetchone()[0]
        assert mode.lower() == "wal"
    finally:
        conn_check.close()

    captured_timeout: list[float] = []
    real_connect = sqlite3.connect

    def spy_connect(*args, **kwargs):
        captured_timeout.append(kwargs.get("timeout"))
        return real_connect(*args, **kwargs)

    monkeypatch.setattr("app.db.connection.sqlite3.connect", spy_connect)

    conn = get_connection(str(db_file))
    try:
        assert captured_timeout == [15.0]
        busy = conn.execute("PRAGMA busy_timeout").fetchone()[0]
        assert busy == 5000
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 2. app/db/repositories.py
# ---------------------------------------------------------------------------


def test_add_message_catches_integrity_error_race_on_duplicate_external_id(
    test_settings, monkeypatch
):
    init_db(test_settings.database_path)
    db = Database(test_settings.database_path)
    patient = db.upsert_patient(phone="+919800001001", name="Race User")
    conv = db.get_or_create_conversation(patient["id"])

    first = db.add_message(conv["id"], sender="patient", text="First", external_message_id="wamid.RACE1")
    assert first is not None

    # Simulate a concurrent writer inserting the row between SELECT and INSERT
    class _RacingConn:
        def __init__(self, real_conn: sqlite3.Connection) -> None:
            self._real = real_conn
            self._select_calls = 0

        def execute(self, sql: str, params=()):
            if sql.strip().startswith("SELECT id FROM messages WHERE external_message_id"):
                self._select_calls += 1
                if self._select_calls == 1:
                    # Pretend pre-check SELECT did not see the concurrent row yet
                    return self._real.execute("SELECT id FROM messages WHERE 1 = 0")
            return self._real.execute(sql, params)

        def commit(self) -> None:
            self._real.commit()

        def rollback(self) -> None:
            self._real.rollback()

        def close(self) -> None:
            self._real.close()

    real_get_conn = get_connection
    monkeypatch.setattr(
        "app.db.connection.get_connection",
        lambda db_path: _RacingConn(real_get_conn(db_path)),
    )

    dup = db.add_message(conv["id"], sender="patient", text="Dup", external_message_id="wamid.RACE1")
    assert dup is None
    assert len(db.list_messages(conv["id"])) == 1


def test_set_conversation_state_clears_escalation_reason_when_resolved(test_settings):
    init_db(test_settings.database_path)
    db = Database(test_settings.database_path)
    patient = db.upsert_patient(phone="+919800001002", name="Esc User")
    conv = db.get_or_create_conversation(patient["id"])

    escalated = db.set_conversation_state(
        conv["id"],
        ai_paused=True,
        escalated=True,
        escalation_reason="Urgent symptoms",
    )
    assert escalated["escalated"] == 1
    assert escalated["escalation_reason"] == "Urgent symptoms"

    # Updating only ai_paused keeps escalation_reason intact
    still_esc = db.set_conversation_state(conv["id"], ai_paused=False)
    assert still_esc["escalated"] == 1
    assert still_esc["escalation_reason"] == "Urgent symptoms"

    # Resolving escalation with no reason clears escalation_reason to NULL
    resolved = db.set_conversation_state(conv["id"], escalated=False)
    assert resolved["escalated"] == 0
    assert resolved["escalation_reason"] is None

    # Resolving escalation with an explicit reason preserves the explicit reason
    resolved_with_note = db.set_conversation_state(
        conv["id"], escalated=False, escalation_reason="Handled by Dr. Nair"
    )
    assert resolved_with_note["escalated"] == 0
    assert resolved_with_note["escalation_reason"] == "Handled by Dr. Nair"


# ---------------------------------------------------------------------------
# 3. app/services/prescriptions.py
# ---------------------------------------------------------------------------


def test_prescription_strips_phone_and_validates_magic_bytes(test_settings):
    init_db(test_settings.database_path)
    db = Database(test_settings.database_path)
    svc = PrescriptionService(db, Path(test_settings.prescription_dir))

    # Phone whitespace is stripped
    saved = svc.save_prescription(
        phone="  +919800002001  ",
        filename="rx.webp",
        content=b"RIFF\x00\x00\x00\x00WEBPvp8x",
        mime_type="image/webp",
    )
    patient = db.get_patient_by_phone("+919800002001")
    assert patient is not None
    assert saved["patient_id"] == patient["id"]

    # Valid JPEG, PNG, PDF succeed
    assert svc.save_prescription("+919800002001", "a.jpg", b"\xff\xd8\xff\xe0jpg", "image/jpeg")["id"] > 0
    assert svc.save_prescription("+919800002001", "b.png", b"\x89PNG\r\n\x1a\npng", "image/png")["id"] > 0
    assert svc.save_prescription("+919800002001", "c.pdf", b"%PDF-1.4\nbody", "application/pdf")["id"] > 0

    # Spoofed/mismatched magic bytes rejected
    for mime, bad_bytes in [
        ("image/jpeg", b"\x89PNG\r\n\x1a\nfake"),
        ("image/png", b"<html>not png</html>"),
        ("image/webp", b"RIFF\x00\x00\x00\x00WAVEdata"),
        ("image/webp", b"RIFFshort"),
        ("application/pdf", b"not a pdf file"),
    ]:
        with pytest.raises(PrescriptionValidationError, match="does not match"):
            svc.save_prescription("+919800002001", "bad.bin", bad_bytes, mime)


# ---------------------------------------------------------------------------
# 4. app/services/chat.py
# ---------------------------------------------------------------------------


async def test_chat_service_escalates_on_agent_error_and_records_prescription_marker(test_settings):
    init_db(test_settings.database_path)
    db = Database(test_settings.database_path)
    rx_svc = PrescriptionService(db, Path(test_settings.prescription_dir))
    clinic = ClinicService(db, LocalMockCalendlyClient(), test_settings.calendly_video_event_type_uri)
    pharmacy = PharmacyService(db)
    toolkit = AgentToolkit(db=db, clinic=clinic, pharmacy=pharmacy, prescriptions=rx_svc)

    rx = rx_svc.save_prescription("+919800003001", "rx.pdf", b"%PDF-1.4\ncontent", "application/pdf")

    class BrokenAgent:
        async def generate_reply(self, **kwargs):
            raise RuntimeError("Upstream AI outage")

    chat = ChatService(db=db, toolkit=toolkit, agent=BrokenAgent())
    res = await chat.handle_incoming_message(
        phone="+919800003001",
        text="Please order this",
        external_message_id="chat-fix-1",
        prescription_id=rx["id"],
    )
    assert res["status"] == "replied"
    assert res["reply_text"] == FALLBACK_ERROR_REPLY

    conv = db.get_conversation(res["conversation_id"])
    assert conv["escalated"] == 1
    assert conv["escalation_reason"] == "AI processing error"

    msgs = db.list_messages(res["conversation_id"])
    assert msgs[0]["text"] == f"Please order this [prescription_id={rx['id']}]"

    # Marker is not duplicated if already present in incoming text
    res2 = await chat.handle_incoming_message(
        phone="+919800003001",
        text=f"Resending [prescription_id={rx['id']}]",
        external_message_id="chat-fix-2",
        prescription_id=rx["id"],
    )
    msgs2 = db.list_messages(res2["conversation_id"])
    patient_msg2 = [m for m in msgs2 if m["external_message_id"] == "chat-fix-2"][0]
    assert patient_msg2["text"] == f"Resending [prescription_id={rx['id']}]"

    # Empty caption still gets the marker without leading whitespace
    res3 = await chat.handle_incoming_message(
        phone="+919800003001",
        text="   ",
        external_message_id="chat-fix-3",
        prescription_id=rx["id"],
    )
    msgs3 = db.list_messages(res3["conversation_id"])
    patient_msg3 = [m for m in msgs3 if m["external_message_id"] == "chat-fix-3"][0]
    assert patient_msg3["text"] == f"[prescription_id={rx['id']}]"


# ---------------------------------------------------------------------------
# 5. app/services/clinic.py
# ---------------------------------------------------------------------------


async def test_clinic_email_validation_utc_conversion_and_compensating_cancel(test_settings):
    init_db(test_settings.database_path)
    db = Database(test_settings.database_path)

    captured_slots: list[tuple[str, str]] = []
    cancelled: list[tuple[str, str]] = []

    class RecordingCalendly(LocalMockCalendlyClient):
        async def list_available_slots(self, event_type_uri: str, start_time: str, end_time: str):
            captured_slots.append((start_time, end_time))
            return await super().list_available_slots(event_type_uri, start_time, end_time)

        async def cancel_event(self, event_uri: str, reason: str = "") -> None:
            cancelled.append((event_uri, reason))

    clinic = ClinicService(
        db=db,
        calendly=RecordingCalendly(),
        default_video_event_type_uri="https://api.calendly.com/event_types/EV1",
    )

    # Non-UTC aware datetime is converted to UTC before replacing +00:00 with Z
    await clinic.check_video_slots("2099-12-20T15:30:00+05:30", days=1)
    assert captured_slots[0][0] == "2099-12-20T10:00:00Z"
    assert captured_slots[0][1] == "2099-12-21T10:00:00Z"

    # Weak emails rejected
    for bad_email in ("@", "a@", "@b.com", "user@domain", "bad email@example.com", "user@example.c"):
        with pytest.raises(ClinicValidationError, match="email"):
            await clinic.book_video_consultation(
                name="Asha",
                phone="+919800004001",
                email=bad_email,
                start_time="2099-12-20T10:00:00Z",
                reason="Follow-up",
            )

    # DB failure after Calendly booking triggers compensating cancel_event
    def boom(**kwargs):
        raise RuntimeError("SQLite disk full")

    db.create_appointment = boom  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="SQLite disk full"):
        await clinic.book_video_consultation(
            name="Asha",
            phone="+919800004001",
            email="asha@example.com",
            start_time="2099-12-20T10:00:00Z",
            reason="Follow-up",
        )
    assert len(cancelled) == 1
    assert cancelled[0][0].startswith("https://api.calendly.com/scheduled_events/MOCK_")
    assert cancelled[0][1] == "Booking save failed"


# ---------------------------------------------------------------------------
# 6. app/services/pharmacy.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_items",
    [
        "Paracetamol",
        {"name": "Dolo", "quantity": "1"},
        [{}],
        ["Paracetamol"],
        [{"name": "", "quantity": "1 strip"}],
        [{"name": "   ", "quantity": "1 strip"}],
        [{"name": 123, "quantity": "1 strip"}],
        [{"name": "Dolo 650", "quantity": ""}],
        [{"name": "Dolo 650", "quantity": "   "}],
        [{"name": "Dolo 650", "quantity": None}],
        [{"name": "Dolo 650", "quantity": True}],
    ],
)
def test_pharmacy_validates_items_structure(test_settings, bad_items: Any):
    init_db(test_settings.database_path)
    db = Database(test_settings.database_path)
    pharmacy = PharmacyService(db=db)

    with pytest.raises(PharmacyValidationError):
        pharmacy.create_online_order(
            name="Neha",
            phone="+919800005001",
            items=bad_items,
            delivery_mode="pickup",
        )


def test_pharmacy_accepts_valid_numeric_or_string_quantity(test_settings):
    init_db(test_settings.database_path)
    db = Database(test_settings.database_path)
    pharmacy = PharmacyService(db=db)

    order = pharmacy.create_online_order(
        name="Neha",
        phone="+919800005002",
        items=[{"name": "Dolo 650", "quantity": "1 strip"}, {"name": "ORS", "quantity": 2}],
        delivery_mode="pickup",
    )
    assert len(order["items"]) == 2


# ---------------------------------------------------------------------------
# 7. app/integrations/whatsapp.py
# ---------------------------------------------------------------------------


def test_whatsapp_parse_incoming_handles_null_caption():
    payload = {
        "entry": [
            {
                "changes": [
                    {
                        "value": {
                            "messages": [
                                {
                                    "id": "wamid.IMG1",
                                    "from": "919876543210",
                                    "type": "image",
                                    "image": {"id": "M1", "mime_type": "image/jpeg", "caption": None},
                                },
                                {
                                    "id": "wamid.DOC1",
                                    "from": "919876543210",
                                    "type": "document",
                                    "document": {
                                        "id": "M2",
                                        "mime_type": "application/pdf",
                                        "filename": "rx.pdf",
                                        "caption": None,
                                    },
                                },
                            ]
                        }
                    }
                ]
            }
        ]
    }
    parsed = parse_incoming_messages(payload)
    assert [m.text for m in parsed] == ["", ""]


async def test_whatsapp_send_text_message_chunks_over_4096_preferring_newlines():
    sent_bodies: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent_bodies.append(json.loads(request.content.decode("utf-8"))["text"]["body"])
        return httpx.Response(200, json={"messages": [{"id": f"wamid.{len(sent_bodies)}"}]})

    client = WhatsAppClient(
        access_token="tok",
        phone_number_id="PHONE_1",
        transport=httpx.MockTransport(handler),
    )

    # Newline boundary chunking
    part1 = "A" * 3000
    part2 = "B" * 2000
    await client.send_text_message("919876543210", f"{part1}\n{part2}")
    assert sent_bodies == [part1, part2]
    assert all(len(b) <= 4096 for b in sent_bodies)

    # Hard split when no newline exists
    sent_bodies.clear()
    long_line = "X" * 9000
    await client.send_text_message("919876543210", long_line)
    assert [len(b) for b in sent_bodies] == [4096, 4096, 808]
    assert "".join(sent_bodies) == long_line


# ---------------------------------------------------------------------------
# 8. app/integrations/calendly.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("status_code", [400, 409, 422])
async def test_calendly_handles_non_json_error_bodies(status_code: int):
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code,
            content=b"<html>Gateway error</html>",
            headers={"content-type": "text/html"},
        )

    client = CalendlyClient(api_token="test-token", transport=httpx.MockTransport(handler))
    with pytest.raises(CalendlySlotUnavailableError, match="Gateway error"):
        await client.create_invitee_booking(
            event_type_uri="https://api.calendly.com/event_types/EV1",
            start_time="2099-12-20T05:00:00Z",
            name="Asha Rao",
            email="asha@example.com",
            phone="+919876543210",
            reason="Fever check",
        )
