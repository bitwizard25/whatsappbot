from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.agent.adk_agent import build_adk_tools
from app.agent.gemini_agent import LocalDemoAgent
from app.agent.tools import TOOL_SCHEMAS, AgentToolkit, gemini_tools
from app.db.connection import init_db
from app.db.repositories import Database
from app.integrations.calendly import LocalMockCalendlyClient
from app.services.chat import ChatService
from app.services.clinic import ClinicService, ClinicValidationError
from app.services.pharmacy import PharmacyService, PharmacyValidationError
from app.services.prescriptions import PrescriptionService


def _build_stack(test_settings):
    init_db(test_settings.database_path)
    db = Database(test_settings.database_path)
    rx = PrescriptionService(db, Path(test_settings.prescription_dir))
    calendly = LocalMockCalendlyClient()
    clinic = ClinicService(db, calendly, test_settings.calendly_video_event_type_uri)
    pharmacy = PharmacyService(db)
    toolkit = AgentToolkit(db=db, clinic=clinic, pharmacy=pharmacy, prescriptions=rx)
    return db, rx, clinic, pharmacy, calendly, toolkit


# ---------------------------------------------------------------------------
# 1. Prescription existence & cross-patient ownership validation
# ---------------------------------------------------------------------------


async def test_clinic_rejects_missing_and_foreign_prescription_id(test_settings):
    db, rx_svc, clinic, _, calendly, _ = _build_stack(test_settings)
    owner_phone = "+919900000001"
    other_phone = "+919900000002"
    rx = rx_svc.save_prescription(owner_phone, "rx.pdf", b"%PDF-1.4\nowner", "application/pdf")

    slots = await clinic.check_video_slots("2026-12-20", days=1)
    slot_time = slots[0]["start_time"]

    # Non-existent prescription_id
    with pytest.raises(ClinicValidationError, match="not found"):
        clinic.book_in_clinic("Other", other_phone, "2026-12-21T10:00:00+05:30", "Fever", prescription_id=9999)
    with pytest.raises(ClinicValidationError, match="not found"):
        clinic.book_home_visit(
            "Other", other_phone, "2026-12-21T10:00:00+05:30", "12 Main St", "Fever", prescription_id=9999
        )
    with pytest.raises(ClinicValidationError, match="not found"):
        await clinic.book_video_consultation(
            "Other", other_phone, "other@example.com", slot_time, "Fever", prescription_id=9999
        )

    # Foreign patient's prescription_id (IDOR attempt)
    with pytest.raises(ClinicValidationError, match="does not belong"):
        clinic.book_in_clinic("Other", other_phone, "2026-12-21T10:00:00+05:30", "Fever", prescription_id=rx["id"])
    with pytest.raises(ClinicValidationError, match="does not belong"):
        clinic.book_home_visit(
            "Other", other_phone, "2026-12-21T10:00:00+05:30", "12 Main St", "Fever", prescription_id=rx["id"]
        )
    with pytest.raises(ClinicValidationError, match="does not belong"):
        await clinic.book_video_consultation(
            "Other", other_phone, "other@example.com", slot_time, "Fever", prescription_id=rx["id"]
        )

    # Nothing created and no Calendly booking burned
    assert db.list_appointments() == []
    assert db.get_patient_by_phone(other_phone) is None
    assert db.get_prescription(rx["id"])["linked_id"] is None

    # Owner succeeds
    appt = clinic.book_in_clinic("Owner", owner_phone, "2026-12-21T10:00:00+05:30", "Follow-up", prescription_id=rx["id"])
    assert appt["prescription_id"] == rx["id"]
    assert db.get_prescription(rx["id"])["linked_type"] == "appointment"
    assert db.get_prescription(rx["id"])["linked_id"] == appt["id"]


def test_pharmacy_rejects_missing_and_foreign_prescription_id(test_settings):
    db, rx_svc, _, pharmacy, _, _ = _build_stack(test_settings)
    owner_phone = "+919900000011"
    other_phone = "+919900000012"
    rx = rx_svc.save_prescription(owner_phone, "rx.png", b"\x89PNG\r\n\x1a\nowner", "image/png")

    items = [{"name": "Dolo 650", "quantity": "1 strip"}]

    with pytest.raises(PharmacyValidationError, match="not found"):
        pharmacy.create_online_order("Other", other_phone, items, "pickup", prescription_id=8888)
    with pytest.raises(PharmacyValidationError, match="not found"):
        pharmacy.create_monthly_order("Other", other_phone, items, "pickup", prescription_id=8888)

    with pytest.raises(PharmacyValidationError, match="does not belong"):
        pharmacy.create_online_order("Other", other_phone, items, "pickup", prescription_id=rx["id"])
    with pytest.raises(PharmacyValidationError, match="does not belong"):
        pharmacy.create_monthly_order("Other", other_phone, items, "pickup", prescription_id=rx["id"])

    assert db.list_orders() == []
    assert db.get_patient_by_phone(other_phone) is None
    assert db.get_prescription(rx["id"])["linked_id"] is None

    order = pharmacy.create_online_order("Owner", owner_phone, items, "pickup", prescription_id=rx["id"])
    assert order["prescription_id"] == rx["id"]
    assert db.get_prescription(rx["id"])["linked_type"] == "order"
    assert db.get_prescription(rx["id"])["linked_id"] == order["id"]


async def test_chat_service_rejects_missing_and_foreign_prescription_id(test_settings):
    db, rx_svc, _, _, _, toolkit = _build_stack(test_settings)
    owner_phone = "+919900000021"
    other_phone = "+919900000022"
    rx = rx_svc.save_prescription(owner_phone, "rx.pdf", b"%PDF-1.4\nchat", "application/pdf")

    chat = ChatService(db=db, toolkit=toolkit, agent=LocalDemoAgent())

    with pytest.raises(FileNotFoundError, match="not found"):
        await chat.handle_incoming_message(
            phone=other_phone,
            text="Order this",
            external_message_id="missing-rx-1",
            prescription_id=7777,
        )

    with pytest.raises(ValueError, match="does not belong"):
        await chat.handle_incoming_message(
            phone=other_phone,
            text="Order this stolen rx",
            external_message_id="idor-rx-1",
            prescription_id=rx["id"],
        )

    other_patient = db.get_patient_by_phone(other_phone)
    other_conv = db.get_or_create_conversation(other_patient["id"])
    assert db.list_messages(other_conv["id"]) == []

    # Owner succeeds with attachment
    ok = await chat.handle_incoming_message(
        phone=owner_phone,
        text="Here is my prescription",
        external_message_id="owner-rx-1",
        prescription_id=rx["id"],
    )
    assert ok["status"] == "replied"
    assert f"Prescription #{rx['id']}" in ok["reply_text"]


# ---------------------------------------------------------------------------
# 2. escalate_to_staff sets escalated=True AND ai_paused=True
# ---------------------------------------------------------------------------


async def test_escalate_to_staff_pauses_ai_and_stops_subsequent_replies(test_settings):
    db, _, _, _, _, toolkit = _build_stack(test_settings)
    chat = ChatService(db=db, toolkit=toolkit, agent=LocalDemoAgent())

    first = await chat.handle_incoming_message(
        phone="+919900000031",
        text="What dose should I take?",
        external_message_id="esc-turn-1",
    )
    assert first["status"] == "replied"

    conv = db.get_conversation(first["conversation_id"])
    assert conv["escalated"] == 1
    assert conv["ai_paused"] == 1

    # Next message from the same patient must NOT receive an AI reply
    second = await chat.handle_incoming_message(
        phone="+919900000031",
        text="Are you still there?",
        external_message_id="esc-turn-2",
    )
    assert second["status"] == "ai_paused"
    assert second["reply_text"] is None


# ---------------------------------------------------------------------------
# 3. get_my_status & TypeError handling in AgentToolkit.execute
# ---------------------------------------------------------------------------


async def test_get_my_status_isolated_by_patient_phone_in_toolkit_and_adk(test_settings):
    db, _, clinic, pharmacy, _, toolkit = _build_stack(test_settings)

    p1_phone = "+919900000041"
    p2_phone = "+919900000042"
    clinic.book_in_clinic("Alice", p1_phone, "2026-12-21T10:00:00+05:30", "Checkup")
    pharmacy.create_online_order("Alice", p1_phone, [{"name": "Vitamin D", "quantity": "1 box"}], "pickup")
    clinic.book_in_clinic("Bob", p2_phone, "2026-12-22T11:00:00+05:30", "Back pain")
    pharmacy.create_monthly_order("Bob", p2_phone, [{"name": "Telma 40", "quantity": "30 tabs"}], "pickup")

    # Present in TOOL_SCHEMAS and gemini_tools
    assert any(s["name"] == "get_my_status" for s in TOOL_SCHEMAS)
    declared_names = [d.name for d in gemini_tools()[0].function_declarations]
    assert "get_my_status" in declared_names

    # Unknown phone returns empty lists
    assert db.get_patient_status("+910000000000") == {"appointments": [], "orders": []}

    # Toolkit lookup is strictly scoped to Alice
    conv1 = db.get_or_create_conversation(db.get_patient_by_phone(p1_phone)["id"])
    res1 = await toolkit.execute(
        "get_my_status",
        {},
        patient_phone=p1_phone,
        conversation_id=conv1["id"],
    )
    assert res1["ok"] is True
    assert len(res1["appointments"]) == 1
    assert res1["appointments"][0]["patient_phone"] == p1_phone
    assert len(res1["orders"]) == 1
    assert res1["orders"][0]["patient_phone"] == p1_phone

    # ADK tool uses ToolContext.state["patient_phone"]
    adk_tools = {fn.__name__: fn for fn in build_adk_tools(toolkit)}
    assert "get_my_status" in adk_tools
    conv2 = db.get_or_create_conversation(db.get_patient_by_phone(p2_phone)["id"])
    ctx2 = SimpleNamespace(state={"patient_phone": p2_phone, "conversation_id": conv2["id"]})
    adk_res = await adk_tools["get_my_status"](tool_context=ctx2)
    assert adk_res["ok"] is True
    assert [a["reason"] for a in adk_res["appointments"]] == ["Back pain"]
    assert [o["order_type"] for o in adk_res["orders"]] == ["monthly"]


async def test_toolkit_execute_catches_type_error(test_settings):
    db, _, _, _, _, toolkit = _build_stack(test_settings)
    patient = db.upsert_patient("+919900000051", name="Test")
    conv = db.get_or_create_conversation(patient["id"])

    res_days_none = await toolkit.execute(
        "check_video_slots",
        {"start_date": "2026-12-20", "days": None},
        patient_phone=patient["phone"],
        conversation_id=conv["id"],
    )
    assert res_days_none["ok"] is False
    assert res_days_none["error"]

    res_items_int = await toolkit.execute(
        "create_medicine_order",
        {"name": "Test", "items": 123, "delivery_mode": "pickup"},
        patient_phone=patient["phone"],
        conversation_id=conv["id"],
    )
    assert res_items_int["ok"] is False
    assert res_items_int["error"]


# ---------------------------------------------------------------------------
# 4. LocalDemoAgent expanded safety keywords
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Heavy bleeding after a cut",
        "My father is having trouble breathing",
        "She became unconscious suddenly",
        "Which antibiotic should I take?",
        "Can you prescribe something for my cough?",
    ],
)
async def test_local_demo_agent_escalates_expanded_safety_keywords(test_settings, text: str):
    db, _, _, _, _, toolkit = _build_stack(test_settings)
    chat = ChatService(db=db, toolkit=toolkit, agent=LocalDemoAgent())

    res = await chat.handle_incoming_message(
        phone="+919900000061",
        text=text,
        external_message_id=f"kw-{abs(hash(text))}",
    )
    assert res["status"] == "replied"
    conv = db.get_conversation(res["conversation_id"])
    assert conv["escalated"] == 1
    assert conv["ai_paused"] == 1


# ---------------------------------------------------------------------------
# 5. PharmacyService UTC default date math
# ---------------------------------------------------------------------------


def test_pharmacy_default_date_math_uses_utc(test_settings, monkeypatch):
    _, _, _, pharmacy, _, _ = _build_stack(test_settings)
    fixed_utc_now = datetime(2026, 6, 15, 23, 30, 0, tzinfo=timezone.utc)

    class _FakeDatetime:
        @classmethod
        def now(cls, tz=None):
            assert tz is timezone.utc
            return fixed_utc_now

    monkeypatch.setattr("app.services.pharmacy.datetime", _FakeDatetime)

    order = pharmacy.create_monthly_order(
        name="UTC User",
        phone="+919900000071",
        items=[{"name": "Metformin", "quantity": "30 tabs"}],
        delivery_mode="pickup",
        refill_interval_days=30,
    )
    expected_refill = (fixed_utc_now.date() + timedelta(days=30)).isoformat()
    assert order["next_refill_date"] == expected_refill

    # Not due yet on 2026-06-15
    assert pharmacy.list_due_monthly_orders() == []

    # Advance UTC clock to exact refill date
    fixed_utc_now = datetime(2026, 7, 15, 0, 5, 0, tzinfo=timezone.utc)
    due = pharmacy.list_due_monthly_orders()
    assert [o["id"] for o in due] == [order["id"]]
