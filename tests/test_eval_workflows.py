from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import httpx
import pytest

from app.agent.tools import AgentToolkit
from app.db.connection import init_db
from app.db.repositories import Database
from app.integrations.calendly import (
    CalendlyClient,
    CalendlyError,
    CalendlySlotUnavailableError,
    LocalMockCalendlyClient,
)
from app.main import create_app
from app.services.clinic import ClinicService, ClinicValidationError
from app.services.pharmacy import PharmacyService, PharmacyValidationError
from app.services.prescriptions import PrescriptionService


def _make_fixed_datetime(fixed_now: datetime):
    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            if tz is None:
                return fixed_now.replace(tzinfo=None)
            return fixed_now.astimezone(tz)

    return FixedDateTime


def _make_fixed_date(fixed_today: date):
    class FixedDate(date):
        @classmethod
        def today(cls):
            return fixed_today

    return FixedDate


def _build_clinic_stack(
    tmp_path: Path,
    calendly_client: Any | None = None,
    default_uri: str = "https://api.calendly.com/event_types/EV_DEFAULT",
) -> tuple[Database, PrescriptionService, ClinicService, PharmacyService, AgentToolkit]:
    db_path = str(tmp_path / "workflows.db")
    init_db(db_path)
    db = Database(db_path)
    rx_svc = PrescriptionService(db, tmp_path / "rx")
    calendly = calendly_client or LocalMockCalendlyClient()
    clinic = ClinicService(
        db=db,
        calendly=calendly,
        default_video_event_type_uri=default_uri,
        timezone_name="Asia/Kolkata",
    )
    pharmacy = PharmacyService(db=db)
    toolkit = AgentToolkit(db=db, clinic=clinic, pharmacy=pharmacy, prescriptions=rx_svc)
    return db, rx_svc, clinic, pharmacy, toolkit


# ---------------------------------------------------------------------------
# 1. Clinic Appointment Modes (In-Clinic, Home Visit, Calendly Video)
# ---------------------------------------------------------------------------


def test_clinic_in_clinic_booking_validation_trimming_and_rx_link(tmp_path: Path):
    db, rx_svc, clinic, _, _ = _build_clinic_stack(tmp_path)
    rx = rx_svc.save_prescription("+919811110001", "visit.png", b"\x89PNG\r\n\x1a\nimg", "image/png")

    appt = clinic.book_in_clinic(
        name="  Rohan Verma  ",
        phone="  +919811110001  ",
        scheduled_at="  2026-12-22T10:30:00+05:30  ",
        reason="  Annual physical  ",
        doctor_name="  Dr. Meera Nair  ",
        prescription_id=rx["id"],
    )

    assert appt["appointment_type"] == "in_clinic"
    assert appt["status"] == "confirmed"
    assert appt["doctor_name"] == "Dr. Meera Nair"
    assert appt["scheduled_at"] == "2026-12-22T10:30:00+05:30"
    assert appt["reason"] == "Annual physical"
    assert appt["prescription_id"] == rx["id"]

    patient = db.get_patient_by_phone("+919811110001")
    assert patient is not None
    assert patient["name"] == "Rohan Verma"

    linked_rx = db.get_prescription(rx["id"])
    assert linked_rx is not None
    assert linked_rx["linked_type"] == "appointment"
    assert linked_rx["linked_id"] == appt["id"]

    # Optional doctor_name omitted
    appt_no_doc = clinic.book_in_clinic(
        name="Rohan Verma",
        phone="+919811110001",
        scheduled_at="2026-12-23T11:00:00+05:30",
        reason="Follow-up",
    )
    assert appt_no_doc["doctor_name"] is None
    assert appt_no_doc["status"] == "confirmed"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": "   ", "phone": "+919811110001", "scheduled_at": "2026-12-22T10:00", "reason": "Checkup"},
        {"name": "Asha", "phone": "  ", "scheduled_at": "2026-12-22T10:00", "reason": "Checkup"},
        {"name": "Asha", "phone": "+919811110001", "scheduled_at": "", "reason": "Checkup"},
        {"name": "Asha", "phone": "+919811110001", "scheduled_at": "2026-12-22T10:00", "reason": "   "},
    ],
)
def test_clinic_in_clinic_rejects_blank_required_fields(tmp_path: Path, kwargs: dict[str, str]):
    _, _, clinic, _, _ = _build_clinic_stack(tmp_path)
    with pytest.raises(ClinicValidationError, match="required"):
        clinic.book_in_clinic(**kwargs)


def test_clinic_home_visit_address_landmark_and_pending_status(tmp_path: Path):
    db, rx_svc, clinic, _, _ = _build_clinic_stack(tmp_path)
    rx = rx_svc.save_prescription("+919822220002", "home.pdf", b"%PDF-1.4\nbody", "application/pdf")

    visit_with_landmark = clinic.book_home_visit(
        name="  Sita Menon  ",
        phone="+919822220002",
        scheduled_at="2026-12-22T16:00:00+05:30",
        address="  22 Lotus Enclave, Indiranagar  ",
        landmark="  Opposite Metro Pillar 48  ",
        reason="  Post-op dressing  ",
        prescription_id=rx["id"],
    )
    assert visit_with_landmark["appointment_type"] == "home_visit"
    assert visit_with_landmark["status"] == "pending"
    assert visit_with_landmark["address"] == "22 Lotus Enclave, Indiranagar"
    assert visit_with_landmark["landmark"] == "Opposite Metro Pillar 48"
    assert db.get_prescription(rx["id"])["linked_id"] == visit_with_landmark["id"]

    patient = db.get_patient_by_phone("+919822220002")
    assert patient is not None
    assert patient["default_address"] == "22 Lotus Enclave, Indiranagar"

    visit_without_landmark = clinic.book_home_visit(
        name="Sita Menon",
        phone="+919822220002",
        scheduled_at="2026-12-24T17:00:00+05:30",
        address="22 Lotus Enclave, Indiranagar",
        landmark=None,
        reason="BP monitoring",
    )
    assert visit_without_landmark["landmark"] is None

    visit_blank_landmark = clinic.book_home_visit(
        name="Sita Menon",
        phone="+919822220002",
        scheduled_at="2026-12-24T18:00:00+05:30",
        address="22 Lotus Enclave, Indiranagar",
        landmark="   ",
        reason="Follow-up",
    )
    assert visit_blank_landmark["landmark"] == ""


@pytest.mark.parametrize(
    ("kwargs", "error_fragment"),
    [
        (
            {
                "name": "Sita",
                "phone": "+919822220002",
                "scheduled_at": "2026-12-22T16:00",
                "address": "   ",
                "reason": "Fever",
            },
            "address",
        ),
        (
            {
                "name": "  ",
                "phone": "+919822220002",
                "scheduled_at": "2026-12-22T16:00",
                "address": "22 Lotus Enclave",
                "reason": "Fever",
            },
            "required",
        ),
        (
            {
                "name": "Sita",
                "phone": "",
                "scheduled_at": "2026-12-22T16:00",
                "address": "22 Lotus Enclave",
                "reason": "Fever",
            },
            "required",
        ),
        (
            {
                "name": "Sita",
                "phone": "+919822220002",
                "scheduled_at": "2026-12-22T16:00",
                "address": "22 Lotus Enclave",
                "reason": "  ",
            },
            "required",
        ),
    ],
)
def test_clinic_home_visit_validation_errors(tmp_path: Path, kwargs: dict[str, str], error_fragment: str):
    _, _, clinic, _, _ = _build_clinic_stack(tmp_path)
    with pytest.raises(ClinicValidationError, match=error_fragment):
        clinic.book_home_visit(**kwargs)


async def test_calendly_slot_lookup_clamping_filtering_and_settings_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    fixed_now = datetime(2026, 12, 19, 9, 0, 0, tzinfo=timezone.utc)
    monkeypatch.setattr("app.services.clinic.datetime", _make_fixed_datetime(fixed_now))

    captured_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        if request.url.path == "/event_type_available_times":
            return httpx.Response(
                200,
                json={
                    "collection": [
                        {
                            "status": "available",
                            "invitees_remaining": 1,
                            "start_time": "2026-12-19T10:00:00Z",
                            "scheduling_url": "https://calendly.com/clinic/slot-1",
                        },
                        {
                            "status": "reserved",
                            "invitees_remaining": 0,
                            "start_time": "2026-12-19T10:30:00Z",
                            "scheduling_url": "https://calendly.com/clinic/slot-reserved",
                        },
                        {
                            "invitees_remaining": 2,
                            "start_time": "2026-12-19T11:00:00Z",
                        },
                    ]
                },
            )
        return httpx.Response(404)

    calendly = CalendlyClient(api_token="cal-secret", transport=httpx.MockTransport(handler))
    db, _, clinic, _, _ = _build_clinic_stack(
        tmp_path,
        calendly_client=calendly,
        default_uri="https://api.calendly.com/event_types/EV_DEFAULT",
    )

    # Past date is clamped to now + 5m, and days=0 is clamped to 1 day
    slots = await clinic.check_video_slots("2026-12-01", days=0)
    assert [s["start_time"] for s in slots] == [
        "2026-12-19T10:00:00Z",
        "2026-12-19T11:00:00Z",
    ]
    req1 = captured_requests[0]
    assert req1.url.params["event_type"] == "https://api.calendly.com/event_types/EV_DEFAULT"
    assert req1.url.params["start_time"] == "2026-12-19T09:05:00Z"
    assert req1.url.params["end_time"] == "2026-12-20T09:05:00Z"

    # Settings override takes precedence and days=20 clamps to 7 days
    db.update_setting("calendly_video_event_type_uri", "  https://api.calendly.com/event_types/EV_OVERRIDE  ")
    await clinic.check_video_slots("2026-12-20T08:00:00", days=20)
    req2 = captured_requests[1]
    assert req2.url.params["event_type"] == "https://api.calendly.com/event_types/EV_OVERRIDE"
    assert req2.url.params["start_time"] == "2026-12-20T08:00:00Z"
    assert req2.url.params["end_time"] == "2026-12-27T08:00:00Z"


async def test_calendly_error_when_unconfigured_or_slot_lookup_fails(tmp_path: Path):
    def failing_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="Calendly temporarily unavailable")

    calendly = CalendlyClient(api_token="cal-secret", transport=httpx.MockTransport(failing_handler))
    _, _, unconfigured_clinic, _, _ = _build_clinic_stack(
        tmp_path / "unconfigured", calendly_client=calendly, default_uri=""
    )
    with pytest.raises(CalendlyError, match="not configured"):
        await unconfigured_clinic.check_video_slots("2026-12-20", days=1)

    _, _, failing_clinic, _, _ = _build_clinic_stack(
        tmp_path / "failing",
        calendly_client=calendly,
        default_uri="https://api.calendly.com/event_types/EV1",
    )
    with pytest.raises(CalendlyError, match="503"):
        await failing_clinic.check_video_slots("2099-01-01", days=1)


async def test_calendly_video_booking_fallback_scheduled_event_join_url_lookup(tmp_path: Path):
    requests_seen: list[tuple[str, str]] = []
    invitee_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests_seen.append((request.method, request.url.path))
        if request.method == "POST" and request.url.path == "/invitees":
            payload = json.loads(request.content.decode("utf-8"))
            invitee_payloads.append(payload)
            # Omit join_url on invitee response so CalendlyClient must query /scheduled_events/{uuid}
            return httpx.Response(
                201,
                json={
                    "resource": {
                        "uri": "https://api.calendly.com/scheduled_events/SE_FB_901/invitees/INV_1",
                        "event": "https://api.calendly.com/scheduled_events/SE_FB_901/",
                        "reschedule_url": "https://calendly.com/reschedulings/INV_1",
                        "cancel_url": "https://calendly.com/cancellations/INV_1",
                        "location": None,
                    }
                },
            )
        if request.method == "GET" and request.url.path == "/scheduled_events/SE_FB_901":
            return httpx.Response(
                200,
                json={
                    "resource": {
                        "uri": "https://api.calendly.com/scheduled_events/SE_FB_901",
                        "location": {
                            "type": "zoom",
                            "join_url": "https://zoom.us/j/9012345678",
                        },
                    }
                },
            )
        return httpx.Response(404)

    calendly = CalendlyClient(api_token="cal-secret", transport=httpx.MockTransport(handler))
    db, rx_svc, clinic, _, _ = _build_clinic_stack(tmp_path, calendly_client=calendly)
    rx = rx_svc.save_prescription("+919833330003", "labs.webp", b"RIFFxxxxWEBP", "image/webp")

    appt = await clinic.book_video_consultation(
        name="  Ananya Rao  ",
        phone="+919833330003",
        email="ananya@example.com",
        start_time="2026-12-25T10:00:00Z",
        reason="Thyroid panel review",
        prescription_id=rx["id"],
    )

    assert requests_seen == [
        ("POST", "/invitees"),
        ("GET", "/scheduled_events/SE_FB_901"),
    ]
    assert invitee_payloads[0]["invitee"]["first_name"] == "Ananya"
    assert invitee_payloads[0]["invitee"]["last_name"] == "Rao"
    assert invitee_payloads[0]["invitee"]["timezone"] == "Asia/Kolkata"
    assert invitee_payloads[0]["invitee"]["text_reminder_number"] == "+919833330003"
    assert invitee_payloads[0]["questions_and_answers"][0]["answer"] == "Thyroid panel review"

    assert appt["appointment_type"] == "video"
    assert appt["status"] == "confirmed"
    assert appt["video_join_url"] == "https://zoom.us/j/9012345678"
    assert appt["calendly_event_uri"] == "https://api.calendly.com/scheduled_events/SE_FB_901/"
    assert appt["calendly_invitee_uri"] == "https://api.calendly.com/scheduled_events/SE_FB_901/invitees/INV_1"
    assert appt["reschedule_url"] == "https://calendly.com/reschedulings/INV_1"

    patient = db.get_patient_by_phone("+919833330003")
    assert patient is not None
    assert patient["email"] == "ananya@example.com"
    assert db.get_prescription(rx["id"])["linked_id"] == appt["id"]


async def test_calendly_fallback_scheduled_event_non_200_gracefully_returns_empty_join_url(tmp_path: Path):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/invitees":
            return httpx.Response(
                201,
                json={
                    "resource": {
                        "uri": "https://api.calendly.com/scheduled_events/SE_404/invitees/INV_2",
                        "event": "https://api.calendly.com/scheduled_events/SE_404",
                        "location": {},
                    }
                },
            )
        if request.method == "GET" and request.url.path == "/scheduled_events/SE_404":
            return httpx.Response(404, json={"message": "Not found"})
        return httpx.Response(500)

    calendly = CalendlyClient(api_token="cal-secret", transport=httpx.MockTransport(handler))
    _, _, clinic, _, _ = _build_clinic_stack(tmp_path, calendly_client=calendly)
    appt = await clinic.book_video_consultation(
        name="Vikram",
        phone="+919844440004",
        email="vikram@example.com",
        start_time="2026-12-25T11:00:00Z",
        reason="General consult",
    )
    assert appt["video_join_url"] == ""
    assert appt["status"] == "confirmed"


@pytest.mark.parametrize(
    ("status_code", "response_kwargs", "expected_msg"),
    [
        (400, {"json": {"message": "Invalid start_time parameter"}}, "Invalid start_time"),
        (409, {"json": {"message": "Slot already taken"}}, "Slot already taken"),
        (422, {"json": {"message": "Unprocessable slot entity"}}, "Unprocessable slot"),
        (409, {"content": b""}, "Slot unavailable"),
    ],
)
async def test_calendly_400_409_422_conflicts_raise_slot_unavailable_without_db_write(
    tmp_path: Path,
    status_code: int,
    response_kwargs: dict[str, Any],
    expected_msg: str,
):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/invitees":
            return httpx.Response(status_code, **response_kwargs)
        return httpx.Response(200)

    calendly = CalendlyClient(api_token="cal-secret", transport=httpx.MockTransport(handler))
    db, _, clinic, _, _ = _build_clinic_stack(tmp_path, calendly_client=calendly)

    with pytest.raises(CalendlySlotUnavailableError, match=expected_msg):
        await clinic.book_video_consultation(
            name="Nisha",
            phone="+919855550005",
            email="nisha@example.com",
            start_time="2026-12-26T10:00:00Z",
            reason="Consult",
        )

    assert db.list_appointments() == []
    assert db.get_patient_by_phone("+919855550005") is None


async def test_calendly_conflict_recovery_workflow_via_toolkit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    fixed_now = datetime(2026, 12, 19, 8, 0, 0, tzinfo=timezone.utc)
    monkeypatch.setattr("app.services.clinic.datetime", _make_fixed_datetime(fixed_now))

    attempt = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/event_type_available_times":
            attempt["count"] += 1
            if attempt["count"] == 1:
                return httpx.Response(
                    200,
                    json={
                        "collection": [
                            {"status": "available", "start_time": "2026-12-20T10:00:00Z"},
                            {"status": "available", "start_time": "2026-12-20T11:00:00Z"},
                        ]
                    },
                )
            return httpx.Response(
                200,
                json={
                    "collection": [
                        {"status": "available", "start_time": "2026-12-20T11:00:00Z"},
                    ]
                },
            )
        if request.method == "POST" and request.url.path == "/invitees":
            payload = json.loads(request.content.decode("utf-8"))
            if payload["start_time"] == "2026-12-20T10:00:00Z":
                return httpx.Response(409, json={"message": "Slot 10:00Z was just booked"})
            return httpx.Response(
                201,
                json={
                    "resource": {
                        "uri": "https://api.calendly.com/scheduled_events/SE_REC/invitees/INV_REC",
                        "event": "https://api.calendly.com/scheduled_events/SE_REC",
                        "location": {"join_url": "https://meet.google.com/rec-over-y01"},
                    }
                },
            )
        return httpx.Response(404)

    calendly = CalendlyClient(api_token="cal-secret", transport=httpx.MockTransport(handler))
    db, _, _, _, toolkit = _build_clinic_stack(tmp_path, calendly_client=calendly)
    patient = db.upsert_patient("+919866660006", name="Deepak")
    conv = db.get_or_create_conversation(patient["id"])

    # 1. Check initial slots
    slots_res = await toolkit.execute(
        "check_video_slots",
        {"start_date": "2026-12-20", "days": 1},
        patient_phone=patient["phone"],
        conversation_id=conv["id"],
    )
    assert slots_res["ok"] is True
    first_slot = slots_res["slots"][0]["start_time"]

    # 2. Attempt booking first slot -> 409 conflict handled cleanly by toolkit
    conflict_res = await toolkit.execute(
        "book_video_consultation",
        {
            "name": "Deepak",
            "email": "deepak@example.com",
            "start_time": first_slot,
            "reason": "Skin rash",
        },
        patient_phone=patient["phone"],
        conversation_id=conv["id"],
    )
    assert conflict_res["ok"] is False
    assert "just booked" in conflict_res["error"]
    assert db.list_appointments() == []

    # 3. Re-check slots and book the remaining open slot
    refreshed = await toolkit.execute(
        "check_video_slots",
        {"start_date": "2026-12-20", "days": 1},
        patient_phone=patient["phone"],
        conversation_id=conv["id"],
    )
    alt_slot = refreshed["slots"][0]["start_time"]
    assert alt_slot == "2026-12-20T11:00:00Z"

    booked_res = await toolkit.execute(
        "book_video_consultation",
        {
            "name": "Deepak",
            "email": "deepak@example.com",
            "start_time": alt_slot,
            "reason": "Skin rash",
        },
        patient_phone=patient["phone"],
        conversation_id=conv["id"],
    )
    assert booked_res["ok"] is True
    assert booked_res["appointment"]["video_join_url"] == "https://meet.google.com/rec-over-y01"

    appts = db.list_appointments(appointment_type="video")
    assert len(appts) == 1
    assert appts[0]["scheduled_at"] == "2026-12-20T11:00:00Z"


async def test_calendly_cancel_event_and_video_email_validation(tmp_path: Path):
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(f"{request.method} {request.url.path}")
        if request.url.path == "/scheduled_events/SE_CANCEL_OK/cancellation":
            return httpx.Response(201, json={"resource": {"canceled_by": "clinic"}})
        return httpx.Response(500, text="Cancel failed")

    calendly = CalendlyClient(api_token="cal-secret", transport=httpx.MockTransport(handler))
    _, _, clinic, _, _ = _build_clinic_stack(tmp_path, calendly_client=calendly)

    for bad_email in ("", "   ", "not-an-email"):
        with pytest.raises(ClinicValidationError, match="email"):
            await clinic.book_video_consultation(
                name="Test",
                phone="+919877770007",
                email=bad_email,
                start_time="2026-12-20T10:00:00Z",
                reason="Consult",
            )

    await calendly.cancel_event("")
    assert calls == []

    await calendly.cancel_event("https://api.calendly.com/scheduled_events/SE_CANCEL_OK")
    assert calls == ["POST /scheduled_events/SE_CANCEL_OK/cancellation"]

    with pytest.raises(CalendlyError, match="500"):
        await calendly.cancel_event("https://api.calendly.com/scheduled_events/SE_FAIL")


# ---------------------------------------------------------------------------
# 2. Pharmacy Order Modes (One-Time & Monthly Refill)
# ---------------------------------------------------------------------------


def test_pharmacy_one_time_delivery_and_pickup_validation(tmp_path: Path):
    db, rx_svc, _, pharmacy, _ = _build_clinic_stack(tmp_path)
    rx = rx_svc.save_prescription("+919911110001", "rx.jpg", b"\xff\xd8\xff\xe0jpeg", "image/jpeg")

    # Pickup with normalized casing & whitespace; address omitted -> None
    pickup = pharmacy.create_online_order(
        name="  Kavita Sharma  ",
        phone="  +919911110001  ",
        items=[{"name": "Dolo 650", "quantity": "2 strips"}],
        delivery_mode="  PICKUP ",
        delivery_address="   ",
    )
    assert pickup["order_type"] == "one_time"
    assert pickup["delivery_mode"] == "pickup"
    assert pickup["delivery_address"] is None
    assert pickup["status"] == "pending"
    assert pickup["next_refill_date"] is None
    assert pickup["items"] == [{"name": "Dolo 650", "quantity": "2 strips"}]

    # Delivery prescription-only order (items=[], prescription_id set)
    delivery = pharmacy.create_online_order(
        name="Kavita Sharma",
        phone="+919911110001",
        items=[],
        delivery_mode="Delivery",
        delivery_address="  88 MG Road, Apt 4B  ",
        prescription_id=rx["id"],
    )
    assert delivery["delivery_mode"] == "delivery"
    assert delivery["delivery_address"] == "88 MG Road, Apt 4B"
    assert delivery["items"] == []
    assert delivery["prescription_id"] == rx["id"]
    assert db.get_prescription(rx["id"])["linked_type"] == "order"
    assert db.get_prescription(rx["id"])["linked_id"] == delivery["id"]
    assert db.get_patient_by_phone("+919911110001")["default_address"] == "88 MG Road, Apt 4B"


@pytest.mark.parametrize(
    ("kwargs", "error_fragment"),
    [
        (
            {
                "name": "   ",
                "phone": "+919911110002",
                "items": [{"name": "Zinc", "quantity": "1"}],
                "delivery_mode": "pickup",
            },
            "name and phone",
        ),
        (
            {
                "name": "Arun",
                "phone": "",
                "items": [{"name": "Zinc", "quantity": "1"}],
                "delivery_mode": "pickup",
            },
            "name and phone",
        ),
        (
            {
                "name": "Arun",
                "phone": "+919911110002",
                "items": [],
                "delivery_mode": "pickup",
                "prescription_id": None,
            },
            "medicine item or a prescription_id",
        ),
        (
            {
                "name": "Arun",
                "phone": "+919911110002",
                "items": [{"name": "Zinc", "quantity": "1"}],
                "delivery_mode": "courier",
            },
            "delivery' or 'pickup",
        ),
        (
            {
                "name": "Arun",
                "phone": "+919911110002",
                "items": [{"name": "Zinc", "quantity": "1"}],
                "delivery_mode": "delivery",
                "delivery_address": "   ",
            },
            "delivery address is required",
        ),
    ],
)
def test_pharmacy_one_time_order_rejects_invalid_inputs(
    tmp_path: Path, kwargs: dict[str, Any], error_fragment: str
):
    _, _, _, pharmacy, _ = _build_clinic_stack(tmp_path)
    with pytest.raises(PharmacyValidationError, match=error_fragment):
        pharmacy.create_online_order(**kwargs)


def test_pharmacy_monthly_refill_interval_boundaries_and_date_math(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _, _, _, pharmacy, _ = _build_clinic_stack(tmp_path)

    # Below 7 and above 90 rejected
    for invalid_interval in (0, 6, 91, 120):
        with pytest.raises(PharmacyValidationError, match="between 7 and 90"):
            pharmacy.create_monthly_order(
                name="Mohan",
                phone="+919922220001",
                items=[{"name": "Metformin 500mg", "quantity": "60 tabs"}],
                delivery_mode="pickup",
                start_date="2026-12-01",
                refill_interval_days=invalid_interval,
            )

    # Exact lower boundary = 7 (including leap-year Feb rollover)
    min_order = pharmacy.create_monthly_order(
        name="Mohan",
        phone="+919922220001",
        items=[{"name": "Metformin 500mg", "quantity": "14 tabs"}],
        delivery_mode="pickup",
        start_date="2028-02-25",
        refill_interval_days=7,
    )
    assert min_order["order_type"] == "monthly"
    assert min_order["status"] == "confirmed"
    assert min_order["refill_interval_days"] == 7
    assert min_order["next_refill_date"] == "2028-03-03"

    # Exact upper boundary = 90 (including year rollover)
    max_order = pharmacy.create_monthly_order(
        name="Mohan",
        phone="+919922220001",
        items=[{"name": "Atorvastatin 10mg", "quantity": "90 tabs"}],
        delivery_mode="delivery",
        delivery_address="9 Cedar Street",
        start_date="2026-11-15",
        refill_interval_days=90,
    )
    assert max_order["refill_interval_days"] == 90
    assert max_order["next_refill_date"] == "2027-02-13"

    # Default start_date=None uses UTC datetime.now(timezone.utc).date() deterministically
    monkeypatch.setattr(
        "app.services.pharmacy.datetime",
        _make_fixed_datetime(datetime(2026, 6, 10, 0, 0, 0, tzinfo=timezone.utc)),
    )
    default_anchor = pharmacy.create_monthly_order(
        name="Mohan",
        phone="+919922220001",
        items=[{"name": "Aspirin 75mg", "quantity": "30 tabs"}],
        delivery_mode="pickup",
    )
    assert default_anchor["refill_interval_days"] == 30
    assert default_anchor["next_refill_date"] == "2026-07-10"


def test_pharmacy_due_monthly_query_accuracy_filtering_and_ordering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    db, _, _, pharmacy, _ = _build_clinic_stack(tmp_path)

    # One-time order must never appear in due-monthly
    pharmacy.create_online_order(
        name="Priya",
        phone="+919933330001",
        items=[{"name": "Vitamin D3", "quantity": "4 caps"}],
        delivery_mode="pickup",
    )

    # Due on exact cutoff 2026-12-20
    due_exact = pharmacy.create_monthly_order(
        name="Priya",
        phone="+919933330001",
        items=[{"name": "Drug A", "quantity": "30"}],
        delivery_mode="pickup",
        start_date="2026-11-20",
        refill_interval_days=30,  # -> 2026-12-20
    )
    # Overdue (earlier next_refill_date -> should sort first)
    overdue = pharmacy.create_monthly_order(
        name="Priya",
        phone="+919933330001",
        items=[{"name": "Drug B", "quantity": "30"}],
        delivery_mode="pickup",
        start_date="2026-11-10",
        refill_interval_days=30,  # -> 2026-12-10
    )
    # Dispatched but not cancelled -> still included if due
    dispatched_due = pharmacy.create_monthly_order(
        name="Priya",
        phone="+919933330001",
        items=[{"name": "Drug C", "quantity": "30"}],
        delivery_mode="pickup",
        start_date="2026-11-15",
        refill_interval_days=30,  # -> 2026-12-15
    )
    db.update_order_status(dispatched_due["id"], "dispatched")

    # Cancelled overdue order -> must be excluded
    cancelled_overdue = pharmacy.create_monthly_order(
        name="Priya",
        phone="+919933330001",
        items=[{"name": "Drug D", "quantity": "30"}],
        delivery_mode="pickup",
        start_date="2026-11-05",
        refill_interval_days=30,  # -> 2026-12-05
    )
    db.update_order_status(cancelled_overdue["id"], "cancelled")

    # Future order (2026-12-21) -> excluded on 2026-12-20, included on 2026-12-21
    future_order = pharmacy.create_monthly_order(
        name="Priya",
        phone="+919933330001",
        items=[{"name": "Drug E", "quantity": "30"}],
        delivery_mode="pickup",
        start_date="2026-11-21",
        refill_interval_days=30,  # -> 2026-12-21
    )

    due_on_20 = pharmacy.list_due_monthly_orders(as_of_date="2026-12-20T23:59:59Z")
    assert [o["id"] for o in due_on_20] == [
        overdue["id"],
        dispatched_due["id"],
        due_exact["id"],
    ]

    # When as_of_date is omitted, uses deterministic UTC today()
    monkeypatch.setattr(
        "app.services.pharmacy.datetime",
        _make_fixed_datetime(datetime(2026, 12, 21, 0, 0, 0, tzinfo=timezone.utc)),
    )
    due_on_21 = pharmacy.list_due_monthly_orders()
    assert [o["id"] for o in due_on_21] == [
        overdue["id"],
        dispatched_due["id"],
        due_exact["id"],
        future_order["id"],
    ]


# ---------------------------------------------------------------------------
# 3. Simulator -> Admin API State Consistency & Auth Enforcement
# ---------------------------------------------------------------------------


class ScriptedWorkflowAgent:
    """Deterministic BaseAgent executing real AgentToolkit workflows from simulator messages."""

    async def generate_reply(
        self,
        toolkit: AgentToolkit,
        business_settings: dict[str, Any],
        history: list[dict[str, Any]],
        patient_phone: str,
        conversation_id: int,
        prescription_attachment: tuple[dict[str, Any], bytes] | None = None,
    ) -> str:
        text = (history[-1].get("text") or "").strip()
        rx_id = prescription_attachment[0]["id"] if prescription_attachment else None

        if text.startswith("BOOK_IN_CLINIC"):
            res = await toolkit.execute(
                "book_in_clinic_appointment",
                {
                    "name": "Lakshmi Iyer",
                    "scheduled_at": "2026-12-24T10:00:00+05:30",
                    "reason": "Blood pressure review",
                    "doctor_name": "Dr. Meera Nair",
                    "prescription_id": rx_id,
                },
                patient_phone=patient_phone,
                conversation_id=conversation_id,
            )
            return f"IN_CLINIC_OK:{res['appointment']['id']}"

        if text.startswith("BOOK_HOME_VISIT"):
            res = await toolkit.execute(
                "book_home_visit",
                {
                    "name": "Lakshmi Iyer",
                    "scheduled_at": "2026-12-24T15:30:00+05:30",
                    "address": "77 Palm Grove",
                    "landmark": "Near Post Office",
                    "reason": "Mobility check",
                },
                patient_phone=patient_phone,
                conversation_id=conversation_id,
            )
            return f"HOME_VISIT_OK:{res['appointment']['id']}"

        if text.startswith("BOOK_VIDEO_WITH_CONFLICT_RECOVERY"):
            slots_res = await toolkit.execute(
                "check_video_slots",
                {"start_date": "2026-12-25", "days": 1},
                patient_phone=patient_phone,
                conversation_id=conversation_id,
            )
            first_try = await toolkit.execute(
                "book_video_consultation",
                {
                    "name": "Lakshmi Iyer",
                    "email": "lakshmi@example.com",
                    "start_time": slots_res["slots"][0]["start_time"],
                    "reason": "Video follow-up",
                    "prescription_id": rx_id,
                },
                patient_phone=patient_phone,
                conversation_id=conversation_id,
            )
            assert first_try["ok"] is False
            second_try = await toolkit.execute(
                "book_video_consultation",
                {
                    "name": "Lakshmi Iyer",
                    "email": "lakshmi@example.com",
                    "start_time": slots_res["slots"][1]["start_time"],
                    "reason": "Video follow-up",
                    "prescription_id": rx_id,
                },
                patient_phone=patient_phone,
                conversation_id=conversation_id,
            )
            return f"VIDEO_OK:{second_try['appointment']['id']}"

        if text.startswith("ORDER_ONE_TIME"):
            res = await toolkit.execute(
                "create_medicine_order",
                {
                    "name": "Lakshmi Iyer",
                    "items": [{"name": "Paracetamol 500mg", "quantity": "1 strip"}],
                    "delivery_mode": "pickup",
                    "prescription_id": rx_id,
                },
                patient_phone=patient_phone,
                conversation_id=conversation_id,
            )
            return f"ONE_TIME_OK:{res['order']['id']}"

        if text.startswith("ORDER_MONTHLY"):
            res = await toolkit.execute(
                "create_monthly_order",
                {
                    "name": "Lakshmi Iyer",
                    "items": [{"name": "Telmisartan 40mg", "quantity": "30 tabs"}],
                    "delivery_mode": "delivery",
                    "delivery_address": "77 Palm Grove",
                    "start_date": "2026-11-15",
                    "refill_interval_days": 30,
                    "prescription_id": rx_id,
                },
                patient_phone=patient_phone,
                conversation_id=conversation_id,
            )
            return f"MONTHLY_OK:{res['order']['id']}"

        return f"ACK:{text}"


def test_auth_enforcement_across_all_admin_and_simulator_endpoints(test_settings):
    app = create_app(settings=test_settings)
    client = TestClient(app)

    # Unauthenticated page routes: "/" redirects to "/admin", which redirects to "/login"
    root_resp = client.get("/", follow_redirects=False)
    assert root_resp.status_code == 303
    assert root_resp.headers["location"] == "/admin"

    for page_path in ("/admin", "/simulator"):
        resp = client.get(page_path, follow_redirects=False)
        assert resp.status_code == 303
        assert resp.headers["location"] == "/login"

    # Unauthenticated API routes return 401
    protected_api_calls = [
        ("GET", "/api/admin/appointments", {}),
        ("PATCH", "/api/admin/appointments/1", {"json": {"status": "completed"}}),
        ("GET", "/api/admin/orders", {}),
        ("GET", "/api/admin/orders/due-monthly", {}),
        ("PATCH", "/api/admin/orders/1", {"json": {"status": "dispatched"}}),
        ("GET", "/api/admin/prescriptions", {}),
        ("GET", "/api/admin/prescriptions/1/file", {}),
        ("GET", "/api/admin/conversations", {}),
        ("GET", "/api/admin/conversations/1", {}),
        ("POST", "/api/admin/conversations/1/pause", {"json": {"ai_paused": True}}),
        ("POST", "/api/admin/conversations/1/reply", {"json": {"text": "Hello"}}),
        ("GET", "/api/admin/settings", {}),
        ("PUT", "/api/admin/settings", {"json": {"clinic_hours": "9-5"}}),
        ("POST", "/api/simulator/message", {"json": {"phone": "+919800001111", "text": "Hi"}}),
        (
            "POST",
            "/api/simulator/prescription",
            {
                "data": {"phone": "+919800001111", "notes": "rx"},
                "files": {"file": ("rx.png", b"\x89PNG\r\n\x1a\ndata", "image/png")},
            },
        ),
    ]
    for method, path, kwargs in protected_api_calls:
        resp = client.request(method, path, **kwargs)
        assert resp.status_code == 401, f"{method} {path} should require auth"

    # Tampered session cookie rejected everywhere
    client.cookies.set("clinic_session", "forged.token.value")
    assert client.get("/api/admin/appointments").status_code == 401
    assert client.get("/admin", follow_redirects=False).status_code == 303
    client.cookies.clear()

    # Invalid credentials return 401 and set no cookie
    bad_user = client.post("/login", data={"username": "wrong", "password": "test-password-123"})
    assert bad_user.status_code == 401
    assert "clinic_session" not in client.cookies

    bad_pass = client.post("/login", data={"username": "admin", "password": "wrong"})
    assert bad_pass.status_code == 401
    assert "clinic_session" not in client.cookies

    # Valid login sets httponly session cookie and grants access
    login = client.post(
        "/login",
        data={"username": "admin", "password": "test-password-123"},
        follow_redirects=False,
    )
    assert login.status_code == 303
    assert login.headers["location"] == "/admin"
    assert "clinic_session" in login.cookies
    assert "httponly" in login.headers.get("set-cookie", "").lower()
    assert client.get("/api/admin/settings").status_code == 200

    # Logout invalidates session
    logout = client.post("/logout", follow_redirects=False)
    assert logout.status_code == 303
    assert logout.headers["location"] == "/login"
    assert client.get("/api/admin/settings").status_code == 401


def test_simulator_to_admin_full_workflow_state_consistency(
    test_settings, monkeypatch: pytest.MonkeyPatch
):
    fixed_now = datetime(2026, 12, 19, 8, 0, 0, tzinfo=timezone.utc)
    monkeypatch.setattr("app.services.clinic.datetime", _make_fixed_datetime(fixed_now))

    seen_event_types: list[str] = []

    def calendly_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/event_type_available_times":
            seen_event_types.append(request.url.params["event_type"])
            return httpx.Response(
                200,
                json={
                    "collection": [
                        {"status": "available", "start_time": "2026-12-25T10:00:00Z"},
                        {"status": "available", "start_time": "2026-12-25T11:00:00Z"},
                    ]
                },
            )
        if request.method == "POST" and request.url.path == "/invitees":
            payload = json.loads(request.content.decode("utf-8"))
            if payload["start_time"] == "2026-12-25T10:00:00Z":
                return httpx.Response(409, json={"message": "Slot conflict"})
            return httpx.Response(
                201,
                json={
                    "resource": {
                        "uri": "https://api.calendly.com/scheduled_events/SE_E2E/invitees/INV_E2E",
                        "event": "https://api.calendly.com/scheduled_events/SE_E2E",
                        "reschedule_url": "https://calendly.com/reschedulings/INV_E2E",
                        "location": None,
                    }
                },
            )
        if request.method == "GET" and request.url.path == "/scheduled_events/SE_E2E":
            return httpx.Response(
                200,
                json={"resource": {"location": {"join_url": "https://meet.google.com/e2e-join-link"}}},
            )
        return httpx.Response(404)

    calendly = CalendlyClient(api_token="cal-e2e-token", transport=httpx.MockTransport(calendly_handler))
    app = create_app(
        settings=test_settings,
        agent=ScriptedWorkflowAgent(),
        calendly_client=calendly,
    )
    client = TestClient(app)

    assert (
        client.post(
            "/login",
            data={"username": "admin", "password": "test-password-123"},
            follow_redirects=False,
        ).status_code
        == 303
    )

    # Admin updates Calendly event_type_uri setting -> video workflow must use it
    new_uri = "https://api.calendly.com/event_types/EV_CUSTOM_ADMIN"
    put_settings = client.put(
        "/api/admin/settings",
        json={"calendly_video_event_type_uri": new_uri, "clinic_hours": "Daily 8 AM - 9 PM"},
    )
    assert put_settings.status_code == 200
    assert put_settings.json()["settings"]["calendly_video_event_type_uri"] == new_uri
    assert client.get("/api/admin/settings").json()["settings"]["clinic_hours"] == "Daily 8 AM - 9 PM"

    # Reject invalid prescription MIME and empty file via simulator
    bad_mime = client.post(
        "/api/simulator/prescription",
        data={"phone": "+919899990001", "notes": "bad"},
        files={"file": ("script.txt", b"hello", "text/plain")},
    )
    assert bad_mime.status_code == 400

    empty_file = client.post(
        "/api/simulator/prescription",
        data={"phone": "+919899990001", "notes": "empty"},
        files={"file": ("empty.png", b"", "image/png")},
    )
    assert empty_file.status_code == 400

    # Valid prescription upload visible in admin prescriptions list & file download
    rx_bytes = b"\x89PNG\r\n\x1a\nvalid-prescription-bytes"
    rx_upload = client.post(
        "/api/simulator/prescription",
        data={"phone": "+919899990001", "notes": "BP + Thyroid Rx"},
        files={"file": ("rx.png", rx_bytes, "image/png")},
    )
    assert rx_upload.status_code == 200
    rx_id = rx_upload.json()["prescription"]["id"]

    admin_rx_list = client.get("/api/admin/prescriptions")
    assert admin_rx_list.status_code == 200
    assert [r["id"] for r in admin_rx_list.json()["prescriptions"]] == [rx_id]
    dl = client.get(f"/api/admin/prescriptions/{rx_id}/file")
    assert dl.status_code == 200
    assert dl.content == rx_bytes

    # Execute all 3 appointment modes and both pharmacy modes via simulator messages
    phone = "+919899990001"
    steps = [
        ("BOOK_IN_CLINIC", rx_id, "IN_CLINIC_OK:"),
        ("BOOK_HOME_VISIT", None, "HOME_VISIT_OK:"),
        ("BOOK_VIDEO_WITH_CONFLICT_RECOVERY", rx_id, "VIDEO_OK:"),
        ("ORDER_ONE_TIME", rx_id, "ONE_TIME_OK:"),
        ("ORDER_MONTHLY", rx_id, "MONTHLY_OK:"),
    ]
    conv_id: int | None = None
    for text, attach_rx, expected_prefix in steps:
        res = client.post(
            "/api/simulator/message",
            json={
                "phone": phone,
                "patient_name": "Lakshmi Iyer",
                "text": text,
                "prescription_id": attach_rx,
            },
        )
        assert res.status_code == 200
        payload = res.json()
        assert payload["status"] == "replied"
        assert payload["reply_text"].startswith(expected_prefix)
        conv_id = payload["conversation_id"]

    assert conv_id is not None
    assert seen_event_types == [new_uri]

    # Admin appointments reflect all 3 modes & support filtering + patching
    all_appts = client.get("/api/admin/appointments").json()["appointments"]
    assert len(all_appts) == 3
    by_type = {a["appointment_type"]: a for a in all_appts}
    assert set(by_type) == {"in_clinic", "home_visit", "video"}
    assert by_type["in_clinic"]["status"] == "confirmed"
    assert by_type["home_visit"]["status"] == "pending"
    assert by_type["home_visit"]["landmark"] == "Near Post Office"
    assert by_type["video"]["video_join_url"] == "https://meet.google.com/e2e-join-link"
    assert by_type["video"]["scheduled_at"] == "2026-12-25T11:00:00Z"

    pending_appts = client.get("/api/admin/appointments?appointment_type=home_visit&status_filter=pending").json()[
        "appointments"
    ]
    assert len(pending_appts) == 1
    assert pending_appts[0]["id"] == by_type["home_visit"]["id"]

    patched_home = client.patch(
        f"/api/admin/appointments/{by_type['home_visit']['id']}",
        json={"status": "confirmed", "doctor_name": "Dr. Meera Nair"},
    )
    assert patched_home.status_code == 200
    assert patched_home.json()["appointment"]["status"] == "confirmed"
    assert patched_home.json()["appointment"]["doctor_name"] == "Dr. Meera Nair"

    # Admin orders reflect both modes & due-monthly updates when order is cancelled
    all_orders = client.get("/api/admin/orders").json()["orders"]
    assert len(all_orders) == 2
    orders_by_type = {o["order_type"]: o for o in all_orders}
    assert orders_by_type["one_time"]["delivery_mode"] == "pickup"
    assert orders_by_type["monthly"]["next_refill_date"] == "2026-12-15"

    due_before_cancel = client.get("/api/admin/orders/due-monthly?as_of_date=2026-12-19").json()["orders"]
    assert [o["id"] for o in due_before_cancel] == [orders_by_type["monthly"]["id"]]

    cancel_monthly = client.patch(
        f"/api/admin/orders/{orders_by_type['monthly']['id']}",
        json={"status": "cancelled"},
    )
    assert cancel_monthly.status_code == 200
    assert cancel_monthly.json()["order"]["status"] == "cancelled"

    due_after_cancel = client.get("/api/admin/orders/due-monthly?as_of_date=2026-12-19").json()["orders"]
    assert due_after_cancel == []

    # Admin conversation transcript, pause/takeover, staff reply, and unpause
    convs = client.get("/api/admin/conversations").json()["conversations"]
    assert len(convs) == 1
    assert convs[0]["id"] == conv_id

    conv_detail = client.get(f"/api/admin/conversations/{conv_id}").json()
    assert len(conv_detail["messages"]) == 10  # 5 patient + 5 AI

    pause_resp = client.post(f"/api/admin/conversations/{conv_id}/pause", json={"ai_paused": True})
    assert pause_resp.status_code == 200
    assert pause_resp.json()["conversation"]["ai_paused"] == 1

    paused_msg = client.post(
        "/api/simulator/message",
        json={"phone": phone, "text": "Are you open now?"},
    )
    assert paused_msg.status_code == 200
    assert paused_msg.json()["status"] == "ai_paused"
    assert paused_msg.json()["reply_text"] is None

    bad_staff_reply = client.post(f"/api/admin/conversations/{conv_id}/reply", json={"text": "   "})
    assert bad_staff_reply.status_code == 400

    staff_reply = client.post(
        f"/api/admin/conversations/{conv_id}/reply",
        json={"text": "Staff here, yes we are open until 9 PM."},
    )
    assert staff_reply.status_code == 200
    assert staff_reply.json()["message"]["sender"] == "staff"

    unpause_resp = client.post(f"/api/admin/conversations/{conv_id}/pause", json={"ai_paused": False})
    assert unpause_resp.status_code == 200
    assert unpause_resp.json()["conversation"]["ai_paused"] == 0

    resumed_msg = client.post(
        "/api/simulator/message",
        json={"phone": phone, "text": "Thank you!"},
    )
    assert resumed_msg.status_code == 200
    assert resumed_msg.json()["status"] == "replied"
    assert resumed_msg.json()["reply_text"] == "ACK:Thank you!"

    final_messages = client.get(f"/api/admin/conversations/{conv_id}").json()["messages"]
    assert [m["sender"] for m in final_messages[-4:]] == ["patient", "staff", "patient", "ai"]

    # 404 checks for missing IDs across simulator and admin
    assert client.post("/api/simulator/message", json={"phone": phone, "text": "hi", "prescription_id": 9999}).status_code == 404
    assert client.patch("/api/admin/appointments/9999", json={"status": "confirmed"}).status_code == 404
    assert client.patch("/api/admin/orders/9999", json={"status": "dispatched"}).status_code == 404
    assert client.get("/api/admin/prescriptions/9999/file").status_code == 404
    assert client.get("/api/admin/conversations/9999").status_code == 404
    assert client.post("/api/admin/conversations/9999/pause", json={"ai_paused": True}).status_code == 404
    assert client.post("/api/admin/conversations/9999/reply", json={"text": "hello"}).status_code == 404
