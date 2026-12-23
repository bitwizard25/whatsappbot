from pathlib import Path
import pytest

from app.db.connection import init_db
from app.db.repositories import Database
from app.integrations.calendly import CalendlySlotUnavailableError, LocalMockCalendlyClient
from app.services.clinic import ClinicService, ClinicValidationError
from app.services.pharmacy import PharmacyService, PharmacyValidationError
from app.services.prescriptions import PrescriptionService


async def test_clinic_service_in_clinic_home_visit_and_video_booking(test_settings):
    init_db(test_settings.database_path)
    db = Database(test_settings.database_path)
    rx_svc = PrescriptionService(db, Path(test_settings.prescription_dir))
    rx = rx_svc.save_prescription("+919800001111", "rx.jpg", b"\xff\xd8\xff\xe0jpeg", "image/jpeg")

    clinic = ClinicService(
        db=db,
        calendly=LocalMockCalendlyClient(),
        default_video_event_type_uri="https://api.calendly.com/event_types/EV1",
        timezone_name="Asia/Kolkata",
    )

    in_clinic = clinic.book_in_clinic(
        name="Kiran",
        phone="+919800001111",
        scheduled_at="2026-12-20T11:00:00+05:30",
        reason="General checkup",
        doctor_name="Dr. Meera Nair",
        prescription_id=rx["id"],
    )
    assert in_clinic["appointment_type"] == "in_clinic"
    assert db.get_prescription(rx["id"])["linked_type"] == "appointment"

    home = clinic.book_home_visit(
        name="Kiran",
        phone="+919800001111",
        scheduled_at="2026-12-20T16:00:00+05:30",
        address="42 Lake View Road",
        landmark="Near City Park",
        reason="Elderly consultation",
    )
    assert home["appointment_type"] == "home_visit"
    assert home["address"] == "42 Lake View Road"

    slots = await clinic.check_video_slots("2026-12-20", days=1)
    assert len(slots) >= 2

    video = await clinic.book_video_consultation(
        name="Kiran",
        phone="+919800001111",
        email="kiran@example.com",
        start_time=slots[0]["start_time"],
        reason="Lab report review",
    )
    assert video["appointment_type"] == "video"
    assert video["video_join_url"].startswith("https://")
    assert video["calendly_event_uri"]


async def test_clinic_service_validates_required_fields_and_slot_conflicts(test_settings):
    init_db(test_settings.database_path)
    db = Database(test_settings.database_path)

    class ConflictCalendly(LocalMockCalendlyClient):
        async def create_invitee_booking(self, **kwargs):
            raise CalendlySlotUnavailableError("Slot already booked")

    clinic = ClinicService(
        db=db,
        calendly=ConflictCalendly(),
        default_video_event_type_uri="https://api.calendly.com/event_types/EV1",
    )

    with pytest.raises(ClinicValidationError, match="address"):
        clinic.book_home_visit(
            name="Asha",
            phone="+919800001112",
            scheduled_at="2026-12-20T10:00:00+05:30",
            address="   ",
            reason="Visit",
        )

    with pytest.raises(ClinicValidationError, match="email"):
        await clinic.book_video_consultation(
            name="Asha",
            phone="+919800001112",
            email="",
            start_time="2026-12-20T10:00:00Z",
            reason="Follow-up",
        )

    with pytest.raises(CalendlySlotUnavailableError):
        await clinic.book_video_consultation(
            name="Asha",
            phone="+919800001112",
            email="asha@example.com",
            start_time="2026-12-20T10:00:00Z",
            reason="Follow-up",
        )


def test_pharmacy_service_online_and_monthly_orders(test_settings):
    init_db(test_settings.database_path)
    db = Database(test_settings.database_path)
    pharmacy = PharmacyService(db=db)

    online = pharmacy.create_online_order(
        name="Neha",
        phone="+919900002222",
        items=[{"name": "Paracetamol 650mg", "quantity": "1 strip"}],
        delivery_mode="pickup",
    )
    assert online["order_type"] == "one_time"
    assert online["next_refill_date"] is None

    monthly = pharmacy.create_monthly_order(
        name="Neha",
        phone="+919900002222",
        items=[{"name": "Amlodipine 5mg", "quantity": "30 tabs"}],
        delivery_mode="delivery",
        delivery_address="15 Green Park",
        start_date="2026-12-01",
        refill_interval_days=30,
    )
    assert monthly["order_type"] == "monthly"
    assert monthly["next_refill_date"] == "2026-12-31"

    due = pharmacy.list_due_monthly_orders(as_of_date="2026-12-31")
    assert [o["id"] for o in due] == [monthly["id"]]

    with pytest.raises(PharmacyValidationError, match="address"):
        pharmacy.create_online_order(
            name="Neha",
            phone="+919900002222",
            items=[{"name": "Crocin", "quantity": "1"}],
            delivery_mode="delivery",
            delivery_address="",
        )
