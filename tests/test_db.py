from app.db.connection import init_db
from app.db.repositories import Database


def test_init_db_seeds_default_business_settings(test_settings):
    init_db(test_settings.database_path)
    db = Database(test_settings.database_path)

    settings = db.get_all_settings()
    assert "clinic_hours" in settings
    assert "pharmacy_hours" in settings
    assert "doctors" in settings
    assert "faqs" in settings


def test_patient_upsert_and_message_deduplication(test_settings):
    init_db(test_settings.database_path)
    db = Database(test_settings.database_path)

    p1 = db.upsert_patient(phone="+919876543210", name="Asha")
    p2 = db.upsert_patient(phone="+919876543210", email="asha@example.com")
    assert p1["id"] == p2["id"]
    assert p2["name"] == "Asha"
    assert p2["email"] == "asha@example.com"

    conv = db.get_or_create_conversation(p1["id"])
    first = db.add_message(conv["id"], sender="patient", text="Hi", external_message_id="wamid.1")
    dup = db.add_message(conv["id"], sender="patient", text="Hi again", external_message_id="wamid.1")
    assert first is not None
    assert dup is None
    assert len(db.list_messages(conv["id"])) == 1


def test_appointments_orders_and_due_monthly_refills(test_settings):
    init_db(test_settings.database_path)
    db = Database(test_settings.database_path)
    patient = db.upsert_patient(phone="+919811112222", name="Rohan", email="rohan@example.com")

    appt = db.create_appointment(
        patient_id=patient["id"],
        appointment_type="video",
        scheduled_at="2026-12-20T10:30:00+05:30",
        reason="Follow-up",
        calendly_event_uri="https://api.calendly.com/scheduled_events/EV1",
        calendly_invitee_uri="https://api.calendly.com/scheduled_events/EV1/invitees/IN1",
        video_join_url="https://meet.google.com/abc-defg-hij",
        reschedule_url="https://calendly.com/reschedulings/123",
    )
    assert appt["appointment_type"] == "video"
    assert appt["video_join_url"] == "https://meet.google.com/abc-defg-hij"

    due_order = db.create_order(
        patient_id=patient["id"],
        order_type="monthly",
        items=[{"name": "Metformin 500mg", "quantity": "1 strip"}],
        delivery_mode="delivery",
        delivery_address="22 MG Road",
        next_refill_date="2026-12-18",
    )
    future_order = db.create_order(
        patient_id=patient["id"],
        order_type="monthly",
        items=[{"name": "Vitamin D3", "quantity": "4 caps"}],
        delivery_mode="pickup",
        next_refill_date="2026-12-30",
    )

    due = db.list_due_monthly_orders("2026-12-19")
    assert [o["id"] for o in due] == [due_order["id"]]
    assert future_order["id"] not in [o["id"] for o in due]
