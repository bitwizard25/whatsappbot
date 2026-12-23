import json
from typing import Any

import httpx

from app.integrations.whatsapp import WhatsAppClient, parse_incoming_messages
from app.services.interactive import (
    MAX_BUTTON_COUNT,
    MAX_BUTTON_TITLE_LEN,
    MAX_LIST_BUTTON_LEN,
    MAX_LIST_ROWS,
    MAX_ROW_DESC_LEN,
    MAX_ROW_TITLE_LEN,
    MAX_SECTION_TITLE_LEN,
    build_interactive_payload,
)


def test_build_interactive_greeting_returns_valid_list_menu():
    payload = build_interactive_payload(
        "Hello! How can I help you today? Book an appointment or order medicines."
    )
    assert payload is not None
    assert payload["type"] == "list"
    assert len(payload["button_label"]) <= MAX_LIST_BUTTON_LEN
    total_rows = 0
    for sec in payload["sections"]:
        assert len(sec["title"]) <= MAX_SECTION_TITLE_LEN
        for row in sec["rows"]:
            total_rows += 1
            assert len(row["title"]) <= MAX_ROW_TITLE_LEN
            assert len(row["description"]) <= MAX_ROW_DESC_LEN
    assert 1 <= total_rows <= MAX_LIST_ROWS


def test_build_interactive_buttons_for_prescription_appointment_delivery_and_order():
    rx = build_interactive_payload(
        "Prescription ID 1 has been saved. You can order medicines or book an appointment."
    )
    assert rx is not None and rx["type"] == "button"
    assert len(rx["buttons"]) <= MAX_BUTTON_COUNT
    assert all(len(b["title"]) <= MAX_BUTTON_TITLE_LEN for b in rx["buttons"])

    appt = build_interactive_payload(
        "Would you like an in-clinic visit, online video consultation, or a home visit?"
    )
    assert appt is not None and appt["type"] == "button"
    assert [b["title"] for b in appt["buttons"]] == [
        "In-Clinic Visit",
        "Video Consult",
        "Home Visit",
    ]

    delivery = build_interactive_payload("Would you prefer home delivery or store pickup?")
    assert delivery is not None and delivery["type"] == "button"
    assert [b["title"] for b in delivery["buttons"]] == ["Home Delivery", "Store Pickup"]

    freq = build_interactive_payload("Should this be a one-time order or a monthly refill?")
    assert freq is not None and freq["type"] == "button"
    assert [b["title"] for b in freq["buttons"]] == ["One-Time Order", "Monthly Refill"]


def test_build_interactive_suppressed_on_escalation_pause_or_long_body():
    msg = "Would you like an in-clinic visit, video consultation, or home visit?"
    assert build_interactive_payload(msg, escalated=True) is None
    assert build_interactive_payload(msg, ai_paused=True) is None
    assert build_interactive_payload(msg + " " + ("x" * 1050)) is None


def test_parse_incoming_interactive_button_and_list_replies():
    payload = {
        "entry": [
            {
                "changes": [
                    {
                        "value": {
                            "contacts": [{"wa_id": "919876543210", "profile": {"name": "Asha"}}],
                            "messages": [
                                {
                                    "id": "wamid.BTN1",
                                    "from": "919876543210",
                                    "type": "interactive",
                                    "interactive": {
                                        "type": "button_reply",
                                        "button_reply": {"id": "appt_video", "title": "Video Consult"},
                                    },
                                },
                                {
                                    "id": "wamid.LST1",
                                    "from": "919876543210",
                                    "type": "interactive",
                                    "interactive": {
                                        "type": "list_reply",
                                        "list_reply": {"id": "order_monthly", "title": "Monthly Refill"},
                                    },
                                },
                            ],
                        }
                    }
                ]
            }
        ]
    }
    parsed = parse_incoming_messages(payload)
    assert [(m.message_type, m.text) for m in parsed] == [
        ("interactive", "Video Consult"),
        ("interactive", "Monthly Refill"),
    ]


async def test_whatsapp_client_send_interactive_buttons_list_and_fallback():
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"messages": [{"id": "wamid.OUT"}]})

    client = WhatsAppClient("tok", "PHONE_1", transport=httpx.MockTransport(handler))

    btn_payload = build_interactive_payload("In-clinic, video, or home visit?")
    await client.send_interactive_message("+91 98765 43210", "Choose visit type:", btn_payload)
    assert captured[0]["type"] == "interactive"
    assert captured[0]["to"] == "919876543210"
    assert captured[0]["interactive"]["type"] == "button"
    assert len(captured[0]["interactive"]["action"]["buttons"]) == 3

    list_payload = build_interactive_payload(
        "How can I help you today? Appointments or medicine orders."
    )
    await client.send_interactive_message("919876543210", "Welcome!", list_payload)
    assert captured[1]["type"] == "interactive"
    assert captured[1]["interactive"]["type"] == "list"
    assert captured[1]["interactive"]["action"]["button"] == "View options"

    # Body > 1024 chars falls back gracefully to plain text
    await client.send_interactive_message("919876543210", "a" * 1100, btn_payload)
    assert captured[2]["type"] == "text"


async def test_set_interactive_options_presets_custom_limits_and_isolation(test_settings):
    from pathlib import Path

    from app.agent.gemini_agent import LocalDemoAgent
    from app.agent.tools import AgentToolkit
    from app.db.connection import init_db
    from app.db.repositories import Database
    from app.integrations.calendly import LocalMockCalendlyClient
    from app.services.chat import ChatService
    from app.services.clinic import ClinicService
    from app.services.pharmacy import PharmacyService
    from app.services.prescriptions import PrescriptionService

    init_db(test_settings.database_path)
    db = Database(test_settings.database_path)
    rx = PrescriptionService(db, Path(test_settings.prescription_dir))
    clinic = ClinicService(db, LocalMockCalendlyClient(), test_settings.calendly_video_event_type_uri)
    pharmacy = PharmacyService(db)
    toolkit = AgentToolkit(db=db, clinic=clinic, pharmacy=pharmacy, prescriptions=rx)

    # Preset confirm_booking
    res = await toolkit.execute(
        "set_interactive_options",
        {"preset": "confirm_booking"},
        patient_phone="+919876543210",
        conversation_id=101,
    )
    assert res["ok"] is True
    assert [b["title"] for b in res["interactive"]["buttons"]] == [
        "Confirm",
        "Change Details",
        "Cancel",
    ]
    # Per-conversation isolation
    assert toolkit.pop_interactive(202) is None
    popped = toolkit.pop_interactive(101)
    assert popped is not None and popped["type"] == "button"
    assert toolkit.pop_interactive(101) is None

    # Custom buttons clamped to max 3 and 20 chars
    custom = await toolkit.execute(
        "set_interactive_options",
        {
            "option_type": "button",
            "buttons": [
                {"id": "s1", "title": "2026-12-24 10:00 AM UTC Extra Long"},
                {"id": "s2", "title": "2026-12-24 11:00 AM"},
                {"id": "s3", "title": "2026-12-24 04:00 PM"},
                {"id": "s4", "title": "Ignored 4th button"},
            ],
        },
        patient_phone="+919876543210",
        conversation_id=101,
    )
    assert custom["ok"] is True
    assert len(custom["interactive"]["buttons"]) == 3
    assert all(len(b["title"]) <= MAX_BUTTON_TITLE_LEN for b in custom["interactive"]["buttons"])

    # Invalid preset rejected cleanly
    bad = await toolkit.execute(
        "set_interactive_options",
        {"preset": "nonexistent"},
        patient_phone="+919876543210",
        conversation_id=101,
    )
    assert bad["ok"] is False

    # Fallback catches "what we offer" / "which service" phrases
    table_like = (
        "Here's a quick snapshot of what we offer:\n"
        "- In-Clinic Appointment\n- Medicine Order\n"
        "Let me know which service you'd like to explore!"
    )
    fallback_menu = build_interactive_payload(table_like)
    assert fallback_menu is not None and fallback_menu["type"] == "list"

    # Confirmation fallback
    confirm = build_interactive_payload("Shall I confirm these details for your appointment?")
    assert confirm is not None and [b["title"] for b in confirm["buttons"]] == [
        "Confirm",
        "Change Details",
        "Cancel",
    ]

    # ChatService uses AI tool interactive payload and demo mode emits identical WhatsApp interactive objects
    chat = ChatService(db=db, toolkit=toolkit, agent=LocalDemoAgent())
    demo_hi = await chat.handle_incoming_message("+919876543210", "Hi")
    assert demo_hi["interactive"] is not None
    assert demo_hi["interactive"]["type"] == "list"

    demo_video = await chat.handle_incoming_message("+919876543210", "video consultation")
    assert demo_video["interactive"] is not None
    assert demo_video["interactive"]["type"] == "button"

    demo_monthly = await chat.handle_incoming_message("+919876543210", "monthly order")
    assert demo_monthly["interactive"] is not None
    assert [b["title"] for b in demo_monthly["interactive"]["buttons"]] == [
        "Home Delivery",
        "Store Pickup",
    ]
    # Escalated turn suppresses interactive payload
    demo_esc = await chat.handle_incoming_message("+919876543210", "chest pain")
    assert demo_esc["interactive"] is None
