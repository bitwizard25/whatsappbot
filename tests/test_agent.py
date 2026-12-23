from pathlib import Path
from types import SimpleNamespace

from app.agent.gemini_agent import GeminiAgent
from app.agent.prompts import build_system_prompt
from app.agent.tools import AgentToolkit
from app.db.connection import init_db
from app.db.repositories import Database
from app.integrations.calendly import LocalMockCalendlyClient
from app.services.chat import ChatService
from app.services.clinic import ClinicService
from app.services.pharmacy import PharmacyService
from app.services.prescriptions import PrescriptionService


def _build_toolkit(test_settings):
    init_db(test_settings.database_path)
    db = Database(test_settings.database_path)
    rx = PrescriptionService(db, Path(test_settings.prescription_dir))
    clinic = ClinicService(db, LocalMockCalendlyClient(), test_settings.calendly_video_event_type_uri)
    pharmacy = PharmacyService(db)
    return db, rx, AgentToolkit(db=db, clinic=clinic, pharmacy=pharmacy, prescriptions=rx)


def test_system_prompt_enforces_medical_safety_and_business_context(test_settings):
    db, _, _ = _build_toolkit(test_settings)
    prompt = build_system_prompt(db.get_all_settings())
    assert "NEVER diagnose" in prompt
    assert "escalate_to_staff" in prompt
    assert "CarePlus Clinic" in prompt


async def test_agent_toolkit_executes_clinic_and_pharmacy_tools(test_settings):
    db, rx_svc, toolkit = _build_toolkit(test_settings)
    patient = db.upsert_patient("+919800001234", name="Ravi")
    conv = db.get_or_create_conversation(patient["id"])
    rx = rx_svc.save_prescription("+919800001234", "rx.pdf", b"%PDF-1.4...", "application/pdf")

    slots_res = await toolkit.execute(
        "check_video_slots",
        {"start_date": "2026-12-20", "days": 1},
        patient_phone="+919800001234",
        conversation_id=conv["id"],
    )
    assert slots_res["ok"] is True
    assert len(slots_res["slots"]) >= 1

    video_res = await toolkit.execute(
        "book_video_consultation",
        {
            "name": "Ravi",
            "email": "ravi@example.com",
            "start_time": slots_res["slots"][0]["start_time"],
            "reason": "Skin rash",
            "prescription_id": rx["id"],
        },
        patient_phone="+919800001234",
        conversation_id=conv["id"],
    )
    assert video_res["ok"] is True
    assert video_res["appointment"]["video_join_url"].startswith("https://")

    order_res = await toolkit.execute(
        "create_monthly_order",
        {
            "name": "Ravi",
            "items": [{"name": "Telma 40", "quantity": "30 tabs"}],
            "delivery_mode": "delivery",
            "delivery_address": "10 Park Street",
            "prescription_id": rx["id"],
        },
        patient_phone="+919800001234",
        conversation_id=conv["id"],
    )
    assert order_res["ok"] is True
    assert order_res["order"]["order_type"] == "monthly"

    esc_res = await toolkit.execute(
        "escalate_to_staff",
        {"reason": "Patient asked for dosage advice"},
        patient_phone="+919800001234",
        conversation_id=conv["id"],
    )
    assert esc_res["ok"] is True
    assert db.get_conversation(conv["id"])["escalated"] == 1


async def test_gemini_agent_runs_tool_call_loop_and_returns_final_text(test_settings):
    _, _, toolkit = _build_toolkit(test_settings)
    calls = []

    class FakeAsyncModels:
        async def generate_content(self, *, model, contents, config):
            calls.append((model, len(contents)))
            if len(calls) == 1:
                fc = SimpleNamespace(name="get_business_info", args={})
                part = SimpleNamespace(function_call=fc, text=None)
                content = SimpleNamespace(role="model", parts=[part])
                return SimpleNamespace(
                    function_calls=[fc],
                    candidates=[SimpleNamespace(content=content)],
                    text="",
                )
            return SimpleNamespace(
                function_calls=[],
                candidates=[],
                text="We are open Mon-Sat 9:00 AM - 8:00 PM. How can I help you today?",
            )

    fake_client = SimpleNamespace(aio=SimpleNamespace(models=FakeAsyncModels()))
    agent = GeminiAgent(api_key="fake-key", model="gemini-4-hydrogen", client=fake_client)

    reply = await agent.generate_reply(
        toolkit=toolkit,
        business_settings=toolkit.db.get_all_settings(),
        history=[{"sender": "patient", "text": "What are your clinic timings?"}],
        patient_phone="+919800001234",
        conversation_id=1,
    )
    assert "9:00 AM" in reply
    assert len(calls) == 2


async def test_chat_service_respects_ai_paused_and_handles_agent_errors(test_settings):
    init_db(test_settings.database_path)
    db = Database(test_settings.database_path)
    rx = PrescriptionService(db, Path(test_settings.prescription_dir))
    clinic = ClinicService(db, LocalMockCalendlyClient(), test_settings.calendly_video_event_type_uri)
    pharmacy = PharmacyService(db)
    toolkit = AgentToolkit(db=db, clinic=clinic, pharmacy=pharmacy, prescriptions=rx)

    class BrokenAgent:
        async def generate_reply(self, **kwargs):
            raise RuntimeError("Gemini network timeout")

    chat = ChatService(db=db, toolkit=toolkit, agent=BrokenAgent())
    res = await chat.handle_incoming_message(phone="+919800009999", text="Hi", external_message_id="m1")
    assert res["status"] == "replied"
    assert "staff" in res["reply_text"].lower()

    # Duplicate external_message_id is ignored
    dup = await chat.handle_incoming_message(phone="+919800009999", text="Hi", external_message_id="m1")
    assert dup["status"] == "duplicate"

    # When AI is paused for staff takeover, incoming message is saved without AI reply
    db.set_conversation_state(res["conversation_id"], ai_paused=True)
    paused = await chat.handle_incoming_message(phone="+919800009999", text="Hello?", external_message_id="m2")
    assert paused["status"] == "ai_paused"
    assert paused["reply_text"] is None
