from pathlib import Path
from types import SimpleNamespace

from google.adk.agents import LlmAgent
import pytest

from app.agent.adk_agent import AdkAgent, build_adk_agent, build_adk_tools
from app.agent.tools import AgentToolkit
from app.db.connection import init_db
from app.db.repositories import Database
from app.integrations.calendly import LocalMockCalendlyClient
from app.main import create_app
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


def test_build_adk_agent_returns_configured_llm_agent(test_settings):
    db, _, toolkit = _build_toolkit(test_settings)
    agent = build_adk_agent(
        toolkit=toolkit,
        business_settings=db.get_all_settings(),
        model="gemini-4-hydrogen",
    )
    assert isinstance(agent, LlmAgent)
    assert agent.model == "gemini-4-hydrogen"
    assert "NEVER diagnose" in agent.instruction
    assert "escalate_to_staff" in agent.instruction
    tool_names = {fn.__name__ for fn in agent.tools}
    assert tool_names == {
        "get_business_info",
        "check_video_slots",
        "book_video_consultation",
        "book_in_clinic_appointment",
        "book_home_visit",
        "create_medicine_order",
        "create_monthly_order",
        "get_my_status",
        "set_interactive_options",
        "escalate_to_staff",
    }


async def test_adk_tools_use_tool_context_state_for_patient_identity(test_settings):
    db, rx_svc, toolkit = _build_toolkit(test_settings)
    patient = db.upsert_patient("+919876500111", name="Ananya")
    conv = db.get_or_create_conversation(patient["id"])
    rx = rx_svc.save_prescription("+919876500111", "rx.png", b"\x89PNG\r\n\x1a\nfake", "image/png")

    tools = {fn.__name__: fn for fn in build_adk_tools(toolkit)}
    ctx = SimpleNamespace(
        state={"patient_phone": "+919876500111", "conversation_id": conv["id"]}
    )

    slots_res = await tools["check_video_slots"](start_date="2026-12-22", days=1, tool_context=ctx)
    assert slots_res["ok"] is True
    assert len(slots_res["slots"]) >= 1

    video_res = await tools["book_video_consultation"](
        name="Ananya",
        email="ananya@example.com",
        start_time=slots_res["slots"][0]["start_time"],
        reason="Follow-up consultation",
        prescription_id=rx["id"],
        tool_context=ctx,
    )
    assert video_res["ok"] is True
    assert video_res["appointment"]["video_join_url"].startswith("https://")
    assert db.get_prescription(rx["id"])["linked_type"] == "appointment"

    esc_res = await tools["escalate_to_staff"](reason="Patient asked for dosage advice", tool_context=ctx)
    assert esc_res["ok"] is True
    assert db.get_conversation(conv["id"])["escalated"] == 1


async def test_adk_agent_seeds_history_and_returns_final_runner_response(test_settings):
    db, _, toolkit = _build_toolkit(test_settings)
    captured = {}

    class FakeRunner:
        def __init__(self, *, app_name, agent, session_service):
            captured["app_name"] = app_name
            captured["agent"] = agent
            captured["session_service"] = session_service

        async def run_async(self, *, user_id, session_id, new_message):
            captured["user_id"] = user_id
            captured["session_id"] = session_id
            captured["new_message"] = new_message
            session = await captured["session_service"].get_session(
                app_name=captured["app_name"],
                user_id=user_id,
                session_id=session_id,
            )
            captured["session_state"] = dict(session.state)
            captured["seeded_events"] = len(session.events)
            yield SimpleNamespace(
                is_final_response=lambda: True,
                content=SimpleNamespace(
                    parts=[SimpleNamespace(text="Your clinic hours are Mon-Sat 9 AM - 8 PM.")]
                ),
            )

    adk_agent = AdkAgent(api_key="test-key", model="gemini-4-hydrogen", runner_factory=FakeRunner)
    reply = await adk_agent.generate_reply(
        toolkit=toolkit,
        business_settings=db.get_all_settings(),
        history=[
            {"sender": "patient", "text": "Hi"},
            {"sender": "ai", "text": "Hello! How can I help?"},
            {"sender": "patient", "text": "What are your clinic hours?"},
        ],
        patient_phone="+919876500222",
        conversation_id=42,
        prescription_attachment=({"id": 7, "mime_type": "image/png"}, b"\x89PNG\r\n\x1a\n"),
    )

    assert reply == "Your clinic hours are Mon-Sat 9 AM - 8 PM."
    assert captured["session_state"] == {"patient_phone": "+919876500222", "conversation_id": 42}
    assert captured["seeded_events"] == 2
    assert len(captured["new_message"].parts) == 3  # text + rx metadata + rx bytes


async def test_adk_agent_requires_api_key_when_no_runner_factory(test_settings):
    db, _, toolkit = _build_toolkit(test_settings)
    adk_agent = AdkAgent(api_key="", model="gemini-4-hydrogen")
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        await adk_agent.generate_reply(
            toolkit=toolkit,
            business_settings=db.get_all_settings(),
            history=[{"sender": "patient", "text": "Hi"}],
            patient_phone="+919876500333",
            conversation_id=1,
        )


def test_create_app_uses_adk_agent_when_gemini_key_is_set(test_settings):
    settings = test_settings.model_copy(update={"gemini_api_key": "fake-live-key"})
    app = create_app(settings=settings)
    assert isinstance(app.state.services.chat.agent, AdkAgent)
