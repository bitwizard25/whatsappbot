from pathlib import Path

from app.agent.prompts import build_system_prompt
from app.agent.tools import AgentToolkit
from app.db.connection import init_db
from app.db.repositories import Database
from app.integrations.calendly import CalendlyClient, CalendlySlotUnavailableError, LocalMockCalendlyClient
from app.services.clinic import ClinicService
from app.services.pharmacy import PharmacyService
from app.services.prescriptions import PrescriptionService


def test_system_prompt_enforces_professional_client_facing_tone():
    prompt = build_system_prompt({"clinic_name": "CarePlus Clinic"})
    assert "NEVER mention internal tools" in prompt
    assert "not configured" in prompt
    assert "temporarily unavailable" in prompt


def test_adk_and_groq_share_unified_prompt_and_temperature(test_settings):
    from app.agent.adk_agent import build_adk_agent
    from app.agent.groq_agent import groq_tools
    from app.agent.tools import TOOL_SCHEMAS

    init_db(test_settings.database_path)
    db = Database(test_settings.database_path)
    settings = db.get_all_settings()
    rx = PrescriptionService(db, Path(test_settings.prescription_dir))
    clinic = ClinicService(db=db, calendly=LocalMockCalendlyClient(), default_video_event_type_uri="")
    pharmacy = PharmacyService(db=db)
    toolkit = AgentToolkit(db=db, clinic=clinic, pharmacy=pharmacy, prescriptions=rx)

    adk = build_adk_agent(toolkit=toolkit, business_settings=settings)
    assert adk.instruction == build_system_prompt(settings)
    assert adk.generate_content_config.temperature == 0.3

    # Ensure tool descriptions stay vendor-neutral across both ADK and Groq schemas
    for schema in TOOL_SCHEMAS:
        assert "calendly" not in schema["description"].lower()
    for tool in groq_tools():
        assert "calendly" not in tool["function"]["description"].lower()
    for fn in adk.tools:
        assert "calendly" not in (fn.__doc__ or "").lower()


async def test_toolkit_hides_internal_calendly_uri_and_sanitizes_errors(test_settings):
    init_db(test_settings.database_path)
    db = Database(test_settings.database_path)
    db.update_setting("calendly_video_event_type_uri", "")
    rx = PrescriptionService(db, Path(test_settings.prescription_dir))
    clinic = ClinicService(
        db=db,
        calendly=CalendlyClient(api_token=""),
        default_video_event_type_uri="",
    )
    pharmacy = PharmacyService(db=db)
    toolkit = AgentToolkit(db=db, clinic=clinic, pharmacy=pharmacy, prescriptions=rx)

    info = await toolkit.execute("get_business_info", {}, "+919876543210", 1)
    assert info["ok"] is True
    assert "calendly_video_event_type_uri" not in info["settings"]

    slots_err = await toolkit.execute(
        "check_video_slots",
        {"start_date": "2026-12-24", "days": 2},
        "+919876543210",
        1,
    )
    assert slots_err["ok"] is False
    msg = slots_err["error"].lower()
    assert "temporarily unavailable" in msg
    assert "calendly" not in msg
    assert "event_type" not in msg
    assert "not configured" not in msg


async def test_toolkit_preserves_slot_unavailable_conflict_message(test_settings):
    class _ConflictCalendly(LocalMockCalendlyClient):
        async def create_invitee_booking(self, **kwargs):
            raise CalendlySlotUnavailableError("raw calendly 409 payload")

    init_db(test_settings.database_path)
    db = Database(test_settings.database_path)
    rx = PrescriptionService(db, Path(test_settings.prescription_dir))
    clinic = ClinicService(
        db=db,
        calendly=_ConflictCalendly(),
        default_video_event_type_uri="https://api.calendly.com/event_types/EV1",
    )
    pharmacy = PharmacyService(db=db)
    toolkit = AgentToolkit(db=db, clinic=clinic, pharmacy=pharmacy, prescriptions=rx)

    err = await toolkit.execute(
        "book_video_consultation",
        {
            "name": "Asha",
            "email": "asha@example.com",
            "start_time": "2026-12-24T10:00:00Z",
            "reason": "Checkup",
        },
        "+919876543210",
        1,
    )
    assert err["ok"] is False
    assert "raw calendly 409 payload" in err["error"]
