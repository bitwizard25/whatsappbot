from dataclasses import dataclass
import logging
from pathlib import Path

from fastapi import FastAPI, Request, status
from fastapi.responses import RedirectResponse

logger = logging.getLogger(__name__)

from app.agent.adk_agent import AdkAgent
from app.agent.fallback import FallbackAgent
from app.agent.gemini_agent import BaseAgent, LocalDemoAgent
from app.agent.groq_agent import GroqAgent
from app.agent.tools import AgentToolkit
from app.api.admin import router as admin_router
from app.api.auth import AdminPageUnauthorized, router as auth_router
from app.api.simulator import router as simulator_router
from app.api.whatsapp import router as whatsapp_router
from app.config import Settings, get_settings
from app.db.connection import init_db
from app.db.repositories import Database
from app.integrations.calendly import CalendlyClient, CalendlyProvider, LocalMockCalendlyClient
from app.integrations.whatsapp import WhatsAppClient
from app.services.chat import ChatService
from app.services.clinic import ClinicService
from app.services.pharmacy import PharmacyService
from app.services.prescriptions import PrescriptionService


@dataclass
class ServiceContainer:
    db: Database
    prescriptions: PrescriptionService
    calendly: CalendlyProvider
    clinic: ClinicService
    pharmacy: PharmacyService
    toolkit: AgentToolkit
    chat: ChatService
    whatsapp_client: WhatsAppClient | None = None


def build_services(
    settings: Settings,
    agent: BaseAgent | None = None,
    calendly_client: CalendlyProvider | None = None,
    whatsapp_client: WhatsAppClient | None = None,
) -> ServiceContainer:
    init_db(settings.database_path)
    db = Database(settings.database_path)
    prescriptions = PrescriptionService(db, Path(settings.prescription_dir))

    if calendly_client is not None:
        calendly = calendly_client
    elif settings.calendly_api_token:
        calendly = CalendlyClient(api_token=settings.calendly_api_token)
    elif settings.allow_mock_integrations:
        calendly = LocalMockCalendlyClient()
    else:
        calendly = CalendlyClient(api_token="")

    clinic = ClinicService(
        db=db,
        calendly=calendly,
        default_video_event_type_uri=settings.calendly_video_event_type_uri,
        timezone_name=settings.calendly_timezone,
    )
    pharmacy = PharmacyService(db=db)
    toolkit = AgentToolkit(db=db, clinic=clinic, pharmacy=pharmacy, prescriptions=prescriptions)

    if agent is not None:
        resolved_agent = agent
    elif settings.gemini_api_key and settings.groq_api_key:
        resolved_agent = FallbackAgent(
            primary=AdkAgent(api_key=settings.gemini_api_key, model=settings.gemini_model),
            fallback=GroqAgent(
                api_key=settings.groq_api_key,
                model=settings.groq_model,
                vision_model=settings.groq_vision_model,
                base_url=settings.groq_base_url,
            ),
        )
    elif settings.gemini_api_key:
        resolved_agent = AdkAgent(api_key=settings.gemini_api_key, model=settings.gemini_model)
    elif settings.groq_api_key:
        resolved_agent = GroqAgent(
            api_key=settings.groq_api_key,
            model=settings.groq_model,
            vision_model=settings.groq_vision_model,
            base_url=settings.groq_base_url,
        )
    elif settings.allow_mock_integrations:
        resolved_agent = LocalDemoAgent()
    else:
        resolved_agent = AdkAgent(api_key="", model=settings.gemini_model)

    if whatsapp_client is not None:
        resolved_whatsapp = whatsapp_client
    elif settings.whatsapp_access_token and settings.whatsapp_phone_number_id:
        resolved_whatsapp = WhatsAppClient(
            access_token=settings.whatsapp_access_token,
            phone_number_id=settings.whatsapp_phone_number_id,
        )
    else:
        resolved_whatsapp = None

    chat = ChatService(db=db, toolkit=toolkit, agent=resolved_agent)
    return ServiceContainer(
        db=db,
        prescriptions=prescriptions,
        calendly=calendly,
        clinic=clinic,
        pharmacy=pharmacy,
        toolkit=toolkit,
        chat=chat,
        whatsapp_client=resolved_whatsapp,
    )


def create_app(
    settings: Settings | None = None,
    agent: BaseAgent | None = None,
    calendly_client: CalendlyProvider | None = None,
    whatsapp_client: WhatsAppClient | None = None,
) -> FastAPI:
    resolved_settings = settings or get_settings()
    if resolved_settings.app_env.lower() in {"prod", "production"}:
        if (
            resolved_settings.session_secret.startswith(("dev-insecure-", "change-this-"))
            or len(resolved_settings.session_secret) < 16
        ):
            raise RuntimeError(
                "SESSION_SECRET must be set to a strong secret (>=16 chars, not a default placeholder) in production."
            )
        if (
            not resolved_settings.admin_password_hash
            and resolved_settings.admin_password == "change-me-in-production"
        ):
            raise RuntimeError(
                "ADMIN_PASSWORD_HASH or a non-default ADMIN_PASSWORD must be configured in production."
            )
        if not resolved_settings.whatsapp_app_secret:
            raise RuntimeError(
                "WHATSAPP_APP_SECRET must be configured in production for webhook signature verification."
            )
        if not resolved_settings.gemini_api_key and not resolved_settings.groq_api_key:
            logger.warning("Neither GEMINI_API_KEY nor GROQ_API_KEY is set in production; AI replies will fail unless mocks are enabled.")
    app = FastAPI(title="Clinic & Medical Shop WhatsApp AI Assistant", version="0.1.0")
    app.state.settings = resolved_settings
    app.state.admin_password_hash = resolved_settings.resolved_admin_password_hash()
    app.state.services = build_services(
        resolved_settings,
        agent=agent,
        calendly_client=calendly_client,
        whatsapp_client=whatsapp_client,
    )

    @app.exception_handler(AdminPageUnauthorized)
    async def _redirect_to_login(_request: Request, _exc: AdminPageUnauthorized):
        return RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)

    @app.api_route("/health", methods=["GET", "HEAD"])
    async def health():
        return {"status": "ok", "env": resolved_settings.app_env}

    app.include_router(auth_router)
    app.include_router(admin_router)
    app.include_router(simulator_router)
    app.include_router(whatsapp_router)
    return app


app = create_app()
