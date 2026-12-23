from pathlib import Path
from typing import Any

from app.agent.adk_agent import AdkAgent
from app.agent.fallback import FallbackAgent
from app.agent.gemini_agent import BaseAgent, LocalDemoAgent
from app.agent.groq_agent import GroqAgent
from app.config import Settings
from app.main import create_app


class _DummyAgent(BaseAgent):
    async def generate_reply(
        self,
        toolkit,
        business_settings,
        history,
        patient_phone,
        conversation_id,
        prescription_attachment=None,
    ) -> str:
        return "custom"


def _make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "app_env": "test",
        "database_path": str(tmp_path / "wiring.db"),
        "prescription_dir": str(tmp_path / "rx"),
        "allow_mock_integrations": True,
        "admin_username": "admin",
        "admin_password": "test-password-123",
        "admin_password_hash": "",
        "session_secret": "strong-test-session-secret-1234",
        "whatsapp_app_secret": "wa-secret-123",
        "gemini_api_key": "",
        "gemini_model": "gemini-4-hydrogen",
        "groq_api_key": "",
        "groq_model": "llama-3.3-70b-versatile",
        "groq_base_url": "https://api.groq.com/openai/v1",
    }
    defaults.update(overrides)
    return Settings(**defaults)


def test_agent_wiring_gemini_only(tmp_path: Path):
    settings = _make_settings(tmp_path, gemini_api_key="gem-key", groq_api_key="")
    app = create_app(settings=settings)
    assert isinstance(app.state.services.chat.agent, AdkAgent)


def test_agent_wiring_gemini_plus_groq_uses_fallback(tmp_path: Path):
    settings = _make_settings(
        tmp_path,
        gemini_api_key="gem-key",
        gemini_model="gemini-4-hydrogen",
        groq_api_key="groq-key",
        groq_model="llama-3.3-70b-versatile",
        groq_base_url="https://api.groq.example/openai/v1",
    )
    app = create_app(settings=settings)
    agent = app.state.services.chat.agent
    assert isinstance(agent, FallbackAgent)
    assert isinstance(agent.primary, AdkAgent)
    assert isinstance(agent.fallback, GroqAgent)
    assert agent.fallback.api_key == "groq-key"
    assert agent.fallback.model == "llama-3.3-70b-versatile"
    assert agent.fallback.base_url == "https://api.groq.example/openai/v1"


def test_agent_wiring_groq_only(tmp_path: Path):
    settings = _make_settings(
        tmp_path,
        gemini_api_key="",
        groq_api_key="groq-only-key",
        groq_model="custom-groq-model",
    )
    app = create_app(settings=settings)
    agent = app.state.services.chat.agent
    assert isinstance(agent, GroqAgent)
    assert agent.api_key == "groq-only-key"
    assert agent.model == "custom-groq-model"


def test_agent_wiring_neither_with_mocks_uses_local_demo(tmp_path: Path):
    settings = _make_settings(
        tmp_path,
        gemini_api_key="",
        groq_api_key="",
        allow_mock_integrations=True,
    )
    app = create_app(settings=settings)
    assert isinstance(app.state.services.chat.agent, LocalDemoAgent)


def test_agent_wiring_neither_without_mocks_uses_adk_agent(tmp_path: Path):
    settings = _make_settings(
        tmp_path,
        gemini_api_key="",
        groq_api_key="",
        allow_mock_integrations=False,
    )
    app = create_app(settings=settings)
    assert isinstance(app.state.services.chat.agent, AdkAgent)


def test_agent_wiring_custom_override_wins(tmp_path: Path):
    custom = _DummyAgent()
    settings = _make_settings(tmp_path, gemini_api_key="gem-key", groq_api_key="groq-key")
    app = create_app(settings=settings, agent=custom)
    assert app.state.services.chat.agent is custom


def test_prod_startup_allows_empty_groq_api_key(tmp_path: Path):
    settings = _make_settings(
        tmp_path,
        app_env="production",
        gemini_api_key="gem-key",
        groq_api_key="",
    )
    app = create_app(settings=settings)
    assert isinstance(app.state.services.chat.agent, AdkAgent)
