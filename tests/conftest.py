from pathlib import Path

import pytest

from app.config import Settings


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    return Settings(
        app_env="test",
        database_path=str(tmp_path / "test_clinic.db"),
        prescription_dir=str(tmp_path / "prescriptions"),
        allow_mock_integrations=True,
        admin_username="admin",
        admin_password="test-password-123",
        session_secret="test-session-secret-key",
        gemini_api_key="",
        groq_api_key="",
        calendly_api_token="",
        calendly_video_event_type_uri="https://api.calendly.com/event_types/TEST_VIDEO",
        whatsapp_access_token="",
        whatsapp_phone_number_id="",
        whatsapp_verify_token="",
        whatsapp_app_secret="",
    )
