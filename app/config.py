from functools import lru_cache
import hashlib
import hmac
import secrets

from pydantic_settings import BaseSettings, SettingsConfigDict


def hash_password(password: str, iterations: int = 200_000) -> str:
    """Hash a plaintext password using PBKDF2-SHA256."""
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), iterations)
    return f"pbkdf2_sha256${iterations}${salt}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored PBKDF2-SHA256 hash."""
    try:
        scheme, iter_str, salt, expected_hex = stored_hash.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
    except ValueError:
        return False
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), iterations)
    return hmac.compare_digest(digest.hex(), expected_hex)


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_env: str = "dev"
    database_path: str = "data/clinic_bot.db"
    prescription_dir: str = "data/prescriptions"
    allow_mock_integrations: bool = True

    admin_username: str = "admin"
    admin_password: str = "change-me-in-production"
    admin_password_hash: str = ""
    session_secret: str = "dev-insecure-session-secret-change-me"

    gemini_api_key: str = ""
    gemini_model: str = "gemini-4-hydrogen"

    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    groq_vision_model: str = "qwen/qwen3.8-27b"
    groq_base_url: str = "https://api.groq.com/openai/v1"

    calendly_api_token: str = ""
    calendly_video_event_type_uri: str = ""
    calendly_timezone: str = "Asia/Kolkata"

    whatsapp_access_token: str = ""
    whatsapp_phone_number_id: str = ""
    whatsapp_verify_token: str = ""
    whatsapp_app_secret: str = ""

    def resolved_admin_password_hash(self) -> str:
        """Return configured password hash, or derive one from admin_password."""
        if self.admin_password_hash:
            return self.admin_password_hash
        return hash_password(self.admin_password)


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
