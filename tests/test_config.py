from app.config import Settings, hash_password, verify_password


def test_settings_defaults_and_env_override(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "bot.db"))
    monkeypatch.setenv("ADMIN_USERNAME", "clinic_admin")
    settings = Settings()
    assert settings.database_path.endswith("bot.db")
    assert settings.admin_username == "clinic_admin"
    assert settings.calendly_timezone == "Asia/Kolkata"


def test_password_hash_and_verify():
    hashed = hash_password("S3cur3Clinic!")
    assert hashed != "S3cur3Clinic!"
    assert hashed.startswith("pbkdf2_sha256$")
    assert verify_password("S3cur3Clinic!", hashed) is True
    assert verify_password("wrong", hashed) is False
    assert verify_password("S3cur3Clinic!", "malformed") is False
