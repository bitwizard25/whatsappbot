# Clinic & Medical Shop WhatsApp AI Agent — Phase 1 Backend Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and test the complete Phase 1 Python FastAPI backend—SQLite storage, prescription file handling, Calendly Online Video booking integration, Gemini AI agent with medical-safety tool calling, local Chat Simulator API/UI, and password-protected Admin Web Panel—ready for Phase 2 Meta WhatsApp Cloud API hookup.

**Architecture:** Modular single-server FastAPI monolith (`app/config.py`, `app/db/`, `app/integrations/calendly.py`, `app/services/`, `app/agent/`, `app/api/`) backed by SQLite in WAL mode. All domain mutations happen inside typed service functions called by both Gemini tools and admin endpoints, with deterministic mock/dependency-injection boundaries for Calendly and Gemini in automated tests.

**Tech Stack:** Python 3.14, `uv`, FastAPI, Uvicorn, Pydantic v2, `pydantic-settings`, `httpx`, `google-genai`, `jinja2`, `python-multipart`, `itsdangerous`, `pytest`.

**Spec:** `docs/superpowers/specs/2026-12-19-clinic-whatsapp-bot-design.md`

## Global Constraints

- Runtime: Python 3.14 managed via `uv` (`pyproject.toml` + `uv.lock`).
- Framework: FastAPI + Uvicorn + Pydantic v2 + SQLite (`sqlite3`, WAL mode).
- AI SDK: `google-genai` (Google Gemini API) with function/tool calling and multimodal image/PDF parts.
- External Meet Integration: Calendly REST API v2 (`GET /event_type_available_times`, `POST /invitees`, `POST /scheduled_events/{uuid}/cancellation`) via `httpx`.
- Admin Auth: Session-cookie authentication (`itsdangerous` HMAC-signed cookies) with PBKDF2-SHA256 hashed admin password configured via environment variables (`ADMIN_USERNAME`, `ADMIN_PASSWORD` / `ADMIN_PASSWORD_HASH`, `SESSION_SECRET`).
- Strict Medical Safety: The AI agent must never diagnose conditions, prescribe medications, or interpret clinical lab/symptom results. Clinical questions or requests for human help must trigger `escalate_to_staff`.
- TDD & Verification: Every backend module and endpoint is implemented test-first with `pytest` and verified before moving forward.

---

### Task 1: Project Scaffolding & Configuration (`pyproject.toml`, `.env.example`, `app/config.py`)

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `.env.example`
- Create: `app/__init__.py`
- Create: `app/config.py`
- Create: `tests/conftest.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `Settings` (`app.config.Settings`), `get_settings() -> Settings`, `hash_password(password: str) -> str`, `verify_password(password: str, stored_hash: str) -> bool`.

- [ ] **Step 1: Initialize git & project packaging files**

Create `.gitignore`, `pyproject.toml`, `.env.example`, and install dependencies with `uv sync`.

- [ ] **Step 2: Write failing config & password hashing tests**

```python
from app.config import Settings, hash_password, verify_password


def test_settings_defaults_and_env_override(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "bot.db"))
    monkeypatch.setenv("ADMIN_USERNAME", "clinic_admin")
    settings = Settings()
    assert settings.database_path.endswith("bot.db")
    assert settings.admin_username == "clinic_admin"


def test_password_hash_and_verify():
    hashed = hash_password("S3cur3Clinic!")
    assert hashed != "S3cur3Clinic!"
    assert verify_password("S3cur3Clinic!", hashed) is True
    assert verify_password("wrong", hashed) is False
```

- [ ] **Step 3: Run test to verify it fails**

Run: `uv run pytest tests/test_config.py -v`

- [ ] **Step 4: Implement `app/config.py` and verify tests pass**

Run: `uv run pytest tests/test_config.py -v`

---

### Task 2: SQLite Schema & Repositories (`app/db/connection.py`, `app/db/repositories.py`)

**Files:**
- Create: `app/db/__init__.py`
- Create: `app/db/connection.py`
- Create: `app/db/repositories.py`
- Test: `tests/test_db.py`

**Interfaces:**
- Consumes: `Settings.database_path`
- Produces:
  - `init_db(db_path: str) -> None`
  - `get_connection(db_path: str) -> sqlite3.Connection`
  - `Database` repository facade with methods:
    - `upsert_patient(phone: str, name: str | None = None, email: str | None = None, default_address: str | None = None) -> dict`
    - `get_patient_by_phone(phone: str) -> dict | None`
    - `get_or_create_conversation(patient_id: int) -> dict`
    - `set_conversation_state(conversation_id: int, ai_paused: bool | None = None, escalated: bool | None = None, escalation_reason: str | None = None) -> dict`
    - `add_message(conversation_id: int, sender: str, text: str, external_message_id: str | None = None, media_path: str | None = None, media_mime: str | None = None) -> dict | None` (returns `None` on duplicate `external_message_id`)
    - `list_messages(conversation_id: int, limit: int = 20) -> list[dict]`
    - `create_prescription(...) -> dict`, `get_prescription(prescription_id: int) -> dict | None`, `link_prescription(prescription_id: int, linked_type: str, linked_id: int) -> None`, `list_prescriptions(patient_id: int | None = None) -> list[dict]`
    - `create_appointment(...) -> dict`, `list_appointments(appointment_type: str | None = None, status: str | None = None) -> list[dict]`, `update_appointment(...) -> dict | None`
    - `create_order(...) -> dict`, `list_orders(order_type: str | None = None, status: str | None = None) -> list[dict]`, `list_due_monthly_orders(as_of_date: str) -> list[dict]`, `update_order_status(order_id: int, status: str) -> dict | None`
    - `get_all_settings() -> dict`, `update_setting(key: str, value: object) -> None`

- [ ] **Step 1: Write failing tests for schema, patient upsert, message deduplication, appointments, orders, and business settings defaults**
- [ ] **Step 2: Run `uv run pytest tests/test_db.py -v` and verify it fails**
- [ ] **Step 3: Implement `app/db/connection.py` and `app/db/repositories.py`**
- [ ] **Step 4: Run `uv run pytest tests/test_db.py -v` and verify all pass**

---

### Task 3: Prescription Validation & Storage Service (`app/services/prescriptions.py`)

**Files:**
- Create: `app/services/__init__.py`
- Create: `app/services/prescriptions.py`
- Test: `tests/test_prescriptions.py`

**Interfaces:**
- Consumes: `Database` (`app.db.repositories`)
- Produces:
  - `PrescriptionValidationError(ValueError)`
  - `PrescriptionService(db: Database, storage_dir: Path, max_bytes: int = 10 * 1024 * 1024)`
  - `save_prescription(phone: str, filename: str, content: bytes, mime_type: str, notes: str = "") -> dict`
  - `read_prescription_bytes(prescription_id: int) -> tuple[dict, bytes]`

- [ ] **Step 1: Write failing tests for valid image/PDF upload, invalid MIME rejection, oversized payload rejection, and safe path storage**
- [ ] **Step 2: Run `uv run pytest tests/test_prescriptions.py -v` and verify it fails**
- [ ] **Step 3: Implement `app/services/prescriptions.py`**
- [ ] **Step 4: Run `uv run pytest tests/test_prescriptions.py -v` and verify all pass**

---

### Task 4: Calendly Integration Client (`app/integrations/calendly.py`)

**Files:**
- Create: `app/integrations/__init__.py`
- Create: `app/integrations/calendly.py`
- Test: `tests/test_calendly.py`

**Interfaces:**
- Produces:
  - `CalendlyError(RuntimeError)`, `CalendlySlotUnavailableError(CalendlyError)`
  - `CalendlySlot`, `CalendlyBookingResult` (Pydantic models)
  - `CalendlyClient` (uses `httpx.AsyncClient` against `https://api.calendly.com`)
    - `list_available_slots(event_type_uri: str, start_time: str, end_time: str) -> list[CalendlySlot]`
    - `create_invitee_booking(event_type_uri: str, start_time: str, name: str, email: str, phone: str, reason: str, timezone: str = "Asia/Kolkata") -> CalendlyBookingResult`
    - `cancel_event(event_uri: str, reason: str = "") -> None`
  - `LocalMockCalendlyClient` (deterministic slots + booking for local Phase 1 testing when `ALLOW_MOCK_INTEGRATIONS=true` and no token set)

- [ ] **Step 1: Write failing tests using `httpx.MockTransport` covering `list_available_slots`, `create_invitee_booking` (extracting `join_url` from response or `GET /scheduled_events/{uuid}`), `409/422` slot conflict raising `CalendlySlotUnavailableError`, and `LocalMockCalendlyClient`**
- [ ] **Step 2: Run `uv run pytest tests/test_calendly.py -v` and verify it fails**
- [ ] **Step 3: Implement `app/integrations/calendly.py`**
- [ ] **Step 4: Run `uv run pytest tests/test_calendly.py -v` and verify all pass**

---

### Task 5: Clinic & Pharmacy Domain Services (`app/services/clinic.py`, `app/services/pharmacy.py`)

**Files:**
- Create: `app/services/clinic.py`
- Create: `app/services/pharmacy.py`
- Test: `tests/test_services.py`

**Interfaces:**
- Consumes: `Database`, `CalendlyClient | LocalMockCalendlyClient`
- Produces:
  - `ClinicService`:
    - `check_video_slots(start_date: str, days: int = 3) -> list[dict]`
    - `book_in_clinic(name: str, phone: str, scheduled_at: str, reason: str, doctor_name: str | None = None, prescription_id: int | None = None) -> dict`
    - `book_home_visit(name: str, phone: str, scheduled_at: str, address: str, reason: str, landmark: str | None = None, prescription_id: int | None = None) -> dict`
    - `book_video_consultation(name: str, phone: str, email: str, start_time: str, reason: str, prescription_id: int | None = None) -> dict`
  - `PharmacyService`:
    - `create_online_order(name: str, phone: str, items: list[dict], delivery_mode: str, delivery_address: str | None = None, prescription_id: int | None = None) -> dict`
    - `create_monthly_order(name: str, phone: str, items: list[dict], delivery_mode: str, delivery_address: str | None = None, start_date: str | None = None, refill_interval_days: int = 30, prescription_id: int | None = None) -> dict`
    - `list_due_monthly_orders(as_of_date: str | None = None) -> list[dict]`

- [ ] **Step 1: Write failing tests for all 3 clinic appointment types (including Calendly video booking + conflict propagation + prescription linking) and both pharmacy order types (including delivery address validation and monthly refill due date calculation)**
- [ ] **Step 2: Run `uv run pytest tests/test_services.py -v` and verify it fails**
- [ ] **Step 3: Implement `app/services/clinic.py` and `app/services/pharmacy.py`**
- [ ] **Step 4: Run `uv run pytest tests/test_services.py -v` and verify all pass**

---

### Task 6: Gemini AI Agent, Guardrailed Tools & Chat Orchestrator (`app/agent/*`, `app/services/chat.py`)

**Files:**
- Create: `app/agent/__init__.py`
- Create: `app/agent/prompts.py`
- Create: `app/agent/tools.py`
- Create: `app/agent/gemini_agent.py`
- Create: `app/services/chat.py`
- Test: `tests/test_agent.py`

**Interfaces:**
- Consumes: `Database`, `ClinicService`, `PharmacyService`, `PrescriptionService`
- Produces:
  - `build_system_prompt(business_settings: dict) -> str`
  - `AgentToolkit` (methods registered directly as Gemini tool functions: `get_business_info`, `check_video_slots`, `book_video_consultation`, `book_in_clinic_appointment`, `book_home_visit`, `create_medicine_order`, `create_monthly_order`, `escalate_to_staff`)
  - `GeminiAgent(api_key: str, model: str, client_factory=None)`
  - `ChatService(db: Database, agent: BaseAgent, prescriptions: PrescriptionService)` with `handle_incoming_message(phone: str, text: str, external_message_id: str | None = None, prescription_id: int | None = None) -> dict`

- [ ] **Step 1: Write failing tests for system prompt safety rules, `AgentToolkit` tool executions, `ChatService` handling of `ai_paused` (human takeover), deduplication by `external_message_id`, Gemini fallback error handling, and scripted Gemini tool-calling flow**
- [ ] **Step 2: Run `uv run pytest tests/test_agent.py -v` and verify it fails**
- [ ] **Step 3: Implement `app/agent/prompts.py`, `app/agent/tools.py`, `app/agent/gemini_agent.py`, and `app/services/chat.py`**
- [ ] **Step 4: Run `uv run pytest tests/test_agent.py -v` and verify all pass**

---

### Task 7: FastAPI App, Admin Auth, Admin Web Panel & Chat Simulator (`app/main.py`, `app/api/*`, `app/templates/*`)

**Files:**
- Create: `app/api/__init__.py`
- Create: `app/api/auth.py`
- Create: `app/api/simulator.py`
- Create: `app/api/admin.py`
- Create: `app/templates/base.html`
- Create: `app/templates/login.html`
- Create: `app/templates/admin.html`
- Create: `app/templates/simulator.html`
- Create: `app/main.py`
- Test: `tests/test_api.py`

**Interfaces:**
- Produces:
  - `create_app(settings: Settings | None = None, agent=None, calendly_client=None) -> FastAPI`
  - Auth endpoints: `GET /login`, `POST /login`, `POST /logout`
  - Admin endpoints (session-protected): `GET /admin`, `GET /api/admin/appointments`, `PATCH /api/admin/appointments/{id}`, `GET /api/admin/orders`, `GET /api/admin/orders/due-monthly`, `PATCH /api/admin/orders/{id}`, `GET /api/admin/prescriptions/{id}/file`, `GET /api/admin/conversations`, `GET /api/admin/conversations/{id}`, `POST /api/admin/conversations/{id}/reply`, `POST /api/admin/conversations/{id}/pause`, `GET /api/admin/settings`, `PUT /api/admin/settings`
  - Simulator endpoints (session-protected): `GET /simulator`, `POST /api/simulator/message`, `POST /api/simulator/prescription`
  - Health endpoint: `GET /health`

- [ ] **Step 1: Write failing FastAPI `TestClient` tests covering `/health`, auth redirect/401 on unauthenticated `/admin` & `/api/admin/*`, login flow, simulator chat + prescription upload, appointment status & video link update, monthly due refills API, staff takeover pause + reply, and business settings update**
- [ ] **Step 2: Run `uv run pytest tests/test_api.py -v` and verify it fails**
- [ ] **Step 3: Implement `app/api/auth.py`, `app/api/simulator.py`, `app/api/admin.py`, HTML templates, and `app/main.py`**
- [ ] **Step 4: Run full test suite `uv run pytest -v` and verify all tests pass**
