# Clinic & Medical Shop WhatsApp Business AI Agent — Design Spec

**Date:** 2026-12-19
**Status:** Approved for Phase 1 Backend Implementation

## 1. Goal & Phased Delivery

Build a self-contained Python backend service for a **Clinic & Medical Shop (Pharmacy)** WhatsApp Business AI Assistant that interacts with customers naturally, handles clinic appointments and medicine orders on behalf of the owner, books Online Video consultations via **Calendly**, accepts prescription uploads, enforces strict medical safety boundaries, and provides a password-protected Admin Web Panel.

Delivery is split into two phases:
- **Phase 1 (Current):** Core backend functionality—SQLite database & repositories, Calendly integration, prescription file storage, Google Gemini AI agent with guardrailed tool calls, local Chat Simulator API/UI, and password-protected Admin Web Panel—fully tested with `pytest`.
- **Phase 2 (Next):** Connect live Meta WhatsApp Cloud API webhooks (`GET/POST /webhook/whatsapp`, `X-Hub-Signature-256` verification, async background processing, Graph API text/interactive messaging, and prescription media download).

## 2. Global Constraints

- Runtime: Python 3.14 managed via `uv` (`pyproject.toml` + `uv.lock`).
- Framework: FastAPI + Uvicorn + Pydantic v2 + SQLite (`sqlite3`, WAL mode).
- AI SDK: `google-genai` (Google Gemini API) with function/tool calling and multimodal image/PDF parts.
- External Meet Integration: Calendly REST API v2 (`GET /event_type_available_times`, `POST /invitees`, `POST /scheduled_events/{uuid}/cancellation`) via `httpx`.
- Admin Auth: Session-cookie authentication (`itsdangerous` HMAC-signed cookies) with PBKDF2-SHA256 hashed admin password configured via environment variables (`ADMIN_USERNAME`, `ADMIN_PASSWORD` / `ADMIN_PASSWORD_HASH`, `SESSION_SECRET`).
- Strict Medical Safety: The AI agent must never diagnose conditions, prescribe medications, or interpret clinical lab/symptom results. Clinical questions or requests for human help must trigger `escalate_to_staff`.
- TDD & Verification: Every backend module and endpoint is implemented test-first with `pytest` and verified before moving forward.

## 3. Architecture & Directory Structure

```text
whatsappbot/
├── app/
│   ├── __init__.py
│   ├── config.py              # Pydantic settings loaded from .env / environment
│   ├── main.py                # FastAPI app factory, lifespan DB init, routers
│   ├── db/
│   │   ├── __init__.py
│   │   ├── connection.py      # SQLite connection helper + schema initialization
│   │   └── repositories.py    # Patient, Conversation, Message, Appointment, Order, Prescription, Settings repos
│   ├── integrations/
│   │   ├── __init__.py
│   │   └── calendly.py        # Calendly API v2 client + LocalMockCalendly fallback for tests/dev
│   ├── services/
│   │   ├── __init__.py
│   │   ├── prescriptions.py   # MIME/size validation + disk storage under data/prescriptions/
│   │   ├── clinic.py          # In-clinic, Home Visit, and Calendly Online Video booking services
│   │   ├── pharmacy.py        # One-time Online Order & Monthly Order refill services
│   │   └── chat.py            # Orchestrates patient message -> Gemini agent -> reply/persistence
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── prompts.py         # Medical-safety system prompt & business context builder
│   │   ├── tools.py           # Typed tool functions exposed to Gemini
│   │   └── gemini_agent.py    # Gemini conversation runner + fallback error handling
│   ├── api/
│   │   ├── __init__.py
│   │   ├── auth.py            # Admin session cookie sign/verify + FastAPI dependency
│   │   ├── simulator.py       # POST /api/simulator/message & prescription upload for Phase 1 testing
│   │   └── admin.py           # JSON APIs + HTML routes for Admin Web Panel
│   └── templates/             # Jinja2 HTML/CSS/JS templates for Admin Panel & Simulator
├── tests/
│   ├── conftest.py
│   ├── test_db.py
│   ├── test_prescriptions.py
│   ├── test_calendly.py
│   ├── test_services.py
│   ├── test_agent.py
│   └── test_api.py
├── data/                      # Runtime SQLite DB + prescriptions (gitignored)
├── .env.example
└── pyproject.toml
```

## 4. SQLite Schema (`app/db/connection.py`)

1. **`patients`**:
   - `id` INTEGER PRIMARY KEY AUTOINCREMENT
   - `phone` TEXT UNIQUE NOT NULL
   - `name` TEXT
   - `email` TEXT
   - `default_address` TEXT
   - `created_at` TEXT NOT NULL
2. **`conversations`**:
   - `id` INTEGER PRIMARY KEY AUTOINCREMENT
   - `patient_id` INTEGER NOT NULL REFERENCES patients(id)
   - `ai_paused` INTEGER NOT NULL DEFAULT 0
   - `escalated` INTEGER NOT NULL DEFAULT 0
   - `escalation_reason` TEXT
   - `updated_at` TEXT NOT NULL
3. **`messages`**:
   - `id` INTEGER PRIMARY KEY AUTOINCREMENT
   - `conversation_id` INTEGER NOT NULL REFERENCES conversations(id)
   - `external_message_id` TEXT UNIQUE
   - `sender` TEXT NOT NULL (`patient` | `ai` | `staff`)
   - `text` TEXT NOT NULL DEFAULT ''
   - `media_path` TEXT
   - `media_mime` TEXT
   - `created_at` TEXT NOT NULL
4. **`prescriptions`**:
   - `id` INTEGER PRIMARY KEY AUTOINCREMENT
   - `patient_id` INTEGER NOT NULL REFERENCES patients(id)
   - `file_path` TEXT NOT NULL
   - `mime_type` TEXT NOT NULL
   - `notes` TEXT NOT NULL DEFAULT ''
   - `linked_type` TEXT (`appointment` | `order` | NULL)
   - `linked_id` INTEGER
   - `created_at` TEXT NOT NULL
5. **`appointments`**:
   - `id` INTEGER PRIMARY KEY AUTOINCREMENT
   - `patient_id` INTEGER NOT NULL REFERENCES patients(id)
   - `appointment_type` TEXT NOT NULL (`in_clinic` | `video` | `home_visit`)
   - `doctor_name` TEXT
   - `scheduled_at` TEXT NOT NULL
   - `address` TEXT
   - `landmark` TEXT
   - `reason` TEXT NOT NULL
   - `status` TEXT NOT NULL DEFAULT 'confirmed' (`confirmed` | `pending` | `completed` | `cancelled`)
   - `calendly_event_uri` TEXT
   - `calendly_invitee_uri` TEXT
   - `video_join_url` TEXT
   - `reschedule_url` TEXT
   - `prescription_id` INTEGER REFERENCES prescriptions(id)
   - `created_at` TEXT NOT NULL
6. **`medicine_orders`**:
   - `id` INTEGER PRIMARY KEY AUTOINCREMENT
   - `patient_id` INTEGER NOT NULL REFERENCES patients(id)
   - `order_type` TEXT NOT NULL (`one_time` | `monthly`)
   - `items_json` TEXT NOT NULL
   - `delivery_mode` TEXT NOT NULL (`delivery` | `pickup`)
   - `delivery_address` TEXT
   - `prescription_id` INTEGER REFERENCES prescriptions(id)
   - `status` TEXT NOT NULL DEFAULT 'pending' (`pending` | `confirmed` | `dispatched` | `delivered` | `cancelled`)
   - `next_refill_date` TEXT
   - `refill_interval_days` INTEGER NOT NULL DEFAULT 30
   - `created_at` TEXT NOT NULL
7. **`business_settings`**:
   - `key` TEXT PRIMARY KEY
   - `value_json` TEXT NOT NULL

## 5. Core Workflows & Interfaces

### 5.1 Clinic Bookings (`app/services/clinic.py` & `app/integrations/calendly.py`)
- **In-Clinic Appointment:** Requires patient `name`, `phone`, `scheduled_at` (ISO datetime/slot), and `reason`; optional `doctor_name` and `prescription_id`. Validates non-empty fields and stores `appointment_type="in_clinic"`.
- **Home Visit Appointment:** Requires patient `name`, `phone`, `scheduled_at`, `address`, and `reason`; optional `landmark` and `prescription_id`. Stores `appointment_type="home_visit"`.
- **Online Video Consultation (Calendly):**
  - `CalendlyClient.list_available_slots(start_time, end_time)` calls `GET https://api.calendly.com/event_type_available_times` using `CALENDLY_VIDEO_EVENT_TYPE_URI` and returns available `start_time` slots.
  - `CalendlyClient.create_invitee_booking(event_type_uri, start_time, name, email, phone, reason)` calls `POST https://api.calendly.com/invitees`. From the `201` response (`resource`), it extracts `uri` (`calendly_invitee_uri`), `event` (`calendly_event_uri`), `reschedule_url`, and `location.join_url` (or queries `GET /scheduled_events/{uuid}` if location details live on the event).
  - If Calendly returns HTTP `400`/`409`/`422` (e.g., slot just taken), `CalendlySlotUnavailableError` is raised and returned cleanly to the AI agent so it suggests alternative slots.
  - When `CALENDLY_API_TOKEN` is unset (local dev/tests), `LocalMockCalendlyClient` provides deterministic slots and join URLs (`https://meet.example.local/video-...`) when enabled via `ALLOW_MOCK_INTEGRATIONS=true`.

### 5.2 Medical Shop Orders (`app/services/pharmacy.py`)
- **One-Time Online Order:** Accepts `name`, `phone`, `items` (list of `{name, quantity, notes}`), `delivery_mode` (`delivery` | `pickup`), optional `delivery_address` (required if `delivery_mode == "delivery"`), and optional `prescription_id`. Saves `order_type="one_time"`.
- **Monthly Order (Recurring Refill):** Same inputs plus optional `start_date` and `refill_interval_days` (default `30`). Saves `order_type="monthly"` and computes `next_refill_date = start_date + timedelta(days=refill_interval_days)`.
- **Due Refills Query:** `list_due_monthly_orders(as_of_date)` returns active monthly orders whose `next_refill_date <= as_of_date` so staff see them in the Admin Web Panel.

### 5.3 Prescriptions (`app/services/prescriptions.py`)
- Validates MIME type against `{"image/jpeg", "image/png", "image/webp", "application/pdf"}` and size `<= 10 MB`.
- Saves file with a safe UUID filename under `data/prescriptions/` and records a `prescriptions` row.
- Links `prescription_id` to `appointments` or `medicine_orders` when attached during booking/ordering.

### 5.4 Gemini AI Agent (`app/agent/`)
- Builds system prompt with clinic/pharmacy hours, doctors, fees, delivery areas, FAQs, and explicit medical-safety rules.
- Sends conversation history (last 20 messages) plus latest uploaded prescription image/PDF (if attached to the current turn) to Gemini (`google-genai`).
- Registers tool functions: `get_business_info`, `check_video_slots`, `book_video_consultation`, `book_in_clinic_appointment`, `book_home_visit`, `create_medicine_order`, `create_monthly_order`, `escalate_to_staff`.
- If `ai_paused` is true on the conversation, `ChatService` stores the incoming patient message and returns without generating an AI reply so staff control the conversation.
- If Gemini raises an exception or `GEMINI_API_KEY` is missing in production, logs the failure and replies with a safe fallback message.

### 5.5 Admin Web Panel & Simulator (`app/api/`)
- Protected admin routes (`/admin`, `/api/admin/*`) redirect or return `401` unless a valid signed session cookie is present.
- Admin capabilities: view/filter Appointments (including adding/editing `video_join_url` if needed), view One-Time & Monthly Orders + Due Refills, view/download linked Prescriptions, inspect Live Chats, toggle `ai_paused`, send manual staff replies, and update `business_settings`.
- Local Simulator (`/simulator`, `POST /api/simulator/message`, `POST /api/simulator/prescription`) protected under admin session (or open when `APP_ENV=dev` with local binding) so Phase 1 can be tested interactively in the browser.
