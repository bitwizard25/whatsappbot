# Clinic & Medical Shop WhatsApp Business AI Assistant

FastAPI backend for a Clinic & Medical Shop WhatsApp Business AI Assistant with:
- **Clinic appointments**: In-Clinic visits, Home Visits, and Online Video Consultations via **Calendly**
- **Pharmacy orders**: One-time online orders (delivery/pickup) and recurring **Monthly Refill** plans
- **Prescription handling**: Image/PDF upload validation (MIME + 10 MB limit), safe local storage, and automatic linking to appointments/orders
- **Strict medical safety**: AI refuses diagnosis/prescribing/dosage advice and escalates directly to staff (auto-pausing AI)
- **Live WhatsApp Cloud API webhook**: `GET/POST /webhook/whatsapp` with HMAC-SHA256 signature verification, async processing, deduplication, and media download
- **Admin Web Panel** (`/admin`) & **Local Chat Simulator** (`/simulator`) protected by signed session cookies

## Setup

```powershell
uv sync
Copy-Item .env.example .env
```

Edit `.env` with your credentials:
- **Admin Auth**: `ADMIN_USERNAME`, `ADMIN_PASSWORD` (or `ADMIN_PASSWORD_HASH`), `SESSION_SECRET`
- **Google Gemini AI**: `GEMINI_API_KEY`, `GEMINI_MODEL` (leave `GEMINI_API_KEY` empty with `ALLOW_MOCK_INTEGRATIONS=true` for offline demo mode)
- **Groq AI (optional)**: `GROQ_API_KEY`, `GROQ_MODEL`, `GROQ_BASE_URL` (used automatically as a fallback when Gemini fails, or standalone when only `GROQ_API_KEY` is set)
- **Calendly Video Consultations**: `CALENDLY_API_TOKEN`, `CALENDLY_VIDEO_EVENT_TYPE_URI`, `CALENDLY_TIMEZONE`
- **Meta WhatsApp Cloud API**: `WHATSAPP_ACCESS_TOKEN`, `WHATSAPP_PHONE_NUMBER_ID`, `WHATSAPP_VERIFY_TOKEN`, `WHATSAPP_APP_SECRET`

## Run Locally

```powershell
.venv\Scripts\uvicorn.exe app.main:app --reload
```

- Health check: `http://127.0.0.1:8000/health`
- Admin Dashboard: `http://127.0.0.1:8000/admin`
- Local Chat Simulator: `http://127.0.0.1:8000/simulator`

## Tests & Evaluations

```powershell
# Automated test suite
.venv\Scripts\pytest.exe -q

# Offline agent evals
.venv\Scripts\python.exe -m evals.run_evals

# Live Gemini agent evals (requires GEMINI_API_KEY in .env)
.venv\Scripts\python.exe -m evals.run_evals --live
```

## Send a Live WhatsApp Test Message

```powershell
.venv\Scripts\python.exe scripts\send_test_whatsapp.py 919876543210
.venv\Scripts\python.exe scripts\send_test_whatsapp.py 919876543210 --text "Hello from CarePlus Clinic"
```

## Production Go-Live Checklist

1. Set `APP_ENV=prod` and `ALLOW_MOCK_INTEGRATIONS=false` in `.env` (enables `Secure` session cookies and startup checks).
2. Configure a strong random `SESSION_SECRET`, `ADMIN_PASSWORD_HASH`, and `WHATSAPP_APP_SECRET`.
3. Set `GEMINI_API_KEY`, `CALENDLY_API_TOKEN`, and `CALENDLY_VIDEO_EVENT_TYPE_URI`.
4. Point Meta's WhatsApp webhook callback URL to `https://<your-domain>/webhook/whatsapp` with your `WHATSAPP_VERIFY_TOKEN` and subscribe to the `messages` field.
