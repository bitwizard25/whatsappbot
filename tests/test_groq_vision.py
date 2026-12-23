import json
from pathlib import Path

import httpx
import pymupdf

from app.agent.groq_agent import GroqAgent, _prepare_vision_images
from app.agent.tools import AgentToolkit
from app.db.connection import init_db
from app.db.repositories import Database
from app.integrations.calendly import LocalMockCalendlyClient
from app.services.clinic import ClinicService
from app.services.pharmacy import PharmacyService
from app.services.prescriptions import PrescriptionService


def _make_toolkit(test_settings):
    init_db(test_settings.database_path)
    db = Database(test_settings.database_path)
    rx = PrescriptionService(db, Path(test_settings.prescription_dir))
    clinic = ClinicService(db, LocalMockCalendlyClient(), test_settings.calendly_video_event_type_uri)
    pharmacy = PharmacyService(db)
    return db, AgentToolkit(db=db, clinic=clinic, pharmacy=pharmacy, prescriptions=rx)


def _make_sample_pdf(text: str = "Rx: Paracetamol 650mg - 1 strip") -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=200)
    page.insert_text((24, 80), text, fontsize=14)
    data = doc.tobytes()
    doc.close()
    return data


def test_prepare_vision_images_handles_image_pdf_and_corrupt_pdf():
    imgs = _prepare_vision_images(b"\x89PNG\r\n\x1a\nfake", "image/png")
    assert len(imgs) == 1
    assert imgs[0][0] == "image/png"

    pdf_imgs = _prepare_vision_images(_make_sample_pdf(), "application/pdf")
    assert len(pdf_imgs) == 1
    assert pdf_imgs[0][0] == "image/png"
    assert pdf_imgs[0][1].startswith(b"\x89PNG\r\n\x1a\n")

    assert _prepare_vision_images(b"%PDF-1.4\ncorrupt", "application/pdf") == []
    assert _prepare_vision_images(b"not-an-image", "text/plain") == []


async def test_groq_agent_reads_pdf_via_vision_model_and_caches_result(test_settings):
    db, toolkit = _make_toolkit(test_settings)
    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        if body["model"] == "qwen/qwen3.8-27b":
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "Paracetamol 650mg - 1 strip"}}]},
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "I read Paracetamol 650mg (1 strip)."}}]},
        )

    agent = GroqAgent(
        api_key="gsk_test_secret_123",
        model="openai/gpt-oss-20b",
        vision_model="qwen/qwen3.8-27b",
        transport=httpx.MockTransport(handler),
    )
    pdf_bytes = _make_sample_pdf()
    rx_meta = {"id": 7, "mime_type": "application/pdf"}

    reply1 = await agent.generate_reply(
        toolkit=toolkit,
        business_settings=db.get_all_settings(),
        history=[{"sender": "patient", "text": "Please read my prescription"}],
        patient_phone="+919876543210",
        conversation_id=1,
        prescription_attachment=(rx_meta, pdf_bytes),
    )
    assert "Paracetamol" in reply1
    assert [c["model"] for c in calls] == ["qwen/qwen3.8-27b", "openai/gpt-oss-20b"]
    assert "image_url" in str(calls[0]["messages"][0]["content"])
    assert "Paracetamol 650mg - 1 strip" in calls[1]["messages"][-1]["content"]
    assert "unverified" in calls[1]["messages"][-1]["content"]

    # Second call for same prescription reuses cache (skips vision model call)
    await agent.generate_reply(
        toolkit=toolkit,
        business_settings=db.get_all_settings(),
        history=[{"sender": "patient", "text": "Order it please"}],
        patient_phone="+919876543210",
        conversation_id=1,
        prescription_attachment=(rx_meta, pdf_bytes),
    )
    assert [c["model"] for c in calls] == ["qwen/qwen3.8-27b", "openai/gpt-oss-20b", "openai/gpt-oss-20b"]


async def test_groq_agent_handles_unreadable_and_vision_api_errors_gracefully(test_settings):
    db, toolkit = _make_toolkit(test_settings)
    mode = {"vision": "unreadable"}
    seen_main_notes: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body["model"] == "qwen/qwen3.8-27b":
            if mode["vision"] == "unreadable":
                return httpx.Response(200, json={"choices": [{"message": {"content": "UNREADABLE"}}]})
            return httpx.Response(429, json={"error": {"message": "Rate limit gsk_test_secret_123"}})
        seen_main_notes.append(body["messages"][-1]["content"])
        return httpx.Response(200, json={"choices": [{"message": {"content": "Please upload a clearer photo."}}]})

    agent = GroqAgent(
        api_key="gsk_test_secret_123",
        model="openai/gpt-oss-20b",
        vision_model="qwen/qwen3.8-27b",
        transport=httpx.MockTransport(handler),
    )

    await agent.generate_reply(
        toolkit=toolkit,
        business_settings=db.get_all_settings(),
        history=[{"sender": "patient", "text": "read this"}],
        patient_phone="+919876543210",
        conversation_id=1,
        prescription_attachment=({"id": 1, "mime_type": "image/png"}, b"\x89PNG\r\n\x1a\nfake"),
    )
    assert "blurry or illegible" in seen_main_notes[0]
    assert "Do NOT guess" in seen_main_notes[0]

    mode["vision"] = "error"
    await agent.generate_reply(
        toolkit=toolkit,
        business_settings=db.get_all_settings(),
        history=[{"sender": "patient", "text": "read this"}],
        patient_phone="+919876543210",
        conversation_id=1,
        prescription_attachment=({"id": 2, "mime_type": "image/png"}, b"\x89PNG\r\n\x1a\nfake2"),
    )
    assert "cannot be viewed directly" in seen_main_notes[1]
    assert "gsk_test_secret_123" not in seen_main_notes[1]
