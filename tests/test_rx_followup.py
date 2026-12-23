from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

from app.agent.groq_agent import GroqAgent
from app.agent.prompts import build_system_prompt
from app.agent.tools import AgentToolkit
from app.db.connection import init_db
from app.db.repositories import Database
from app.integrations.calendly import LocalMockCalendlyClient
from app.services.chat import ChatService
from app.services.clinic import ClinicService
from app.services.pharmacy import PharmacyService
from app.services.prescriptions import PrescriptionService


def _build_stack(test_settings):
    init_db(test_settings.database_path)
    db = Database(test_settings.database_path)
    rx = PrescriptionService(db, Path(test_settings.prescription_dir))
    clinic = ClinicService(db, LocalMockCalendlyClient(), test_settings.calendly_video_event_type_uri)
    pharmacy = PharmacyService(db)
    toolkit = AgentToolkit(db=db, clinic=clinic, pharmacy=pharmacy, prescriptions=rx)
    return db, rx, toolkit


def test_system_prompt_includes_jargon_free_prescription_handling_rule():
    prompt = build_system_prompt({"clinic_name": "CarePlus Clinic"})
    assert "PRESCRIPTION HANDLING:" in prompt
    assert "prescription_id" in prompt
    assert "cannot read the image/PDF directly" in prompt
    assert "escalate_to_staff" in prompt
    assert "Never guess or hallucinate medicine names" in prompt


async def test_chat_service_reattaches_recent_same_patient_prescription_on_followup(test_settings):
    db, rx_svc, toolkit = _build_stack(test_settings)
    owner_phone = "+919800007001"
    rx_bytes = b"%PDF-1.4\nprescription-followup"
    rx = rx_svc.save_prescription(owner_phone, "rx.pdf", rx_bytes, "application/pdf")

    seen: list[tuple[dict[str, Any], bytes] | None] = []

    class RecordingAgent:
        async def generate_reply(self, *, prescription_attachment=None, **kwargs):
            seen.append(prescription_attachment)
            return "Acknowledged."

    chat = ChatService(db=db, toolkit=toolkit, agent=RecordingAgent())

    # Turn 1: patient uploads prescription
    r1 = await chat.handle_incoming_message(
        phone=owner_phone,
        text="Here is my prescription",
        external_message_id="rx-fu-1",
        prescription_id=rx["id"],
    )
    assert seen[-1] is not None
    assert seen[-1][0]["id"] == rx["id"]
    assert seen[-1][1] == rx_bytes

    # Turn 2: follow-up without prescription_id re-attaches recent Rx without polluting media_path
    await chat.handle_incoming_message(
        phone=owner_phone,
        text="go through the attached",
        external_message_id="rx-fu-2",
    )
    assert seen[-1] is not None
    assert seen[-1][0]["id"] == rx["id"]
    assert seen[-1][1] == rx_bytes

    msgs = db.list_messages(r1["conversation_id"])
    followup_msg = [m for m in msgs if m["external_message_id"] == "rx-fu-2"][0]
    assert followup_msg["media_path"] is None
    assert followup_msg["media_mime"] is None

    # Push the original upload past the last 6 messages -> no longer auto-attached
    for i in range(6):
        await chat.handle_incoming_message(
            phone=owner_phone,
            text=f"general question {i}",
            external_message_id=f"rx-fu-spacer-{i}",
        )
    assert seen[-1] is None


async def test_chat_service_ignores_foreign_missing_and_deleted_prescription_markers(test_settings):
    db, rx_svc, toolkit = _build_stack(test_settings)
    owner_phone = "+919800007011"
    other_phone = "+919800007012"
    foreign_rx = rx_svc.save_prescription(other_phone, "other.png", b"\x89PNG\r\n\x1a\nother", "image/png")
    deleted_rx = rx_svc.save_prescription(owner_phone, "gone.png", b"\x89PNG\r\n\x1a\ngone", "image/png")
    Path(deleted_rx["file_path"]).unlink()

    seen: list[tuple[dict[str, Any], bytes] | None] = []

    class RecordingAgent:
        async def generate_reply(self, *, prescription_attachment=None, **kwargs):
            seen.append(prescription_attachment)
            return "Ok."

    chat = ChatService(db=db, toolkit=toolkit, agent=RecordingAgent())

    # Foreign prescription marker in patient text is silently ignored
    await chat.handle_incoming_message(
        phone=owner_phone,
        text=f"read [prescription_id={foreign_rx['id']}]",
        external_message_id="rx-sec-1",
    )
    assert seen[-1] is None

    # Missing prescription marker is silently ignored
    await chat.handle_incoming_message(
        phone=owner_phone,
        text="read [prescription_id=99999]",
        external_message_id="rx-sec-2",
    )
    assert seen[-1] is None

    # Owned prescription whose file was deleted on disk is silently ignored
    await chat.handle_incoming_message(
        phone=owner_phone,
        text=f"read [prescription_id={deleted_rx['id']}]",
        external_message_id="rx-sec-3",
    )
    assert seen[-1] is None


async def test_groq_agent_prescription_note_is_jargon_free_on_upload_and_followup(test_settings):
    db, rx_svc, toolkit = _build_stack(test_settings)
    owner_phone = "+919800007021"
    rx = rx_svc.save_prescription(owner_phone, "rx.jpg", b"\xff\xd8\xff\xe0jpeg", "image/jpeg")

    captured_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": f"I have saved prescription #{rx['id']} for staff review.",
                        }
                    }
                ]
            },
        )

    groq = GroqAgent(api_key="gsk_test_key", transport=httpx.MockTransport(handler))
    chat = ChatService(db=db, toolkit=toolkit, agent=groq)

    # Upload turn
    await chat.handle_incoming_message(
        phone=owner_phone,
        text="Please check this prescription",
        external_message_id="rx-groq-1",
        prescription_id=rx["id"],
    )
    # Follow-up turn (re-attaches Rx via ChatService)
    await chat.handle_incoming_message(
        phone=owner_phone,
        text="go through the attached",
        external_message_id="rx-groq-2",
    )

    assert len(captured_payloads) == 2
    for payload in captured_payloads:
        last_user = payload["messages"][-1]
        assert last_user["role"] == "user"
        content = last_user["content"]
        assert f"prescription_id={rx['id']}" in content
        assert "cannot be viewed directly" in content
        assert "cannot read the image/PDF directly" in content
        assert "fallback" not in content.lower()
        assert "model" not in content.lower()
        assert "groq" not in content.lower()
        assert "gemini" not in content.lower()
