import json
import logging
from pathlib import Path

import httpx
import pytest

from app.agent.fallback import FallbackAgent
from app.agent.groq_agent import (
    DEFAULT_EMPTY_REPLY,
    MAX_ROUNDS_HANDOFF_REPLY,
    GroqAgent,
    groq_tools,
)
from app.agent.tools import TOOL_SCHEMAS, AgentToolkit
from app.db.connection import init_db
from app.db.repositories import Database
from app.integrations.calendly import LocalMockCalendlyClient
from app.services.clinic import ClinicService
from app.services.pharmacy import PharmacyService
from app.services.prescriptions import PrescriptionService


def _build_toolkit(test_settings):
    init_db(test_settings.database_path)
    db = Database(test_settings.database_path)
    rx = PrescriptionService(db, Path(test_settings.prescription_dir))
    clinic = ClinicService(
        db, LocalMockCalendlyClient(), test_settings.calendly_video_event_type_uri
    )
    pharmacy = PharmacyService(db)
    return db, rx, AgentToolkit(db=db, clinic=clinic, pharmacy=pharmacy, prescriptions=rx)


def test_groq_tools_converts_all_nine_schemas():
    tools = groq_tools()
    assert len(TOOL_SCHEMAS) == 10
    assert len(tools) == 10
    assert [t["type"] for t in tools] == ["function"] * 10
    assert [t["function"]["name"] for t in tools] == [s["name"] for s in TOOL_SCHEMAS]
    for converted, source in zip(tools, TOOL_SCHEMAS, strict=True):
        fn = converted["function"]
        assert fn["description"] == source["description"]
        assert fn["parameters"] == source["parameters_json_schema"]


async def test_groq_agent_missing_api_key_raises(test_settings):
    db, _, toolkit = _build_toolkit(test_settings)
    agent = GroqAgent(api_key="")
    with pytest.raises(RuntimeError, match="GROQ_API_KEY is not configured\\."):
        await agent.generate_reply(
            toolkit=toolkit,
            business_settings=db.get_all_settings(),
            history=[{"sender": "patient", "text": "Hello"}],
            patient_phone="+919800001234",
            conversation_id=1,
        )


@pytest.mark.parametrize("status_code", [429, 500])
async def test_groq_agent_http_errors_do_not_leak_api_key(test_settings, status_code, caplog):
    db, _, toolkit = _build_toolkit(test_settings)
    secret_key = "gsk_super_secret_test_key_12345"

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == f"Bearer {secret_key}"
        return httpx.Response(
            status_code,
            json={
                "error": {
                    "message": f"Upstream error for Bearer {secret_key} and {secret_key}"
                }
            },
        )

    agent = GroqAgent(api_key=secret_key, transport=httpx.MockTransport(handler))
    with caplog.at_level(logging.DEBUG):
        with pytest.raises(RuntimeError) as exc_info:
            await agent.generate_reply(
                toolkit=toolkit,
                business_settings=db.get_all_settings(),
                history=[{"sender": "patient", "text": "Hi"}],
                patient_phone="+919800001234",
                conversation_id=1,
            )

    err_text = str(exc_info.value)
    assert str(status_code) in err_text
    assert secret_key not in err_text
    assert secret_key not in caplog.text


async def test_groq_agent_maps_history_skips_empty_and_injects_prescription_note(test_settings):
    db, _, toolkit = _build_toolkit(test_settings)
    captured: list[tuple[str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append((str(request.url), json.loads(request.content.decode("utf-8"))))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "   "}}]},
        )

    agent = GroqAgent(
        api_key="gsk_test_key",
        model="llama-3.3-70b-versatile",
        base_url="https://api.groq.com/openai/v1/",
        transport=httpx.MockTransport(handler),
    )

    history = [
        {"sender": "patient", "text": "Hi there"},
        {"sender": "patient", "text": "   "},
        {"sender": "ai", "text": "Hello! How can I help?"},
        {"sender": "staff", "text": "Dr. Sharma is available."},
        {"sender": "ai", "text": ""},
        {"sender": "patient", "text": ""},
    ]
    rx_attachment = ({"id": 42, "mime_type": "image/jpeg"}, b"\xff\xd8\xff\xe0fake")

    reply = await agent.generate_reply(
        toolkit=toolkit,
        business_settings=db.get_all_settings(),
        history=history,
        patient_phone="+919800001234",
        conversation_id=7,
        prescription_attachment=rx_attachment,
    )

    assert reply == DEFAULT_EMPTY_REPLY
    assert len(captured) == 1
    url, body = captured[0]
    assert url == "https://api.groq.com/openai/v1/chat/completions"
    assert body["model"] == "llama-3.3-70b-versatile"
    assert body["tool_choice"] == "auto"
    assert body["temperature"] == 0.3
    assert len(body["tools"]) == 10

    msgs = body["messages"]
    assert msgs[0]["role"] == "system"
    assert "CarePlus Clinic" in msgs[0]["content"]
    assert [(m["role"], m["content"]) for m in msgs[1:-1]] == [
        ("user", "Hi there"),
        ("assistant", "Hello! How can I help?"),
        ("assistant", "Dr. Sharma is available."),
    ]
    expected_note = (
        "\n[Patient uploaded prescription_id=42, mime=image/jpeg. "
        "Note: the file contents cannot be viewed directly in this message. "
        "Confirm the prescription ID is saved for staff review, politely say you cannot "
        "read the image/PDF directly, and offer to take typed medicine names, help "
        "book/order using this prescription_id, or connect with staff.]"
    )
    assert msgs[-1] == {"role": "user", "content": expected_note}


async def test_groq_agent_tool_call_loop_and_invalid_json_args(test_settings):
    db, _, toolkit = _build_toolkit(test_settings)
    seen_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        round_num = len(seen_payloads)
        if round_num == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_biz_1",
                                        "type": "function",
                                        "function": {
                                            "name": "get_business_info",
                                            "arguments": "{}",
                                        },
                                    },
                                    {
                                        "id": "call_bad_2",
                                        "type": "function",
                                        "function": {
                                            "name": "book_in_clinic_appointment",
                                            "arguments": "{not valid json",
                                        },
                                    },
                                ],
                            }
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "  We are open Mon-Sat 9:00 AM - 8:00 PM. Please resend your preferred time.  ",
                        }
                    }
                ]
            },
        )

    agent = GroqAgent(api_key="gsk_test_key", transport=httpx.MockTransport(handler))
    reply = await agent.generate_reply(
        toolkit=toolkit,
        business_settings=db.get_all_settings(),
        history=[{"sender": "patient", "text": "Hours and book me in"}],
        patient_phone="+919800001234",
        conversation_id=3,
    )

    assert reply == "We are open Mon-Sat 9:00 AM - 8:00 PM. Please resend your preferred time."
    assert len(seen_payloads) == 2

    second_msgs = seen_payloads[1]["messages"]
    assert second_msgs[-3]["role"] == "assistant"
    assert len(second_msgs[-3]["tool_calls"]) == 2

    tool_msg_1 = second_msgs[-2]
    assert tool_msg_1["role"] == "tool"
    assert tool_msg_1["tool_call_id"] == "call_biz_1"
    biz_result = json.loads(tool_msg_1["content"])
    assert biz_result["ok"] is True
    assert "clinic_name" in biz_result["settings"]

    tool_msg_2 = second_msgs[-1]
    assert tool_msg_2["role"] == "tool"
    assert tool_msg_2["tool_call_id"] == "call_bad_2"
    bad_result = json.loads(tool_msg_2["content"])
    assert bad_result["ok"] is False
    assert "json" in bad_result["error"].lower()

    # Invalid JSON args must not create a partial appointment record
    assert db.list_appointments() == []


async def test_groq_agent_caps_max_tool_rounds(test_settings):
    db, _, toolkit = _build_toolkit(test_settings)
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": f"call_{calls}",
                                    "type": "function",
                                    "function": {
                                        "name": "get_business_info",
                                        "arguments": "{}",
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
        )

    agent = GroqAgent(
        api_key="gsk_test_key",
        transport=httpx.MockTransport(handler),
        max_tool_rounds=2,
    )
    reply = await agent.generate_reply(
        toolkit=toolkit,
        business_settings=db.get_all_settings(),
        history=[{"sender": "patient", "text": "Loop test"}],
        patient_phone="+919800001234",
        conversation_id=9,
    )

    assert calls == 2
    assert reply == MAX_ROUNDS_HANDOFF_REPLY


async def test_fallback_agent_primary_success_skips_fallback(test_settings):
    db, _, toolkit = _build_toolkit(test_settings)
    calls: list[str] = []

    class Primary:
        async def generate_reply(self, **kwargs):
            calls.append("primary")
            assert kwargs["prescription_attachment"] == ({"id": 5, "mime_type": "application/pdf"}, b"%PDF")
            return "From Gemini"

    class Secondary:
        async def generate_reply(self, **kwargs):
            calls.append("fallback")
            return "From Groq"

    agent = FallbackAgent(primary=Primary(), fallback=Secondary())
    reply = await agent.generate_reply(
        toolkit=toolkit,
        business_settings=db.get_all_settings(),
        history=[{"sender": "patient", "text": "Hi"}],
        patient_phone="+919800001234",
        conversation_id=11,
        prescription_attachment=({"id": 5, "mime_type": "application/pdf"}, b"%PDF"),
    )

    assert reply == "From Gemini"
    assert calls == ["primary"]


async def test_fallback_agent_uses_fallback_on_primary_error_and_sanitizes_log(test_settings, caplog):
    db, _, toolkit = _build_toolkit(test_settings)
    calls: list[str] = []
    secret = "AIzaFakeSecretKey987654"

    class FailingPrimary:
        async def generate_reply(self, **kwargs):
            calls.append("primary")
            raise RuntimeError(f"429 quota exceeded api_key={secret}")

    class WorkingFallback:
        async def generate_reply(self, **kwargs):
            calls.append("fallback")
            return "From Groq fallback"

    agent = FallbackAgent(primary=FailingPrimary(), fallback=WorkingFallback())
    with caplog.at_level(logging.WARNING):
        reply = await agent.generate_reply(
            toolkit=toolkit,
            business_settings=db.get_all_settings(),
            history=[{"sender": "patient", "text": "Need slots"}],
            patient_phone="+919800001234",
            conversation_id=12,
        )

    assert reply == "From Groq fallback"
    assert calls == ["primary", "fallback"]
    assert "Primary agent (gemini) failed for conversation 12; falling back to groq" in caplog.text
    assert "RuntimeError" in caplog.text
    assert secret not in caplog.text


async def test_fallback_agent_propagates_fallback_exception(test_settings):
    db, _, toolkit = _build_toolkit(test_settings)

    class FailingPrimary:
        async def generate_reply(self, **kwargs):
            raise RuntimeError("primary boom")

    class FailingFallback:
        async def generate_reply(self, **kwargs):
            raise ValueError("fallback boom")

    agent = FallbackAgent(primary=FailingPrimary(), fallback=FailingFallback())
    with pytest.raises(ValueError, match="fallback boom"):
        await agent.generate_reply(
            toolkit=toolkit,
            business_settings=db.get_all_settings(),
            history=[{"sender": "patient", "text": "Hi"}],
            patient_phone="+919800001234",
            conversation_id=13,
        )
