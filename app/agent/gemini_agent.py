from typing import Any, Protocol

from google import genai
from google.genai import types

from app.agent.prompts import build_system_prompt
from app.agent.tools import AgentToolkit, gemini_tools


class BaseAgent(Protocol):
    async def generate_reply(
        self,
        toolkit: AgentToolkit,
        business_settings: dict[str, Any],
        history: list[dict[str, Any]],
        patient_phone: str,
        conversation_id: int,
        prescription_attachment: tuple[dict[str, Any], bytes] | None = None,
    ) -> str: ...


class GeminiAgent:
    """Conversational AI agent powered by Google Gemini with async tool-call execution."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-4-hydrogen",
        client: Any | None = None,
        max_tool_rounds: int = 5,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self._client = client
        self.max_tool_rounds = max_tool_rounds

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured.")
        self._client = genai.Client(api_key=self.api_key)
        return self._client

    def _build_contents(
        self,
        history: list[dict[str, Any]],
        prescription_attachment: tuple[dict[str, Any], bytes] | None = None,
    ) -> list[types.Content]:
        contents: list[types.Content] = []
        for idx, msg in enumerate(history):
            role = "model" if msg.get("sender") in ("ai", "staff") else "user"
            parts: list[types.Part] = []
            text = msg.get("text") or ""
            if text:
                parts.append(types.Part.from_text(text=text))
            is_last = idx == len(history) - 1
            if is_last and prescription_attachment is not None:
                rx_meta, rx_bytes = prescription_attachment
                parts.append(
                    types.Part.from_text(
                        text=f"[Patient uploaded prescription_id={rx_meta['id']}, mime={rx_meta['mime_type']}]"
                    )
                )
                parts.append(types.Part.from_bytes(data=rx_bytes, mime_type=rx_meta["mime_type"]))
            if parts:
                contents.append(types.Content(role=role, parts=parts))
        return contents

    async def generate_reply(
        self,
        toolkit: AgentToolkit,
        business_settings: dict[str, Any],
        history: list[dict[str, Any]],
        patient_phone: str,
        conversation_id: int,
        prescription_attachment: tuple[dict[str, Any], bytes] | None = None,
    ) -> str:
        client = self._get_client()
        contents = self._build_contents(history, prescription_attachment)
        config = types.GenerateContentConfig(
            system_instruction=build_system_prompt(business_settings),
            tools=gemini_tools(),
            temperature=0.3,
        )

        for _ in range(self.max_tool_rounds):
            response = await client.aio.models.generate_content(
                model=self.model,
                contents=contents,
                config=config,
            )
            function_calls = getattr(response, "function_calls", None) or []
            if not function_calls:
                reply = (getattr(response, "text", None) or "").strip()
                return reply or "How can I assist you with our clinic or medical shop today?"

            candidates = getattr(response, "candidates", None) or []
            if candidates and getattr(candidates[0], "content", None) is not None:
                contents.append(candidates[0].content)

            fn_response_parts: list[types.Part] = []
            for fc in function_calls:
                args = dict(getattr(fc, "args", None) or {})
                result = await toolkit.execute(
                    tool_name=fc.name,
                    args=args,
                    patient_phone=patient_phone,
                    conversation_id=conversation_id,
                )
                fn_response_parts.append(
                    types.Part.from_function_response(name=fc.name, response=result)
                )
            contents.append(types.Content(role="user", parts=fn_response_parts))

        return "I've gathered your request and notified our clinic staff to complete the next step."


class LocalDemoAgent:
    """Offline demo responder used only when GEMINI_API_KEY is unset and mocks are enabled."""

    async def generate_reply(
        self,
        toolkit: AgentToolkit,
        business_settings: dict[str, Any],
        history: list[dict[str, Any]],
        patient_phone: str,
        conversation_id: int,
        prescription_attachment: tuple[dict[str, Any], bytes] | None = None,
    ) -> str:
        last_text = (history[-1].get("text") if history else "") or ""
        lower = last_text.lower()
        clinic_name = business_settings.get("clinic_name", "CarePlus Clinic & Medical Shop")

        if any(
            word in lower
            for word in (
                "dose",
                "dosage",
                "diagnos",
                "chest pain",
                "bleeding",
                "breathing",
                "unconscious",
                "antibiotic",
                "prescribe",
                "prescription advice",
                "human",
                "doctor advice",
            )
        ):
            await toolkit.execute(
                "escalate_to_staff",
                {"reason": f"Medical/staff request: {last_text[:120]}"},
                patient_phone=patient_phone,
                conversation_id=conversation_id,
            )
            return (
                "I cannot provide medical advice or diagnoses. I have forwarded your message to our "
                "clinic staff, who will assist you shortly."
            )

        if "video" in lower or "calendly" in lower:
            slots_res = await toolkit.execute(
                "check_video_slots",
                {"start_date": "2026-12-20", "days": 2},
                patient_phone=patient_phone,
                conversation_id=conversation_id,
            )
            slots = [s["start_time"] for s in slots_res.get("slots", [])[:3]]
            if slots:
                await toolkit.execute(
                    "set_interactive_options",
                    {
                        "option_type": "button",
                        "buttons": [
                            {"id": f"slot_{idx}", "title": slot[:16].replace("T", " ")}
                            for idx, slot in enumerate(slots, start=1)
                        ],
                    },
                    patient_phone=patient_phone,
                    conversation_id=conversation_id,
                )
            return (
                f"For an Online Video Consultation at {clinic_name}, open Calendly slots include: "
                f"{', '.join(slots)}. Tap a slot below or share your name, email, and reason."
            )

        if "monthly" in lower:
            await toolkit.execute(
                "set_interactive_options",
                {"preset": "delivery_mode"},
                patient_phone=patient_phone,
                conversation_id=conversation_id,
            )
            return (
                "I can set up your Monthly Medicine Order! Please share your name, medicine list "
                "(or upload a prescription), and choose delivery or pickup below."
            )

        if prescription_attachment is not None:
            rx_meta, _ = prescription_attachment
            await toolkit.execute(
                "set_interactive_options",
                {"preset": "prescription_actions"},
                patient_phone=patient_phone,
                conversation_id=conversation_id,
            )
            return (
                f"Welcome to {clinic_name}! (Prescription #{rx_meta['id']} received and saved.)\n"
                "Choose what you'd like to do next below."
            )

        await toolkit.execute(
            "set_interactive_options",
            {"preset": "main_menu"},
            patient_phone=patient_phone,
            conversation_id=conversation_id,
        )
        return f"Welcome to {clinic_name}! Tap **View options** below to get started."
