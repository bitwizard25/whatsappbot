import os
from typing import Any, Callable
import uuid

from google.adk.agents import LlmAgent
from google.adk.events import Event
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools import ToolContext
from google.genai import types

from app.agent.prompts import build_system_prompt
from app.agent.tools import AgentToolkit

ADK_APP_NAME = "clinic_whatsapp_bot"
ADK_AGENT_NAME = "clinic_medical_assistant"
DEFAULT_EMPTY_REPLY = "How can I assist you with our clinic or medical shop today?"


def build_adk_tools(toolkit: AgentToolkit) -> list[Callable[..., Any]]:
    """Build Google ADK function tools backed by AgentToolkit and trusted ToolContext state."""

    async def get_business_info(tool_context: ToolContext) -> dict[str, Any]:
        """Return clinic hours, pharmacy hours, address, doctors, fees, delivery areas, and FAQs."""
        return await toolkit.execute(
            "get_business_info",
            {},
            patient_phone=str(tool_context.state["patient_phone"]),
            conversation_id=int(tool_context.state["conversation_id"]),
        )

    async def check_video_slots(
        start_date: str,
        tool_context: ToolContext,
        days: int = 3,
    ) -> dict[str, Any]:
        """Check open slots for an Online Video Consultation.

        Args:
            start_date: Start date in YYYY-MM-DD format.
            days: Number of days to inspect (1-7).
        """
        return await toolkit.execute(
            "check_video_slots",
            {"start_date": start_date, "days": days},
            patient_phone=str(tool_context.state["patient_phone"]),
            conversation_id=int(tool_context.state["conversation_id"]),
        )

    async def book_video_consultation(
        name: str,
        email: str,
        start_time: str,
        reason: str,
        tool_context: ToolContext,
        prescription_id: int | None = None,
    ) -> dict[str, Any]:
        """Book an Online Video Consultation and return the video meeting link.

        Args:
            name: Patient full name.
            email: Patient email address required for sending the video meeting link.
            start_time: ISO 8601 UTC slot start_time from check_video_slots.
            reason: Reason for consultation.
            prescription_id: Optional uploaded prescription ID to attach.
        """
        args: dict[str, Any] = {
            "name": name,
            "email": email,
            "start_time": start_time,
            "reason": reason,
        }
        if prescription_id is not None:
            args["prescription_id"] = prescription_id
        return await toolkit.execute(
            "book_video_consultation",
            args,
            patient_phone=str(tool_context.state["patient_phone"]),
            conversation_id=int(tool_context.state["conversation_id"]),
        )

    async def book_in_clinic_appointment(
        name: str,
        scheduled_at: str,
        reason: str,
        tool_context: ToolContext,
        doctor_name: str | None = None,
        prescription_id: int | None = None,
    ) -> dict[str, Any]:
        """Book an In-Clinic physical visit appointment.

        Args:
            name: Patient full name.
            scheduled_at: Preferred date and time.
            reason: Reason for the visit.
            doctor_name: Optional preferred doctor name.
            prescription_id: Optional uploaded prescription ID to attach.
        """
        args: dict[str, Any] = {
            "name": name,
            "scheduled_at": scheduled_at,
            "reason": reason,
        }
        if doctor_name is not None:
            args["doctor_name"] = doctor_name
        if prescription_id is not None:
            args["prescription_id"] = prescription_id
        return await toolkit.execute(
            "book_in_clinic_appointment",
            args,
            patient_phone=str(tool_context.state["patient_phone"]),
            conversation_id=int(tool_context.state["conversation_id"]),
        )

    async def book_home_visit(
        name: str,
        scheduled_at: str,
        address: str,
        reason: str,
        tool_context: ToolContext,
        landmark: str | None = None,
        prescription_id: int | None = None,
    ) -> dict[str, Any]:
        """Book a Home Visit doctor appointment.

        Args:
            name: Patient full name.
            scheduled_at: Preferred visit date and time window.
            address: Full home visit address.
            reason: Reason for the home visit.
            landmark: Optional nearby landmark.
            prescription_id: Optional uploaded prescription ID to attach.
        """
        args: dict[str, Any] = {
            "name": name,
            "scheduled_at": scheduled_at,
            "address": address,
            "reason": reason,
        }
        if landmark is not None:
            args["landmark"] = landmark
        if prescription_id is not None:
            args["prescription_id"] = prescription_id
        return await toolkit.execute(
            "book_home_visit",
            args,
            patient_phone=str(tool_context.state["patient_phone"]),
            conversation_id=int(tool_context.state["conversation_id"]),
        )

    async def create_medicine_order(
        name: str,
        items: list[dict[str, str]],
        delivery_mode: str,
        tool_context: ToolContext,
        delivery_address: str | None = None,
        prescription_id: int | None = None,
    ) -> dict[str, Any]:
        """Create a one-time Online Medicine Order.

        Args:
            name: Customer full name.
            items: List of medicines with 'name' and 'quantity' keys.
            delivery_mode: Either 'delivery' or 'pickup'.
            delivery_address: Required when delivery_mode is 'delivery'.
            prescription_id: Optional uploaded prescription ID to attach.
        """
        args: dict[str, Any] = {
            "name": name,
            "items": items,
            "delivery_mode": delivery_mode,
        }
        if delivery_address is not None:
            args["delivery_address"] = delivery_address
        if prescription_id is not None:
            args["prescription_id"] = prescription_id
        return await toolkit.execute(
            "create_medicine_order",
            args,
            patient_phone=str(tool_context.state["patient_phone"]),
            conversation_id=int(tool_context.state["conversation_id"]),
        )

    async def create_monthly_order(
        name: str,
        items: list[dict[str, str]],
        delivery_mode: str,
        tool_context: ToolContext,
        delivery_address: str | None = None,
        start_date: str | None = None,
        refill_interval_days: int = 30,
        prescription_id: int | None = None,
    ) -> dict[str, Any]:
        """Set up a recurring Monthly Medicine Order refill plan.

        Args:
            name: Customer full name.
            items: List of medicines with 'name' and 'quantity' keys.
            delivery_mode: Either 'delivery' or 'pickup'.
            delivery_address: Required when delivery_mode is 'delivery'.
            start_date: Optional YYYY-MM-DD start date.
            refill_interval_days: Days between refills (7 to 90, default 30).
            prescription_id: Optional uploaded prescription ID to attach.
        """
        args: dict[str, Any] = {
            "name": name,
            "items": items,
            "delivery_mode": delivery_mode,
            "refill_interval_days": refill_interval_days,
        }
        if delivery_address is not None:
            args["delivery_address"] = delivery_address
        if start_date is not None:
            args["start_date"] = start_date
        if prescription_id is not None:
            args["prescription_id"] = prescription_id
        return await toolkit.execute(
            "create_monthly_order",
            args,
            patient_phone=str(tool_context.state["patient_phone"]),
            conversation_id=int(tool_context.state["conversation_id"]),
        )

    async def get_my_status(tool_context: ToolContext) -> dict[str, Any]:
        """Look up the current patient's clinic appointments and medicine orders."""
        return await toolkit.execute(
            "get_my_status",
            {},
            patient_phone=str(tool_context.state["patient_phone"]),
            conversation_id=int(tool_context.state["conversation_id"]),
        )

    async def set_interactive_options(
        tool_context: ToolContext,
        preset: str | None = None,
        option_type: str | None = None,
        button_label: str | None = None,
        buttons: list[dict[str, str]] | None = None,
        sections: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Attach WhatsApp interactive reply buttons (1-3) or a list menu (1-10 rows) to this reply.

        Args:
            preset: Optional preset name (main_menu, visit_type, delivery_mode, order_type, prescription_actions, confirm_booking).
            option_type: Either 'button' or 'list' when sending custom options (such as open video slots).
            button_label: Menu trigger button text (<=20 chars) for list menus.
            buttons: List of 1-3 button dicts with 'id' and 'title' (<=20 chars).
            sections: List of section dicts with 'title' (<=24 chars) and 'rows' (title <=24 chars).
        """
        return await toolkit.execute(
            "set_interactive_options",
            {
                "preset": preset,
                "option_type": option_type,
                "button_label": button_label,
                "buttons": buttons,
                "sections": sections,
            },
            patient_phone=str(tool_context.state["patient_phone"]),
            conversation_id=int(tool_context.state["conversation_id"]),
        )

    async def escalate_to_staff(reason: str, tool_context: ToolContext) -> dict[str, Any]:
        """Escalate the conversation to clinic or pharmacy staff for medical advice or human help.

        Args:
            reason: Brief explanation of why staff attention is needed.
        """
        return await toolkit.execute(
            "escalate_to_staff",
            {"reason": reason},
            patient_phone=str(tool_context.state["patient_phone"]),
            conversation_id=int(tool_context.state["conversation_id"]),
        )

    return [
        get_business_info,
        check_video_slots,
        book_video_consultation,
        book_in_clinic_appointment,
        book_home_visit,
        create_medicine_order,
        create_monthly_order,
        get_my_status,
        set_interactive_options,
        escalate_to_staff,
    ]


def build_adk_agent(
    toolkit: AgentToolkit,
    business_settings: dict[str, Any],
    model: str = "gemini-4-hydrogen",
) -> LlmAgent:
    """Construct a Google ADK LlmAgent configured for the clinic and medical shop."""
    return LlmAgent(
        name=ADK_AGENT_NAME,
        model=model,
        description="WhatsApp Business AI Assistant for Clinic appointments and Medical Shop orders.",
        instruction=build_system_prompt(business_settings),
        tools=build_adk_tools(toolkit),
        generate_content_config=types.GenerateContentConfig(temperature=0.3),
    )


class AdkAgent:
    """Runs the Google ADK LlmAgent via Runner with SQLite history seeded into each turn's session."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-4-hydrogen",
        app_name: str = ADK_APP_NAME,
        runner_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.app_name = app_name
        self._runner_factory = runner_factory or Runner

    def _build_latest_message(
        self,
        history: list[dict[str, Any]],
        prescription_attachment: tuple[dict[str, Any], bytes] | None = None,
    ) -> types.Content:
        last_text = (history[-1].get("text") if history else "") or ""
        parts: list[types.Part] = []
        if last_text:
            parts.append(types.Part.from_text(text=last_text))
        if prescription_attachment is not None:
            rx_meta, rx_bytes = prescription_attachment
            parts.append(
                types.Part.from_text(
                    text=f"[Patient uploaded prescription_id={rx_meta['id']}, mime={rx_meta['mime_type']}]"
                )
            )
            parts.append(types.Part.from_bytes(data=rx_bytes, mime_type=rx_meta["mime_type"]))
        if not parts:
            parts.append(types.Part.from_text(text="Hello"))
        return types.Content(role="user", parts=parts)

    async def generate_reply(
        self,
        toolkit: AgentToolkit,
        business_settings: dict[str, Any],
        history: list[dict[str, Any]],
        patient_phone: str,
        conversation_id: int,
        prescription_attachment: tuple[dict[str, Any], bytes] | None = None,
    ) -> str:
        if self._runner_factory is Runner:
            if not self.api_key:
                raise RuntimeError("GEMINI_API_KEY is not configured.")
            os.environ.setdefault("GOOGLE_API_KEY", self.api_key)

        agent = build_adk_agent(
            toolkit=toolkit,
            business_settings=business_settings,
            model=self.model,
        )
        session_service = InMemorySessionService()
        session_id = f"conv-{conversation_id}-{uuid.uuid4().hex[:8]}"
        session = await session_service.create_session(
            app_name=self.app_name,
            user_id=patient_phone,
            session_id=session_id,
            state={
                "patient_phone": patient_phone,
                "conversation_id": conversation_id,
            },
        )

        # Seed prior SQLite turns into ADK session history (exclude latest turn passed as new_message).
        prior_messages = history[:-1] if history else []
        for msg in prior_messages:
            text = (msg.get("text") or "").strip()
            if not text:
                continue
            is_user = msg.get("sender") == "patient"
            role = "user" if is_user else "model"
            author = "user" if is_user else ADK_AGENT_NAME
            await session_service.append_event(
                session=session,
                event=Event(
                    author=author,
                    content=types.Content(role=role, parts=[types.Part.from_text(text=text)]),
                ),
            )

        runner = self._runner_factory(
            app_name=self.app_name,
            agent=agent,
            session_service=session_service,
        )
        new_message = self._build_latest_message(history, prescription_attachment)

        final_text = ""
        async for event in runner.run_async(
            user_id=patient_phone,
            session_id=session_id,
            new_message=new_message,
        ):
            if event.is_final_response() and event.content and event.content.parts:
                chunks = [
                    part.text for part in event.content.parts if getattr(part, "text", None)
                ]
                if chunks:
                    final_text = "\n".join(chunks).strip()

        return final_text or DEFAULT_EMPTY_REPLY
