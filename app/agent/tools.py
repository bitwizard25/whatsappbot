import logging
from typing import Any

from google.genai import types

from app.db.repositories import Database
from app.integrations.calendly import CalendlyError, CalendlySlotUnavailableError
from app.services.clinic import ClinicService, ClinicValidationError
from app.services.interactive import normalize_interactive_payload
from app.services.pharmacy import PharmacyService, PharmacyValidationError
from app.services.prescriptions import PrescriptionService

logger = logging.getLogger(__name__)
INTERNAL_SETTING_KEYS = {"calendly_video_event_type_uri"}

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "get_business_info",
        "description": "Return current clinic hours, pharmacy hours, address, doctors, fees, delivery areas, and FAQs.",
        "parameters_json_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "check_video_slots",
        "description": "Check open slots for Online Video Consultation starting from start_date (YYYY-MM-DD).",
        "parameters_json_schema": {
            "type": "object",
            "properties": {
                "start_date": {"type": "string", "description": "Start date in YYYY-MM-DD format."},
                "days": {"type": "integer", "description": "Number of days to inspect (1-7).", "default": 3},
            },
            "required": ["start_date"],
        },
    },
    {
        "name": "book_video_consultation",
        "description": "Book an Online Video Consultation on behalf of the patient and return the video meeting link.",
        "parameters_json_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "email": {"type": "string", "description": "Patient email address required for sending the video meeting link."},
                "start_time": {"type": "string", "description": "ISO 8601 UTC slot start_time from check_video_slots."},
                "reason": {"type": "string"},
                "prescription_id": {"type": "integer"},
            },
            "required": ["name", "email", "start_time", "reason"],
        },
    },
    {
        "name": "book_in_clinic_appointment",
        "description": "Book an In-Clinic physical visit appointment.",
        "parameters_json_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "scheduled_at": {"type": "string", "description": "Preferred date and time."},
                "reason": {"type": "string"},
                "doctor_name": {"type": "string"},
                "prescription_id": {"type": "integer"},
            },
            "required": ["name", "scheduled_at", "reason"],
        },
    },
    {
        "name": "book_home_visit",
        "description": "Book a Home Visit doctor appointment.",
        "parameters_json_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "scheduled_at": {"type": "string"},
                "address": {"type": "string"},
                "landmark": {"type": "string"},
                "reason": {"type": "string"},
                "prescription_id": {"type": "integer"},
            },
            "required": ["name", "scheduled_at", "address", "reason"],
        },
    },
    {
        "name": "create_medicine_order",
        "description": "Create a one-time Online Medicine Order from medicine items and/or a prescription_id.",
        "parameters_json_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "quantity": {"type": "string"},
                            "notes": {"type": "string"},
                        },
                        "required": ["name", "quantity"],
                    },
                },
                "delivery_mode": {"type": "string", "enum": ["delivery", "pickup"]},
                "delivery_address": {"type": "string"},
                "prescription_id": {"type": "integer"},
            },
            "required": ["name", "items", "delivery_mode"],
        },
    },
    {
        "name": "create_monthly_order",
        "description": "Set up a recurring Monthly Medicine Order refill plan.",
        "parameters_json_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "quantity": {"type": "string"},
                            "notes": {"type": "string"},
                        },
                        "required": ["name", "quantity"],
                    },
                },
                "delivery_mode": {"type": "string", "enum": ["delivery", "pickup"]},
                "delivery_address": {"type": "string"},
                "start_date": {"type": "string", "description": "Optional YYYY-MM-DD start date."},
                "refill_interval_days": {"type": "integer", "default": 30},
                "prescription_id": {"type": "integer"},
            },
            "required": ["name", "items", "delivery_mode"],
        },
    },
    {
        "name": "get_my_status",
        "description": "Look up the current patient's appointments and medicine orders using their verified phone number.",
        "parameters_json_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "set_interactive_options",
        "description": (
            "Attach WhatsApp interactive reply buttons (1-3) or a list menu (1-10 rows) to this reply. "
            "Prefer a preset when applicable: main_menu, visit_type, delivery_mode, order_type, "
            "prescription_actions, or confirm_booking. Use option_type='button' or 'list' for custom "
            "choices such as available video consultation slots."
        ),
        "parameters_json_schema": {
            "type": "object",
            "properties": {
                "preset": {
                    "type": "string",
                    "enum": [
                        "main_menu",
                        "visit_type",
                        "delivery_mode",
                        "order_type",
                        "prescription_actions",
                        "confirm_booking",
                    ],
                },
                "option_type": {"type": "string", "enum": ["button", "list"]},
                "button_label": {"type": "string", "description": "Menu trigger button text (<=20 chars) for list menus."},
                "buttons": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "title": {"type": "string", "description": "Short button label (<=20 chars)."},
                        },
                        "required": ["id", "title"],
                    },
                },
                "sections": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string", "description": "Section title (<=24 chars)."},
                            "rows": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "id": {"type": "string"},
                                        "title": {"type": "string", "description": "Option label (<=24 chars)."},
                                        "description": {"type": "string", "description": "Optional short hint (<=72 chars)."},
                                    },
                                    "required": ["id", "title"],
                                },
                            },
                        },
                        "required": ["title", "rows"],
                    },
                },
            },
            "required": [],
        },
    },
    {
        "name": "escalate_to_staff",
        "description": "Escalate the conversation to clinic or pharmacy staff for clinical advice or human assistance.",
        "parameters_json_schema": {
            "type": "object",
            "properties": {"reason": {"type": "string"}},
            "required": ["reason"],
        },
    },
]


def gemini_tools() -> list[types.Tool]:
    """Build google-genai Tool declarations from TOOL_SCHEMAS."""
    declarations = [
        types.FunctionDeclaration(
            name=schema["name"],
            description=schema["description"],
            parameters_json_schema=schema["parameters_json_schema"],
        )
        for schema in TOOL_SCHEMAS
    ]
    return [types.Tool(function_declarations=declarations)]


class AgentToolkit:
    """Executes structured clinic, pharmacy, and escalation tools for the AI agent."""

    def __init__(
        self,
        db: Database,
        clinic: ClinicService,
        pharmacy: PharmacyService,
        prescriptions: PrescriptionService,
    ) -> None:
        self.db = db
        self.clinic = clinic
        self.pharmacy = pharmacy
        self.prescriptions = prescriptions
        self._pending_interactive: dict[int, dict[str, Any]] = {}

    def clear_interactive(self, conversation_id: int) -> None:
        self._pending_interactive.pop(conversation_id, None)

    def pop_interactive(self, conversation_id: int) -> dict[str, Any] | None:
        return self._pending_interactive.pop(conversation_id, None)

    async def execute(
        self,
        tool_name: str,
        args: dict[str, Any],
        patient_phone: str,
        conversation_id: int,
    ) -> dict[str, Any]:
        try:
            if tool_name == "get_business_info":
                public_settings = {
                    k: v
                    for k, v in self.db.get_all_settings().items()
                    if k not in INTERNAL_SETTING_KEYS
                }
                return {"ok": True, "settings": public_settings}

            if tool_name == "check_video_slots":
                slots = await self.clinic.check_video_slots(
                    start_date=str(args["start_date"]),
                    days=int(args.get("days", 3)),
                )
                return {"ok": True, "slots": slots}

            if tool_name == "book_video_consultation":
                appt = await self.clinic.book_video_consultation(
                    name=str(args["name"]),
                    phone=patient_phone,
                    email=str(args["email"]),
                    start_time=str(args["start_time"]),
                    reason=str(args["reason"]),
                    prescription_id=args.get("prescription_id"),
                )
                return {"ok": True, "appointment": appt}

            if tool_name == "book_in_clinic_appointment":
                appt = self.clinic.book_in_clinic(
                    name=str(args["name"]),
                    phone=patient_phone,
                    scheduled_at=str(args["scheduled_at"]),
                    reason=str(args["reason"]),
                    doctor_name=args.get("doctor_name"),
                    prescription_id=args.get("prescription_id"),
                )
                return {"ok": True, "appointment": appt}

            if tool_name == "book_home_visit":
                appt = self.clinic.book_home_visit(
                    name=str(args["name"]),
                    phone=patient_phone,
                    scheduled_at=str(args["scheduled_at"]),
                    address=str(args["address"]),
                    landmark=args.get("landmark"),
                    reason=str(args["reason"]),
                    prescription_id=args.get("prescription_id"),
                )
                return {"ok": True, "appointment": appt}

            if tool_name == "create_medicine_order":
                order = self.pharmacy.create_online_order(
                    name=str(args["name"]),
                    phone=patient_phone,
                    items=list(args.get("items") or []),
                    delivery_mode=str(args["delivery_mode"]),
                    delivery_address=args.get("delivery_address"),
                    prescription_id=args.get("prescription_id"),
                )
                return {"ok": True, "order": order}

            if tool_name == "create_monthly_order":
                order = self.pharmacy.create_monthly_order(
                    name=str(args["name"]),
                    phone=patient_phone,
                    items=list(args.get("items") or []),
                    delivery_mode=str(args["delivery_mode"]),
                    delivery_address=args.get("delivery_address"),
                    start_date=args.get("start_date"),
                    refill_interval_days=int(args.get("refill_interval_days", 30)),
                    prescription_id=args.get("prescription_id"),
                )
                return {"ok": True, "order": order}

            if tool_name == "get_my_status":
                status = self.db.get_patient_status(patient_phone)
                return {"ok": True, **status}

            if tool_name == "set_interactive_options":
                payload = normalize_interactive_payload(
                    preset=args.get("preset"),
                    option_type=args.get("option_type"),
                    button_label=args.get("button_label"),
                    buttons=args.get("buttons"),
                    sections=args.get("sections"),
                )
                self._pending_interactive[conversation_id] = payload
                return {"ok": True, "interactive": payload}

            if tool_name == "escalate_to_staff":
                reason = str(args.get("reason", "Customer requested staff assistance"))
                self.db.set_conversation_state(
                    conversation_id=conversation_id,
                    escalated=True,
                    ai_paused=True,
                    escalation_reason=reason,
                )
                return {"ok": True, "escalated": True, "reason": reason}

            return {"ok": False, "error": f"Unknown tool: {tool_name}"}

        except CalendlySlotUnavailableError as exc:
            return {"ok": False, "error": str(exc)}
        except CalendlyError:
            logger.exception("Calendly error while executing tool %s", tool_name)
            return {
                "ok": False,
                "error": (
                    "Online video consultation scheduling is temporarily unavailable for instant booking. "
                    "Politely offer to collect the patient's preferred time and connect them with clinic staff, "
                    "or help book an in-clinic appointment or home visit instead. Do not mention technical or setup details."
                ),
            }
        except (
            ClinicValidationError,
            PharmacyValidationError,
            KeyError,
            TypeError,
            ValueError,
        ) as exc:
            return {"ok": False, "error": str(exc)}
