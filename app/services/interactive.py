"""Build Meta WhatsApp Cloud API compatible interactive button and list payloads."""

from typing import Any

MAX_INTERACTIVE_BODY_LEN = 1024
MAX_BUTTON_COUNT = 3
MAX_BUTTON_TITLE_LEN = 20
MAX_LIST_BUTTON_LEN = 20
MAX_SECTION_TITLE_LEN = 24
MAX_ROW_TITLE_LEN = 24
MAX_ROW_DESC_LEN = 72
MAX_LIST_ROWS = 10


def _clip(text: str, limit: int) -> str:
    clean = " ".join(text.split())
    return clean[:limit].rstrip()


def _reply_buttons(buttons: list[tuple[str, str]]) -> dict[str, Any]:
    return {
        "type": "button",
        "buttons": [
            {"id": btn_id, "title": _clip(title, MAX_BUTTON_TITLE_LEN)}
            for btn_id, title in buttons[:MAX_BUTTON_COUNT]
        ],
    }


def _list_menu(button_label: str, sections: list[dict[str, Any]]) -> dict[str, Any]:
    remaining = MAX_LIST_ROWS
    clean_sections: list[dict[str, Any]] = []
    for section in sections:
        if remaining <= 0:
            break
        rows = []
        for row in section.get("rows", []):
            if remaining <= 0:
                break
            rows.append(
                {
                    "id": str(row["id"]),
                    "title": _clip(str(row["title"]), MAX_ROW_TITLE_LEN),
                    "description": _clip(str(row.get("description", "")), MAX_ROW_DESC_LEN),
                }
            )
            remaining -= 1
        if rows:
            clean_sections.append(
                {
                    "title": _clip(str(section["title"]), MAX_SECTION_TITLE_LEN),
                    "rows": rows,
                }
            )
    return {
        "type": "list",
        "button_label": _clip(button_label, MAX_LIST_BUTTON_LEN),
        "sections": clean_sections,
    }


MAIN_MENU_SECTIONS: list[dict[str, Any]] = [
    {
        "title": "Clinic Appointments",
        "rows": [
            {
                "id": "appt_in_clinic",
                "title": "In-Clinic Visit",
                "description": "Book an in-person doctor visit at our clinic",
            },
            {
                "id": "appt_video",
                "title": "Video Consultation",
                "description": "Schedule an online video call with the doctor",
            },
            {
                "id": "appt_home",
                "title": "Home Visit",
                "description": "Request a doctor visit at your home address",
            },
        ],
    },
    {
        "title": "Medical Shop",
        "rows": [
            {
                "id": "order_one_time",
                "title": "One-Time Order",
                "description": "Order medicines for delivery or store pickup",
            },
            {
                "id": "order_monthly",
                "title": "Monthly Refill",
                "description": "Set up a recurring monthly medicine plan",
            },
        ],
    },
    {
        "title": "Info & Support",
        "rows": [
            {
                "id": "info_hours",
                "title": "Clinic Hours & Fees",
                "description": "Timings, address, doctors, and consultation fees",
            },
            {
                "id": "info_status",
                "title": "My Status",
                "description": "Check your appointments and medicine orders",
            },
            {
                "id": "support_staff",
                "title": "Speak to Staff",
                "description": "Connect with clinic or pharmacy team",
            },
        ],
    },
]


def build_interactive_payload(
    reply_text: str,
    *,
    escalated: bool = False,
    ai_paused: bool = False,
) -> dict[str, Any] | None:
    """Infer safe WhatsApp interactive buttons or list menu for an AI reply."""
    if not reply_text or escalated or ai_paused:
        return None
    if len(reply_text) > MAX_INTERACTIVE_BODY_LEN:
        return None

    lower = reply_text.lower()

    has_in_clinic = "in-clinic" in lower or "in‑clinic" in lower or "in clinic" in lower
    has_video = "video" in lower
    has_home = "home visit" in lower
    has_one_time = "one-time" in lower or "one‑time" in lower or "one time" in lower
    has_monthly = "monthly" in lower
    has_delivery = "delivery" in lower
    has_pickup = "pickup" in lower or "pick-up" in lower or "pick up" in lower

    # 1. Explicit broad menu / greeting -> WhatsApp interactive List sheet
    if (
        ("how can i help" in lower or "how can i assist" in lower or "welcome to" in lower)
        and (has_in_clinic or "appointment" in lower)
        and ("medicine" in lower or "order" in lower)
        and "prescription id" not in lower
    ):
        return _list_menu("View options", MAIN_MENU_SECTIONS)

    # 2. Prescription received / transcribed -> 3 quick next-step buttons
    if "prescription id" in lower and ("order" in lower or "appointment" in lower):
        return _reply_buttons(
            [
                ("rx_order", "Order Medicines"),
                ("rx_book", "Book Appointment"),
                ("rx_staff", "Speak to Staff"),
            ]
        )

    # 3. Appointment type choice -> 3 reply buttons
    if has_in_clinic and has_video and has_home:
        return _reply_buttons(
            [
                ("appt_in_clinic", "In-Clinic Visit"),
                ("appt_video", "Video Consult"),
                ("appt_home", "Home Visit"),
            ]
        )

    # 4. Delivery mode choice -> 2 reply buttons
    if has_delivery and has_pickup and ("would you like" in lower or "prefer" in lower or "or" in lower):
        return _reply_buttons(
            [
                ("mode_delivery", "Home Delivery"),
                ("mode_pickup", "Store Pickup"),
            ]
        )

    # 5. Order frequency choice -> 2 reply buttons
    if has_one_time and has_monthly:
        return _reply_buttons(
            [
                ("order_one_time", "One-Time Order"),
                ("order_monthly", "Monthly Refill"),
            ]
        )

    return None
