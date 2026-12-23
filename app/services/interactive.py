"""Build and validate Meta WhatsApp Cloud API interactive button and list payloads."""

from typing import Any

MAX_INTERACTIVE_BODY_LEN = 1024
MAX_BUTTON_COUNT = 3
MAX_BUTTON_TITLE_LEN = 20
MAX_BUTTON_ID_LEN = 256
MAX_LIST_BUTTON_LEN = 20
MAX_SECTION_TITLE_LEN = 24
MAX_ROW_TITLE_LEN = 24
MAX_ROW_DESC_LEN = 72
MAX_ROW_ID_LEN = 200
MAX_LIST_ROWS = 10


def _clip(text: str, limit: int) -> str:
    clean = " ".join(str(text or "").split())
    return clean[:limit].rstrip()


def _reply_buttons(buttons: list[tuple[str, str]]) -> dict[str, Any]:
    out: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    for idx, (btn_id, title) in enumerate(buttons[:MAX_BUTTON_COUNT], start=1):
        clean_title = _clip(title, MAX_BUTTON_TITLE_LEN)
        if not clean_title:
            continue
        clean_id = _clip(btn_id, MAX_BUTTON_ID_LEN) or f"btn_{idx}"
        if clean_id in seen_ids:
            clean_id = f"{clean_id[: MAX_BUTTON_ID_LEN - 4]}_{idx}"
        seen_ids.add(clean_id)
        out.append({"id": clean_id, "title": clean_title})
    if not out:
        raise ValueError("Provide at least 1 button with a non-empty title.")
    return {"type": "button", "buttons": out}


def _list_menu(button_label: str, sections: list[dict[str, Any]]) -> dict[str, Any]:
    remaining = MAX_LIST_ROWS
    clean_sections: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    row_counter = 0
    for section in sections:
        if remaining <= 0 or not isinstance(section, dict):
            break
        rows: list[dict[str, str]] = []
        for row in section.get("rows") or []:
            if remaining <= 0 or not isinstance(row, dict):
                break
            row_counter += 1
            title = _clip(str(row.get("title") or ""), MAX_ROW_TITLE_LEN)
            if not title:
                continue
            row_id = _clip(str(row.get("id") or f"row_{row_counter}"), MAX_ROW_ID_LEN)
            if row_id in seen_ids:
                row_id = f"{row_id[: MAX_ROW_ID_LEN - 4]}_{row_counter}"
            seen_ids.add(row_id)
            clean_row: dict[str, str] = {"id": row_id, "title": title}
            desc = _clip(str(row.get("description") or ""), MAX_ROW_DESC_LEN)
            if desc:
                clean_row["description"] = desc
            rows.append(clean_row)
            remaining -= 1
        if rows:
            clean_sections.append(
                {
                    "title": _clip(str(section.get("title") or "Options"), MAX_SECTION_TITLE_LEN),
                    "rows": rows,
                }
            )
    if not clean_sections:
        raise ValueError("List menu requires at least 1 section with a non-empty row.")
    return {
        "type": "list",
        "button_label": _clip(button_label or "View options", MAX_LIST_BUTTON_LEN) or "View options",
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

PRESET_PAYLOADS: dict[str, dict[str, Any]] = {
    "main_menu": _list_menu("View options", MAIN_MENU_SECTIONS),
    "visit_type": _reply_buttons(
        [
            ("appt_in_clinic", "In-Clinic Visit"),
            ("appt_video", "Video Consult"),
            ("appt_home", "Home Visit"),
        ]
    ),
    "delivery_mode": _reply_buttons(
        [
            ("mode_delivery", "Home Delivery"),
            ("mode_pickup", "Store Pickup"),
        ]
    ),
    "order_type": _reply_buttons(
        [
            ("order_one_time", "One-Time Order"),
            ("order_monthly", "Monthly Refill"),
        ]
    ),
    "prescription_actions": _reply_buttons(
        [
            ("rx_order", "Order Medicines"),
            ("rx_book", "Book Appointment"),
            ("rx_staff", "Speak to Staff"),
        ]
    ),
    "confirm_booking": _reply_buttons(
        [
            ("confirm_yes", "Confirm"),
            ("confirm_edit", "Change Details"),
            ("confirm_cancel", "Cancel"),
        ]
    ),
}


def get_preset_payload(preset: str) -> dict[str, Any]:
    """Return a deep copy of a named Meta-compatible interactive preset."""
    import copy

    key = (preset or "").strip().lower()
    if key not in PRESET_PAYLOADS:
        raise ValueError(
            f"Unknown preset '{preset}'. Allowed: {sorted(PRESET_PAYLOADS)}"
        )
    return copy.deepcopy(PRESET_PAYLOADS[key])


def normalize_interactive_payload(
    *,
    preset: str | None = None,
    option_type: str | None = None,
    button_label: str | None = None,
    buttons: list[dict[str, Any]] | None = None,
    sections: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Normalize a preset or custom button/list payload to strict Meta WhatsApp limits."""
    if preset and preset.strip():
        return get_preset_payload(preset)

    kind = (option_type or "").strip().lower()
    if kind == "button":
        if not isinstance(buttons, list) or not buttons:
            raise ValueError("option_type='button' requires 1 to 3 buttons.")
        pairs = [
            (
                str(b.get("id") or f"btn_{idx}"),
                str(b.get("title") or ""),
            )
            for idx, b in enumerate(buttons, start=1)
            if isinstance(b, dict)
        ]
        return _reply_buttons(pairs)

    if kind == "list":
        if not isinstance(sections, list) or not sections:
            raise ValueError("option_type='list' requires 1 or more sections with rows.")
        return _list_menu(button_label or "View options", sections)

    raise ValueError("Provide a valid preset or option_type ('button' or 'list').")


def build_interactive_payload(
    reply_text: str,
    *,
    escalated: bool = False,
    ai_paused: bool = False,
) -> dict[str, Any] | None:
    """Fallback rule-based matcher when the AI didn't call set_interactive_options."""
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

    # 1. Broad service menu / greeting / "what we offer" -> interactive List sheet
    menu_phrases = (
        "how can i help",
        "how can i assist",
        "welcome to",
        "what we offer",
        "which service",
        "like to explore",
        "quick snapshot",
        "services we offer",
    )
    if (
        any(p in lower for p in menu_phrases)
        and (has_in_clinic or "appointment" in lower or "clinic" in lower)
        and ("medicine" in lower or "order" in lower)
        and "prescription id" not in lower
    ):
        return get_preset_payload("main_menu")

    # 2. Prescription received / transcribed -> 3 quick next-step buttons
    if "prescription id" in lower and ("order" in lower or "appointment" in lower):
        return get_preset_payload("prescription_actions")

    # 3. Confirmation prompt before booking/ordering
    confirm_phrases = (
        "shall i confirm",
        "please confirm",
        "confirm these details",
        "confirm this booking",
        "confirm this order",
        "go ahead and book",
        "go ahead and place",
        "would you like me to confirm",
    )
    if any(p in lower for p in confirm_phrases):
        return get_preset_payload("confirm_booking")

    # 4. Appointment type choice -> 3 reply buttons
    if has_in_clinic and has_video and has_home:
        return get_preset_payload("visit_type")

    # 5. Delivery mode choice -> 2 reply buttons
    if has_delivery and has_pickup and ("would you like" in lower or "prefer" in lower or "or" in lower):
        return get_preset_payload("delivery_mode")

    # 6. Order frequency choice -> 2 reply buttons
    if has_one_time and has_monthly:
        return get_preset_payload("order_type")

    return None
