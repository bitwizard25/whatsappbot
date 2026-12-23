from datetime import date
import logging
from pathlib import Path
import re
from typing import Any
from urllib.parse import urlparse

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from app.api.auth import require_admin_api, require_admin_page, templates

logger = logging.getLogger(__name__)
router = APIRouter()

ALLOWED_APPOINTMENT_STATUSES = {"confirmed", "pending", "completed", "cancelled"}
ALLOWED_ORDER_STATUSES = {"pending", "confirmed", "dispatched", "delivered", "cancelled"}
ALLOWED_SETTING_KEYS = {
    "clinic_name",
    "clinic_hours",
    "pharmacy_hours",
    "clinic_address",
    "delivery_areas",
    "doctors",
    "faqs",
    "calendly_video_event_type_uri",
}
LIST_SETTING_KEYS = {"doctors", "faqs"}
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _validate_video_join_url(url: str | None) -> str | None:
    if url is None or url == "":
        return url
    stripped = url.strip()
    parsed = urlparse(stripped)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="video_join_url must be empty or a valid http/https URL.",
        )
    return stripped


class AppointmentPatchIn(BaseModel):
    status: str | None = None
    video_join_url: str | None = None
    doctor_name: str | None = None


class OrderPatchIn(BaseModel):
    status: str


class PauseIn(BaseModel):
    ai_paused: bool
    escalated: bool | None = None


class StaffReplyIn(BaseModel):
    text: str


@router.get("/admin", response_class=HTMLResponse)
async def admin_page(request: Request, _admin: str = Depends(require_admin_page)):
    return templates.TemplateResponse(request, "admin.html", {})


@router.get("/api/admin/appointments")
async def admin_list_appointments(
    request: Request,
    appointment_type: str | None = None,
    status_filter: str | None = None,
    _admin: str = Depends(require_admin_api),
):
    db = request.app.state.services.db
    return {"appointments": db.list_appointments(appointment_type=appointment_type, status=status_filter)}


@router.patch("/api/admin/appointments/{appointment_id}")
async def admin_update_appointment(
    appointment_id: int,
    payload: AppointmentPatchIn,
    request: Request,
    _admin: str = Depends(require_admin_api),
):
    if payload.status is not None and payload.status not in ALLOWED_APPOINTMENT_STATUSES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid appointment status. Allowed: {sorted(ALLOWED_APPOINTMENT_STATUSES)}",
        )
    validated_video_url = _validate_video_join_url(payload.video_join_url)
    db = request.app.state.services.db
    updated = db.update_appointment(
        appointment_id=appointment_id,
        status=payload.status,
        video_join_url=validated_video_url,
        doctor_name=payload.doctor_name,
    )
    if updated is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Appointment not found.")
    return {"appointment": updated}


@router.get("/api/admin/orders")
async def admin_list_orders(
    request: Request,
    order_type: str | None = None,
    status_filter: str | None = None,
    _admin: str = Depends(require_admin_api),
):
    db = request.app.state.services.db
    return {"orders": db.list_orders(order_type=order_type, status=status_filter)}


@router.get("/api/admin/orders/due-monthly")
async def admin_list_due_monthly_orders(
    request: Request,
    as_of_date: str | None = None,
    _admin: str = Depends(require_admin_api),
):
    if as_of_date is not None:
        try:
            if not _ISO_DATE_RE.match(as_of_date):
                raise ValueError("Expected YYYY-MM-DD")
            date.fromisoformat(as_of_date)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="as_of_date must be a valid ISO date in YYYY-MM-DD format.",
            ) from exc
    pharmacy = request.app.state.services.pharmacy
    return {"orders": pharmacy.list_due_monthly_orders(as_of_date=as_of_date)}


@router.patch("/api/admin/orders/{order_id}")
async def admin_update_order(
    order_id: int,
    payload: OrderPatchIn,
    request: Request,
    _admin: str = Depends(require_admin_api),
):
    if payload.status not in ALLOWED_ORDER_STATUSES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid order status. Allowed: {sorted(ALLOWED_ORDER_STATUSES)}",
        )
    db = request.app.state.services.db
    updated = db.update_order_status(order_id=order_id, status=payload.status)
    if updated is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Order not found.")
    return {"order": updated}


@router.get("/api/admin/prescriptions")
async def admin_list_prescriptions(
    request: Request,
    _admin: str = Depends(require_admin_api),
):
    db = request.app.state.services.db
    return {"prescriptions": db.list_prescriptions()}


@router.get("/api/admin/prescriptions/{prescription_id}/file")
async def admin_get_prescription_file(
    prescription_id: int,
    request: Request,
    _admin: str = Depends(require_admin_api),
):
    prescriptions = request.app.state.services.prescriptions
    try:
        record, raw = prescriptions.read_prescription_bytes(prescription_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    filename = Path(record["file_path"]).name
    return Response(
        content=raw,
        media_type=record["mime_type"],
        headers={
            "X-Content-Type-Options": "nosniff",
            "Content-Disposition": f'inline; filename="{filename}"',
        },
    )


@router.get("/api/admin/conversations")
async def admin_list_conversations(
    request: Request,
    _admin: str = Depends(require_admin_api),
):
    db = request.app.state.services.db
    return {"conversations": db.list_conversations()}


@router.get("/api/admin/conversations/{conversation_id}")
async def admin_get_conversation(
    conversation_id: int,
    request: Request,
    _admin: str = Depends(require_admin_api),
):
    db = request.app.state.services.db
    conv = db.get_conversation(conversation_id)
    if conv is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")
    return {"conversation": conv, "messages": db.list_messages(conversation_id, limit=100)}


@router.post("/api/admin/conversations/{conversation_id}/pause")
async def admin_pause_conversation(
    conversation_id: int,
    payload: PauseIn,
    request: Request,
    _admin: str = Depends(require_admin_api),
):
    db = request.app.state.services.db
    updated = db.set_conversation_state(
        conversation_id=conversation_id,
        ai_paused=payload.ai_paused,
        escalated=payload.escalated,
    )
    if updated is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")
    return {"conversation": updated}


@router.post("/api/admin/conversations/{conversation_id}/reply")
async def admin_staff_reply(
    conversation_id: int,
    payload: StaffReplyIn,
    request: Request,
    _admin: str = Depends(require_admin_api),
):
    services = request.app.state.services
    db = services.db
    conv = db.get_conversation(conversation_id)
    if conv is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Reply text cannot be empty.")

    msg = db.add_message(conversation_id=conversation_id, sender="staff", text=text)
    whatsapp_sent = False
    whatsapp_error: str | None = None
    if services.whatsapp_client is not None:
        try:
            await services.whatsapp_client.send_text_message(conv["patient_phone"], text)
            whatsapp_sent = True
        except Exception as exc:
            logger.exception("Failed delivering staff reply to WhatsApp for conversation %s", conversation_id)
            whatsapp_error = str(exc)

    return {
        "message": msg,
        "whatsapp_sent": whatsapp_sent,
        "whatsapp_error": whatsapp_error,
    }


@router.get("/api/admin/settings")
async def admin_get_settings(
    request: Request,
    _admin: str = Depends(require_admin_api),
):
    db = request.app.state.services.db
    return {"settings": db.get_all_settings()}


@router.put("/api/admin/settings")
async def admin_update_settings(
    payload: dict[str, Any],
    request: Request,
    _admin: str = Depends(require_admin_api),
):
    unknown_keys = sorted(set(payload.keys()) - ALLOWED_SETTING_KEYS)
    if unknown_keys:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unknown settings key(s): {', '.join(unknown_keys)}.",
        )
    for key in LIST_SETTING_KEYS:
        if key in payload and not isinstance(payload[key], list):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Setting '{key}' must be a list.",
            )
    db = request.app.state.services.db
    for key, value in payload.items():
        db.update_setting(key, value)
    return {"settings": db.get_all_settings()}
