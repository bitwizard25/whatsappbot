import hmac
import json
import logging
from typing import Any

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query, Request, status
from fastapi.responses import PlainTextResponse

from app.integrations.whatsapp import (
    IncomingWhatsAppMessage,
    parse_incoming_messages,
    verify_webhook_signature,
)
from app.services.prescriptions import PrescriptionValidationError

logger = logging.getLogger(__name__)

router = APIRouter()


async def _process_incoming_message(services: Any, msg: IncomingWhatsAppMessage) -> None:
    """Background task that optionally downloads media, invokes ChatService, and replies."""
    try:
        prescription_id: int | None = None
        message_text = msg.text

        if msg.media_id:
            wa_client = services.whatsapp_client
            if wa_client is None:
                logger.warning(
                    "Skipping media download for message %s: whatsapp_client not configured",
                    msg.message_id,
                )
            else:
                media_bytes, downloaded_mime = await wa_client.download_media(msg.media_id)
                mime_type = (downloaded_mime or msg.media_mime or "application/octet-stream").strip()
                filename = msg.media_filename or f"{msg.media_id}"
                try:
                    record = services.prescriptions.save_prescription(
                        phone=msg.from_phone,
                        filename=filename,
                        content=media_bytes,
                        mime_type=mime_type,
                        notes=msg.text or filename,
                    )
                    prescription_id = record["id"]
                except PrescriptionValidationError as exc:
                    logger.warning(
                        "Rejected WhatsApp media %s from %s: %s",
                        msg.media_id,
                        msg.from_phone,
                        exc,
                    )
                    if not message_text:
                        patient = services.db.upsert_patient(
                            phone=msg.from_phone,
                            name=msg.patient_name,
                        )
                        conversation = services.db.get_or_create_conversation(patient["id"])
                        stored = services.db.add_message(
                            conversation_id=conversation["id"],
                            sender="patient",
                            text="[Unsupported media rejected]",
                            external_message_id=msg.message_id,
                            media_mime=mime_type,
                        )
                        if stored is None:
                            logger.info(
                                "Skipping duplicate rejected WhatsApp media message %s",
                                msg.message_id,
                            )
                            return
                        await wa_client.send_text_message(
                            msg.from_phone,
                            "Sorry, I couldn't save that file. Please upload a JPEG, PNG, WEBP image or PDF under 10 MB.",
                        )
                        return

            if not message_text:
                message_text = (
                    "[Prescription attached]"
                    if prescription_id is not None
                    else "[Unsupported media received]"
                )

        result = await services.chat.handle_incoming_message(
            phone=msg.from_phone,
            text=message_text,
            external_message_id=msg.message_id,
            prescription_id=prescription_id,
            patient_name=msg.patient_name,
        )

        reply_text = result.get("reply_text")
        interactive = result.get("interactive")
        if reply_text and services.whatsapp_client is not None:
            if interactive:
                await services.whatsapp_client.send_interactive_message(
                    msg.from_phone, reply_text, interactive
                )
            else:
                await services.whatsapp_client.send_text_message(msg.from_phone, reply_text)
    except Exception:
        logger.exception(
            "Failed processing incoming WhatsApp message %s from %s",
            msg.message_id,
            msg.from_phone,
        )


@router.get("/webhook/whatsapp")
async def verify_whatsapp_webhook(
    request: Request,
    hub_mode: str | None = Query(default=None, alias="hub.mode"),
    hub_verify_token: str | None = Query(default=None, alias="hub.verify_token"),
    hub_challenge: str | None = Query(default=None, alias="hub.challenge"),
):
    settings = request.app.state.settings
    expected_token = settings.whatsapp_verify_token
    if (
        hub_mode == "subscribe"
        and expected_token
        and hub_verify_token is not None
        and hmac.compare_digest(hub_verify_token, expected_token)
    ):
        return PlainTextResponse(content=hub_challenge or "", status_code=status.HTTP_200_OK)
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Webhook verification failed.",
    )


@router.post("/webhook/whatsapp")
async def receive_whatsapp_webhook(
    request: Request,
    background_tasks: BackgroundTasks,
):
    settings = request.app.state.settings
    raw_body = await request.body()

    is_prod = settings.app_env.lower() in {"prod", "production"}
    if settings.whatsapp_app_secret:
        signature = request.headers.get("X-Hub-Signature-256")
        if not verify_webhook_signature(raw_body, signature, settings.whatsapp_app_secret):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Invalid webhook signature.",
            )
    elif is_prod:
        logger.error("WHATSAPP_APP_SECRET is empty in production; rejecting webhook request.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Webhook signature verification is not configured.",
        )

    try:
        payload = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid JSON payload.",
        ) from exc

    messages = parse_incoming_messages(payload)
    services = request.app.state.services
    for msg in messages:
        background_tasks.add_task(_process_incoming_message, services, msg)

    return {"status": "accepted"}
