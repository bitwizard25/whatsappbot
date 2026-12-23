import logging
import re
from typing import Any

from app.agent.gemini_agent import BaseAgent
from app.agent.tools import AgentToolkit
from app.db.repositories import Database
from app.services.interactive import build_interactive_payload

logger = logging.getLogger(__name__)
_RX_MARKER_RE = re.compile(r"\[prescription_id=(\d+)\]")

FALLBACK_ERROR_REPLY = (
    "Sorry, I'm having trouble processing your request right now. "
    "Our clinic and medical shop staff have been notified and will assist you shortly."
)


class ChatService:
    """Orchestrates incoming customer messages through persistence, AI reply, and human-takeover checks."""

    def __init__(self, db: Database, toolkit: AgentToolkit, agent: BaseAgent) -> None:
        self.db = db
        self.toolkit = toolkit
        self.agent = agent

    async def handle_incoming_message(
        self,
        phone: str,
        text: str,
        external_message_id: str | None = None,
        prescription_id: int | None = None,
        patient_name: str | None = None,
    ) -> dict[str, Any]:
        patient = self.db.upsert_patient(phone=phone.strip(), name=patient_name)
        conversation = self.db.get_or_create_conversation(patient["id"])

        rx_attachment: tuple[dict[str, Any], bytes] | None = None
        media_path: str | None = None
        media_mime: str | None = None
        if prescription_id is not None:
            rx_record = self.db.get_prescription(prescription_id)
            if rx_record is None:
                raise FileNotFoundError(f"Prescription {prescription_id} not found.")
            if rx_record["patient_id"] != patient["id"]:
                raise ValueError(
                    f"Prescription {prescription_id} does not belong to this patient."
                )
            rx_attachment = self.toolkit.prescriptions.read_prescription_bytes(prescription_id)
            media_path = rx_attachment[0]["file_path"]
            media_mime = rx_attachment[0]["mime_type"]

        stored_text = text.strip()
        if prescription_id is not None:
            marker = f"[prescription_id={prescription_id}]"
            if marker not in stored_text:
                stored_text = f"{stored_text} {marker}".strip() if stored_text else marker

        stored = self.db.add_message(
            conversation_id=conversation["id"],
            sender="patient",
            text=stored_text,
            external_message_id=external_message_id,
            media_path=media_path,
            media_mime=media_mime,
        )
        if stored is None:
            return {
                "status": "duplicate",
                "conversation_id": conversation["id"],
                "reply_text": None,
            }

        if conversation["ai_paused"]:
            return {
                "status": "ai_paused",
                "conversation_id": conversation["id"],
                "reply_text": None,
            }

        history = self.db.list_messages(conversation["id"], limit=20)
        if rx_attachment is None:
            for msg in reversed(history[-6:]):
                if msg.get("sender") != "patient":
                    continue
                found = _RX_MARKER_RE.findall(msg.get("text") or "")
                for raw_id in reversed(found):
                    cand_id = int(raw_id)
                    cand_record = self.db.get_prescription(cand_id)
                    if cand_record is None or cand_record["patient_id"] != patient["id"]:
                        continue
                    try:
                        rx_attachment = self.toolkit.prescriptions.read_prescription_bytes(cand_id)
                    except FileNotFoundError:
                        continue
                    break
                if rx_attachment is not None:
                    break

        business_settings = self.db.get_all_settings()
        self.toolkit.clear_interactive(conversation["id"])

        try:
            reply_text = await self.agent.generate_reply(
                toolkit=self.toolkit,
                business_settings=business_settings,
                history=history,
                patient_phone=patient["phone"],
                conversation_id=conversation["id"],
                prescription_attachment=rx_attachment,
            )
        except Exception:
            logger.exception("AI reply generation failed for conversation %s", conversation["id"])
            self.db.set_conversation_state(
                conversation["id"],
                escalated=True,
                escalation_reason="AI processing error",
            )
            reply_text = FALLBACK_ERROR_REPLY

        self.db.add_message(
            conversation_id=conversation["id"],
            sender="ai",
            text=reply_text,
        )
        updated_conv = self.db.get_conversation(conversation["id"]) or conversation
        ai_interactive = self.toolkit.pop_interactive(conversation["id"])
        is_escalated = bool(updated_conv.get("escalated"))
        is_paused = bool(updated_conv.get("ai_paused"))
        if is_escalated or is_paused or len(reply_text) > 1024:
            interactive = None
        else:
            interactive = ai_interactive or build_interactive_payload(
                reply_text,
                escalated=is_escalated,
                ai_paused=is_paused,
            )
        return {
            "status": "replied",
            "conversation_id": conversation["id"],
            "reply_text": reply_text,
            "interactive": interactive,
        }
