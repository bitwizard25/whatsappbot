import logging
import re
from typing import Any

from app.agent.gemini_agent import BaseAgent
from app.agent.tools import AgentToolkit

logger = logging.getLogger(__name__)

_KEY_VALUE_SECRET_RE = re.compile(
    r"((?:api[_-]?key|token|secret)\s*[:=]\s*)\S+",
    re.IGNORECASE,
)
_QUERY_SECRET_RE = re.compile(
    r"([?&](?:key|api_key|token)=)[^&\s]+",
    re.IGNORECASE,
)
_BEARER_RE = re.compile(r"(Bearer\s+)\S+", re.IGNORECASE)
_TOKEN_PREFIX_RE = re.compile(r"\b(?:gsk_|AIza|sk-)[A-Za-z0-9_-]+")


def _sanitize_exception(exc: Exception) -> str:
    msg = str(exc)
    msg = _BEARER_RE.sub(r"\1[REDACTED]", msg)
    msg = _QUERY_SECRET_RE.sub(r"\1[REDACTED]", msg)
    msg = _KEY_VALUE_SECRET_RE.sub(r"\1[REDACTED]", msg)
    msg = _TOKEN_PREFIX_RE.sub("[REDACTED]", msg)
    msg = " ".join(msg.split())[:200]
    if msg:
        return f"{type(exc).__name__}: {msg}"
    return type(exc).__name__


class FallbackAgent:
    """Runs a primary agent and falls back to a secondary agent on any exception."""

    def __init__(
        self,
        primary: BaseAgent,
        fallback: BaseAgent,
        primary_name: str = "gemini",
        fallback_name: str = "groq",
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.primary_name = primary_name
        self.fallback_name = fallback_name

    async def generate_reply(
        self,
        toolkit: AgentToolkit,
        business_settings: dict[str, Any],
        history: list[dict[str, Any]],
        patient_phone: str,
        conversation_id: int,
        prescription_attachment: tuple[dict[str, Any], bytes] | None = None,
    ) -> str:
        try:
            return await self.primary.generate_reply(
                toolkit=toolkit,
                business_settings=business_settings,
                history=history,
                patient_phone=patient_phone,
                conversation_id=conversation_id,
                prescription_attachment=prescription_attachment,
            )
        except Exception as exc:
            logger.warning(
                "Primary agent (%s) failed for conversation %s; falling back to %s (%s)",
                self.primary_name,
                conversation_id,
                self.fallback_name,
                _sanitize_exception(exc),
            )
            return await self.fallback.generate_reply(
                toolkit=toolkit,
                business_settings=business_settings,
                history=history,
                patient_phone=patient_phone,
                conversation_id=conversation_id,
                prescription_attachment=prescription_attachment,
            )
