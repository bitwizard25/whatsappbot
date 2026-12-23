import base64
from collections import OrderedDict
import json
import logging
import re
from typing import Any

import httpx

from app.agent.prompts import build_system_prompt
from app.agent.tools import AgentToolkit, TOOL_SCHEMAS

logger = logging.getLogger(__name__)

DEFAULT_EMPTY_REPLY = "How can I assist you with our clinic or medical shop today?"
MAX_ROUNDS_HANDOFF_REPLY = (
    "I've gathered your request and notified our clinic staff to complete the next step."
)
VISION_EXTRACTION_PROMPT = (
    "Transcribe ONLY clearly legible printed or handwritten text from this prescription "
    "(patient name, date, medicine names, strengths, quantities, and directions if clearly written). "
    "Do NOT guess, infer, or invent any unclear text—write [unclear] for illegible parts. "
    "If the entire document is too blurry or illegible to read reliably, reply with exactly UNREADABLE. "
    "Do NOT give medical advice, diagnoses, or recommendations."
)
MAX_VISION_IMAGE_BYTES = 3_500_000
MAX_VISION_PDF_PAGES = 2
MAX_RX_CACHE_ENTRIES = 200

_BEARER_RE = re.compile(r"(Bearer\s+)\S+", re.IGNORECASE)
_GROQ_KEY_RE = re.compile(r"\bgsk_[A-Za-z0-9_-]+")


def _prepare_vision_images(
    rx_bytes: bytes,
    mime_type: str,
    max_pages: int = MAX_VISION_PDF_PAGES,
    max_bytes: int = MAX_VISION_IMAGE_BYTES,
) -> list[tuple[str, bytes]]:
    """Return image (mime, bytes) tuples suitable for Groq vision input, rendering PDF pages via PyMuPDF."""
    clean_mime = (mime_type or "").split(";", 1)[0].strip().lower()
    if clean_mime in {"image/jpeg", "image/png", "image/webp"}:
        return [(clean_mime, rx_bytes)] if 0 < len(rx_bytes) <= max_bytes else []
    if clean_mime != "application/pdf":
        return []
    try:
        import pymupdf

        images: list[tuple[str, bytes]] = []
        with pymupdf.open(stream=rx_bytes, filetype="pdf") as doc:
            page_count = min(len(doc), max(1, max_pages))
            for page_idx in range(page_count):
                pix = doc[page_idx].get_pixmap(dpi=150)
                png_bytes = pix.tobytes("png")
                if len(png_bytes) > max_bytes:
                    pix = doc[page_idx].get_pixmap(dpi=100)
                    png_bytes = pix.tobytes("png")
                if 0 < len(png_bytes) <= max_bytes:
                    images.append(("image/png", png_bytes))
        return images
    except Exception as exc:
        logger.warning("Failed converting prescription PDF to PNG for vision OCR: %s", exc)
        return []


def groq_tools() -> list[dict[str, Any]]:
    """Convert TOOL_SCHEMAS into OpenAI chat-completions function tool definitions."""
    return [
        {
            "type": "function",
            "function": {
                "name": schema["name"],
                "description": schema["description"],
                "parameters": schema["parameters_json_schema"],
            },
        }
        for schema in TOOL_SCHEMAS
    ]


def _sanitize_error_text(text: str, api_key: str) -> str:
    cleaned = text
    if api_key:
        cleaned = cleaned.replace(api_key, "[REDACTED]")
    cleaned = _BEARER_RE.sub(r"\1[REDACTED]", cleaned)
    cleaned = _GROQ_KEY_RE.sub("[REDACTED]", cleaned)
    cleaned = " ".join(cleaned.split())
    return cleaned[:200]


def _format_http_error(response: httpx.Response, api_key: str) -> str:
    status = response.status_code
    detail = ""
    try:
        payload = response.json()
        if isinstance(payload, dict):
            err = payload.get("error")
            if isinstance(err, dict) and isinstance(err.get("message"), str):
                detail = err["message"]
            elif isinstance(err, str):
                detail = err
    except ValueError:
        detail = ""
    if detail:
        safe_detail = _sanitize_error_text(detail, api_key)
        return f"Groq API request failed with status {status}: {safe_detail}"
    return f"Groq API request failed with status {status}."


def _parse_tool_arguments(raw_args: Any) -> tuple[dict[str, Any], str | None]:
    if raw_args is None or raw_args == "":
        return {}, None
    if isinstance(raw_args, dict):
        return raw_args, None
    if not isinstance(raw_args, str):
        return {}, "Tool call arguments must be a JSON object string."
    try:
        parsed = json.loads(raw_args)
    except json.JSONDecodeError:
        return {}, "Invalid JSON arguments for tool call."
    if parsed is None:
        return {}, None
    if not isinstance(parsed, dict):
        return {}, "Tool call arguments must decode to a JSON object."
    return parsed, None


class GroqAgent:
    """Conversational AI agent powered by Groq's OpenAI-compatible Chat Completions API."""

    def __init__(
        self,
        api_key: str,
        model: str = "llama-3.3-70b-versatile",
        base_url: str = "https://api.groq.com/openai/v1",
        transport: httpx.AsyncBaseTransport | None = None,
        max_tool_rounds: int = 5,
        timeout: float = 30.0,
        vision_model: str = "",
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.vision_model = vision_model.strip()
        self.base_url = base_url
        self.transport = transport
        self.max_tool_rounds = max_tool_rounds
        self.timeout = timeout
        self._rx_cache: OrderedDict[tuple[Any, str, int], str] = OrderedDict()

    async def _extract_prescription_text(
        self,
        client: httpx.AsyncClient,
        endpoint: str,
        headers: dict[str, str],
        rx_meta: dict[str, Any],
        rx_bytes: bytes,
    ) -> str | None:
        if not self.vision_model:
            return None
        cache_key = (rx_meta.get("id"), str(rx_meta.get("mime_type") or ""), len(rx_bytes))
        cached = self._rx_cache.get(cache_key)
        if cached is not None:
            self._rx_cache.move_to_end(cache_key)
            return cached

        images = _prepare_vision_images(rx_bytes, str(rx_meta.get("mime_type") or ""))
        if not images:
            return None

        content: list[dict[str, Any]] = [{"type": "text", "text": VISION_EXTRACTION_PROMPT}]
        for mime, raw in images:
            b64 = base64.b64encode(raw).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})

        payload = {
            "model": self.vision_model,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0.0,
            "max_tokens": 700,
        }
        try:
            response = await client.post(endpoint, headers=headers, json=payload)
            if response.status_code >= 400:
                logger.warning("Groq vision OCR failed: %s", _format_http_error(response, self.api_key))
                return None
            data = response.json()
            choices = data.get("choices") if isinstance(data, dict) else None
            msg = choices[0].get("message") if isinstance(choices, list) and choices and isinstance(choices[0], dict) else None
            extracted = (msg.get("content") or "").strip() if isinstance(msg, dict) else ""
            if not extracted:
                return None
        except Exception as exc:
            logger.warning(
                "Groq vision OCR error: %s",
                _sanitize_error_text(str(exc), self.api_key),
            )
            return None

        self._rx_cache[cache_key] = extracted
        while len(self._rx_cache) > MAX_RX_CACHE_ENTRIES:
            self._rx_cache.popitem(last=False)
        return extracted

    def _build_messages(
        self,
        business_settings: dict[str, Any],
        history: list[dict[str, Any]],
        prescription_attachment: tuple[dict[str, Any], bytes] | None = None,
        rx_extraction: str | None = None,
    ) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": build_system_prompt(business_settings)}
        ]
        rx_note = ""
        if prescription_attachment is not None:
            rx_meta, _ = prescription_attachment
            if rx_extraction and rx_extraction.strip().upper() == "UNREADABLE":
                rx_note = (
                    f"\n[Patient uploaded prescription_id={rx_meta['id']}, mime={rx_meta['mime_type']}. "
                    "The file is saved for staff review, but the text appears blurry or illegible and cannot be read reliably. "
                    "Do NOT guess any medicine names or dosages. Politely ask for a clearer photo/scan, offer to take typed "
                    "medicine names, attach this prescription_id to a booking/order, or connect them with staff.]"
                )
            elif rx_extraction:
                rx_note = (
                    f"\n[Patient uploaded prescription_id={rx_meta['id']}, mime={rx_meta['mime_type']}. "
                    "Automated transcription (unverified — share only clearly read details, flag [unclear] parts honestly, "
                    "remind the patient our pharmacist/doctor will verify the original file before dispensing, and never give "
                    f"medical advice or guess dosages):\n{rx_extraction}]"
                )
            else:
                rx_note = (
                    f"\n[Patient uploaded prescription_id={rx_meta['id']}, mime={rx_meta['mime_type']}. "
                    "Note: the file contents cannot be viewed directly in this message. "
                    "Confirm the prescription ID is saved for staff review, politely say you cannot "
                    "read the image/PDF directly, and offer to take typed medicine names, help "
                    "book/order using this prescription_id, or connect with staff.]"
                )

        if not history and rx_note:
            messages.append({"role": "user", "content": rx_note})
            return messages

        for idx, msg in enumerate(history):
            sender = msg.get("sender")
            if sender == "patient":
                role = "user"
            elif sender in ("ai", "staff"):
                role = "assistant"
            else:
                continue

            text = msg.get("text") or ""
            is_last = idx == len(history) - 1
            if is_last and rx_note:
                text = f"{text}{rx_note}"

            if not text.strip():
                continue

            messages.append({"role": role, "content": text})

        return messages

    async def generate_reply(
        self,
        toolkit: AgentToolkit,
        business_settings: dict[str, Any],
        history: list[dict[str, Any]],
        patient_phone: str,
        conversation_id: int,
        prescription_attachment: tuple[dict[str, Any], bytes] | None = None,
    ) -> str:
        if not self.api_key:
            raise RuntimeError("GROQ_API_KEY is not configured.")

        endpoint = f"{self.base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        tools = groq_tools()

        async with httpx.AsyncClient(transport=self.transport, timeout=self.timeout) as client:
            rx_extraction: str | None = None
            if prescription_attachment is not None and self.vision_model:
                rx_meta, rx_bytes = prescription_attachment
                rx_extraction = await self._extract_prescription_text(
                    client, endpoint, headers, rx_meta, rx_bytes
                )
            messages = self._build_messages(
                business_settings,
                history,
                prescription_attachment,
                rx_extraction=rx_extraction,
            )
            for round_idx in range(self.max_tool_rounds):
                payload = {
                    "model": self.model,
                    "messages": messages,
                    "tools": tools,
                    "tool_choice": "auto",
                    "temperature": 0.3,
                }
                response = await client.post(endpoint, headers=headers, json=payload)
                if response.status_code >= 400:
                    raise RuntimeError(_format_http_error(response, self.api_key))

                try:
                    data = response.json()
                except ValueError as exc:
                    raise RuntimeError("Groq API returned invalid JSON.") from exc

                choices = data.get("choices") if isinstance(data, dict) else None
                if not isinstance(choices, list) or not choices:
                    raise RuntimeError("Groq API returned no completion choices.")

                assistant_msg = choices[0].get("message") if isinstance(choices[0], dict) else None
                if not isinstance(assistant_msg, dict):
                    raise RuntimeError("Groq API returned an invalid assistant message.")

                tool_calls = assistant_msg.get("tool_calls") or []
                if not tool_calls:
                    reply = (assistant_msg.get("content") or "").strip()
                    return reply or DEFAULT_EMPTY_REPLY

                messages.append(
                    {
                        "role": "assistant",
                        "content": assistant_msg.get("content"),
                        "tool_calls": tool_calls,
                    }
                )

                for tc_idx, tc in enumerate(tool_calls):
                    if not isinstance(tc, dict):
                        continue
                    tool_call_id = str(tc.get("id") or f"call_{round_idx}_{tc_idx}")
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                    name = str(fn.get("name") or "")
                    parsed_args, parse_error = _parse_tool_arguments(fn.get("arguments"))

                    if parse_error is not None:
                        result: dict[str, Any] = {"ok": False, "error": parse_error}
                    else:
                        result = await toolkit.execute(
                            tool_name=name,
                            args=parsed_args,
                            patient_phone=patient_phone,
                            conversation_id=conversation_id,
                        )

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call_id,
                            "content": json.dumps(result, ensure_ascii=False, default=str),
                        }
                    )

        return MAX_ROUNDS_HANDOFF_REPLY
