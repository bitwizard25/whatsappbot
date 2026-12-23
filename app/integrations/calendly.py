from datetime import datetime, timedelta, timezone
from typing import Any, Protocol
import uuid

import httpx
from pydantic import BaseModel


class CalendlyError(RuntimeError):
    """Base error raised for Calendly API failures."""


class CalendlySlotUnavailableError(CalendlyError):
    """Raised when the requested Calendly slot is unavailable or rejected."""


class CalendlySlot(BaseModel):
    start_time: str
    scheduling_url: str = ""
    invitees_remaining: int = 1


class CalendlyBookingResult(BaseModel):
    calendly_event_uri: str
    calendly_invitee_uri: str
    start_time: str
    video_join_url: str
    reschedule_url: str = ""
    cancel_url: str = ""


class CalendlyProvider(Protocol):
    async def list_available_slots(
        self, event_type_uri: str, start_time: str, end_time: str
    ) -> list[CalendlySlot]: ...

    async def create_invitee_booking(
        self,
        event_type_uri: str,
        start_time: str,
        name: str,
        email: str,
        phone: str,
        reason: str,
        timezone_name: str = "Asia/Kolkata",
    ) -> CalendlyBookingResult: ...

    async def cancel_event(self, event_uri: str, reason: str = "") -> None: ...


class CalendlyClient:
    """Async client for Calendly REST API v2 scheduling endpoints."""

    BASE_URL = "https://api.calendly.com"

    def __init__(
        self,
        api_token: str,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: float = 15.0,
    ) -> None:
        self.api_token = api_token
        self._transport = transport
        self._timeout = timeout

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.BASE_URL,
            headers={
                "Authorization": f"Bearer {self.api_token}",
                "Content-Type": "application/json",
            },
            transport=self._transport,
            timeout=self._timeout,
        )

    async def list_available_slots(
        self, event_type_uri: str, start_time: str, end_time: str
    ) -> list[CalendlySlot]:
        if not event_type_uri:
            raise CalendlyError("Calendly video event_type_uri is not configured.")
        async with self._client() as client:
            resp = await client.get(
                "/event_type_available_times",
                params={
                    "event_type": event_type_uri,
                    "start_time": start_time,
                    "end_time": end_time,
                },
            )
        if resp.status_code >= 400:
            raise CalendlyError(f"Calendly slot lookup failed ({resp.status_code}): {resp.text}")
        items = resp.json().get("collection", [])
        return [
            CalendlySlot(
                start_time=item["start_time"],
                scheduling_url=item.get("scheduling_url", ""),
                invitees_remaining=item.get("invitees_remaining", 1),
            )
            for item in items
            if item.get("status", "available") == "available"
        ]

    async def create_invitee_booking(
        self,
        event_type_uri: str,
        start_time: str,
        name: str,
        email: str,
        phone: str,
        reason: str,
        timezone_name: str = "Asia/Kolkata",
    ) -> CalendlyBookingResult:
        if not event_type_uri:
            raise CalendlyError("Calendly video event_type_uri is not configured.")

        parts = name.strip().split(maxsplit=1)
        first_name = parts[0] if parts else "Patient"
        last_name = parts[1] if len(parts) > 1 else ""

        payload: dict[str, Any] = {
            "event_type": event_type_uri,
            "start_time": start_time,
            "invitee": {
                "name": name.strip() or "Patient",
                "first_name": first_name,
                "last_name": last_name,
                "email": email.strip(),
                "timezone": timezone_name,
                "text_reminder_number": phone.strip(),
            },
            "questions_and_answers": [
                {"question": "Reason for consultation", "answer": reason[:500]}
            ],
        }

        async with self._client() as client:
            resp = await client.post("/invitees", json=payload)
            if resp.status_code in (400, 409, 422):
                detail = "Slot unavailable"
                if resp.text:
                    try:
                        data = resp.json()
                        detail = data.get("message", resp.text) if isinstance(data, dict) else resp.text
                    except ValueError:
                        detail = resp.text
                raise CalendlySlotUnavailableError(detail)
            if resp.status_code >= 400:
                raise CalendlyError(f"Calendly booking failed ({resp.status_code}): {resp.text}")

            resource = resp.json().get("resource", {})
            event_uri = resource.get("event", "")
            location = resource.get("location") or {}
            join_url = location.get("join_url", "")

            # Some event types attach conference join_url on the scheduled event resource
            if not join_url and event_uri:
                event_uuid = event_uri.rstrip("/").split("/")[-1]
                ev_resp = await client.get(f"/scheduled_events/{event_uuid}")
                if ev_resp.status_code == 200:
                    ev_loc = ev_resp.json().get("resource", {}).get("location") or {}
                    join_url = ev_loc.get("join_url", "")

        return CalendlyBookingResult(
            calendly_event_uri=event_uri,
            calendly_invitee_uri=resource.get("uri", ""),
            start_time=start_time,
            video_join_url=join_url,
            reschedule_url=resource.get("reschedule_url", ""),
            cancel_url=resource.get("cancel_url", ""),
        )

    async def cancel_event(self, event_uri: str, reason: str = "") -> None:
        if not event_uri:
            return
        event_uuid = event_uri.rstrip("/").split("/")[-1]
        async with self._client() as client:
            resp = await client.post(
                f"/scheduled_events/{event_uuid}/cancellation",
                json={"reason": reason or "Cancelled via clinic assistant"},
            )
        if resp.status_code >= 400:
            raise CalendlyError(f"Calendly cancellation failed ({resp.status_code}): {resp.text}")


class LocalMockCalendlyClient:
    """Deterministic Calendly stand-in for Phase 1 local testing without live credentials."""

    async def list_available_slots(
        self, event_type_uri: str, start_time: str, end_time: str
    ) -> list[CalendlySlot]:
        base = datetime.fromisoformat(start_time.replace("Z", "+00:00"))
        if base.tzinfo is None:
            base = base.replace(tzinfo=timezone.utc)
        slots = []
        for hour_offset in (10, 11, 16, 17):
            slot_dt = base.replace(hour=hour_offset, minute=0, second=0, microsecond=0)
            if slot_dt < base:
                slot_dt += timedelta(days=1)
            slots.append(
                CalendlySlot(
                    start_time=slot_dt.isoformat().replace("+00:00", "Z"),
                    scheduling_url="https://calendly.local/mock/video",
                    invitees_remaining=1,
                )
            )
        return slots

    async def create_invitee_booking(
        self,
        event_type_uri: str,
        start_time: str,
        name: str,
        email: str,
        phone: str,
        reason: str,
        timezone_name: str = "Asia/Kolkata",
    ) -> CalendlyBookingResult:
        token = uuid.uuid4().hex[:8]
        return CalendlyBookingResult(
            calendly_event_uri=f"https://api.calendly.com/scheduled_events/MOCK_{token}",
            calendly_invitee_uri=f"https://api.calendly.com/scheduled_events/MOCK_{token}/invitees/INV_{token}",
            start_time=start_time,
            video_join_url=f"https://meet.example.local/clinic-{token}",
            reschedule_url=f"https://calendly.local/reschedulings/{token}",
            cancel_url=f"https://calendly.local/cancellations/{token}",
        )

    async def cancel_event(self, event_uri: str, reason: str = "") -> None:
        return None
