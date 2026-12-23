from datetime import date, datetime, timedelta, timezone
import logging
import re
from typing import Any

from app.db.repositories import Database
from app.integrations.calendly import CalendlyProvider

logger = logging.getLogger(__name__)
_EMAIL_RE = re.compile(r"^[^@\s]+@(?:[^@.\s]+\.)+[A-Za-z]{2,}$")


class ClinicValidationError(ValueError):
    """Raised when clinic appointment inputs are invalid or incomplete."""


class ClinicService:
    """Handles In-Clinic, Home Visit, and Calendly-backed Online Video appointments."""

    def __init__(
        self,
        db: Database,
        calendly: CalendlyProvider,
        default_video_event_type_uri: str = "",
        timezone_name: str = "Asia/Kolkata",
    ) -> None:
        self.db = db
        self.calendly = calendly
        self.default_video_event_type_uri = default_video_event_type_uri
        self.timezone_name = timezone_name

    def _video_event_type_uri(self) -> str:
        settings = self.db.get_all_settings()
        return (settings.get("calendly_video_event_type_uri") or self.default_video_event_type_uri).strip()

    async def check_video_slots(self, start_date: str, days: int = 3) -> list[dict[str, Any]]:
        try:
            start_dt = datetime.fromisoformat(start_date.replace("Z", "+00:00"))
        except ValueError:
            parsed_date = date.fromisoformat(start_date[:10])
            start_dt = datetime.combine(parsed_date, datetime.min.time(), tzinfo=timezone.utc)
        if start_dt.tzinfo is None:
            start_dt = start_dt.replace(tzinfo=timezone.utc)
        else:
            start_dt = start_dt.astimezone(timezone.utc)
        now_utc = datetime.now(timezone.utc)
        if start_dt < now_utc:
            start_dt = now_utc + timedelta(minutes=5)
        end_dt = start_dt + timedelta(days=max(1, min(days, 7)))

        slots = await self.calendly.list_available_slots(
            event_type_uri=self._video_event_type_uri(),
            start_time=start_dt.isoformat().replace("+00:00", "Z"),
            end_time=end_dt.isoformat().replace("+00:00", "Z"),
        )
        return [s.model_dump() for s in slots]

    def _validate_prescription_ownership(self, prescription_id: int | None, phone: str) -> None:
        if prescription_id is None:
            return
        rx = self.db.get_prescription(prescription_id)
        if rx is None:
            raise ClinicValidationError(f"Prescription {prescription_id} not found.")
        patient = self.db.get_patient_by_phone(phone.strip())
        if patient is None or rx["patient_id"] != patient["id"]:
            raise ClinicValidationError(
                f"Prescription {prescription_id} does not belong to this patient."
            )

    def book_in_clinic(
        self,
        name: str,
        phone: str,
        scheduled_at: str,
        reason: str,
        doctor_name: str | None = None,
        prescription_id: int | None = None,
    ) -> dict[str, Any]:
        if not phone.strip() or not name.strip() or not scheduled_at.strip() or not reason.strip():
            raise ClinicValidationError("name, phone, scheduled_at, and reason are required.")
        self._validate_prescription_ownership(prescription_id, phone)
        patient = self.db.upsert_patient(phone=phone.strip(), name=name.strip())
        return self.db.create_appointment(
            patient_id=patient["id"],
            appointment_type="in_clinic",
            doctor_name=doctor_name.strip() if doctor_name else None,
            scheduled_at=scheduled_at.strip(),
            reason=reason.strip(),
            status="confirmed",
            prescription_id=prescription_id,
        )

    def book_home_visit(
        self,
        name: str,
        phone: str,
        scheduled_at: str,
        address: str,
        reason: str,
        landmark: str | None = None,
        prescription_id: int | None = None,
    ) -> dict[str, Any]:
        if not phone.strip() or not name.strip() or not scheduled_at.strip() or not reason.strip():
            raise ClinicValidationError("name, phone, scheduled_at, and reason are required.")
        if not address.strip():
            raise ClinicValidationError("Home visit requires a valid address.")
        self._validate_prescription_ownership(prescription_id, phone)
        patient = self.db.upsert_patient(
            phone=phone.strip(),
            name=name.strip(),
            default_address=address.strip(),
        )
        return self.db.create_appointment(
            patient_id=patient["id"],
            appointment_type="home_visit",
            scheduled_at=scheduled_at.strip(),
            address=address.strip(),
            landmark=landmark.strip() if landmark else None,
            reason=reason.strip(),
            status="pending",
            prescription_id=prescription_id,
        )

    async def book_video_consultation(
        self,
        name: str,
        phone: str,
        email: str,
        start_time: str,
        reason: str,
        prescription_id: int | None = None,
    ) -> dict[str, Any]:
        if not phone.strip() or not name.strip() or not start_time.strip() or not reason.strip():
            raise ClinicValidationError("name, phone, start_time, and reason are required.")
        clean_email = email.strip()
        if not clean_email or not _EMAIL_RE.match(clean_email):
            raise ClinicValidationError("A valid patient email is required to book a Calendly video consultation.")
        self._validate_prescription_ownership(prescription_id, phone)

        booking = await self.calendly.create_invitee_booking(
            event_type_uri=self._video_event_type_uri(),
            start_time=start_time.strip(),
            name=name.strip(),
            email=clean_email,
            phone=phone.strip(),
            reason=reason.strip(),
            timezone_name=self.timezone_name,
        )
        try:
            patient = self.db.upsert_patient(phone=phone.strip(), name=name.strip(), email=clean_email)
            return self.db.create_appointment(
                patient_id=patient["id"],
                appointment_type="video",
                scheduled_at=booking.start_time,
                reason=reason.strip(),
                status="confirmed",
                calendly_event_uri=booking.calendly_event_uri,
                calendly_invitee_uri=booking.calendly_invitee_uri,
                video_join_url=booking.video_join_url,
                reschedule_url=booking.reschedule_url,
                prescription_id=prescription_id,
            )
        except Exception:
            try:
                await self.calendly.cancel_event(
                    booking.calendly_event_uri,
                    reason="Booking save failed",
                )
            except Exception:
                logger.exception(
                    "Failed to cancel Calendly event %s after DB save failure",
                    booking.calendly_event_uri,
                )
            raise
