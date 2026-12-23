from datetime import date, datetime, timedelta, timezone
from typing import Any

from app.db.repositories import Database


class PharmacyValidationError(ValueError):
    """Raised when medicine order inputs are invalid or incomplete."""


class PharmacyService:
    """Handles one-time online medicine orders and recurring monthly refill orders."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def _validate_order_inputs(
        self,
        name: str,
        phone: str,
        items: list[dict[str, Any]],
        delivery_mode: str,
        delivery_address: str | None,
        prescription_id: int | None,
    ) -> str:
        if not phone.strip() or not name.strip():
            raise PharmacyValidationError("Customer name and phone are required.")
        if not isinstance(items, list):
            raise PharmacyValidationError("items must be a list of medicine objects.")
        for item in items:
            if not isinstance(item, dict):
                raise PharmacyValidationError(
                    "Each medicine item must be a dict with 'name' and 'quantity'."
                )
            item_name = item.get("name")
            item_qty = item.get("quantity")
            if not isinstance(item_name, str) or not item_name.strip():
                raise PharmacyValidationError(
                    "Each medicine item must include a non-empty string 'name'."
                )
            if (
                not isinstance(item_qty, (str, int, float))
                or isinstance(item_qty, bool)
                or not str(item_qty).strip()
            ):
                raise PharmacyValidationError(
                    "Each medicine item must include a non-empty 'quantity'."
                )
        if not items and prescription_id is None:
            raise PharmacyValidationError("Provide at least one medicine item or a prescription_id.")
        mode = delivery_mode.strip().lower()
        if mode not in ("delivery", "pickup"):
            raise PharmacyValidationError("delivery_mode must be 'delivery' or 'pickup'.")
        if mode == "delivery" and not (delivery_address and delivery_address.strip()):
            raise PharmacyValidationError("A delivery address is required for home delivery orders.")
        if prescription_id is not None:
            rx = self.db.get_prescription(prescription_id)
            if rx is None:
                raise PharmacyValidationError(f"Prescription {prescription_id} not found.")
            patient = self.db.get_patient_by_phone(phone.strip())
            if patient is None or rx["patient_id"] != patient["id"]:
                raise PharmacyValidationError(
                    f"Prescription {prescription_id} does not belong to this patient."
                )
        return mode

    def create_online_order(
        self,
        name: str,
        phone: str,
        items: list[dict[str, Any]],
        delivery_mode: str,
        delivery_address: str | None = None,
        prescription_id: int | None = None,
    ) -> dict[str, Any]:
        mode = self._validate_order_inputs(name, phone, items, delivery_mode, delivery_address, prescription_id)
        clean_addr = delivery_address.strip() if delivery_address and delivery_address.strip() else None
        patient = self.db.upsert_patient(
            phone=phone.strip(),
            name=name.strip(),
            default_address=clean_addr,
        )
        return self.db.create_order(
            patient_id=patient["id"],
            order_type="one_time",
            items=items,
            delivery_mode=mode,
            delivery_address=clean_addr,
            prescription_id=prescription_id,
            status="pending",
        )

    def create_monthly_order(
        self,
        name: str,
        phone: str,
        items: list[dict[str, Any]],
        delivery_mode: str,
        delivery_address: str | None = None,
        start_date: str | None = None,
        refill_interval_days: int = 30,
        prescription_id: int | None = None,
    ) -> dict[str, Any]:
        mode = self._validate_order_inputs(name, phone, items, delivery_mode, delivery_address, prescription_id)
        if refill_interval_days < 7 or refill_interval_days > 90:
            raise PharmacyValidationError("refill_interval_days must be between 7 and 90.")

        anchor = date.fromisoformat(start_date[:10]) if start_date else datetime.now(timezone.utc).date()
        next_refill = (anchor + timedelta(days=refill_interval_days)).isoformat()
        clean_addr = delivery_address.strip() if delivery_address and delivery_address.strip() else None

        patient = self.db.upsert_patient(
            phone=phone.strip(),
            name=name.strip(),
            default_address=clean_addr,
        )
        return self.db.create_order(
            patient_id=patient["id"],
            order_type="monthly",
            items=items,
            delivery_mode=mode,
            delivery_address=clean_addr,
            prescription_id=prescription_id,
            status="confirmed",
            next_refill_date=next_refill,
            refill_interval_days=refill_interval_days,
        )

    def list_due_monthly_orders(self, as_of_date: str | None = None) -> list[dict[str, Any]]:
        cutoff = as_of_date[:10] if as_of_date else datetime.now(timezone.utc).date().isoformat()
        return self.db.list_due_monthly_orders(cutoff)
