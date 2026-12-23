from datetime import datetime, timezone
import json
import sqlite3
from typing import Any

from app.db.connection import db_session


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return dict(row) if row is not None else None


class Database:
    """SQLite repository facade for patients, chats, appointments, orders, prescriptions, and settings."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path

    # --- Patients ---

    def get_patient_by_phone(self, phone: str) -> dict[str, Any] | None:
        with db_session(self.db_path) as conn:
            row = conn.execute("SELECT * FROM patients WHERE phone = ?", (phone,)).fetchone()
            return _row_to_dict(row)

    def get_patient(self, patient_id: int) -> dict[str, Any] | None:
        with db_session(self.db_path) as conn:
            row = conn.execute("SELECT * FROM patients WHERE id = ?", (patient_id,)).fetchone()
            return _row_to_dict(row)

    def upsert_patient(
        self,
        phone: str,
        name: str | None = None,
        email: str | None = None,
        default_address: str | None = None,
    ) -> dict[str, Any]:
        with db_session(self.db_path) as conn:
            existing = conn.execute("SELECT * FROM patients WHERE phone = ?", (phone,)).fetchone()
            if existing is None:
                cur = conn.execute(
                    "INSERT INTO patients (phone, name, email, default_address, created_at) VALUES (?, ?, ?, ?, ?)",
                    (phone, name, email, default_address, _utc_now()),
                )
                row = conn.execute("SELECT * FROM patients WHERE id = ?", (cur.lastrowid,)).fetchone()
                return dict(row)

            conn.execute(
                """
                UPDATE patients
                SET name = COALESCE(?, name),
                    email = COALESCE(?, email),
                    default_address = COALESCE(?, default_address)
                WHERE id = ?
                """,
                (name or None, email or None, default_address or None, existing["id"]),
            )
            row = conn.execute("SELECT * FROM patients WHERE id = ?", (existing["id"],)).fetchone()
            return dict(row)

    # --- Conversations & Messages ---

    def get_or_create_conversation(self, patient_id: int) -> dict[str, Any]:
        with db_session(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM conversations WHERE patient_id = ? ORDER BY id DESC LIMIT 1",
                (patient_id,),
            ).fetchone()
            if row is not None:
                return dict(row)
            cur = conn.execute(
                "INSERT INTO conversations (patient_id, updated_at) VALUES (?, ?)",
                (patient_id, _utc_now()),
            )
            row = conn.execute("SELECT * FROM conversations WHERE id = ?", (cur.lastrowid,)).fetchone()
            return dict(row)

    def get_conversation(self, conversation_id: int) -> dict[str, Any] | None:
        with db_session(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT c.*, p.phone AS patient_phone, p.name AS patient_name, p.email AS patient_email
                FROM conversations c
                JOIN patients p ON p.id = c.patient_id
                WHERE c.id = ?
                """,
                (conversation_id,),
            ).fetchone()
            return _row_to_dict(row)

    def list_conversations(self) -> list[dict[str, Any]]:
        with db_session(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT c.*, p.phone AS patient_phone, p.name AS patient_name,
                       (SELECT m.text FROM messages m WHERE m.conversation_id = c.id ORDER BY m.id DESC LIMIT 1) AS last_message
                FROM conversations c
                JOIN patients p ON p.id = c.patient_id
                ORDER BY c.updated_at DESC, c.id DESC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def set_conversation_state(
        self,
        conversation_id: int,
        ai_paused: bool | None = None,
        escalated: bool | None = None,
        escalation_reason: str | None = None,
    ) -> dict[str, Any] | None:
        with db_session(self.db_path) as conn:
            existing = conn.execute("SELECT * FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
            if existing is None:
                return None
            clear_reason = escalated is False and escalation_reason is None
            if clear_reason:
                conn.execute(
                    """
                    UPDATE conversations
                    SET ai_paused = COALESCE(?, ai_paused),
                        escalated = 0,
                        escalation_reason = NULL,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        None if ai_paused is None else int(ai_paused),
                        _utc_now(),
                        conversation_id,
                    ),
                )
            else:
                conn.execute(
                    """
                    UPDATE conversations
                    SET ai_paused = COALESCE(?, ai_paused),
                        escalated = COALESCE(?, escalated),
                        escalation_reason = COALESCE(?, escalation_reason),
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        None if ai_paused is None else int(ai_paused),
                        None if escalated is None else int(escalated),
                        escalation_reason,
                        _utc_now(),
                        conversation_id,
                    ),
                )
            row = conn.execute("SELECT * FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
            return dict(row)

    def add_message(
        self,
        conversation_id: int,
        sender: str,
        text: str,
        external_message_id: str | None = None,
        media_path: str | None = None,
        media_mime: str | None = None,
    ) -> dict[str, Any] | None:
        with db_session(self.db_path) as conn:
            if external_message_id is not None:
                dup = conn.execute(
                    "SELECT id FROM messages WHERE external_message_id = ?",
                    (external_message_id,),
                ).fetchone()
                if dup is not None:
                    return None
            now = _utc_now()
            try:
                cur = conn.execute(
                    """
                    INSERT INTO messages (conversation_id, external_message_id, sender, text, media_path, media_mime, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (conversation_id, external_message_id, sender, text, media_path, media_mime, now),
                )
            except sqlite3.IntegrityError:
                if external_message_id is not None:
                    dup = conn.execute(
                        "SELECT id FROM messages WHERE external_message_id = ?",
                        (external_message_id,),
                    ).fetchone()
                    if dup is not None:
                        return None
                raise
            conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id))
            row = conn.execute("SELECT * FROM messages WHERE id = ?", (cur.lastrowid,)).fetchone()
            return dict(row)

    def list_messages(self, conversation_id: int, limit: int = 20) -> list[dict[str, Any]]:
        with db_session(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT * FROM (
                    SELECT * FROM messages WHERE conversation_id = ? ORDER BY id DESC LIMIT ?
                ) sub ORDER BY id ASC
                """,
                (conversation_id, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    # --- Prescriptions ---

    def create_prescription(
        self,
        patient_id: int,
        file_path: str,
        mime_type: str,
        notes: str = "",
        linked_type: str | None = None,
        linked_id: int | None = None,
    ) -> dict[str, Any]:
        with db_session(self.db_path) as conn:
            cur = conn.execute(
                """
                INSERT INTO prescriptions (patient_id, file_path, mime_type, notes, linked_type, linked_id, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (patient_id, file_path, mime_type, notes, linked_type, linked_id, _utc_now()),
            )
            row = conn.execute("SELECT * FROM prescriptions WHERE id = ?", (cur.lastrowid,)).fetchone()
            return dict(row)

    def get_prescription(self, prescription_id: int) -> dict[str, Any] | None:
        with db_session(self.db_path) as conn:
            row = conn.execute("SELECT * FROM prescriptions WHERE id = ?", (prescription_id,)).fetchone()
            return _row_to_dict(row)

    def link_prescription(self, prescription_id: int, linked_type: str, linked_id: int) -> None:
        with db_session(self.db_path) as conn:
            conn.execute(
                "UPDATE prescriptions SET linked_type = ?, linked_id = ? WHERE id = ?",
                (linked_type, linked_id, prescription_id),
            )

    def list_prescriptions(self, patient_id: int | None = None) -> list[dict[str, Any]]:
        with db_session(self.db_path) as conn:
            if patient_id is not None:
                rows = conn.execute(
                    """
                    SELECT rx.*, p.phone AS patient_phone, p.name AS patient_name
                    FROM prescriptions rx
                    JOIN patients p ON p.id = rx.patient_id
                    WHERE rx.patient_id = ?
                    ORDER BY rx.id DESC
                    """,
                    (patient_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT rx.*, p.phone AS patient_phone, p.name AS patient_name
                    FROM prescriptions rx
                    JOIN patients p ON p.id = rx.patient_id
                    ORDER BY rx.id DESC
                    """
                ).fetchall()
            return [dict(r) for r in rows]

    # --- Appointments ---

    def create_appointment(
        self,
        patient_id: int,
        appointment_type: str,
        scheduled_at: str,
        reason: str,
        doctor_name: str | None = None,
        address: str | None = None,
        landmark: str | None = None,
        status: str = "confirmed",
        calendly_event_uri: str | None = None,
        calendly_invitee_uri: str | None = None,
        video_join_url: str | None = None,
        reschedule_url: str | None = None,
        prescription_id: int | None = None,
    ) -> dict[str, Any]:
        with db_session(self.db_path) as conn:
            cur = conn.execute(
                """
                INSERT INTO appointments (
                    patient_id, appointment_type, doctor_name, scheduled_at, address, landmark,
                    reason, status, calendly_event_uri, calendly_invitee_uri,
                    video_join_url, reschedule_url, prescription_id, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    patient_id,
                    appointment_type,
                    doctor_name,
                    scheduled_at,
                    address,
                    landmark,
                    reason,
                    status,
                    calendly_event_uri,
                    calendly_invitee_uri,
                    video_join_url,
                    reschedule_url,
                    prescription_id,
                    _utc_now(),
                ),
            )
            appt_id = cur.lastrowid
            if prescription_id is not None:
                conn.execute(
                    "UPDATE prescriptions SET linked_type = 'appointment', linked_id = ? WHERE id = ?",
                    (appt_id, prescription_id),
                )
            row = conn.execute("SELECT * FROM appointments WHERE id = ?", (appt_id,)).fetchone()
            return dict(row)

    def list_appointments(
        self,
        appointment_type: str | None = None,
        status: str | None = None,
        patient_id: int | None = None,
    ) -> list[dict[str, Any]]:
        query = """
            SELECT a.*, p.phone AS patient_phone, p.name AS patient_name, p.email AS patient_email
            FROM appointments a
            JOIN patients p ON p.id = a.patient_id
            WHERE 1=1
        """
        params: list[Any] = []
        if appointment_type:
            query += " AND a.appointment_type = ?"
            params.append(appointment_type)
        if status:
            query += " AND a.status = ?"
            params.append(status)
        if patient_id is not None:
            query += " AND a.patient_id = ?"
            params.append(patient_id)
        query += " ORDER BY a.id DESC"
        with db_session(self.db_path) as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def update_appointment(
        self,
        appointment_id: int,
        status: str | None = None,
        video_join_url: str | None = None,
        doctor_name: str | None = None,
    ) -> dict[str, Any] | None:
        with db_session(self.db_path) as conn:
            existing = conn.execute("SELECT * FROM appointments WHERE id = ?", (appointment_id,)).fetchone()
            if existing is None:
                return None
            conn.execute(
                """
                UPDATE appointments
                SET status = COALESCE(?, status),
                    video_join_url = COALESCE(?, video_join_url),
                    doctor_name = COALESCE(?, doctor_name)
                WHERE id = ?
                """,
                (status, video_join_url, doctor_name, appointment_id),
            )
            row = conn.execute("SELECT * FROM appointments WHERE id = ?", (appointment_id,)).fetchone()
            return dict(row)

    # --- Medicine Orders ---

    def create_order(
        self,
        patient_id: int,
        order_type: str,
        items: list[dict[str, Any]],
        delivery_mode: str,
        delivery_address: str | None = None,
        prescription_id: int | None = None,
        status: str = "pending",
        next_refill_date: str | None = None,
        refill_interval_days: int = 30,
    ) -> dict[str, Any]:
        with db_session(self.db_path) as conn:
            cur = conn.execute(
                """
                INSERT INTO medicine_orders (
                    patient_id, order_type, items_json, delivery_mode, delivery_address,
                    prescription_id, status, next_refill_date, refill_interval_days, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    patient_id,
                    order_type,
                    json.dumps(items),
                    delivery_mode,
                    delivery_address,
                    prescription_id,
                    status,
                    next_refill_date,
                    refill_interval_days,
                    _utc_now(),
                ),
            )
            order_id = cur.lastrowid
            if prescription_id is not None:
                conn.execute(
                    "UPDATE prescriptions SET linked_type = 'order', linked_id = ? WHERE id = ?",
                    (order_id, prescription_id),
                )
            row = conn.execute("SELECT * FROM medicine_orders WHERE id = ?", (order_id,)).fetchone()
            result = dict(row)
            result["items"] = json.loads(result["items_json"])
            return result

    def list_orders(
        self,
        order_type: str | None = None,
        status: str | None = None,
        patient_id: int | None = None,
    ) -> list[dict[str, Any]]:
        query = """
            SELECT o.*, p.phone AS patient_phone, p.name AS patient_name
            FROM medicine_orders o
            JOIN patients p ON p.id = o.patient_id
            WHERE 1=1
        """
        params: list[Any] = []
        if order_type:
            query += " AND o.order_type = ?"
            params.append(order_type)
        if status:
            query += " AND o.status = ?"
            params.append(status)
        if patient_id is not None:
            query += " AND o.patient_id = ?"
            params.append(patient_id)
        query += " ORDER BY o.id DESC"
        with db_session(self.db_path) as conn:
            rows = conn.execute(query, params).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["items"] = json.loads(d["items_json"])
                out.append(d)
            return out

    def list_due_monthly_orders(self, as_of_date: str) -> list[dict[str, Any]]:
        with db_session(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT o.*, p.phone AS patient_phone, p.name AS patient_name
                FROM medicine_orders o
                JOIN patients p ON p.id = o.patient_id
                WHERE o.order_type = 'monthly'
                  AND o.status != 'cancelled'
                  AND o.next_refill_date IS NOT NULL
                  AND o.next_refill_date <= ?
                ORDER BY o.next_refill_date ASC, o.id ASC
                """,
                (as_of_date,),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["items"] = json.loads(d["items_json"])
                out.append(d)
            return out

    def update_order_status(self, order_id: int, status: str) -> dict[str, Any] | None:
        with db_session(self.db_path) as conn:
            existing = conn.execute("SELECT * FROM medicine_orders WHERE id = ?", (order_id,)).fetchone()
            if existing is None:
                return None
            conn.execute("UPDATE medicine_orders SET status = ? WHERE id = ?", (status, order_id))
            row = conn.execute("SELECT * FROM medicine_orders WHERE id = ?", (order_id,)).fetchone()
            d = dict(row)
            d["items"] = json.loads(d["items_json"])
            return d

    def get_patient_status(self, phone: str) -> dict[str, Any]:
        """Return appointments and medicine orders scoped strictly to the given patient phone."""
        patient = self.get_patient_by_phone(phone.strip())
        if patient is None:
            return {"appointments": [], "orders": []}
        return {
            "appointments": self.list_appointments(patient_id=patient["id"]),
            "orders": self.list_orders(patient_id=patient["id"]),
        }

    # --- Business Settings ---

    def get_all_settings(self) -> dict[str, Any]:
        with db_session(self.db_path) as conn:
            rows = conn.execute("SELECT key, value_json FROM business_settings").fetchall()
            return {row["key"]: json.loads(row["value_json"]) for row in rows}

    def update_setting(self, key: str, value: Any) -> None:
        with db_session(self.db_path) as conn:
            conn.execute(
                "INSERT INTO business_settings (key, value_json) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json",
                (key, json.dumps(value)),
            )
