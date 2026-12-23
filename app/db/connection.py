from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
from typing import Iterator

DEFAULT_SETTINGS = {
    "clinic_name": "CarePlus Clinic & Medical Shop",
    "clinic_hours": "Mon-Sat 9:00 AM - 8:00 PM, Sun 10:00 AM - 2:00 PM",
    "pharmacy_hours": "Daily 8:00 AM - 10:00 PM",
    "clinic_address": "12 Wellness Avenue, Ground Floor",
    "delivery_areas": "Within 5 km radius of Wellness Avenue",
    "doctors": [
        {"name": "Dr. Meera Nair", "specialty": "General Physician", "in_clinic_fee": 500, "video_fee": 400, "home_visit_fee": 900}
    ],
    "faqs": [
        {"q": "Do you offer home sample collection or home visits?", "a": "Yes, doctor home visits can be booked directly via WhatsApp."},
        {"q": "Can I upload a prescription for medicines?", "a": "Yes, send a clear photo or PDF of your prescription here."},
    ],
    "calendly_video_event_type_uri": "",
}

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS patients (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    phone TEXT UNIQUE NOT NULL,
    name TEXT,
    email TEXT,
    default_address TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS conversations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id INTEGER NOT NULL REFERENCES patients(id),
    ai_paused INTEGER NOT NULL DEFAULT 0,
    escalated INTEGER NOT NULL DEFAULT 0,
    escalation_reason TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id INTEGER NOT NULL REFERENCES conversations(id),
    external_message_id TEXT UNIQUE,
    sender TEXT NOT NULL,
    text TEXT NOT NULL DEFAULT '',
    media_path TEXT,
    media_mime TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS prescriptions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id INTEGER NOT NULL REFERENCES patients(id),
    file_path TEXT NOT NULL,
    mime_type TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT '',
    linked_type TEXT,
    linked_id INTEGER,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS appointments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id INTEGER NOT NULL REFERENCES patients(id),
    appointment_type TEXT NOT NULL,
    doctor_name TEXT,
    scheduled_at TEXT NOT NULL,
    address TEXT,
    landmark TEXT,
    reason TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'confirmed',
    calendly_event_uri TEXT,
    calendly_invitee_uri TEXT,
    video_join_url TEXT,
    reschedule_url TEXT,
    prescription_id INTEGER REFERENCES prescriptions(id),
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS medicine_orders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id INTEGER NOT NULL REFERENCES patients(id),
    order_type TEXT NOT NULL,
    items_json TEXT NOT NULL,
    delivery_mode TEXT NOT NULL,
    delivery_address TEXT,
    prescription_id INTEGER REFERENCES prescriptions(id),
    status TEXT NOT NULL DEFAULT 'pending',
    next_refill_date TEXT,
    refill_interval_days INTEGER NOT NULL DEFAULT 30,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS business_settings (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL
);
"""


def get_connection(db_path: str) -> sqlite3.Connection:
    """Open a SQLite connection configured with row factory, foreign keys, and busy timeout."""
    if db_path != ":memory:":
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, check_same_thread=False, timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 5000")
    return conn


@contextmanager
def db_session(db_path: str) -> Iterator[sqlite3.Connection]:
    """Context manager yielding a committed or rolled-back SQLite connection."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str) -> None:
    """Create schema tables, enable WAL mode, and seed default business settings if absent."""
    with db_session(db_path) as conn:
        if db_path != ":memory:":
            conn.execute("PRAGMA journal_mode = WAL")
        conn.executescript(SCHEMA_SQL)
        for key, value in DEFAULT_SETTINGS.items():
            conn.execute(
                "INSERT OR IGNORE INTO business_settings (key, value_json) VALUES (?, ?)",
                (key, json.dumps(value)),
            )
