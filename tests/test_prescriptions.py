from pathlib import Path
import pytest

from app.db.connection import init_db
from app.db.repositories import Database
from app.services.prescriptions import PrescriptionService, PrescriptionValidationError


def test_save_and_read_valid_prescription(test_settings):
    init_db(test_settings.database_path)
    db = Database(test_settings.database_path)
    svc = PrescriptionService(db, Path(test_settings.prescription_dir))

    saved = svc.save_prescription(
        phone="+919876543210",
        filename="rx.png",
        content=b"\x89PNG\r\n\x1a\nfake-png-bytes",
        mime_type="image/png",
        notes="Morning BP Rx",
    )
    assert saved["id"] > 0
    assert saved["mime_type"] == "image/png"
    assert Path(saved["file_path"]).exists()

    record, raw = svc.read_prescription_bytes(saved["id"])
    assert record["notes"] == "Morning BP Rx"
    assert raw.startswith(b"\x89PNG")


def test_rejects_disallowed_mime_and_oversized_file(test_settings):
    init_db(test_settings.database_path)
    db = Database(test_settings.database_path)
    svc = PrescriptionService(db, Path(test_settings.prescription_dir), max_bytes=16)

    with pytest.raises(PrescriptionValidationError, match="Unsupported file type"):
        svc.save_prescription(
            phone="+919876543210",
            filename="script.exe",
            content=b"hello",
            mime_type="application/x-msdownload",
        )

    with pytest.raises(PrescriptionValidationError, match="exceeds"):
        svc.save_prescription(
            phone="+919876543210",
            filename="big.pdf",
            content=b"0" * 32,
            mime_type="application/pdf",
        )
