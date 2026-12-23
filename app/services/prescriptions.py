from pathlib import Path
from typing import Any
import uuid

from app.db.repositories import Database

ALLOWED_PRESCRIPTION_MIMES = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "application/pdf": ".pdf",
}


def _has_valid_magic_bytes(mime_type: str, content: bytes) -> bool:
    if mime_type == "image/jpeg":
        return content.startswith(b"\xff\xd8\xff")
    if mime_type == "image/png":
        return content.startswith(b"\x89PNG\r\n\x1a\n")
    if mime_type == "image/webp":
        return len(content) >= 12 and content[:4] == b"RIFF" and content[8:12] == b"WEBP"
    if mime_type == "application/pdf":
        return content.startswith(b"%PDF-")
    return False


class PrescriptionValidationError(ValueError):
    """Raised when an uploaded prescription violates MIME type or size constraints."""


class PrescriptionService:
    """Validates, stores, and retrieves patient prescription files."""

    def __init__(
        self,
        db: Database,
        storage_dir: Path,
        max_bytes: int = 10 * 1024 * 1024,
    ) -> None:
        self.db = db
        self.storage_dir = Path(storage_dir)
        self.max_bytes = max_bytes

    def save_prescription(
        self,
        phone: str,
        filename: str,
        content: bytes,
        mime_type: str,
        notes: str = "",
    ) -> dict[str, Any]:
        clean_mime = mime_type.split(";", 1)[0].lower().strip()
        ext = ALLOWED_PRESCRIPTION_MIMES.get(clean_mime)
        if ext is None:
            raise PrescriptionValidationError(
                f"Unsupported file type '{clean_mime}'. Allowed: JPEG, PNG, WEBP, PDF."
            )
        if not content:
            raise PrescriptionValidationError("Uploaded prescription file is empty.")
        if len(content) > self.max_bytes:
            raise PrescriptionValidationError(
                f"Prescription file exceeds maximum size of {self.max_bytes} bytes."
            )
        if not _has_valid_magic_bytes(clean_mime, content):
            raise PrescriptionValidationError(
                f"Uploaded file content does not match declared type '{clean_mime}'."
            )

        self.storage_dir.mkdir(parents=True, exist_ok=True)
        safe_name = f"{uuid.uuid4().hex}{ext}"
        target_path = self.storage_dir / safe_name
        target_path.write_bytes(content)

        patient = self.db.upsert_patient(phone=phone.strip())
        return self.db.create_prescription(
            patient_id=patient["id"],
            file_path=str(target_path),
            mime_type=clean_mime,
            notes=notes or filename,
        )

    def read_prescription_bytes(self, prescription_id: int) -> tuple[dict[str, Any], bytes]:
        record = self.db.get_prescription(prescription_id)
        if record is None:
            raise FileNotFoundError(f"Prescription {prescription_id} not found.")
        base_dir = self.storage_dir.resolve()
        path = Path(record["file_path"]).resolve()
        if not path.is_relative_to(base_dir):
            raise FileNotFoundError(f"Prescription file path outside storage directory.")
        if not path.exists():
            raise FileNotFoundError(f"Prescription file missing at {path}.")
        return record, path.read_bytes()
