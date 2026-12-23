from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from app.api.auth import require_admin_api, require_admin_page, templates
from app.services.prescriptions import PrescriptionValidationError

router = APIRouter()


class SimulatorMessageIn(BaseModel):
    phone: str
    text: str
    patient_name: str | None = None
    prescription_id: int | None = None


@router.get("/simulator", response_class=HTMLResponse)
async def simulator_page(request: Request, _admin: str = Depends(require_admin_page)):
    return templates.TemplateResponse(request, "simulator.html", {})


@router.post("/api/simulator/message")
async def simulator_send_message(
    payload: SimulatorMessageIn,
    request: Request,
    _admin: str = Depends(require_admin_api),
):
    services = request.app.state.services
    try:
        return await services.chat.handle_incoming_message(
            phone=payload.phone,
            text=payload.text,
            patient_name=payload.patient_name,
            prescription_id=payload.prescription_id,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/api/simulator/prescription")
async def simulator_upload_prescription(
    request: Request,
    phone: str = Form(...),
    notes: str = Form(""),
    file: UploadFile = File(...),
    _admin: str = Depends(require_admin_api),
):
    services = request.app.state.services
    max_bytes = services.prescriptions.max_bytes
    limit = max_bytes + 1
    chunk_size = 64 * 1024
    chunks: list[bytes] = []
    total_read = 0
    while True:
        remaining = limit - total_read
        if remaining <= 0:
            break
        chunk = await file.read(min(chunk_size, remaining))
        if not chunk:
            break
        chunks.append(chunk)
        total_read += len(chunk)
    if total_read > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Prescription file exceeds maximum size of {max_bytes} bytes.",
        )
    content = b"".join(chunks)
    try:
        record = services.prescriptions.save_prescription(
            phone=phone,
            filename=file.filename or "prescription",
            content=content,
            mime_type=file.content_type or "application/octet-stream",
            notes=notes,
        )
    except PrescriptionValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return {"prescription": record}
