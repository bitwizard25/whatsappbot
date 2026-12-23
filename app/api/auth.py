import hmac
from pathlib import Path

from fastapi import APIRouter, Form, HTTPException, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
from starlette.concurrency import run_in_threadpool

from app.config import verify_password

SESSION_COOKIE_NAME = "clinic_session"
SESSION_MAX_AGE_SECONDS = 60 * 60 * 12

templates = Jinja2Templates(directory=str(Path(__file__).resolve().parent.parent / "templates"))
router = APIRouter()


class AdminPageUnauthorized(Exception):
    """Raised when an unauthenticated user requests an HTML admin/simulator page."""


def _serializer(secret: str) -> URLSafeTimedSerializer:
    return URLSafeTimedSerializer(secret_key=secret, salt="clinic-admin-session")


def create_session_token(username: str, secret: str) -> str:
    return _serializer(secret).dumps({"u": username})


def read_session_username(request: Request) -> str | None:
    token = request.cookies.get(SESSION_COOKIE_NAME)
    if not token:
        return None
    secret = request.app.state.settings.session_secret
    try:
        payload = _serializer(secret).loads(token, max_age=SESSION_MAX_AGE_SECONDS)
    except (BadSignature, SignatureExpired):
        return None
    return payload.get("u")


def require_admin_api(request: Request) -> str:
    username = read_session_username(request)
    if not username:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required.")
    return username


def require_admin_page(request: Request) -> str:
    username = read_session_username(request)
    if not username:
        raise AdminPageUnauthorized()
    return username


@router.get("/", include_in_schema=False)
async def root_redirect() -> RedirectResponse:
    return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)


@router.get("/login", response_class=HTMLResponse)
async def login_page(request: Request) -> HTMLResponse:
    if read_session_username(request):
        return RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)
    return templates.TemplateResponse(request, "login.html", {"error": None})


@router.post("/login")
async def login_submit(
    request: Request,
    username: str = Form(...),
    password: str = Form(...),
):
    settings = request.app.state.settings
    expected_user = settings.admin_username
    expected_hash = request.app.state.admin_password_hash
    user_ok = hmac.compare_digest(username.strip(), expected_user)
    password_ok = await run_in_threadpool(verify_password, password, expected_hash)
    valid = user_ok and password_ok
    if not valid:
        return templates.TemplateResponse(
            request,
            "login.html",
            {"error": "Invalid username or password."},
            status_code=status.HTTP_401_UNAUTHORIZED,
        )

    token = create_session_token(expected_user, settings.session_secret)
    is_prod = settings.app_env.lower() in {"prod", "production"}
    response = RedirectResponse(url="/admin", status_code=status.HTTP_303_SEE_OTHER)
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        secure=is_prod,
        samesite="lax",
        max_age=SESSION_MAX_AGE_SECONDS,
    )
    return response


@router.post("/logout")
async def logout() -> RedirectResponse:
    response = RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)
    response.delete_cookie(SESSION_COOKIE_NAME)
    return response
