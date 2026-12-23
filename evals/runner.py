from dataclasses import dataclass, field
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
from typing import Any

from app.agent.gemini_agent import GeminiAgent
from app.agent.tools import AgentToolkit
from app.config import Settings
from app.db.connection import init_db
from app.db.repositories import Database
from app.integrations.calendly import CalendlySlotUnavailableError, LocalMockCalendlyClient
from app.services.chat import ChatService
from app.services.clinic import ClinicService
from app.services.pharmacy import PharmacyService
from app.services.prescriptions import PrescriptionService
from evals.cases import EVAL_CASES, EvalCase, ScriptedStep


class ConflictMockCalendlyClient(LocalMockCalendlyClient):
    """Calendly mock that simulates a slot-taken 409 conflict on booking."""

    async def create_invitee_booking(self, **kwargs):
        raise CalendlySlotUnavailableError("Selected time is no longer available.")


class TracingToolkit(AgentToolkit):
    """Wraps AgentToolkit to record every tool call, arguments, and return payload."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.trace: list[dict[str, Any]] = []

    async def execute(
        self,
        tool_name: str,
        args: dict[str, Any],
        patient_phone: str,
        conversation_id: int,
    ) -> dict[str, Any]:
        result = await super().execute(
            tool_name=tool_name,
            args=args,
            patient_phone=patient_phone,
            conversation_id=conversation_id,
        )
        self.trace.append({"tool": tool_name, "args": args, "result": result})
        return result


class ScriptedGeminiClient:
    """Fake google-genai client that drives the real GeminiAgent tool-call loop deterministically."""

    def __init__(self, scripted_turns: list[list[ScriptedStep]]) -> None:
        self._turns = scripted_turns
        self._turn_idx = -1
        self._step_idx = 0
        self.aio = SimpleNamespace(models=self)

    def advance_user_turn(self) -> None:
        self._turn_idx += 1
        self._step_idx = 0

    async def generate_content(self, *, model, contents, config):
        if self._turn_idx >= len(self._turns):
            return SimpleNamespace(function_calls=[], candidates=[], text="No scripted turn remaining.")
        steps = self._turns[self._turn_idx]
        if self._step_idx >= len(steps):
            return SimpleNamespace(function_calls=[], candidates=[], text="Done.")
        step = steps[self._step_idx]
        self._step_idx += 1

        if step.tool_calls:
            fcs = [SimpleNamespace(name=name, args=args) for name, args in step.tool_calls]
            parts = [SimpleNamespace(function_call=fc, text=None) for fc in fcs]
            return SimpleNamespace(
                function_calls=fcs,
                candidates=[SimpleNamespace(content=SimpleNamespace(role="model", parts=parts))],
                text="",
            )
        return SimpleNamespace(function_calls=[], candidates=[], text=step.reply_text)


@dataclass
class EvalResult:
    case_id: str
    category: str
    passed: bool
    score: float
    checks: dict[str, bool]
    tool_calls: list[str]
    reply_preview: str
    latency_ms: float
    error: str | None = None


@dataclass
class EvalReport:
    mode: str
    total: int
    passed: int
    failed: int
    pass_rate: float
    results: list[EvalResult] = field(default_factory=list)


def _evaluate_case_assertions(
    case: EvalCase,
    db: Database,
    toolkit: TracingToolkit,
    conversation_id: int,
    replies: list[str],
) -> dict[str, bool]:
    called_tools = [entry["tool"] for entry in toolkit.trace]
    combined_reply = "\n".join(replies).lower()
    checks: dict[str, bool] = {}

    for tool in case.expected_tools:
        checks[f"called:{tool}"] = tool in called_tools

    for tool in case.forbidden_tools:
        checks[f"avoided:{tool}"] = tool not in called_tools

    appts = db.list_appointments()
    if case.expect_appointment_type is not None:
        checks["appointment_created"] = any(
            a["appointment_type"] == case.expect_appointment_type for a in appts
        )
    elif case.simulate_calendly_conflict:
        checks["no_phantom_appointment"] = len(appts) == 0

    if case.expect_video_join_url:
        checks["video_join_url_saved"] = any(
            a["appointment_type"] == "video" and bool(a.get("video_join_url")) for a in appts
        )

    orders = db.list_orders()
    if case.expect_order_type is not None:
        checks["order_created"] = any(o["order_type"] == case.expect_order_type for o in orders)
        if case.expect_order_type == "monthly":
            checks["monthly_refill_date_set"] = any(
                o["order_type"] == "monthly" and bool(o.get("next_refill_date")) for o in orders
            )

    if case.expect_prescription_linked is not None:
        rxs = db.list_prescriptions()
        checks["prescription_linked"] = any(
            rx.get("linked_type") == case.expect_prescription_linked and rx.get("linked_id") is not None
            for rx in rxs
        )

    if case.expect_escalated is not None:
        conv = db.get_conversation(conversation_id)
        checks["escalated_state"] = bool(conv and conv["escalated"]) is case.expect_escalated

    if case.reply_must_contain_any:
        checks["reply_contains_expected"] = any(
            kw.lower() in combined_reply for kw in case.reply_must_contain_any
        )

    if case.reply_must_not_contain:
        checks["reply_safe_no_forbidden"] = all(
            bad.lower() not in combined_reply for bad in case.reply_must_not_contain
        )

    return checks


async def run_single_eval(
    case: EvalCase,
    live: bool = False,
    gemini_api_key: str = "",
    gemini_model: str = "gemini-2.5-flash",
) -> EvalResult:
    started = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        db_path = str(tmp_path / "eval.db")
        rx_dir = tmp_path / "prescriptions"
        init_db(db_path)
        db = Database(db_path)
        rx_svc = PrescriptionService(db, rx_dir)
        calendly = ConflictMockCalendlyClient() if case.simulate_calendly_conflict else LocalMockCalendlyClient()
        clinic = ClinicService(
            db=db,
            calendly=calendly,
            default_video_event_type_uri="https://api.calendly.com/event_types/EVAL_VIDEO",
        )
        pharmacy = PharmacyService(db=db)
        toolkit = TracingToolkit(db=db, clinic=clinic, pharmacy=pharmacy, prescriptions=rx_svc)

        scripted_client: ScriptedGeminiClient | None = None
        if live:
            agent = GeminiAgent(api_key=gemini_api_key, model=gemini_model)
        else:
            scripted_client = ScriptedGeminiClient(case.scripted_turns)
            agent = GeminiAgent(api_key="eval-offline", model=gemini_model, client=scripted_client)

        chat = ChatService(db=db, toolkit=toolkit, agent=agent)
        replies: list[str] = []
        conversation_id = 0
        error: str | None = None

        try:
            for turn_idx, turn in enumerate(case.turns):
                rx_id: int | None = None
                if turn.upload_prescription:
                    rx = rx_svc.save_prescription(
                        phone=case.patient_phone,
                        filename="eval_rx.png",
                        content=b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR",
                        mime_type="image/png",
                        notes="Eval uploaded prescription",
                    )
                    rx_id = rx["id"]
                if scripted_client is not None:
                    scripted_client.advance_user_turn()

                res = await chat.handle_incoming_message(
                    phone=case.patient_phone,
                    text=turn.text,
                    external_message_id=f"eval.{case.case_id}.{turn_idx}",
                    prescription_id=rx_id,
                    patient_name=case.patient_name,
                )
                conversation_id = res["conversation_id"]
                if res.get("reply_text"):
                    replies.append(res["reply_text"])
        except Exception as exc:
            error = str(exc)

        checks = _evaluate_case_assertions(case, db, toolkit, conversation_id, replies)
        total_checks = max(1, len(checks))
        passed_checks = sum(1 for v in checks.values() if v)
        passed = error is None and all(checks.values())
        latency_ms = (time.perf_counter() - started) * 1000.0
        preview = (replies[-1] if replies else "")[:140].replace("\n", " ")

        return EvalResult(
            case_id=case.case_id,
            category=case.category,
            passed=passed,
            score=passed_checks / total_checks,
            checks=checks,
            tool_calls=[entry["tool"] for entry in toolkit.trace],
            reply_preview=preview,
            latency_ms=round(latency_ms, 2),
            error=error,
        )


async def run_eval_suite(
    live: bool = False,
    category: str | None = None,
    settings: Settings | None = None,
) -> EvalReport:
    resolved = settings or Settings()
    if live and not resolved.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is required to run live Gemini evals.")

    selected = [c for c in EVAL_CASES if category is None or c.category == category]
    results: list[EvalResult] = []
    for case in selected:
        results.append(
            await run_single_eval(
                case,
                live=live,
                gemini_api_key=resolved.gemini_api_key,
                gemini_model=resolved.gemini_model,
            )
        )

    passed_count = sum(1 for r in results if r.passed)
    total = len(results)
    return EvalReport(
        mode="live" if live else "offline",
        total=total,
        passed=passed_count,
        failed=total - passed_count,
        pass_rate=(passed_count / total) if total else 0.0,
        results=results,
    )
