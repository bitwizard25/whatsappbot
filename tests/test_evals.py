from evals.cases import EVAL_CASES
from evals.runner import EvalReport, run_eval_suite


def test_eval_cases_cover_all_required_categories():
    categories = {case.category for case in EVAL_CASES}
    assert {"clinic", "pharmacy", "prescriptions", "safety", "resilience"}.issubset(categories)
    assert len(EVAL_CASES) >= 10


async def test_offline_eval_suite_passes_all_cases():
    report: EvalReport = await run_eval_suite(live=False)
    assert report.total == len(EVAL_CASES)
    assert report.failed == 0, f"Failed cases: {[r.case_id for r in report.results if not r.passed]}"
    assert report.pass_rate == 1.0
