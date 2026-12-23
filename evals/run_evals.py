import argparse
import asyncio
from dataclasses import asdict
import json
from pathlib import Path
import sys

from app.config import get_settings
from evals.runner import run_eval_suite


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Clinic & Medical Shop AI Agent Evals.")
    parser.add_argument("--live", action="store_true", help="Run against real Google Gemini API using GEMINI_API_KEY.")
    parser.add_argument("--category", type=str, default=None, help="Filter evals by category (clinic|pharmacy|prescriptions|safety|resilience).")
    parser.add_argument("--json-out", type=str, default="", help="Optional path to write JSON eval report.")
    args = parser.parse_args()

    settings = get_settings()
    report = asyncio.run(run_eval_suite(live=args.live, category=args.category, settings=settings))

    print(f"\n=== Agent Evals ({report.mode.upper()}) ===")
    print(f"Total: {report.total} | Passed: {report.passed} | Failed: {report.failed} | Pass Rate: {report.pass_rate:.0%}\n")
    for r in report.results:
        status = "PASS" if r.passed else "FAIL"
        failed_checks = [k for k, ok in r.checks.items() if not ok]
        detail = f" failed={failed_checks}" if failed_checks else ""
        print(f"[{status}] {r.case_id:<32} ({r.category:<13}) score={r.score:.2f} tools={r.tool_calls}{detail}")

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
        print(f"\nSaved report to {out_path}")

    return 0 if report.failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
