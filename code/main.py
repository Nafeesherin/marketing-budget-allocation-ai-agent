"""CLI entrypoint for running the Marketing Budget Allocation AI Agent."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from code.agent.gemini_client import GeminiClient, UsageTracker
from code.agent.orchestrator import AgentOrchestrator
from code.config import GeminiRuntimeConfig, OUTPUT_CSV_PATH, TRACES_DIR
from code.data.store import DatasetStore, write_output_csv


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Marketing Budget Allocation AI Agent")
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Run against dataset/sample_marketing_requests.csv instead of marketing_requests.csv.",
    )
    parser.add_argument(
        "--case-id",
        nargs="+",
        help="Optional subset of case_id values to run.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of requests to run.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output CSV path (defaults to repository output.csv for full run).",
    )
    parser.add_argument(
        "--no-gemini",
        action="store_true",
        help="Run deterministic pipeline without calling Gemini API.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    output_path = args.output or (
        Path("code/traces/sample_output_generated.csv") if args.sample else OUTPUT_CSV_PATH
    )

    tracker = UsageTracker()
    gemini = None if args.no_gemini else GeminiClient(GeminiRuntimeConfig(), tracker=tracker)

    with DatasetStore() as store:
        requests = store.load_sample_requests() if args.sample else store.load_requests()
        if args.case_id:
            target_ids = set(args.case_id)
            requests = [r for r in requests if r.case_id in target_ids]
        if args.limit is not None:
            requests = requests[: args.limit]

        orchestrator = AgentOrchestrator(
            store=store,
            gemini_client=gemini,
            traces_dir=TRACES_DIR,
        )

        plans = []
        for req in requests:
            res = orchestrator.run_case(req, use_gemini=not args.no_gemini, save_trace=True)
            plans.append(res.plan)

        count = write_output_csv(plans, output_path)
        print(f"Wrote {count} campaign plans to {output_path}")

    if gemini is not None:
        gemini.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
