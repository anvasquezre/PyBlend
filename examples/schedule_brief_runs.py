"""Schedule full workflow runs for all evaluation briefs via the API.

This script posts each brief to the server's /api/run endpoint and records the
returned job/thread IDs for later result collection.

Usage:
  python -m examples.schedule_brief_runs
  python -m examples.schedule_brief_runs --base-url http://localhost:8000
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_BRIEFS_PATH = PROJECT_ROOT / "data" / "evaluation_briefs.json"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "experimentation" / "scheduled_runs.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Schedule workflow runs for all evaluation briefs."
    )
    parser.add_argument(
        "--base-url",
        default="http://localhost:8000",
        help="Base URL for the FastAPI server (default: http://localhost:8000).",
    )
    parser.add_argument(
        "--briefs",
        type=Path,
        default=DEFAULT_BRIEFS_PATH,
        help="Path to evaluation_briefs.json.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Output JSON path for scheduled run metadata.",
    )
    parser.add_argument(
        "--optimizer-strategy",
        default="least_squares",
        choices=["desirability", "least_squares"],
        help="Optimizer strategy to pass to the scheduler.",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.25,
        help="Seconds to sleep between scheduling requests (applies per worker).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of threads to use for scheduling.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional limit on number of briefs to schedule (0 = all).",
    )
    return parser.parse_args()


def load_briefs(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise SystemExit(f"Briefs file not found: {path}")
    data = json.loads(path.read_text())
    if not isinstance(data, list):
        raise SystemExit("Briefs JSON must be a list.")
    return data


def schedule_run(base_url: str, brief_text: str, optimizer_strategy: str) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/api/run"
    response = requests.post(
        url,
        json={
            "brief": brief_text,
            "optimizer_strategy": optimizer_strategy,
        },
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


def _schedule_one(
    *,
    base_url: str,
    brief: dict[str, Any],
    optimizer_strategy: str,
    sleep_seconds: float,
) -> dict[str, Any]:
    brief_id = brief.get("id") or ""
    brief_title = brief.get("title") or ""
    brief_text = brief.get("brief") or brief_title
    if not brief_text:
        raise ValueError(f"Brief {brief_id} missing brief text")

    payload = schedule_run(base_url, brief_text, optimizer_strategy)
    if sleep_seconds:
        time.sleep(sleep_seconds)
    return {
        "brief_id": brief_id,
        "title": brief_title,
        "job_id": payload.get("job_id"),
        "thread_id": payload.get("thread_id"),
        "optimizer_strategy": optimizer_strategy,
        "scheduled_at": datetime.now().isoformat(timespec="seconds"),
    }


def main() -> None:
    args = parse_args()
    briefs = load_briefs(args.briefs)
    if args.limit and args.limit > 0:
        briefs = briefs[: args.limit]

    scheduled = []
    max_workers = max(1, args.workers)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(
                _schedule_one,
                base_url=args.base_url,
                brief=brief,
                optimizer_strategy=args.optimizer_strategy,
                sleep_seconds=args.sleep,
            )
            for brief in briefs
        ]
        for future in as_completed(futures):
            scheduled.append(future.result())

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(scheduled, indent=2))
    print(f"Scheduled {len(scheduled)} runs. Output saved to {args.output}")


if __name__ == "__main__":
    main()
