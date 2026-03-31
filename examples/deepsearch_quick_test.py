"""Minimal DeepSearch sanity-check script."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import litellm
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import logging

from src.deepsearch import DeepSearch, DeepSearchError  # noqa: E402
from src.models import DeepSearchRequest  # noqa: E402

logging.basicConfig(level=logging.INFO)

load_dotenv(PROJECT_ROOT / ".env")


def main() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("Set OPENAI_API_KEY (or .env) before running this test.")

    service = DeepSearch(
        llm_client=litellm,
        deep_research_model="o4-mini-deep-research",
        planning_model="gpt-4.1",
        formatter_model="gpt-4.1-mini",
    )
    request = DeepSearchRequest(
        query="List innovative high-protein vegan breakfast concepts",
        locale="en-US",
        dietary_tags=["vegan", "high-protein"],
        max_ingredients=3,
        max_recipes=2,
    )

    try:
        response = service.search(request)
    except DeepSearchError as exc:
        raise SystemExit(f"DeepSearch call failed: {exc}") from exc

    print(response.model_dump_json(indent=2))


if __name__ == "__main__":
    main()