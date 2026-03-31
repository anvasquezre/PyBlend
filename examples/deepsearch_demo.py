"""Demonstration script for the DeepSearch service using LiteLLM."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Iterable

import litellm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

from src.deepsearch import DeepSearch, DeepSearchError  # noqa: E402
from src.models import DeepSearchRequest  # noqa: E402

load_dotenv(PROJECT_ROOT / ".env")

# Preconfigured scenarios demonstrate how to tailor deepsearch queries without CLI args.
DEFAULT_MODEL = "o4-mini-deep-research"
EXAMPLE_SCENARIOS = [
    {
        "label": "High-protein vegan breakfast powder",
        "model": DEFAULT_MODEL,
        "request": {
            "query": "High-protein vegan breakfast powder using clean-label ingredients",
            "locale": "en-US",
            "dietary_tags": ["vegan", "gluten-free"],
            "max_ingredients": 6,
            "max_recipes": 4,
        },
    },
    {
        "label": "Shelf-stable endurance gel",
        "model": DEFAULT_MODEL,
        "request": {
            "query": "Electrolyte-forward endurance gel with natural sweeteners",
            "locale": "en-US",
            "dietary_tags": ["plant-based"],
            "max_ingredients": 5,
            "max_recipes": 3,
        },
    },
]


def format_bullets(items: Iterable[str]) -> str:
    return "\n".join(f"  - {text}" for text in items)


def print_response(response):  # type: ignore[no-untyped-def]
    print(f"\nQuery: {response.query}\n")

    if response.ingredients:
        print("Feasible ingredients:")
        for idea in response.ingredients:
            print(f"- {idea.name} (score {idea.feasibility_score:.2f})")
            print(f"  {idea.description}")
            if idea.functional_roles:
                print("  Roles:")
                print(format_bullets(idea.functional_roles))
            if idea.nutritional_highlights:
                print("  Nutrition:")
                print(format_bullets(idea.nutritional_highlights))
            if idea.primary_source:
                print(
                    f"  Source: {idea.primary_source.title} -> {idea.primary_source.url}"
                )
            print()
    else:
        print("No ingredient ideas returned.\n")

    if response.recipes:
        print("Similar recipes:")
        for idea in response.recipes:
            print(f"- {idea.name}")
            print(f"  {idea.summary}")
            print(f"  Why relevant: {idea.similarity_reason}")
            if idea.hero_ingredients:
                print("  Hero ingredients:")
                print(format_bullets(idea.hero_ingredients))
            if idea.source:
                print(f"  Source: {idea.source.title} -> {idea.source.url}")
            print()
    else:
        print("No recipe ideas returned.\n")

    if response.insights:
        print("Research insights:")
        print(format_bullets(response.insights))
        print()


def main() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit(
            "OPENAI_API_KEY is not set. Export it before running this demo."
        )

    for scenario in EXAMPLE_SCENARIOS:
        print(f"\n=== Scenario: {scenario['label']} ===")

        service = DeepSearch(
            llm_client=litellm,
            deep_research_model=scenario.get("model", DEFAULT_MODEL),
        )
        request = DeepSearchRequest(**scenario["request"])

        try:
            response = service.search(request)
        except DeepSearchError as exc:
            raise SystemExit(f"Deep search failed: {exc}") from exc

        print_response(response)


if __name__ == "__main__":
    main()
