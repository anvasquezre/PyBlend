"""Test script for IngredientResolverService in isolation.

Run with:
    python -m workflows.test_resolver
    python -m workflows.test_resolver "Pea Protein" "Ashwagandha" "Spirulina"
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.settings import get_settings  # noqa: E402

get_settings()

import litellm

from src.core.settings import default_llm
from src.deepsearch.ingredient_resolver_service import IngredientResolverService
from src.deepsearch.resolver_agent import LangChainResolverAgent
from src.deepsearch.service import DeepSearch
from src.repositories import CSVIngredientRepository
from workflows.powder_blend_langgraph import log_step

INGREDIENT_CSV = PROJECT_ROOT / "data" / "ingredients.csv"

DEFAULT_CANDIDATES = [
    "Kava Root Powder",
]



def _build_resolver() -> IngredientResolverService:
    repository = CSVIngredientRepository(str(INGREDIENT_CSV))
    deep_search_svc = DeepSearch(llm_client=litellm)
    llm = default_llm()
    return IngredientResolverService(
        agent=LangChainResolverAgent(
            repository=repository,
            llm=llm,
            deep_search_service=deep_search_svc,
        )
    )


def run_test(candidate_names: list[str]) -> None:
    log_step(f"Resolving {len(candidate_names)} ingredient(s): {candidate_names}")
    resolver = _build_resolver()
    resolved = resolver.resolve(candidate_names)

    sep = "-" * 60
    print(f"\n{sep}")
    print(f"RESOLVED INGREDIENTS  ({len(resolved)} / {len(candidate_names)})")
    print(sep)
    if resolved:
        for ing in resolved:
            pc = ing.process_constraints
            bounds = (
                f"  [{pc.min_qty_per_100_g:.1f}–{pc.max_qty_per_100_g:.1f} g/100g]"
                if pc
                else ""
            )
            mn = ing.nutritional_profile.macronutrients
            print(
                f"  • [{ing.id}] {ing.name} ({ing.category}){bounds}"
                f"\n    protein={mn.protein_g:.1f}g  fat={mn.fat_g:.1f}g"
                f"  carbs={mn.carbohydrate_g:.1f}g  kcal={mn.energy_kcal:.0f}"
            )
    else:
        print("  (none resolved)")


if __name__ == "__main__":
    candidates = sys.argv[1:] if len(sys.argv) > 1 else DEFAULT_CANDIDATES
    run_test(candidates)
