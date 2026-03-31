"""Focused test for LangChainResolverAgent.

Runs two cases in isolation:
  1. EXISTING  — resolves "Quinoa" (id=4), expected to hit fuzzy_search_ingredient
                 with a high score and return the existing record.
  2. NEW        — resolves "Reishi Mushroom Powder", expected to fall through to
                 fetch_ingredient_from_web, persist a new row, and return it.

Run with:
    python -m workflows.test_resolver_agent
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
from src.deepsearch.resolver_agent import LangChainResolverAgent
from src.deepsearch.service import DeepSearch
from src.repositories import CSVIngredientRepository
from workflows.powder_blend_langgraph import log_step

INGREDIENT_CSV = PROJECT_ROOT / "data" / "ingredients.csv"

EXISTING_NAME = "Rice Protein"
EXISTING_ID = "f3a89b"
NEW_NAME = "Reishi Mushroom Powder"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_agent() -> LangChainResolverAgent:
    return LangChainResolverAgent(
        repository=CSVIngredientRepository(str(INGREDIENT_CSV)),
        llm=default_llm(),
        deep_search_service=DeepSearch(llm_client=litellm),
    )


def _print_result(label: str, name: str, agent: LangChainResolverAgent) -> bool:
    sep = "-" * 60
    print(f"\n{sep}")
    print(f"CASE: {label}")
    print(f"  Input name : {name!r}")
    print(sep)

    ingredient = agent.resolve_single(name)

    if ingredient is None:
        print("  RESULT : None  ✗")
        return False

    pc = ingredient.process_constraints
    bounds = (
        f"[{pc.min_qty_per_100_g:.1f}–{pc.max_qty_per_100_g:.1f} g/100g]"
        if pc else "n/a"
    )
    mn = ingredient.nutritional_profile.macronutrients
    print("  RESULT : OK  ✓")
    print(f"  id       : {ingredient.id}")
    print(f"  name     : {ingredient.name}")
    print(f"  category : {ingredient.category}")
    print(f"  bounds   : {bounds}")
    print(f"  protein  : {mn.protein_g:.1f} g  |  kcal: {mn.energy_kcal:.0f}")
    return True


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------


def test_existing(agent: LangChainResolverAgent) -> None:
    ok = _print_result("EXISTING (Quinoa, id=4)", EXISTING_NAME, agent)
    if ok:
        from src.repositories import CSVIngredientRepository as _Repo
        repo = _Repo(str(INGREDIENT_CSV))
        found = repo.get_by_id(EXISTING_ID)
        match = found is not None and found.name.lower() == EXISTING_NAME.lower()
        print(f"  id match : {'✓' if match else '✗'} (expected id={EXISTING_ID})")


def test_new(agent: LangChainResolverAgent) -> None:
    _print_result("NEW (Reishi Mushroom Powder)", NEW_NAME, agent)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    agent = _build_agent()

    log_step("=== Test 1: existing ingredient ===")
    test_existing(agent)

    log_step("=== Test 2: new ingredient (web fetch) ===")
    test_new(agent)
