"""Mock-based test for LangChainResolverAgent.

Overrides ``_acquire_web_data`` so no real DeepSearch or LLM extraction calls
are made.  The agent (LLM tool-calling loop) and the full persistence path
(add_ingredient → get_by_id) are exercised against a real in-memory repository.

Cases
-----
1. EXISTING  — "Quinoa" (id=4): fuzzy match ≥ 70 → agent returns existing record,
               no web fetch triggered.
2. NEW        — "Reishi Mushroom Powder": fuzzy score < 70 → agent calls
               fetch_ingredient_from_web → mock data persisted → new record returned.

Run with:
    python -m workflows.test_resolver_agent_mock
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.settings import get_settings  # noqa: E402

get_settings()

from src.core.settings import default_llm
from src.deepsearch.resolver_agent import LangChainResolverAgent, _WebIngredientData
from src.deepsearch.service import DeepSearch
from src.repositories import CSVIngredientRepository
from workflows.powder_blend_langgraph import log_step

INGREDIENT_CSV = PROJECT_ROOT / "data" / "ingredients.csv"

EXISTING_NAME = "Quinoa"
NEW_NAME = "Reishi Mushroom Powder"

# Fixed nutritional data returned by the mock — no API call needed.
_MOCK_REISHI_DATA = _WebIngredientData(
    name="Reishi Mushroom Powder",
    category="Supplement",
    protein_g=14.0,
    fat_g=2.0,
    carbohydrate_g=65.0,
    fiber_g=28.0,
    energy_kcal=282.0,
    water_g=10.0,
    calcium_mg=25.0,
    iron_mg=3.5,
    vitamin_a_iu=0.0,
    vitamin_c_mg=3.0,
    cost_per_kg_usd=85.0,
    sweetness_score=1.0,
    bitterness_score=7.5,
    umami_score=3.0,
    sourness_score=0.5,
    saltiness_score=0.5,
    aroma_intensity=6.0,
    texture_profile="fine_powder",
    min_qty_per_100_g=1.0,
    max_qty_per_100_g=5.0,
)


# ---------------------------------------------------------------------------
# Mock agent
# ---------------------------------------------------------------------------


class MockLangChainResolverAgent(LangChainResolverAgent):
    """LangChainResolverAgent with a deterministic web-data source.

    ``_acquire_web_data`` is overridden to return ``_MOCK_REISHI_DATA``
    for any ingredient name, bypassing DeepSearch and the structured-output LLM
    call entirely.  The agent loop, tool dispatch, and persistence path are
    still executed against the real repository.
    """

    def __init__(self, *args, web_data: _WebIngredientData, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._web_data = web_data

    def _acquire_web_data(self, ingredient_name: str) -> _WebIngredientData:
        log_step(f"[MOCK] _acquire_web_data called for {ingredient_name!r} → returning fixture")
        return self._web_data


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _StubLLMClient:
    """Minimal stub satisfying DeepSearch's llm_client contract.
    Never called because _acquire_web_data is overridden in the mock agent.
    """
    def completion(self, *args, **kwargs):
        raise NotImplementedError("stub — should not be called in mock tests")


def _build_agent() -> MockLangChainResolverAgent:
    return MockLangChainResolverAgent(
        repository=CSVIngredientRepository(str(INGREDIENT_CSV)),
        llm=default_llm(),
        deep_search_service=DeepSearch(llm_client=_StubLLMClient()),
        web_data=_MOCK_REISHI_DATA,
    )


def _print_result(label: str, ingredient, *, expected_id: str | None = None) -> None:
    sep = "-" * 60
    print(f"\n{sep}")
    print(f"CASE : {label}")
    print(sep)

    if ingredient is None:
        print("  RESULT : None  ✗")
        return

    pc = ingredient.process_constraints
    bounds = (
        f"[{pc.min_qty_per_100_g:.1f}–{pc.max_qty_per_100_g:.1f} g/100g]"
        if pc else "n/a"
    )
    mn = ingredient.nutritional_profile.macronutrients
    print(f"  RESULT   : OK  ✓")
    print(f"  id       : {ingredient.id}")
    print(f"  name     : {ingredient.name}")
    print(f"  category : {ingredient.category}")
    print(f"  bounds   : {bounds}")
    print(f"  protein  : {mn.protein_g:.1f} g  |  kcal: {mn.energy_kcal:.0f}")

    if expected_id is not None:
        match = ingredient.id == expected_id
        print(f"  id check : {'✓' if match else '✗'} (expected={expected_id}, got={ingredient.id})")


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------


def test_existing(agent: MockLangChainResolverAgent) -> None:
    log_step(f"Resolving existing ingredient: {EXISTING_NAME!r}")
    ingredient = agent.resolve_single(EXISTING_NAME)
    _print_result("EXISTING — Quinoa (id=4)", ingredient, expected_id="4")


def test_new(agent: MockLangChainResolverAgent) -> None:
    log_step(f"Resolving new ingredient: {NEW_NAME!r}")
    ingredient = agent.resolve_single(NEW_NAME)
    _print_result("NEW — Reishi Mushroom Powder (mock web data)", ingredient)

    if ingredient is not None:
        # Verify the new row was actually persisted.
        repo = CSVIngredientRepository(str(INGREDIENT_CSV))
        persisted = repo.find_by_name(ingredient.name)
        print(f"  persisted: {'✓' if persisted else '✗'}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    agent = _build_agent()

    log_step("=== Test 1: existing ingredient (no web fetch expected) ===")
    test_existing(agent)

    log_step("=== Test 2: new ingredient (mock web fetch) ===")
    test_new(agent)
