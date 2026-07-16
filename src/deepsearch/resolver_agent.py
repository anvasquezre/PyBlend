"""Abstract and concrete resolver agents for ingredient name resolution.

``ResolverAgent`` defines the single-item resolution contract.
``LangChainResolverAgent`` is the production implementation: it runs a
LangChain tool-calling agent with two tools:

- ``fuzzy_search_ingredient`` — fuzzy name search over the local CSV database.
- ``fetch_ingredient_from_web``  — DeepSearch web lookup + structured extraction
  that persists new entries back to the repository.
"""

from __future__ import annotations

import json
import threading
from abc import ABC, abstractmethod
from difflib import SequenceMatcher
from typing import List, Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from pydantic import BaseModel, Field

from src.deepsearch.service import DeepSearch
from src.logger.logger import get_logger
from src.models.deepsearch import DeepSearchRequest, DeepSearchResponse
from src.models.ingredient import (
    FlavorProfile,
    Ingredient,
    MacroNutrients,
    MicroNutrients,
    NutritionalProfile,
    ProcessConstraints,
)
from src.repositories.csv_repository import CSVIngredientRepository

LOGGER = get_logger(__name__)

_RESOLVE_SINGLE_SYSTEM = """\
You are a food-science ingredient resolver. You are resolving a SINGLE ingredient name.

Follow these steps in order:
1. Call fuzzy_search_ingredient with the name.
2. If any result has match_score >= 70, select the one with the highest score and
   record its ingredient_id.
3. If no result has match_score >= 70, call fetch_ingredient_from_web to look up
4. Sometimes scores can be low, due to additional descriptors in the name (e.g. "organic", "powdered", "sweetened"). Use your judgement to decide if a fuzzy match is acceptable, even if below 70.
   nutritional data online and persist the new entry. Record the returned ingredient_id.

After completing, output ONLY the following JSON (no extra text):
{"resolved_id": "<id>"}

If the ingredient cannot be resolved, output:
{"resolved_id": null}
"""


# ---------------------------------------------------------------------------
# Internal schema for the structured nutritional extraction step
# ---------------------------------------------------------------------------


class _WebIngredientData(BaseModel):
    """Per-100 g nutritional profile extracted from web research context."""

    name: str = Field(description="Canonical ingredient name")
    category: str = Field(
        description="Category, e.g. Protein, Vegetable, Fruit, Grain, Supplement"
    )
    protein_g: float = Field(ge=0, description="Protein (g per 100 g)")
    fat_g: float = Field(ge=0, description="Total fat (g per 100 g)")
    carbohydrate_g: float = Field(ge=0, description="Carbohydrate (g per 100 g)")
    fiber_g: float = Field(ge=0, default=0.0, description="Dietary fiber (g per 100 g)")
    energy_kcal: float = Field(ge=0, description="Energy (kcal per 100 g)")
    water_g: float = Field(ge=0, le=100, default=0.0, description="Water (g per 100 g)")
    calcium_mg: float = Field(ge=0, default=0.0, description="Calcium (mg per 100 g)")
    iron_mg: float = Field(ge=0, default=0.0, description="Iron (mg per 100 g)")
    vitamin_a_iu: float = Field(ge=0, default=0.0, description="Vitamin A (IU per 100 g)")
    vitamin_c_mg: float = Field(ge=0, default=0.0, description="Vitamin C (mg per 100 g)")
    cost_per_kg_usd: float = Field(
        ge=0, default=5.0, description="Estimated market cost (USD per kg)"
    )
    sweetness_score: float = Field(ge=0, le=10, default=5.0)
    bitterness_score: float = Field(ge=0, le=10, default=0.0)
    umami_score: float = Field(ge=0, le=10, default=0.0)
    sourness_score: float = Field(ge=0, le=10, default=0.0)
    saltiness_score: float = Field(ge=0, le=10, default=0.0)
    aroma_intensity: float = Field(ge=0, le=10, default=3.0)
    texture_profile: Optional[str] = Field(default=None)
    min_qty_per_100_g: float = Field(ge=0, default=5.0)
    max_qty_per_100_g: float = Field(ge=0, default=100.0)
    sources: List[str] = Field(default_factory=list, description="List of sources or references for the ingredient data")


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------


class ResolverAgent(ABC):
    """Contract for single-ingredient name resolution."""

    @abstractmethod
    def resolve_single(self, name: str) -> Optional[Ingredient]:
        """Resolve one ingredient name to an ``Ingredient``, or ``None`` on failure."""


# ---------------------------------------------------------------------------
# LangChain implementation
# ---------------------------------------------------------------------------


class LangChainResolverAgent(ResolverAgent):
    """Tool-calling LangChain agent that resolves a single ingredient name.

    Owns the ``_write_lock`` so CSV writes are serialised even when multiple
    instances of ``IngredientResolverService`` run the agent in parallel threads.

    Parameters
    ----------
    repository:
        CSV-backed ingredient store used for lookups and persistence.
    llm:
        A LangChain ``BaseChatModel`` with tool-calling and
        ``with_structured_output`` support.
    deep_search_service:
        ``DeepSearch`` instance used for web-research lookups.
    """

    def __init__(
        self,
        repository: CSVIngredientRepository,
        llm: BaseChatModel,
        *,
        deep_search_service: DeepSearch,
    ) -> None:
        self._repository = repository
        self._llm = llm
        self._deep_search = deep_search_service
        self._write_lock = threading.Lock()

    # ------------------------------------------------------------------
    # ResolverAgent interface
    # ------------------------------------------------------------------

    def resolve_single(self, name: str) -> Optional[Ingredient]:
        """Run one agent invocation to resolve a single ingredient name."""

        LOGGER.info("Resolving ingredient: %r", name)

        # Snapshot current names so the fuzzy tool stays current for this call.
        live_names: List[str] = [ing.name for ing in self._repository.get_all()]

        @tool
        def fuzzy_search_ingredient(query: str) -> str:
            """Search the local ingredient database using fuzzy name matching.

            Args:
                query: Ingredient name to look up.

            Returns:
                JSON list of up to 10 candidates, each with fields:
                ingredient_id, name, category, match_score (0-100).
                Higher score = closer match. Call this first.
            """
            scored = sorted(
                (
                    (
                        round(
                            SequenceMatcher(None, query.lower(), n.lower()).ratio() * 100,
                            1,
                        ),
                        n,
                    )
                    for n in live_names
                ),
                key=lambda t: t[0],
                reverse=True,
            )[:10]

            results = []
            for score, matched_name in scored:
                ing = self._repository.find_by_name(matched_name)
                if ing:
                    results.append(
                        {
                            "ingredient_id": ing.id,
                            "name": ing.name,
                            "category": ing.category,
                            "match_score": score,
                        }
                    )
            LOGGER.debug("fuzzy_search_ingredient(%r) → %d results", query, len(results))
            return json.dumps(results)

        @tool
        def fetch_ingredient_from_web(ingredient_name: str) -> str:
            """Look up per-100 g nutritional data via web research and persist it.

            Uses DeepSearch (OpenAI web-research pipeline) to gather nutritional
            information, then extracts precise numeric values via structured output
            and stores the new ingredient in the local database.

            Args:
                ingredient_name: Ingredient name to research online.

            Returns:
                JSON with ingredient_id of the newly created and stored ingredient.
            """
            data = self._acquire_web_data(ingredient_name)

            ingredient = _build_ingredient(data)
            with self._write_lock:
                self._repository.add_ingredient(ingredient)
            live_names.append(ingredient.name)
            LOGGER.info(
                "Stored new ingredient %r (id=%s)", ingredient.name, ingredient.id
            )
            return json.dumps(
                {
                    "ingredient_id": ingredient.id,
                    "name": ingredient.name,
                    "status": "created",
                }
            )

        agent = create_react_agent(
            self._llm,
            [fuzzy_search_ingredient, fetch_ingredient_from_web],
            prompt=_RESOLVE_SINGLE_SYSTEM,
        )

        try:
            result = agent.invoke({"messages": [("user", f"Resolve: {name}")]})
            resolved_id = _parse_single_resolved_id(result["messages"])
            if resolved_id is None:
                return None
            return self._repository.get_by_id(resolved_id)
        except Exception as exc:
            import traceback
            LOGGER.error("Agent failed for ingredient %r: %s\n%s", name, exc, traceback.format_exc())
            return None

    def _acquire_web_data(self, ingredient_name: str) -> _WebIngredientData:
        """Fetch and structure per-100 g nutritional data from the web.

        Override this method in subclasses or tests to bypass real network calls.
        """
        LOGGER.info("Running DeepSearch for %r", ingredient_name)
        ds_request = DeepSearchRequest(
            query=(
                f"Precise per-100 g nutritional composition of {ingredient_name}: "
                "protein, fat, carbohydrate, fiber, energy (kcal), water, calcium, "
                "iron, vitamin A, vitamin C. Include market price per kg. "
                "Cite USDA or equivalent authoritative sources."
            ),
            max_ingredients=1,
            max_recipes=1,
        )
        ds_response: DeepSearchResponse = self._deep_search.search(ds_request)
        context = _format_research_context(ingredient_name, ds_response)
        LOGGER.debug("Extracting structured nutritional data for %r", ingredient_name)
        return self._llm.with_structured_output(_WebIngredientData).invoke(context)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _format_research_context(name: str, response: DeepSearchResponse) -> str:
    """Build a structured-output prompt from DeepSearch web-research results."""
    lines = [
        f"Extract precise per-100 g nutritional values for '{name}' from the "
        "following web-research context. Fill all numeric fields accurately.",
        "",
        "--- Web research context ---",
    ]
    for idea in response.ingredients:
        lines.append(f"Ingredient: {idea.name}")
        lines.append(f"Description: {idea.description}")
        if idea.nutritional_highlights:
            lines.append(f"Nutritional highlights: {', '.join(idea.nutritional_highlights)}")
        if idea.sourcing_notes:
            lines.append(f"Sourcing notes: {idea.sourcing_notes}")
    if response.insights:
        lines.append(f"Insights: {'; '.join(response.insights)}")
    if not response.ingredients and not response.insights:
        lines.append(
            f"No web results returned. Use your USDA knowledge base for '{name}'."
        )
    return "\n".join(lines)


def _build_ingredient(data: _WebIngredientData) -> Ingredient:
    """Construct an ``Ingredient`` from extracted nutritional data."""
    sources = data.sources or ["DeepSearch web research"]
    
    
    return Ingredient(
        name=data.name,
        category=data.category,
        nutritional_profile=NutritionalProfile(
            macronutrients=MacroNutrients(
                protein_g=data.protein_g,
                fat_g=data.fat_g,
                carbohydrate_g=data.carbohydrate_g,
                fiber_g=data.fiber_g,
                energy_kcal=data.energy_kcal,
                water_g=data.water_g,
            ),
            micronutrients=MicroNutrients(
                calcium_mg=data.calcium_mg,
                iron_mg=data.iron_mg,
                vitamin_a_iu=data.vitamin_a_iu,
                vitamin_c_mg=data.vitamin_c_mg,
            ),
        ),
        flavor_profile=FlavorProfile(
            sweetness_score=data.sweetness_score,
            bitterness_score=data.bitterness_score,
            umami_score=data.umami_score,
            sourness_score=data.sourness_score,
            saltiness_score=data.saltiness_score,
            aroma_intensity=data.aroma_intensity,
            texture_profile=data.texture_profile,
        ),
        cost_per_kg_usd=data.cost_per_kg_usd,
        process_constraints=ProcessConstraints(
            min_qty_per_100_g=data.min_qty_per_100_g,
            max_qty_per_100_g=data.max_qty_per_100_g,
        ),
        sources=sources,
    )


def _parse_single_resolved_id(messages: list) -> Optional[str]:
    """Extract ``resolved_id`` from the agent's final AI message.

    Falls back to the first ``ingredient_id`` seen in any tool result.
    """
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and not getattr(msg, "tool_calls", None):
            content = msg.content if isinstance(msg.content, str) else ""
            try:
                start = content.index("{")
                end = content.rindex("}") + 1
                data = json.loads(content[start:end])
                value = data.get("resolved_id")
                return str(value) if value is not None else None
            except (ValueError, json.JSONDecodeError):
                pass
            break

    # Fallback: first ingredient_id mentioned in any tool result
    from langchain_core.messages import ToolMessage

    for msg in messages:
        if isinstance(msg, ToolMessage):
            try:
                payload = json.loads(msg.content)
                if isinstance(payload, list):
                    for item in payload:
                        if item.get("ingredient_id"):
                            return str(item["ingredient_id"])
                elif payload.get("ingredient_id"):
                    return str(payload["ingredient_id"])
            except (json.JSONDecodeError, TypeError):
                pass
    return None


__all__ = ["ResolverAgent", "LangChainResolverAgent"]
