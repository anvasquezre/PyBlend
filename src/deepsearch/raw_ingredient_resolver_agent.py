"""Resolver agent for mapping processed/powder ingredients to raw natural counterparts.

Given a powder ingredient name (e.g. 'plantain flour'), the agent finds the
raw natural ingredient from which it would be derived in a spray-drying process
(e.g. 'plantain', 'fresh plantain').

Operates on a dedicated ``RAW_INGREDIENT_REPOSITORY`` so that raw ingredient
data is isolated from the processed-powder database.  New entries discovered
via web research are persisted back to that repository.
"""

from __future__ import annotations

import json
import threading
from difflib import SequenceMatcher
from typing import List, Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

from src.deepsearch.resolver_agent import (
    ResolverAgent,
    _WebIngredientData,
    _build_ingredient,
    _format_research_context,
    _parse_single_resolved_id,
)
from src.deepsearch.service import DeepSearch
from src.logger.logger import get_logger
from src.models.deepsearch import DeepSearchRequest, DeepSearchResponse
from src.models.ingredient import Ingredient
from src.repositories.csv_repository import CSVIngredientRepository

LOGGER = get_logger(__name__)

_RAW_RESOLVE_SYSTEM = """\
You are a food-science ingredient mapper for a spray-drying operation.

Your task: given a PROCESSED or POWDERED ingredient name, identify and resolve
its RAW NATURAL equivalent — the fresh or minimally processed form from which
the powder would be produced.

Examples:
  "plantain flour"       → search for "plantain" (fresh/raw)
  "tomato powder"        → search for "tomato" (fresh)
  "pea protein isolate"  → search for "green peas" or "yellow peas" (raw/dry)
  "spinach powder"       → search for "spinach" (fresh)
  "banana flour"         → search for "banana" (fresh)
  "sweet potato powder"  → search for "sweet potato" (raw)
  "whey protein"         → search for "whey" or "milk" (liquid)

Follow these steps:
1. Identify the raw natural form of the ingredient.
2. Call fuzzy_search_raw_ingredient with that raw name.
3. If any result has match_score >= 60, select the highest-scoring one and
   record its ingredient_id.
4. If no result has match_score >= 60, call fetch_raw_ingredient_from_web with
   the raw natural name to look up nutritional data and persist it.
   Record the returned ingredient_id.

After completing, output ONLY the following JSON (no extra text):
{"resolved_id": "<id>"}

If the raw ingredient cannot be determined, output:
{"resolved_id": null}
"""


class RawIngredientResolverAgent(ResolverAgent):
    """Tool-calling LangChain agent resolving a powder ingredient to its raw counterpart.

    Parameters
    ----------
    repository:
        CSV-backed repository for raw natural ingredients.
    llm:
        LangChain ``BaseChatModel`` with tool-calling and ``with_structured_output`` support.
    deep_search_service:
        ``DeepSearch`` instance for web-research lookups.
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

    def resolve_single(self, name: str) -> Optional[Ingredient]:
        """Resolve a powder ingredient name to its raw natural counterpart."""

        LOGGER.info("Resolving raw counterpart for: %r", name)

        live_names: List[str] = [ing.name for ing in self._repository.get_all()]

        @tool
        def fuzzy_search_raw_ingredient(query: str) -> str:
            """Search the raw ingredient database for a natural/unprocessed ingredient.

            Args:
                query: Name of the raw or natural ingredient to find (not the powder form).

            Returns:
                JSON list of up to 10 candidates, each with ingredient_id, name,
                category, and match_score (0–100).  Higher score = closer match.
            """
            scored = sorted(
                (
                    (
                        round(SequenceMatcher(None, query.lower(), n.lower()).ratio() * 100, 1),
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
            LOGGER.debug("fuzzy_search_raw_ingredient(%r) → %d results", query, len(results))
            return json.dumps(results)

        @tool
        def fetch_raw_ingredient_from_web(ingredient_name: str) -> str:
            """Look up per-100 g nutritional data for a raw natural ingredient and persist it.

            Use the RAW / UNPROCESSED form (e.g. "plantain", not "plantain flour").
            Fetches data via DeepSearch and stores the result in the raw ingredient database.

            Args:
                ingredient_name: Name of the raw/natural ingredient to research.

            Returns:
                JSON with ingredient_id of the newly created and stored ingredient.
            """
            LOGGER.info("Running DeepSearch for raw ingredient %r", ingredient_name)
            ds_request = DeepSearchRequest(
                query=(
                    f"Precise per-100 g nutritional composition of RAW {ingredient_name}: "
                    "protein, fat, carbohydrate, fiber, energy (kcal), water content, "
                    "calcium, iron, vitamin A, vitamin C.  Provide market cost per kg. "
                    "Use USDA or equivalent authoritative sources. "
                    "This is the UNPROCESSED natural form — NOT a powder or concentrate."
                ),
                max_ingredients=1,
                max_recipes=1,
            )
            ds_response: DeepSearchResponse = self._deep_search.search(ds_request)
            context = _format_research_context(ingredient_name, ds_response)
            data: _WebIngredientData = self._llm.with_structured_output(_WebIngredientData).invoke(
                context
            )

            ingredient = _build_ingredient(data)
            with self._write_lock:
                self._repository.add_ingredient(ingredient)
            live_names.append(ingredient.name)
            LOGGER.info("Stored raw ingredient %r (id=%s)", ingredient.name, ingredient.id)
            return json.dumps(
                {
                    "ingredient_id": ingredient.id,
                    "name": ingredient.name,
                    "status": "created",
                }
            )

        agent = create_react_agent(
            self._llm,
            [fuzzy_search_raw_ingredient, fetch_raw_ingredient_from_web],
            prompt=_RAW_RESOLVE_SYSTEM,
        )

        try:
            result = agent.invoke(
                {"messages": [("user", f"Find raw natural counterpart for: {name}")]}
            )
            resolved_id = _parse_single_resolved_id(result["messages"])
            if resolved_id is None:
                return None
            return self._repository.get_by_id(resolved_id)
        except Exception as exc:
            import traceback

            LOGGER.error(
                "Agent failed for raw ingredient %r: %s\n%s",
                name,
                exc,
                traceback.format_exc(),
            )
            return None


__all__ = ["RawIngredientResolverAgent"]
