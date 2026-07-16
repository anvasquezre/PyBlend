"""LangGraph workflow for designing dehydrated powdered blends from raw inputs.

This module wires a LangGraph state machine that mirrors the diagram in
`diagrams/langgraph_powder_blend_flow.puml`. It uses LangChain structured
output for criteria extraction, DeepSearch (remote OpenAI pipeline) for
ingredient inspiration, and LocalDeepSearch (on-disk vector databases) for
comparable formulations. The final optimizer node hooks into the real
`RecipeOptimizerDehydratedFixed` implementation.

Usage
-----
$ python -m workflows.powder_blend_langgraph

The sample run seeds default nutritional constraints, runs both search
services, and prints the optimizer payload returned by the graph.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def log_step(message: str) -> None:
    """Lightweight console logger for workflow progress."""

    print(f"[PowderBlendWorkflow] {message}")


_NODE_LABELS: dict[str, str] = {
    "extract_criteria":          "Extracting Criteria",
    "collect_constraints":       "Collecting Constraints",
    "deep_search":               "Web Deep Search",
    "vector_search":             "Vector Search",
    "insight_merger":            "Merging Insights",
    "resolver":                  "Resolving Ingredients",
    "constraint_annotator":      "Annotating Constraints",
    "seed_recipe":               "Building Seed Recipe",
    "optimizer":                 "Optimizing Recipe",
    "raw_ingredient_resolver":   "Resolving Raw Ingredients",
}


def _update_progress(thread_id: str, node_name: str) -> None:
    """Overwrite the running stub checkpoint with the current node name."""
    stub = OUTPUTS_DIR / f"powder_blend_checkpoint_{thread_id}.json"
    if not stub.exists():
        return
    try:
        data = json.loads(stub.read_text())
        if data.get("status") != "running":
            return
        data["current_node"] = node_name
        data["current_node_label"] = _NODE_LABELS.get(node_name, node_name)
        data["updated"] = datetime.now().isoformat()
        stub.write_text(json.dumps(data, indent=2))
    except Exception:
        pass


try:
    from langgraph.graph import END, START, StateGraph
except ImportError as exc:  # pragma: no cover - dependency guard
    raise ImportError(
        "LangGraph is required for this workflow. Install via `pip install langgraph`."
    ) from exc

from langchain_openai import ChatOpenAI

from src.deepsearch.criteria_extraction import CriteriaExtractionService
from src.deepsearch.ingredient_resolver_service import IngredientResolverService
from src.deepsearch.insight_merger_service import InsightMergerService
from src.deepsearch.local_service import LocalDeepSearch
from src.deepsearch.resolver_agent import LangChainResolverAgent
from src.deepsearch.seed_recipe_service import SeedRecipeRequest, SeedRecipeService
from src.deepsearch.service import DeepSearch
from src.models import (
    CostConstraints,
    Ingredient,
    IngredientConstraints,
    MandatoryIngredient,
    NutritionalTargets,
    OptimizationCriteria,
    OptimizationObjectives,
    OptimizationResult,
    Recipe,
    RecipeIngredient,
)
from src.models.deepsearch import DeepSearchRequest, DeepSearchResponse
from src.nutritional_analysis import NutritionalProfileCalculator
from src.deepsearch.raw_ingredient_resolver_service import RawIngredientResolverService
from src.recipe_optimization.optimizer import RecipeOptimizerFixed
from src.recipe_optimization.protocols import RecipeOptimizerProtocol
from src.repositories import CSVIngredientRepository
from src.repositories.query_service import BrandedFoodQueryService

INGREDIENT_CSV = PROJECT_ROOT / "data" / "ingredients.csv"
INGREDIENT_REPOSITORY = CSVIngredientRepository(str(INGREDIENT_CSV))

RAW_INGREDIENT_CSV = PROJECT_ROOT / "data" / "raw_ingredients.csv"
RAW_INGREDIENT_REPOSITORY = CSVIngredientRepository(str(RAW_INGREDIENT_CSV))

# ---------------------------------------------------------------------------
# Optimizer strategy selection
# ---------------------------------------------------------------------------
# Switch between "desirability" (geometric-mean desirability functions) and
# "least_squares" (weighted L2 regression to targets) by changing this value
# or setting the environment variable OPTIMIZER_STRATEGY.
import os as _os

OPTIMIZER_STRATEGY: str = _os.environ.get("OPTIMIZER_STRATEGY", "desirability")


def _build_optimizer(
    criteria,
    target_moisture_percent=None,
) -> RecipeOptimizerProtocol:
    """Factory returning a non-dehydrated fixed-ingredient optimizer.

    Dehydration is no longer performed inside the optimizer; the downstream
    ``raw_ingredient_resolver_node`` handles the powder→raw mass balance.
    ``target_moisture_percent`` is retained as a parameter for API compatibility
    but is not passed to the optimizer.
    """
    return RecipeOptimizerFixed(
        ingredient_repository=INGREDIENT_REPOSITORY,
        criteria=criteria,
    )


# ---------------------------------------------------------------------------
# Graph state
# ---------------------------------------------------------------------------


class PowderBlendState(BaseModel):
    """Shared LangGraph state passed between nodes."""

    criteria_prompt: Optional[str] = None
    criteria: Optional[OptimizationCriteria] = None
    target_moisture_percent: Optional[float] = None
    deep_search_response: Optional[DeepSearchResponse] = None
    local_search_response: Optional[DeepSearchResponse] = None
    merged_response: Optional[DeepSearchResponse] = None
    resolved_ingredients: Optional[List[Ingredient]] = None
    base_recipe: Optional[Recipe] = None
    seed_metadata: Optional[dict] = None
    optimization_result: Optional[OptimizationResult] = None
    # Raw-ingredient fields (populated by raw_ingredient_resolver_node)
    raw_resolved_ingredients: Optional[List[Ingredient]] = None
    raw_recipe: Optional[Recipe] = None


# ---------------------------------------------------------------------------
# Default criteria (used as fallback when LLM extraction fails)
# ---------------------------------------------------------------------------


def _default_criteria() -> OptimizationCriteria:
    """Fallback criteria used when the caller does not supply one."""

    return OptimizationCriteria(
        nutritional_targets=NutritionalTargets(
            min_protein_g=80.0,
            max_protein_g=85.0,
            min_carbohydrate_g=10.0,
            max_carbohydrate_g=35.0,
            min_fat_g=2.0,
            max_fat_g=12.0,
            min_fiber_g=6.0,
            max_fiber_g=18.0,
            min_water_g=0.0,
            max_water_g=8.0,
            min_energy_kcal=320.0,
            max_energy_kcal=460.0,
        ),
        ingredient_constraints=IngredientConstraints(
            min_ingredients=5,
            max_ingredients=8,
            min_quantity_g=0.1,
            max_quantity_g=100.0,
            mandatory_ingredient_ids=[],
        ),
        cost_constraints=CostConstraints(max_cost_per_kg=80.0),
        objectives=OptimizationObjectives(
            nutrition_weight=5.0,
            cost_weight=1.0,
            flavor_weight=0.5,
        ),
        target_recipe_weight_g=100.0,
    )


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _build_deepsearch_request(state: PowderBlendState) -> DeepSearchRequest:
    """Build a DeepSearchRequest from the current workflow state."""

    prompt = state.criteria_prompt or "Design a dehydrated powdered blend with high protein and vibrant produce."
    criteria = state.criteria
    max_ingredients = criteria.ingredient_constraints.max_ingredients if criteria else 6
    return DeepSearchRequest(
        query=prompt,
        max_ingredients=min(max_ingredients, 20),
        max_recipes=4,
    )


# ---------------------------------------------------------------------------
# Module-level nodes (no service dependencies)
# ---------------------------------------------------------------------------


def collect_constraints_node(state: PowderBlendState) -> PowderBlendState:
    """Apply default criteria and moisture percent when the LLM extraction was skipped."""

    updates: dict = {}
    if state.criteria is None:
        updates["criteria"] = _default_criteria()
        log_step("Criteria defaulted to baseline configuration")
    if state.target_moisture_percent is None:
        updates["target_moisture_percent"] = 5.0
        log_step("Applied default target moisture percent")
    return updates



def _sanitize_qty(value: float | None, *, positive_only: bool = False) -> float | None:
    """Return *value* if it is a finite, usable quantity; otherwise ``None``."""
    import math

    if value is None or math.isnan(value) or math.isinf(value):
        return None
    if positive_only and value <= 0:
        return None
    return value


def _normalize_zero_bounds(
    min_value: float | None, max_value: float | None
) -> tuple[float | None, float | None]:
    if min_value == 0 and max_value == 0:
        return None, None
    return min_value, max_value


def _rebuild_mandatory_constraints(
    criteria: OptimizationCriteria, ingredient_ids: List[str]
) -> OptimizationCriteria:
    ingredient_constraints = criteria.ingredient_constraints
    existing = {}
    for item in ingredient_constraints.mandatory_ingredient_ids:
        if isinstance(item, MandatoryIngredient):
            existing[item.ingredient_id] = item
    mandatory = []
    for ingredient_id in ingredient_ids:
        if ingredient_id in existing:
            mandatory.append(existing[ingredient_id])
        else:
            mandatory.append(MandatoryIngredient(ingredient_id=ingredient_id))
    updated_constraints = ingredient_constraints.model_copy(
        update={"mandatory_ingredient_ids": mandatory}
    )
    return criteria.model_copy(update={"ingredient_constraints": updated_constraints})


def constraint_annotator_node(state: PowderBlendState) -> PowderBlendState:
    """Attach the resolver-derived bounds to the optimization criteria."""

    resolved: List[Ingredient] = state.resolved_ingredients or []
    criteria = state.criteria

    mandatory: List[MandatoryIngredient] = []
    for ingredient in resolved:
        pc = ingredient.process_constraints
        raw_min = pc.min_qty_per_100_g if pc else None
        raw_max = pc.max_qty_per_100_g if pc else None
        raw_min, raw_max = _normalize_zero_bounds(raw_min, raw_max)
        mandatory.append(
            MandatoryIngredient(
                ingredient_id=ingredient.id,
                min_quantity_g=_sanitize_qty(raw_min),
                max_quantity_g=_sanitize_qty(raw_max, positive_only=True),
            )
        )

    n = len(resolved)
    orig = criteria.ingredient_constraints
    # Preserve the original range but ensure it is consistent with the
    # resolved count: min cannot exceed n, max cannot be less than n.
    new_min = min(orig.min_ingredients, n)
    new_max = max(orig.max_ingredients, n)

    ingredient_constraints = orig.model_copy(
        update={
            "mandatory_ingredient_ids": mandatory,
            "min_ingredients": new_min,
            "max_ingredients": new_max,
        }
    )
    updated_criteria = criteria.model_copy(
        update={"ingredient_constraints": ingredient_constraints}
    )

    log_step(
        f"Constraint annotator: {n} resolved ingredients, "
        f"ingredient count range [{new_min}, {new_max}] "
        f"(original [{orig.min_ingredients}, {orig.max_ingredients}])"
    )
    for item in mandatory:
        min_label = "n/a" if item.min_quantity_g is None else f"{item.min_quantity_g:.2f}"
        max_label = "n/a" if item.max_quantity_g is None else f"{item.max_quantity_g:.2f}"
        log_step(
            " • %s -> min %s g / max %s g"
            % (item.ingredient_id, min_label, max_label)
        )
    return {"criteria": updated_criteria}


def _raw_mass_balance(
    powder_qty_g: float,
    powder_water_g: float,
    raw_water_g: float,
) -> float:
    """Compute raw ingredient quantity from a powder quantity via solids conservation.

    Derivation (conservation of dry solids)::

        powder_qty * (1 - powder_water_g/100) = raw_qty * (1 - raw_water_g/100)
        raw_qty = powder_qty * (100 - powder_water_g) / (100 - raw_water_g)

    Args:
        powder_qty_g: Amount of powder ingredient (g).
        powder_water_g: Water content of the powder per 100 g.
        raw_water_g:  Water content of the raw ingredient per 100 g.

    Returns:
        Amount of raw ingredient required (g).
    """
    powder_solids = max(0.0, 100.0 - powder_water_g) / 100.0
    raw_solids = max(0.001, 100.0 - raw_water_g) / 100.0  # guard against pure-water edge case
    return powder_qty_g * powder_solids / raw_solids


def optimizer_node(state: PowderBlendState) -> PowderBlendState:
    """Run RecipeOptimizerDehydratedFixed with the resolved ingredient set."""

    criteria = state.criteria
    ingredient_ids = [ing.id for ing in state.resolved_ingredients or []]
    log_step(
        "Optimizer starting: %d ingredient(s), base_recipe=%s"
        % (len(ingredient_ids), "yes" if state.base_recipe else "no")
    )
    base_recipe_payload = state.base_recipe
    base_recipe = _coerce_recipe(base_recipe_payload) if base_recipe_payload else None
    if base_recipe is not None:
        base_ids = [ri.ingredient.id for ri in base_recipe.ingredients]
        criteria = _rebuild_mandatory_constraints(criteria, base_ids)
        log_step("Optimizer refreshed mandatory ingredient list from base recipe")
        log_step(
            "Optimizer using base recipe with total %.1f g"
            % base_recipe.get_total_weight_g()
        )
    elif ingredient_ids:
        criteria = _rebuild_mandatory_constraints(criteria, ingredient_ids)
        log_step("Optimizer refreshed mandatory ingredient list from resolved IDs")
    log_step(
        "Optimizer mandatory ids: %s"
        % (
            ", ".join(
                [
                    item.ingredient_id
                    if isinstance(item, MandatoryIngredient)
                    else str(item)
                    for item in criteria.ingredient_constraints.mandatory_ingredient_ids
                ]
            )
        )
    )
    optimizer = _build_optimizer(
        criteria=criteria,
        target_moisture_percent=state.target_moisture_percent,
    )
    log_step(f"Optimizer strategy: {OPTIMIZER_STRATEGY}")
    try:
        optimization_result: OptimizationResult = optimizer.optimize(
            base_recipe=base_recipe,
            ingredient_ids=None if base_recipe is not None else ingredient_ids,
        )
    except Exception as exc:
        log_step(f"Optimizer failed: {exc}")
        raise

    log_step("Optimizer completed fixed-ingredient run")
    best_recipe = optimization_result.optimized_recipes[0]
    optimized_recipe = _coerce_recipe(best_recipe["recipe"])
    log_step("Optimized powder recipe:")
    for ri in optimized_recipe.ingredients:
        log_step(f" • {ri.ingredient.name}: {ri.quantity_g:.2f} g")

    return {"optimization_result": optimization_result}


# ---------------------------------------------------------------------------
# Graph builder (service-injected nodes defined as closures)
# ---------------------------------------------------------------------------


def build_powder_blend_graph(
    deep_search_service: DeepSearch,
    local_search_service: LocalDeepSearch,
    criteria_extraction_service: CriteriaExtractionService,
    insight_merger_service: InsightMergerService,
    resolver_service: IngredientResolverService,
    seed_recipe_service: SeedRecipeService,
    raw_ingredient_resolver_service: RawIngredientResolverService,
) -> StateGraph:
    """Compose the StateGraph with all workflow nodes wired together."""

    def _wrap_node(name: str, fn):
        from langchain_core.runnables import RunnableConfig  # noqa: PLC0415

        def _wrapped(state: PowderBlendState, config: RunnableConfig) -> PowderBlendState:
            thread_id = (config or {}).get("configurable", {}).get("thread_id", "")
            if thread_id:
                _update_progress(thread_id, name)
            log_step(f"→ {_NODE_LABELS.get(name, name)}")
            try:
                return fn(state)
            except Exception as exc:
                log_step(f"Node '{name}' failed: {exc}")
                raise

        return _wrapped

    def extract_criteria_node(state: PowderBlendState) -> PowderBlendState:
        """Delegate criteria extraction to CriteriaExtractionService."""

        brief = state.criteria_prompt or "Design a dehydrated powdered blend with high protein and vibrant produce."
        try:
            result = criteria_extraction_service.extract(brief)
            log_step("Structured criteria extracted via CriteriaExtractionService")
            return {
                "criteria": result.criteria,
                "target_moisture_percent": result.target_moisture_percent,
            }
        except Exception as exc:  # pragma: no cover - LLM failure fallback
            log_step(f"Criteria extraction failed ({exc}); will apply defaults")
            return {}

    def deep_search_node(state: PowderBlendState) -> PowderBlendState:
        """Query DeepSearch (OpenAI pipeline) for ingredient inspiration."""

        request = _build_deepsearch_request(state)
        response: DeepSearchResponse = deep_search_service.search(request)
        log_step(f"DeepSearch returned {len(response.ingredients)} ingredient ideas")
        return {"deep_search_response": response}

    def vector_search_node(state: PowderBlendState) -> PowderBlendState:
        """Query LocalDeepSearch (on-disk vector DB) for comparable formulations."""

        request = _build_deepsearch_request(state)
        response: DeepSearchResponse = local_search_service.search(request)
        log_step(f"LocalDeepSearch returned {len(response.ingredients)} ingredient matches")
        return {"local_search_response": response}

    def insight_merger_node(state: PowderBlendState) -> PowderBlendState:
        """Delegate merging and ranking to InsightMergerService."""

        query = state.criteria_prompt or "Design a dehydrated powdered blend with high protein and vibrant produce."
        criteria = state.criteria
        max_ing = criteria.ingredient_constraints.max_ingredients if criteria else None
        web_response = state.deep_search_response
        local_response = state.local_search_response
        merged = insight_merger_service.merge(
            query=query,
            web_response=web_response,
            local_response=local_response,
            max_ingredients=max_ing,
        )
        log_step(
            f"InsightMergerService selected {len(merged.ingredients)} ingredients"
            f" ({len(merged.insights)} insights)"
        )
        return {"merged_response": merged}

    def resolver_node(state: PowderBlendState) -> PowderBlendState:
        """Delegate ingredient resolution to IngredientResolverService."""

        merged = state.merged_response
        candidate_names = [idea.name for idea in merged.ingredients] if merged else []
        resolved = resolver_service.resolve(candidate_names)
        filtered: List[Ingredient] = []
        for ingredient in resolved:
            water_g = ingredient.nutritional_profile.macronutrients.water_g
            solids_g = 100.0 - water_g
            if solids_g <= 0:
                log_step(
                    "Skipping ingredient with zero solids: %s (%s) water_g=%.2f"
                    % (ingredient.name, ingredient.id, water_g)
                )
                continue
            filtered.append(ingredient)
        log_step(
            "IngredientResolverService resolved %d ingredient(s); %d kept after solids filter"
            % (len(resolved), len(filtered))
        )
        return {"resolved_ingredients": filtered}

    def seed_recipe_node(state: PowderBlendState) -> PowderBlendState:
        """Propose an initial raw recipe via SeedRecipeService."""

        resolved: List[Ingredient] = state.resolved_ingredients or []
        if not resolved:
            log_step("Seed recipe skipped: no resolved ingredients available")
            return {}

        criteria = state.criteria
        if criteria is None:
            log_step("Seed recipe skipped: criteria not available")
            return {}
        def _format_ingredient_description(idea) -> str:
            return (
                "name=\"%s\"; description=\"%s\"; feasibility_score=\"%s\"; "
                "functional_roles=\"%s\"; nutritional_highlights=\"%s\"; sourcing_notes=\"%s\""
                % (
                    idea.name or "",
                    idea.description or "",
                    idea.feasibility_score if idea.feasibility_score is not None else "",
                    ", ".join(idea.functional_roles or []),
                    ", ".join(idea.nutritional_highlights or []),
                    idea.sourcing_notes or "",
                )
            )

        descriptions = {}
        if state.merged_response and state.merged_response.ingredients:
            for idea in state.merged_response.ingredients:
                descriptions[idea.name.strip().lower()] = _format_ingredient_description(idea)

        ingredient_descriptions = {
            ing.id: descriptions.get(ing.name.strip().lower(), "")
            for ing in resolved
        }

        request = SeedRecipeRequest(
            ingredients=resolved,
            criteria=criteria,
            query=state.criteria_prompt,
            insights=state.merged_response.insights if state.merged_response else None,
            ingredient_descriptions=ingredient_descriptions,
        )
        try:
            result = seed_recipe_service.generate(request)
        except Exception as exc:
            log_step(f"Seed recipe generation failed: {exc}")
            raise

        log_step(
            f"Seed recipe assembled with {len(result.base_recipe.ingredients)} ingredients"
            f" (total {result.base_recipe.get_total_weight_g():.1f} g)"
        )
        for decision in result.metadata.decisions:
            log_step(
                " • %s -> %.2f g (bounds %.2f–%.2f, %s)"
                % (
                    decision.name,
                    decision.quantity_g,
                    decision.min_quantity_g,
                    decision.max_quantity_g,
                    decision.source,
                )
            )

        return {
            "base_recipe": result.base_recipe,
            "seed_metadata": result.metadata.model_dump(),
        }

    def raw_ingredient_resolver_node(state: PowderBlendState) -> PowderBlendState:
        """Map each optimized powder ingredient to its raw natural counterpart.

        Uses ``raw_ingredient_resolver_service`` to identify the raw form of every
        ingredient in the best optimized recipe, then applies a dry-solids mass
        balance to compute how much raw material is required to produce the
        optimized powder quantities.
        """
        optimization_result = state.optimization_result
        if not optimization_result or not optimization_result.optimized_recipes:
            log_step("Raw ingredient resolver skipped: no optimization result")
            return {}

        best_data = optimization_result.optimized_recipes[0]
        powder_recipe = _coerce_recipe(best_data["recipe"])

        powder_pairs = [
            (ri.ingredient.id, ri.ingredient.name)
            for ri in powder_recipe.ingredients
        ]
        log_step(
            f"Raw ingredient resolver: mapping {len(powder_pairs)} powder ingredient(s)"
        )

        raw_mapping = raw_ingredient_resolver_service.resolve(powder_pairs)

        raw_recipe_ingredients = []
        raw_resolved: List[Ingredient] = []
        for ri in powder_recipe.ingredients:
            raw_ingredient = raw_mapping.get(ri.ingredient.id)
            if raw_ingredient is None:
                log_step(
                    f" ! No raw counterpart found for {ri.ingredient.name!r}; skipping"
                )
                continue

            powder_water_g = ri.ingredient.nutritional_profile.macronutrients.water_g
            raw_water_g = raw_ingredient.nutritional_profile.macronutrients.water_g
            raw_qty_g = _raw_mass_balance(ri.quantity_g, powder_water_g, raw_water_g)

            log_step(
                f" • {ri.ingredient.name!r} ({ri.quantity_g:.2f} g powder, "
                f"water={powder_water_g:.1f}%) → "
                f"{raw_ingredient.name!r} ({raw_qty_g:.2f} g raw, "
                f"water={raw_water_g:.1f}%)"
            )
            raw_recipe_ingredients.append(
                RecipeIngredient(ingredient=raw_ingredient, quantity_g=raw_qty_g)
            )
            raw_resolved.append(raw_ingredient)

        raw_recipe = Recipe(name="RawInputRecipe", ingredients=raw_recipe_ingredients)
        log_step(
            f"Raw ingredient resolver: {len(raw_recipe_ingredients)} ingredient(s) resolved, "
            f"total raw weight {raw_recipe.get_total_weight_g():.1f} g"
        )

        return {
            "raw_resolved_ingredients": raw_resolved,
            "raw_recipe": raw_recipe,
        }

    graph = StateGraph(PowderBlendState)
    graph.add_node("extract_criteria",         _wrap_node("extract_criteria",         extract_criteria_node))
    graph.add_node("collect_constraints",      _wrap_node("collect_constraints",      collect_constraints_node))
    graph.add_node("deep_search",              _wrap_node("deep_search",              deep_search_node))
    graph.add_node("vector_search",            _wrap_node("vector_search",            vector_search_node))
    graph.add_node("insight_merger",           _wrap_node("insight_merger",           insight_merger_node))
    graph.add_node("resolver",                 _wrap_node("resolver",                 resolver_node))
    graph.add_node("constraint_annotator",     _wrap_node("constraint_annotator",     constraint_annotator_node))
    graph.add_node("seed_recipe",              _wrap_node("seed_recipe",              seed_recipe_node))
    graph.add_node("optimizer",                _wrap_node("optimizer",                optimizer_node))
    graph.add_node("raw_ingredient_resolver",  _wrap_node("raw_ingredient_resolver",  raw_ingredient_resolver_node))

    graph.add_edge(START,                     "extract_criteria")
    graph.add_edge("extract_criteria",        "collect_constraints")
    graph.add_edge("collect_constraints",     "vector_search")
    graph.add_edge("vector_search",           "deep_search")
    graph.add_edge("deep_search",             "insight_merger")
    graph.add_edge("insight_merger",          "resolver")
    graph.add_edge("resolver",                "constraint_annotator")
    graph.add_edge("constraint_annotator",    "seed_recipe")
    graph.add_edge("seed_recipe",             "optimizer")
    graph.add_edge("optimizer",               "raw_ingredient_resolver")
    graph.add_edge("raw_ingredient_resolver", END)

    return graph


# ---------------------------------------------------------------------------
# Sample runner
# ---------------------------------------------------------------------------


def run_sample() -> OptimizationResult:
    """Execute the compiled graph with empty initial state."""

    import litellm

    llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)
    query_service = BrandedFoodQueryService.from_artifacts()
    local_search_svc = LocalDeepSearch(query_service=query_service)
    deep_search_svc = DeepSearch(llm_client=litellm)
    extraction_svc = CriteriaExtractionService(llm=llm)
    merger_svc = InsightMergerService(llm=llm)
    seed_recipe_svc = SeedRecipeService(llm=llm)
    resolver_svc = IngredientResolverService(
        agent=LangChainResolverAgent(
            repository=INGREDIENT_REPOSITORY,
            llm=llm,
            deep_search_service=deep_search_svc,
        )
    )

    workflow = build_powder_blend_graph(
        deep_search_service=deep_search_svc,
        local_search_service=local_search_svc,
        criteria_extraction_service=extraction_svc,
        insight_merger_service=merger_svc,
        resolver_service=resolver_svc,
        seed_recipe_service=seed_recipe_svc,
    ).compile()
    final_state = workflow.invoke({})
    return final_state["optimization_result"]


def _coerce_recipe(recipe_payload: object) -> Recipe:
    """Convert serialized recipe payloads back into Recipe models."""

    if isinstance(recipe_payload, Recipe):
        return recipe_payload
    if isinstance(recipe_payload, dict):
        return Recipe.model_validate(recipe_payload)
    raise TypeError(f"Unsupported recipe payload type: {type(recipe_payload)!r}")


if __name__ == "__main__":
    result = run_sample()
    print("Optimization result keys:", list(result.model_fields.keys()))
    first_recipe = result.optimized_recipes[0]
    print("Top dehydrated recipe cost per 100g:", first_recipe["cost_per_100g_usd"])
    analyzer = NutritionalProfileCalculator()

    dehydrated_recipe = _coerce_recipe(first_recipe["recipe"])
    print("Top dehydrated recipe ingredients:")
    for ri in dehydrated_recipe.ingredients:
        print(f" - {ri.ingredient.name}: {ri.quantity_g:.1f} g")

    raw_recipe_payload = first_recipe.get("raw_recipe")
    raw_recipe = _coerce_recipe(raw_recipe_payload) if raw_recipe_payload else None
    if raw_recipe is not None:
        print("Raw load prior to dehydration:")
        for ri in raw_recipe.ingredients:
            print(f" - {ri.ingredient.name}: {ri.quantity_g:.1f} g")

    summary = analyzer.get_nutrition_summary(dehydrated_recipe)
    per_100g = summary["per_100g"]["macronutrients"]
    print("Top dehydrated recipe nutritional profile (per 100g):")
    for label, value in per_100g.items():
        print(f"   {label}: {value:.2f}")
