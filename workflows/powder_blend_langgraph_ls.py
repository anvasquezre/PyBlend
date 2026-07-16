"""LangGraph workflow variant using least-squares optimization.

Identical to ``powder_blend_langgraph`` except the optimizer node
injects ``LeastSquaresRecipeOptimizerDehydratedFixed`` unconditionally,
regardless of the ``OPTIMIZER_STRATEGY`` environment variable.

Usage
-----
$ python -m workflows.powder_blend_langgraph_ls

or from the server / tests::

    from workflows.powder_blend_langgraph_ls import build_powder_blend_graph_ls
"""

from __future__ import annotations

from typing import List

from langgraph.graph import END, START, StateGraph

from src.models import MandatoryIngredient, OptimizationResult, Recipe, RecipeIngredient
from src.deepsearch.raw_ingredient_resolver_service import RawIngredientResolverService
from src.nutritional_analysis import NutritionalProfileCalculator
from src.recipe_optimization.least_squares_optimizer import (
    LeastSquaresRecipeOptimizerDehydratedFixed,
)

# Re-use everything that is shared with the desirability workflow
from workflows.powder_blend_langgraph import (
    INGREDIENT_REPOSITORY,
    OUTPUTS_DIR,
    PowderBlendState,
    _NODE_LABELS,
    _coerce_recipe,
    _raw_mass_balance,
    _rebuild_mandatory_constraints,
    _update_progress,
    collect_constraints_node,
    constraint_annotator_node,
    log_step,
)


# ---------------------------------------------------------------------------
# Optimizer node (least-squares variant)
# ---------------------------------------------------------------------------


def optimizer_node_ls(state: PowderBlendState) -> PowderBlendState:
    """Run LeastSquaresRecipeOptimizerDehydratedFixed with the resolved ingredient set."""

    criteria = state.criteria
    ingredient_ids = [ing.id for ing in state.resolved_ingredients or []]
    log_step(
        "Optimizer (least-squares) starting: %d ingredient(s), base_recipe=%s"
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

    optimizer = LeastSquaresRecipeOptimizerDehydratedFixed(
        ingredient_repository=INGREDIENT_REPOSITORY,
        criteria=criteria,
        target_moisture_percent=state.target_moisture_percent,
    )

    try:
        optimization_result: OptimizationResult = optimizer.optimize(
            base_recipe=base_recipe,
            ingredient_ids=None if base_recipe is not None else ingredient_ids,
        )
    except Exception as exc:
        log_step(f"Optimizer (least-squares) failed: {exc}")
        raise

    log_step("Optimizer (least-squares) completed dehydrated fixed-ingredient run")
    best_recipe = optimization_result.optimized_recipes[0]
    raw_weights = best_recipe.get("raw_recipe")
    if raw_weights:
        raw_recipe = _coerce_recipe(raw_weights)
        log_step("Raw load distribution after optimization:")
        for ri in raw_recipe.ingredients:
            log_step(f" • {ri.ingredient.name}: {ri.quantity_g:.2f} g")

    return {"optimization_result": optimization_result}


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------


def build_powder_blend_graph_ls(
    deep_search_service,
    local_search_service,
    criteria_extraction_service,
    insight_merger_service,
    resolver_service,
    seed_recipe_service,
    raw_ingredient_resolver_service: RawIngredientResolverService,
) -> StateGraph:
    """
    Compose the StateGraph with least-squares optimization.

    All parameters and the graph topology are identical to
    ``build_powder_blend_graph``; only the optimizer node differs.
    ``raw_ingredient_resolver_service`` is wired to the trailing
    ``raw_ingredient_resolver`` node shared with the desirability variant.
    """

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

    # --- service-injected nodes (closures) ---

    def extract_criteria_node(state: PowderBlendState) -> PowderBlendState:
        brief = state.criteria_prompt or "Design a dehydrated powdered blend with high protein and vibrant produce."
        try:
            result = criteria_extraction_service.extract(brief)
            log_step("Structured criteria extracted via CriteriaExtractionService")
            return {
                "criteria": result.criteria,
                "target_moisture_percent": result.target_moisture_percent,
            }
        except Exception as exc:
            log_step(f"Criteria extraction failed ({exc}); will apply defaults")
            return {}

    def deep_search_node(state: PowderBlendState) -> PowderBlendState:
        from workflows.powder_blend_langgraph import _build_deepsearch_request
        request = _build_deepsearch_request(state)
        response = deep_search_service.search(request)
        log_step(f"DeepSearch returned {len(response.ingredients)} ingredient ideas")
        return {"deep_search_response": response}

    def vector_search_node(state: PowderBlendState) -> PowderBlendState:
        from workflows.powder_blend_langgraph import _build_deepsearch_request
        request = _build_deepsearch_request(state)
        response = local_search_service.search(request)
        log_step(f"LocalDeepSearch returned {len(response.ingredients)} ingredient matches")
        return {"local_search_response": response}

    def insight_merger_node(state: PowderBlendState) -> PowderBlendState:
        query = state.criteria_prompt or "Design a dehydrated powdered blend with high protein and vibrant produce."
        criteria = state.criteria
        max_ing = criteria.ingredient_constraints.max_ingredients if criteria else None
        merged = insight_merger_service.merge(
            query=query,
            web_response=state.deep_search_response,
            local_response=state.local_search_response,
            max_ingredients=max_ing,
        )
        log_step(
            f"InsightMergerService selected {len(merged.ingredients)} ingredients"
            f" ({len(merged.insights)} insights)"
        )
        return {"merged_response": merged}

    def resolver_node(state: PowderBlendState) -> PowderBlendState:
        from src.models import Ingredient  # noqa: PLC0415
        merged = state.merged_response
        candidate_names = [idea.name for idea in merged.ingredients] if merged else []
        resolved = resolver_service.resolve(candidate_names)
        filtered: List[Ingredient] = []
        for ingredient in resolved:
            water_g = ingredient.nutritional_profile.macronutrients.water_g
            if 100.0 - water_g <= 0:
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
        from src.deepsearch.seed_recipe_service import SeedRecipeRequest  # noqa: PLC0415
        resolved = state.resolved_ingredients or []
        if not resolved or state.criteria is None:
            log_step("Seed recipe skipped: no resolved ingredients or criteria")
            return {}

        def _fmt(idea) -> str:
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
                descriptions[idea.name.strip().lower()] = _fmt(idea)

        request = SeedRecipeRequest(
            ingredients=resolved,
            criteria=state.criteria,
            query=state.criteria_prompt,
            insights=state.merged_response.insights if state.merged_response else None,
            ingredient_descriptions={
                ing.id: descriptions.get(ing.name.strip().lower(), "")
                for ing in resolved
            },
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
        for d in result.metadata.decisions:
            log_step(
                " • %s -> %.2f g (bounds %.2f–%.2f, %s)"
                % (d.name, d.quantity_g, d.min_quantity_g, d.max_quantity_g, d.source)
            )
        return {
            "base_recipe": result.base_recipe,
            "seed_metadata": result.metadata.model_dump(),
        }

    # --- raw ingredient resolver node (shared logic with desirability variant) ---

    def raw_ingredient_resolver_node(state: PowderBlendState) -> PowderBlendState:
        from typing import List  # noqa: PLC0415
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
        log_step(f"Raw ingredient resolver: mapping {len(powder_pairs)} powder ingredient(s)")

        raw_mapping = raw_ingredient_resolver_service.resolve(powder_pairs)

        raw_recipe_ingredients = []
        raw_resolved: List = []
        for ri in powder_recipe.ingredients:
            raw_ingredient = raw_mapping.get(ri.ingredient.id)
            if raw_ingredient is None:
                log_step(f" ! No raw counterpart found for {ri.ingredient.name!r}; skipping")
                continue
            powder_water_g = ri.ingredient.nutritional_profile.macronutrients.water_g
            raw_water_g = raw_ingredient.nutritional_profile.macronutrients.water_g
            raw_qty_g = _raw_mass_balance(ri.quantity_g, powder_water_g, raw_water_g)
            log_step(
                f" • {ri.ingredient.name!r} ({ri.quantity_g:.2f} g powder) "
                f"→ {raw_ingredient.name!r} ({raw_qty_g:.2f} g raw)"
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
        return {"raw_resolved_ingredients": raw_resolved, "raw_recipe": raw_recipe}

    # --- wire graph ---

    graph = StateGraph(PowderBlendState)
    graph.add_node("extract_criteria",        _wrap_node("extract_criteria",        extract_criteria_node))
    graph.add_node("collect_constraints",     _wrap_node("collect_constraints",     collect_constraints_node))
    graph.add_node("deep_search",             _wrap_node("deep_search",             deep_search_node))
    graph.add_node("vector_search",           _wrap_node("vector_search",           vector_search_node))
    graph.add_node("insight_merger",          _wrap_node("insight_merger",          insight_merger_node))
    graph.add_node("resolver",                _wrap_node("resolver",                resolver_node))
    graph.add_node("constraint_annotator",    _wrap_node("constraint_annotator",    constraint_annotator_node))
    graph.add_node("seed_recipe",             _wrap_node("seed_recipe",             seed_recipe_node))
    graph.add_node("optimizer",               _wrap_node("optimizer",               optimizer_node_ls))
    graph.add_node("raw_ingredient_resolver", _wrap_node("raw_ingredient_resolver", raw_ingredient_resolver_node))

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
    """Execute the compiled graph with empty initial state (least-squares variant)."""

    import litellm
    from langchain_openai import ChatOpenAI

    from src.deepsearch.criteria_extraction import CriteriaExtractionService
    from src.deepsearch.ingredient_resolver_service import IngredientResolverService
    from src.deepsearch.insight_merger_service import InsightMergerService
    from src.deepsearch.local_service import LocalDeepSearch
    from src.deepsearch.resolver_agent import LangChainResolverAgent
    from src.deepsearch.seed_recipe_service import SeedRecipeService
    from src.deepsearch.service import DeepSearch
    from src.repositories.query_service import BrandedFoodQueryService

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

    workflow = build_powder_blend_graph_ls(
        deep_search_service=deep_search_svc,
        local_search_service=local_search_svc,
        criteria_extraction_service=extraction_svc,
        insight_merger_service=merger_svc,
        resolver_service=resolver_svc,
        seed_recipe_service=seed_recipe_svc,
    ).compile()

    final_state = workflow.invoke({})
    return final_state["optimization_result"]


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
        print(f"  {label}: {value}")
