"""Temporal test workflow: executes the powder-blend graph up to and including
the resolver_node, then stops.

Run with:
    python -m workflows.test_up_to_merger
    python -m workflows.test_up_to_merger "High-fibre vegan blend for athletes"
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Bootstrap settings first so env vars (OPENAI_API_KEY, etc.) are in
# os.environ before any client library reads them at import time.
from src.core.settings import get_settings  # noqa: E402

get_settings()

import litellm
from langgraph.graph import END, START, StateGraph


from src.deepsearch.criteria_extraction import CriteriaExtractionService
from src.deepsearch.ingredient_resolver_service import IngredientResolverService
from src.deepsearch.resolver_agent import LangChainResolverAgent
from src.deepsearch.insight_merger_service import InsightMergerService
from src.deepsearch.local_service import LocalDeepSearch
from src.deepsearch.service import DeepSearch
from src.models.deepsearch import DeepSearchResponse
from src.repositories.query_service import BrandedFoodQueryService
from workflows.powder_blend_langgraph import (
    INGREDIENT_REPOSITORY,
    PowderBlendState,
    _build_deepsearch_request,
    collect_constraints_node,
    log_step,
)

# ---------------------------------------------------------------------------
# Partial graph: START → extract_criteria → collect_constraints
#                       → deep_search ┐
#                       → vector_search ┘ → insight_merger → resolver → END
# ---------------------------------------------------------------------------


def build_merger_test_graph(
    deep_search_service: DeepSearch,
    local_search_service: LocalDeepSearch,
    criteria_extraction_service: CriteriaExtractionService,
    insight_merger_service: InsightMergerService,
    resolver_service: IngredientResolverService,
) -> StateGraph:
    """Build a graph that stops after insight_merger_node."""

    def extract_criteria_node(state: PowderBlendState) -> PowderBlendState:
        brief = state.get(
            "criteria_prompt",
            "Design a dehydrated powdered blend with high protein and vibrant produce.",
        )
        try:
            result = criteria_extraction_service.extract(brief)
            log_step("Criteria extracted via CriteriaExtractionService")
            return {
                "criteria": result.criteria,
                "target_moisture_percent": result.target_moisture_percent,
            }
        except Exception as exc:
            log_step(f"Criteria extraction failed ({exc}); applying defaults")
            return {}

    def deep_search_node(state: PowderBlendState) -> PowderBlendState:
        request = _build_deepsearch_request(state)
        response: DeepSearchResponse = deep_search_service.search(request)
        log_step(f"DeepSearch → {len(response.ingredients)} ingredient ideas")
        return {"deep_search_response": response}

    def vector_search_node(state: PowderBlendState) -> PowderBlendState:
        request = _build_deepsearch_request(state)
        response: DeepSearchResponse = local_search_service.search(request)
        log_step(f"LocalDeepSearch → {len(response.ingredients)} ingredient matches")
        return {"local_search_response": response}

    def insight_merger_node(state: PowderBlendState) -> PowderBlendState:
        query = state.get(
            "criteria_prompt",
            "Design a dehydrated powdered blend with high protein and vibrant produce.",
        )
        merged = insight_merger_service.merge(
            query=query,
            web_response=state.get("deep_search_response"),
            local_response=state.get("local_search_response"),
        )
        log_step(
            f"InsightMergerService → {len(merged.ingredients)} ingredients selected,"
            f" {len(merged.insights)} insights"
        )
        return {"merged_response": merged}

    def resolver_node(state: PowderBlendState) -> PowderBlendState:
        merged = state.get("merged_response")
        candidate_names = [idea.name for idea in merged.ingredients] if merged else []
        resolved = resolver_service.resolve(candidate_names)
        log_step(f"IngredientResolverService → {len(resolved)} ingredients resolved")
        return {"resolved_ingredients": resolved}

    graph = StateGraph(PowderBlendState)
    graph.add_node("extract_criteria", extract_criteria_node)
    graph.add_node("collect_constraints", collect_constraints_node)
    graph.add_node("deep_search", deep_search_node)
    graph.add_node("vector_search", vector_search_node)
    graph.add_node("insight_merger", insight_merger_node)
    graph.add_node("resolver", resolver_node)

    graph.add_edge(START, "extract_criteria")
    graph.add_edge("extract_criteria", "collect_constraints")
    graph.add_edge("collect_constraints", "deep_search")
    graph.add_edge("collect_constraints", "vector_search")
    graph.add_edge("deep_search", "insight_merger")
    graph.add_edge("vector_search", "insight_merger")
    graph.add_edge("insight_merger", "resolver")
    graph.add_edge("resolver", END)

    return graph


# ---------------------------------------------------------------------------
# Service initialisation
# ---------------------------------------------------------------------------


def _build_services():
    from src.core.settings import default_llm

    query_service = BrandedFoodQueryService.from_artifacts()
    deep_search_svc = DeepSearch(llm_client=litellm)
    llm = default_llm()
    return dict(
        deep_search_service=deep_search_svc,
        local_search_service=LocalDeepSearch(query_service=query_service),
        criteria_extraction_service=CriteriaExtractionService(llm=llm),
        insight_merger_service=InsightMergerService(llm=llm),
        resolver_service=IngredientResolverService(
            agent=LangChainResolverAgent(
                repository=INGREDIENT_REPOSITORY,
                llm=llm,
                deep_search_service=deep_search_svc,
            )
        ),
    )


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def run_test(brief: str | None = None) -> PowderBlendState:
    """Run the partial graph and return the final state."""

    services = _build_services()
    workflow = build_merger_test_graph(**services).compile()

    initial: PowderBlendState = {}
    if brief:
        initial["criteria_prompt"] = brief

    log_step(f"Starting merger test (brief: {brief or '(default)'})")
    return workflow.invoke(initial)


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------


def _print_state(state: PowderBlendState) -> None:
    sep = "-" * 60

    print(f"\n{sep}")
    print("CRITERIA")
    print(sep)
    criteria = state.get("criteria")
    if criteria:
        nt = criteria.nutritional_targets
        ic = criteria.ingredient_constraints
        if nt:
            print(f"  Protein:  {nt.min_protein_g}–{nt.max_protein_g} g/100g")
            print(f"  Energy:   {nt.min_energy_kcal}–{nt.max_energy_kcal} kcal/100g")
        print(f"  Ingredients: {ic.min_ingredients}–{ic.max_ingredients}")
        print(f"  Moisture: {state.get('target_moisture_percent', 'n/a')} %")
    else:
        print("  (none – defaults were not applied)")

    print(f"\n{sep}")
    print("WEB DEEP-SEARCH  (raw response)")
    print(sep)
    _print_response(state.get("deep_search_response"))

    print(f"\n{sep}")
    print("LOCAL DEEP-SEARCH  (raw response)")
    print(sep)
    _print_response(state.get("local_search_response"))

    print(f"\n{sep}")
    print("MERGED RESPONSE  (after InsightMergerService)")
    print(sep)
    _print_response(state.get("merged_response"), show_score=True)

    merged = state.get("merged_response")
    if merged and merged.insights:
        print(f"\n{sep}")
        print("INSIGHTS")
        print(sep)
        for insight in merged.insights:
            print(f"  • {insight}")

    print(f"\n{sep}")
    print("RESOLVED INGREDIENTS")
    print(sep)
    resolved = state.get("resolved_ingredients", [])
    if resolved:
        for ing in resolved:
            pc = ing.process_constraints
            bounds = (
                f"  [{pc.min_qty_per_100_g:.1f}–{pc.max_qty_per_100_g:.1f} g]"
                if pc else ""
            )
            print(f"  • [{ing.id}] {ing.name} ({ing.category}){bounds}")
    else:
        print("  (none)")


def _print_response(response: DeepSearchResponse | None, *, show_score: bool = False) -> None:
    if response is None:
        print("  (not available)")
        return
    if not response.ingredients:
        print("  (no ingredients)")
        return
    for idea in response.ingredients:
        score_tag = f"  [score={idea.feasibility_score:.2f}]" if show_score else ""
        print(f"  • {idea.name}{score_tag}")
        print(f"    {idea.description}")
        if idea.functional_roles:
            print(f"    Roles: {', '.join(idea.functional_roles)}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _dump_state(state: PowderBlendState, output_path: Path) -> None:
    """Serialize the final graph state to JSON."""
    import json
    from pydantic import BaseModel

    def _serialize(obj):
        if isinstance(obj, BaseModel):
            return obj.model_dump()
        if isinstance(obj, list):
            return [_serialize(item) for item in obj]
        if isinstance(obj, dict):
            return {k: _serialize(v) for k, v in obj.items()}
        return obj

    payload = {key: _serialize(value) for key, value in state.items()}
    output_path.write_text(json.dumps(payload, indent=2, default=str))
    log_step(f"State saved → {output_path}")


if __name__ == "__main__":
    brief = sys.argv[1] if len(sys.argv) > 1 else None
    final_state = run_test(brief)
    _print_state(final_state)

    output_file = PROJECT_ROOT / "outputs" / "test_merger_state.json"
    output_file.parent.mkdir(parents=True, exist_ok=True)
    _dump_state(final_state, output_file)
