"""End-to-end CLI runner for the powder-blend LangGraph workflow.

Executes the full graph:
  START → extract_criteria → collect_constraints
        → vector_search → deep_search → insight_merger → resolver
        → constraint_annotator → seed_recipe → optimizer → END

Usage
-----
    # Fresh run with default brief
    python -m workflows.run_powder_blend

    # Fresh run with custom brief
    python -m workflows.run_powder_blend "Vegan high-protein blend, max $10/100g, 5-7 ingredients"

    # Resume from last checkpoint (auto-detected)
    python -m workflows.run_powder_blend --resume

    # Resume from a specific checkpoint file
    python -m workflows.run_powder_blend --resume outputs/powder_blend_checkpoint.json

On success: final state is printed and saved to outputs/powder_blend_result.json.
On failure: partial state is dumped to outputs/powder_blend_checkpoint.json for later resume.
"""

from __future__ import annotations

import json
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.settings import get_settings  # noqa: E402

get_settings()

import litellm  # noqa: E402
from langgraph.checkpoint.memory import MemorySaver  # noqa: E402
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer  # noqa: E402

from src.core.settings import default_llm
from src.deepsearch.criteria_extraction import CriteriaExtractionService
from src.deepsearch.ingredient_resolver_service import IngredientResolverService
from src.deepsearch.insight_merger_service import InsightMergerService
from src.deepsearch.local_service import LocalDeepSearch
from src.deepsearch.raw_ingredient_resolver_agent import RawIngredientResolverAgent
from src.deepsearch.raw_ingredient_resolver_service import RawIngredientResolverService
from src.deepsearch.resolver_agent import LangChainResolverAgent
from src.deepsearch.seed_recipe_service import SeedRecipeService
from src.deepsearch.service import DeepSearch
from src.models import OptimizationCriteria, OptimizationResult, Recipe
from src.models.deepsearch import DeepSearchResponse
from src.models.ingredient import Ingredient
from src.nutritional_analysis import NutritionalProfileCalculator
from src.repositories.query_service import BrandedFoodQueryService
from workflows.powder_blend_langgraph import (
    INGREDIENT_REPOSITORY,
    RAW_INGREDIENT_REPOSITORY,
    PowderBlendState,
    _coerce_recipe,
    build_powder_blend_graph,
    log_step,
)
from workflows.powder_blend_langgraph_ls import build_powder_blend_graph_ls

SEP = "-" * 64

OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def _checkpoint_path(thread_id: str) -> Path:
    return OUTPUTS_DIR / f"powder_blend_checkpoint_{thread_id}.json"


def _result_path(thread_id: str) -> Path:
    return OUTPUTS_DIR / f"powder_blend_result_{thread_id}.json"


def _latest_checkpoint() -> Path:
    """Return the most recently written checkpoint file, or raise if none exist."""
    candidates = sorted(OUTPUTS_DIR.glob("powder_blend_checkpoint_*.json"))
    if not candidates:
        raise FileNotFoundError(f"No checkpoint files found in {OUTPUTS_DIR}")
    return candidates[-1]

# ---------------------------------------------------------------------------
# Resume injection map
#
# Maps frozenset(next_nodes) → ordered list of as_node values to inject via
# update_state() before calling invoke(None, config).
# ---------------------------------------------------------------------------

RESUME_INJECTIONS: dict[frozenset, list[str]] = {
    frozenset({"extract_criteria"}):          [],                       # re-run from scratch
    frozenset({"collect_constraints"}):       ["extract_criteria"],
    frozenset({"vector_search"}):             ["collect_constraints"],
    frozenset({"deep_search"}):               ["vector_search"],
    frozenset({"insight_merger"}):            ["deep_search"],
    frozenset({"resolver"}):                  ["insight_merger"],
    frozenset({"constraint_annotator"}):      ["resolver"],
    frozenset({"seed_recipe"}):               ["constraint_annotator"],
    frozenset({"optimizer"}):                 ["seed_recipe"],
    frozenset({"raw_ingredient_resolver"}):   ["optimizer"],
}

NODE_TO_RESUME_KEY: dict[str, frozenset] = {
    "extract_criteria":          frozenset({"extract_criteria"}),
    "collect_constraints":       frozenset({"collect_constraints"}),
    "vector_search":             frozenset({"vector_search"}),
    "deep_search":               frozenset({"deep_search"}),
    "insight_merger":            frozenset({"insight_merger"}),
    "resolver":                  frozenset({"resolver"}),
    "constraint_annotator":      frozenset({"constraint_annotator"}),
    "seed_recipe":               frozenset({"seed_recipe"}),
    "optimizer":                 frozenset({"optimizer"}),
    "raw_ingredient_resolver":   frozenset({"raw_ingredient_resolver"}),
}

# Types stored directly as state channel values (nested models are handled by
# model_dump() and do not need separate entries).
_MSGPACK_ALLOWLIST: list[tuple[str, str]] = [
    ("src.models.optimization", "OptimizationCriteria"),
    ("src.models.optimization", "OptimizationResult"),
    ("src.models.ingredient",   "Ingredient"),
    ("src.models.recipe",       "Recipe"),
    ("src.models.deepsearch",   "DeepSearchResponse"),
]


def _make_checkpointer() -> MemorySaver:
    """MemorySaver with an explicit msgpack allowlist to suppress warnings."""
    serde = JsonPlusSerializer(allowed_msgpack_modules=_MSGPACK_ALLOWLIST)
    return MemorySaver(serde=serde)


# ---------------------------------------------------------------------------
# Service initialisation
# ---------------------------------------------------------------------------


def _build_services() -> dict:
    query_service = BrandedFoodQueryService.from_artifacts()
    llm = default_llm()
    deep_search_svc = DeepSearch(llm_client=litellm)
    return dict(
        deep_search_service=deep_search_svc,
        local_search_service=LocalDeepSearch(query_service=query_service),
        criteria_extraction_service=CriteriaExtractionService(llm=llm),
        insight_merger_service=InsightMergerService(llm=llm),
        seed_recipe_service=SeedRecipeService(llm=llm),
        resolver_service=IngredientResolverService(
            agent=LangChainResolverAgent(
                repository=INGREDIENT_REPOSITORY,
                llm=llm,
                deep_search_service=deep_search_svc,
            )
        ),
        raw_ingredient_resolver_service=RawIngredientResolverService(
            agent=RawIngredientResolverAgent(
                repository=RAW_INGREDIENT_REPOSITORY,
                llm=llm,
                deep_search_service=deep_search_svc,
            )
        ),
    )


def _make_thread_id() -> str:
    import uuid as _uuid
    return f"run-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{_uuid.uuid4().hex[:6]}"


# ---------------------------------------------------------------------------
# Run (with checkpoint-on-fail)
# ---------------------------------------------------------------------------


def run(
    brief: str | None = None,
    thread_id: str | None = None,
    optimizer_strategy: str = "desirability",
) -> tuple[PowderBlendState, str]:
    """Compile and invoke the full graph.

    Args:
        brief: Natural-language brief passed to criteria extraction.
        thread_id: Reuse an existing thread (for resume); auto-generated when None.
        optimizer_strategy: ``"desirability"`` (default) or ``"least_squares"``.

    On success returns (final_state, thread_id).
    On failure dumps a checkpoint to outputs/powder_blend_checkpoint_{thread_id}.json and re-raises.
    """
    services = _build_services()
    checkpointer = _make_checkpointer()
    tid = thread_id or _make_thread_id()
    config = {"configurable": {"thread_id": tid}}

    graph_builder = (
        build_powder_blend_graph_ls
        if optimizer_strategy == "least_squares"
        else build_powder_blend_graph
    )
    workflow = graph_builder(**services).compile(checkpointer=checkpointer)
    initial: PowderBlendState = {"criteria_prompt": brief} if brief else {}

    log_step(f"Starting run {tid} (brief: {brief or '(default)'})")
    try:
        final_state = workflow.invoke(initial, config)
        return final_state, tid
    except Exception as exc:
        log_step(f"Run failed at step — dumping checkpoint: {exc}")
        snapshot = workflow.get_state(config)
        _dump_checkpoint(
            state=snapshot.values,
            next_nodes=list(snapshot.next),
            thread_id=tid,
            brief=brief,
            error=str(exc),
            tb=traceback.format_exc(),
        )
        raise


# ---------------------------------------------------------------------------
# Resume
# ---------------------------------------------------------------------------


def resume(
    checkpoint_path: str | Path | None = None,
    from_node: str | None = None,
    optimizer_strategy: str = "desirability",
) -> tuple[PowderBlendState, str]:
    """Resume a failed run from a saved checkpoint.

    Loads the checkpoint JSON, reconstructs the graph state, injects it via
    update_state(), then calls invoke(None) to continue.

    Args:
        checkpoint_path: Path to checkpoint JSON. Defaults to the latest one.
        from_node: Node name to restart from (overrides the checkpoint's next
            node). Valid values: extract_criteria, collect_constraints,
            deep_search, vector_search, insight_merger, resolver,
            constraint_annotator, seed_recipe, optimizer.
        optimizer_strategy: ``"desirability"`` (default) or ``"least_squares"``.
    """
    path = Path(checkpoint_path) if checkpoint_path else _latest_checkpoint()
    if not path.exists():
        raise FileNotFoundError(f"No checkpoint found at {path}")

    data = json.loads(path.read_text())
    tid = data["thread_id"]
    brief = data.get("brief")
    # Fall back to the strategy stored in the checkpoint when not overridden
    if optimizer_strategy == "desirability":
        optimizer_strategy = data.get("optimizer_strategy", "desirability")
    saved_state = _deserialize_state(data["state"])

    if from_node is not None:
        resume_key = NODE_TO_RESUME_KEY.get(from_node)
        if resume_key is None:
            valid = ", ".join(sorted(NODE_TO_RESUME_KEY))
            raise ValueError(
                f"Unknown node {from_node!r}. Valid nodes: {valid}"
            )
        log_step(f"Resuming thread {tid} — forcing restart from node: {from_node}")
    else:
        next_nodes = frozenset(data["next"])
        if next_nodes not in RESUME_INJECTIONS:
            raise ValueError(
                f"Unrecognised next-node set {set(data['next'])}. "
                "Use --from-node to specify where to restart."
            )
        resume_key = next_nodes
        log_step(f"Resuming thread {tid} — checkpoint next nodes: {sorted(next_nodes)}")

    injections = RESUME_INJECTIONS[resume_key]

    services = _build_services()
    checkpointer = _make_checkpointer()
    graph_builder = (
        build_powder_blend_graph_ls
        if optimizer_strategy == "least_squares"
        else build_powder_blend_graph
    )
    log_step(f"Resume optimizer strategy: {optimizer_strategy}")
    workflow = graph_builder(**services).compile(checkpointer=checkpointer)
    config = {"configurable": {"thread_id": tid}}

    if not injections:
        log_step("No completed nodes — restarting from scratch")
        initial = {"criteria_prompt": brief} if brief else {}
        return workflow.invoke(initial, config), tid

    for as_node in injections:
        workflow.update_state(config, saved_state, as_node=as_node)

    snap = workflow.get_state(config)
    log_step(f"State injected — next nodes after injection: {list(snap.next)}")

    return workflow.invoke(None, config), tid


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------


def _serialize(obj: object) -> object:
    import math

    from pydantic import BaseModel

    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, BaseModel):
        return _serialize(obj.model_dump())
    if isinstance(obj, list):
        return [_serialize(item) for item in obj]
    if isinstance(obj, dict):
        return {k: _serialize(v) for k, v in obj.items()}
    return obj


def _dump_checkpoint(
    state: PowderBlendState,
    next_nodes: list[str],
    thread_id: str,
    brief: str | None,
    error: str,
    tb: str = "",
) -> None:
    path = _checkpoint_path(thread_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "thread_id": thread_id,
        "timestamp": datetime.now().isoformat(),
        "brief": brief,
        "next": next_nodes,
        "error": error,
        "traceback": tb,
        "state": {k: _serialize(v) for k, v in state.items() if v is not None},
    }
    path.write_text(json.dumps(payload, indent=2, default=str))
    log_step(f"Checkpoint saved → {path}")


def _deserialize_state(data: dict) -> PowderBlendState:
    """Reconstruct typed PowderBlendState from a serialised dict."""
    return PowderBlendState(
        criteria_prompt=data.get("criteria_prompt"),
        criteria=OptimizationCriteria.model_validate(data["criteria"]) if data.get("criteria") else None,
        target_moisture_percent=float(data["target_moisture_percent"]) if data.get("target_moisture_percent") is not None else None,
        deep_search_response=DeepSearchResponse.model_validate(data["deep_search_response"]) if data.get("deep_search_response") else None,
        local_search_response=DeepSearchResponse.model_validate(data["local_search_response"]) if data.get("local_search_response") else None,
        merged_response=DeepSearchResponse.model_validate(data["merged_response"]) if data.get("merged_response") else None,
        resolved_ingredients=[Ingredient.model_validate(i) for i in data["resolved_ingredients"]] if data.get("resolved_ingredients") else None,
        base_recipe=Recipe.model_validate(data["base_recipe"]) if data.get("base_recipe") else None,
        optimization_result=OptimizationResult.model_validate(data["optimization_result"]) if data.get("optimization_result") else None,
        raw_resolved_ingredients=[Ingredient.model_validate(i) for i in data["raw_resolved_ingredients"]] if data.get("raw_resolved_ingredients") else None,
        raw_recipe=Recipe.model_validate(data["raw_recipe"]) if data.get("raw_recipe") else None,
    )


def _dump_result(state: PowderBlendState, thread_id: str) -> None:
    path = _result_path(thread_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: _serialize(v) for k, v in state.items()}
    path.write_text(json.dumps(payload, indent=2, default=str))
    log_step(f"Result saved → {path}")


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------


def _fmt(value: float | None, spec: str = ".1f") -> str:
    """Format a nullable float; returns '—' when None."""
    return format(value, spec) if value is not None else "—"


def _print_criteria(state: PowderBlendState) -> None:
    print(f"\n{SEP}")
    print("CRITERIA")
    print(SEP)
    criteria = state.get("criteria")
    if not criteria:
        print("  (none)")
        return
    nt = criteria.nutritional_targets
    ic = criteria.ingredient_constraints
    cc = criteria.cost_constraints
    print(f"  Protein:     {_fmt(nt.min_protein_g)} – {_fmt(nt.max_protein_g)} g/100g")
    print(f"  Carbs:       {_fmt(nt.min_carbohydrate_g)} – {_fmt(nt.max_carbohydrate_g)} g/100g")
    print(f"  Fat:         {_fmt(nt.min_fat_g)} – {_fmt(nt.max_fat_g)} g/100g")
    print(f"  Fiber:       {_fmt(nt.min_fiber_g)} – {_fmt(nt.max_fiber_g)} g/100g")
    print(f"  Energy:      {_fmt(nt.min_energy_kcal, '.0f')} – {_fmt(nt.max_energy_kcal, '.0f')} kcal/100g")
    print(f"  Ingredients: {ic.min_ingredients} – {ic.max_ingredients}")
    print(f"  Max cost:    ${_fmt(cc.max_cost_per_kg, '.2f')}/kg")
    print(f"  Moisture:    {state.get('target_moisture_percent', 'n/a')} %")


def _print_search_response(label: str, response: Optional[DeepSearchResponse]) -> None:
    print(f"\n{SEP}")
    print(label)
    print(SEP)
    if response is None:
        print("  (not available)")
        return
    if not response.ingredients:
        print("  (no ingredients)")
        return
    for idea in response.ingredients:
        print(f"  • {idea.name}  [score={idea.feasibility_score:.2f}]")
        if idea.functional_roles:
            print(f"    Roles: {', '.join(idea.functional_roles)}")


def _print_resolved(state: PowderBlendState) -> None:
    print(f"\n{SEP}")
    print("RESOLVED INGREDIENTS")
    print(SEP)
    resolved = state.get("resolved_ingredients", [])
    if not resolved:
        print("  (none)")
        return
    for ing in resolved:
        pc = ing.process_constraints
        bounds = (
            f"  [{pc.min_qty_per_100_g:.1f} – {pc.max_qty_per_100_g:.1f} g/100g]"
            if pc else ""
        )
        print(f"  • [{ing.id[:8]}] {ing.name} ({ing.category}){bounds}")


def _print_seed_recipe(state: PowderBlendState) -> None:
    print(f"\n{SEP}")
    print("SEED RECIPE  (pre-optimisation baseline)")
    print(SEP)
    base = state.get("base_recipe")
    if not base:
        print("  (none)")
        return
    recipe = _coerce_recipe(base)
    for ri in recipe.ingredients:
        print(f"  • {ri.ingredient.name}: {ri.quantity_g:.2f} g")
    print(f"  Total: {recipe.get_total_weight_g():.1f} g")


def _print_optimized(result: OptimizationResult) -> None:
    analyzer = NutritionalProfileCalculator()

    print(f"\n{SEP}")
    print("OPTIMISATION SUMMARY")
    print(SEP)
    print(f"  Generations:       {result.generations_run}")
    print(f"  Total evaluations: {result.total_evaluations}")
    print(f"  Best fitness:      {result.best_fitness:.4f}")
    print(f"  Average fitness:   {result.average_fitness:.4f}")
    print(f"  Runtime:           {result.execution_time_seconds:.1f}s")

    best = result.optimized_recipes[0]
    scores = best["scores"]

    print(f"\n{SEP}")
    print("BEST DEHYDRATED RECIPE")
    print(SEP)
    dehydrated = _coerce_recipe(best["recipe"])
    for ri in dehydrated.ingredients:
        print(f"  • {ri.ingredient.name}: {ri.quantity_g:.2f} g")
    print(f"  Total weight:       {best['total_weight_g']:.1f} g")
    print(f"  Cost per 100g:      ${best['cost_per_100g_usd']:.3f}")
    print(f"  Constraints met:    {best['constraints_met']}")
    if best.get("violations"):
        for v in best["violations"]:
            print(f"    ! {v}")
    print(f"  Overall fitness:    {scores['overall_fitness']:.4f}")
    print(f"  Nutrition score:    {scores['nutrition_score']:.4f}")
    print(f"  Cost score:         {scores['cost_score']:.4f}")
    print(f"  Flavor score:       {scores['flavor_score']:.4f}")

    print(f"\n{SEP}")
    print("NUTRITIONAL PROFILE  (dehydrated, per 100g)")
    print(SEP)
    summary = analyzer.get_nutrition_summary(dehydrated)
    for label, value in summary["per_100g"]["macronutrients"].items():
        print(f"  {label:<22} {value:.2f}")

    raw_payload = best.get("raw_recipe")
    if raw_payload:
        print(f"\n{SEP}")
        print("RAW LOAD BEFORE DEHYDRATION")
        print(SEP)
        raw = _coerce_recipe(raw_payload)
        for ri in raw.ingredients:
            print(f"  • {ri.ingredient.name}: {ri.quantity_g:.2f} g")
        print(f"  Total raw weight: {raw.get_total_weight_g():.1f} g")


def _print_raw_recipe(state: PowderBlendState) -> None:
    raw = state.get("raw_recipe")
    if not raw:
        return
    print(f"\n{SEP}")
    print("RAW INPUT RECIPE  (mass-balanced for spray-drying)")
    print(SEP)
    recipe = _coerce_recipe(raw)
    for ri in recipe.ingredients:
        print(f"  • {ri.ingredient.name}: {ri.quantity_g:.2f} g raw")
    print(f"  Total raw weight: {recipe.get_total_weight_g():.1f} g")


def _print_insights(state: PowderBlendState) -> None:
    merged = state.get("merged_response")
    if not merged or not merged.insights:
        return
    print(f"\n{SEP}")
    print("R&D INSIGHTS")
    print(SEP)
    for insight in merged.insights:
        print(f"  • {insight}")


def _print_state(state: PowderBlendState) -> None:
    _print_criteria(state)
    _print_search_response("WEB DEEP-SEARCH", state.get("deep_search_response"))
    _print_search_response("LOCAL DEEP-SEARCH", state.get("local_search_response"))
    _print_search_response(
        "MERGED RESPONSE  (after InsightMergerService)",
        state.get("merged_response"),
    )
    _print_insights(state)
    _print_resolved(state)
    _print_seed_recipe(state)
    result = state.get("optimization_result")
    if result:
        _print_optimized(result)
    _print_raw_recipe(state)
    print(f"\n{SEP}\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    args = sys.argv[1:]

    # --resume [checkpoint-path] [--from-node NODE]
    if args and args[0] == "--resume":
        checkpoint_path = None
        from_node = None
        i = 1
        while i < len(args):
            if args[i] == "--from-node" and i + 1 < len(args):
                from_node = args[i + 1]
                i += 2
            elif not args[i].startswith("--"):
                checkpoint_path = args[i]
                i += 1
            else:
                i += 1
        final_state, tid = resume(checkpoint_path, from_node=from_node)
    else:
        brief = args[0] if args else None
        final_state, tid = run(brief)

    _print_state(final_state)
    _dump_result(final_state, tid)
