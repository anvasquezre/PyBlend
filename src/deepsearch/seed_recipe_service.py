"""LangChain-backed service for proposing a feasible seed recipe."""

from __future__ import annotations

from typing import Dict, List, Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, ConfigDict, Field

from src.core.settings import default_llm
from src.models import Ingredient, OptimizationCriteria, Recipe, RecipeIngredient

_SEED_RECIPE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are a food-science formulation assistant. Propose an initial raw recipe "
                "for a dehydrated powdered blend using ONLY the provided ingredients. "
                "Respect the per-ingredient quantity bounds and target total weight. "
                "Return only the structured output requested; no prose."
            ),
        ),
        (
            "human",
            (
                "Query context: {query}\n"
                "Merger insights: {insights}\n"
                "Target total weight: {target_recipe_weight_g} g.\n"
                "Ingredients (id, name, min_g, max_g):\n{ingredient_bounds}"
            ),
        ),
    ]
)


class SeedRecipeIngredientBound(BaseModel):
    """Per-ingredient bounds provided to the LLM."""

    model_config = ConfigDict(frozen=True)

    ingredient_id: str = Field(description="Unique ingredient identifier")
    name: str = Field(description="Ingredient name")
    min_quantity_g: float = Field(ge=0, description="Minimum quantity in grams")
    max_quantity_g: float = Field(gt=0, description="Maximum quantity in grams")


class SeedRecipeProposalItem(BaseModel):
    """LLM-proposed quantity for one ingredient."""

    model_config = ConfigDict(frozen=True)

    ingredient_id: str = Field(description="Ingredient identifier")
    quantity_g: float = Field(gt=0, description="Quantity in grams")


class SeedRecipeProposal(BaseModel):
    """Structured output from the LLM."""

    model_config = ConfigDict(frozen=True)

    items: List[SeedRecipeProposalItem] = Field(
        default_factory=list,
        description="Quantities for each ingredient, keyed by ingredient_id",
    )


class SeedRecipeRequest(BaseModel):
    """Input to the seed recipe service."""

    model_config = ConfigDict(frozen=True)

    ingredients: List[Ingredient]
    criteria: OptimizationCriteria
    query: Optional[str] = None
    insights: Optional[List[str]] = None
    ingredient_descriptions: Optional[Dict[str, str]] = None


class SeedRecipeDecision(BaseModel):
    """Final per-ingredient decision after validation and clamping."""

    model_config = ConfigDict(frozen=True)

    ingredient_id: str
    name: str
    min_quantity_g: float
    max_quantity_g: float
    quantity_g: float
    source: str
    note: Optional[str] = None


class SeedRecipeMetadata(BaseModel):
    """Metadata captured for debugging and traceability."""

    model_config = ConfigDict(frozen=True)

    target_recipe_weight_g: float
    total_weight_g: float
    method: str
    decisions: List[SeedRecipeDecision]
    insights: Optional[List[str]] = None


class SeedRecipeResult(BaseModel):
    """Output returned by SeedRecipeService.generate."""

    model_config = ConfigDict(frozen=True)

    base_recipe: Recipe
    metadata: SeedRecipeMetadata


class SeedRecipeService:
    """Generates a feasible seed recipe within per-ingredient bounds.

    Parameters
    ----------
    llm:
        LangChain chat model that supports structured output. Defaults to
        ``default_llm()`` (gpt-4.1-mini).
    """

    def __init__(self, llm: BaseChatModel | None = None) -> None:
        resolved = llm if llm is not None else default_llm()
        self._chain = _SEED_RECIPE_PROMPT | resolved.with_structured_output(
            SeedRecipeProposal
        )

    def generate(self, request: SeedRecipeRequest) -> SeedRecipeResult:
        """Generate a feasible seed recipe from resolved ingredients."""

        bounds = self._build_bounds(request.ingredients, request.criteria)
        target_weight = request.criteria.target_recipe_weight_g
        proposal = self._propose_quantities(
            bounds,
            target_weight,
            request.query,
            request.insights,
            request.ingredient_descriptions,
        )

        quantities = {item.ingredient_id: item.quantity_g for item in proposal.items}
        decisions: List[SeedRecipeDecision] = []
        recipe_ingredients: List[RecipeIngredient] = []
        used_llm = bool(quantities)

        for bound in bounds:
            quantity = quantities.get(bound.ingredient_id)
            quantity, note, source = self._validate_or_fallback(
                quantity,
                bound,
                fallback_source="llm" if used_llm else "fallback",
            )
            description = None
            if request.ingredient_descriptions:
                description = request.ingredient_descriptions.get(bound.ingredient_id)
            if description:
                note = f"{note}; {description}" if note else description
            decisions.append(
                SeedRecipeDecision(
                    ingredient_id=bound.ingredient_id,
                    name=bound.name,
                    min_quantity_g=bound.min_quantity_g,
                    max_quantity_g=bound.max_quantity_g,
                    quantity_g=quantity,
                    source=source,
                    note=note,
                )
            )
            recipe_ingredients.append(
                RecipeIngredient(
                    ingredient=self._find_ingredient(bound.ingredient_id, request.ingredients),
                    quantity_g=quantity,
                )
            )

        if not recipe_ingredients:
            raise ValueError("SeedRecipeService produced an empty recipe")

        base_recipe = Recipe(
            name="Seed Raw Blend",
            description="Baseline raw formulation prior to dehydration",
            ingredients=recipe_ingredients,
        )
        metadata = SeedRecipeMetadata(
            target_recipe_weight_g=target_weight,
            total_weight_g=base_recipe.get_total_weight_g(),
            method="llm" if used_llm else "fallback",
            decisions=decisions,
            insights=request.insights,
        )
        return SeedRecipeResult(base_recipe=base_recipe, metadata=metadata)

    def _propose_quantities(
        self,
        bounds: List[SeedRecipeIngredientBound],
        target_weight: float,
        query: Optional[str],
        insights: Optional[List[str]],
        ingredient_descriptions: Optional[Dict[str, str]],
    ) -> SeedRecipeProposal:
        if not bounds:
            return SeedRecipeProposal(items=[])
        formatted_lines = []
        for b in bounds:
            description = None
            if ingredient_descriptions:
                description = ingredient_descriptions.get(b.ingredient_id)
            description_label = description if description else "(no description)"
            formatted_lines.append(
                "- %s | %s | %s | min %.2f | max %.2f"
                % (
                    b.ingredient_id,
                    b.name,
                    description_label,
                    b.min_quantity_g,
                    b.max_quantity_g,
                )
            )
        formatted = "\n".join(formatted_lines)
        insights_text = "; ".join(insights or [])
        try:
            return self._chain.invoke(
                {
                    "query": query or "(none)",
                    "insights": insights_text or "(none)",
                    "ingredient_bounds": formatted,
                    "target_recipe_weight_g": f"{target_weight:.2f}",
                }
            )
        except Exception:
            return SeedRecipeProposal(items=[])

    def _build_bounds(
        self, ingredients: List[Ingredient], criteria: OptimizationCriteria
    ) -> List[SeedRecipeIngredientBound]:
        constraints = criteria.ingredient_constraints
        bounds: List[SeedRecipeIngredientBound] = []

        for ingredient in ingredients:
            pc = ingredient.process_constraints
            raw_min = pc.min_qty_per_100_g if pc else None
            raw_max = pc.max_qty_per_100_g if pc else None
            raw_min, raw_max = _normalize_zero_bounds(raw_min, raw_max)
            lower = _sanitize_qty(raw_min)
            upper = _sanitize_qty(raw_max, positive_only=True)

            if lower is None:
                lower = constraints.min_quantity_g
            if upper is None:
                upper = constraints.max_quantity_g

            if lower > upper:
                lower, upper = upper, lower

            bounds.append(
                SeedRecipeIngredientBound(
                    ingredient_id=ingredient.id,
                    name=ingredient.name,
                    min_quantity_g=lower,
                    max_quantity_g=upper,
                )
            )
        return bounds

    def _validate_or_fallback(
        self,
        quantity: Optional[float],
        bound: SeedRecipeIngredientBound,
        *,
        fallback_source: str,
    ) -> tuple[float, Optional[str], str]:
        if quantity is None or not _is_finite(quantity):
            return self._midpoint(bound), "Fallback to midpoint", "fallback"

        if quantity < bound.min_quantity_g:
            return (
                bound.min_quantity_g,
                f"Clamped to min ({bound.min_quantity_g:.2f})",
                fallback_source,
            )
        if quantity > bound.max_quantity_g:
            return (
                bound.max_quantity_g,
                f"Clamped to max ({bound.max_quantity_g:.2f})",
                fallback_source,
            )
        return quantity, None, fallback_source

    def _midpoint(self, bound: SeedRecipeIngredientBound) -> float:
        return (bound.min_quantity_g + bound.max_quantity_g) / 2.0

    def _find_ingredient(self, ingredient_id: str, ingredients: List[Ingredient]) -> Ingredient:
        for ingredient in ingredients:
            if ingredient.id == ingredient_id:
                return ingredient
        raise ValueError(f"Ingredient {ingredient_id} not found in request")


def _is_finite(value: float) -> bool:
    import math

    return not (math.isnan(value) or math.isinf(value))


def _sanitize_qty(value: float | None, *, positive_only: bool = False) -> float | None:
    """Return *value* if it is a finite, usable quantity; otherwise ``None``."""
    if value is None or not _is_finite(value):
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


__all__ = [
    "SeedRecipeDecision",
    "SeedRecipeIngredientBound",
    "SeedRecipeMetadata",
    "SeedRecipeRequest",
    "SeedRecipeResult",
    "SeedRecipeService",
]
