"""LangChain-backed service for extracting OptimizationCriteria from a natural-language brief."""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, ConfigDict, Field

from src.core.settings import default_llm

from src.models import (
    CostConstraints,
    IngredientConstraints,
    NutritionalTargets,
    OptimizationCriteria,
    OptimizationObjectives,
)

_EXTRACTION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are a food-science assistant. Convert the user's culinary R&D brief "
                "into precise, quantitative optimization criteria for a dehydrated powdered blend. "
                "All nutritional targets are expressed per 100 g of finished powder. "
                "If the brief is silent on a value, leave the corresponding field at its default."
            ),
        ),
        ("human", "{brief}"),
    ]
)


class CriteriaExtractionInput(BaseModel):
    """LLM-extractable criteria schema.

    Kept flat to avoid exposing internal validators to the structured-output
    parser.  Converted to ``OptimizationCriteria`` by the service.
    """

    model_config = ConfigDict(frozen=True)

    nutritional_targets: NutritionalTargets = Field(
        default_factory=NutritionalTargets,
        description="Per-100g nutritional targets for the dehydrated blend.",
    )
    cost_constraints: CostConstraints = Field(
        default_factory=CostConstraints,
        description="Cost constraints for the recipe.",
    )
    objectives: OptimizationObjectives = Field(
        default_factory=OptimizationObjectives,
        description="Weights controlling how much each objective matters.",
    )
    min_ingredients: int = Field(
        default=5, ge=1, description="Minimum number of distinct ingredients."
    )
    max_ingredients: int = Field(
        default=8, ge=1, description="Maximum number of distinct ingredients."
    )
    min_quantity_g: float = Field(
        default=5.0, ge=0, description="Minimum quantity per ingredient in grams."
    )
    max_quantity_g: float = Field(
        default=200.0, gt=0, description="Maximum quantity per ingredient in grams."
    )
    target_recipe_weight_g: float = Field(
        default=100.0, gt=0, description="Target total recipe weight in grams."
    )
    target_moisture_percent: float = Field(
        default=5.0,
        ge=0,
        le=100,
        description="Target moisture percentage after dehydration (0–100).",
    )


class CriteriaExtractionResult(BaseModel):
    """Output returned by ``CriteriaExtractionService.extract``."""

    model_config = ConfigDict(frozen=True)

    criteria: OptimizationCriteria
    target_moisture_percent: float


class CriteriaExtractionService:
    """Extracts structured ``OptimizationCriteria`` from a free-text R&D brief.

    Parameters
    ----------
    llm:
        Any LangChain ``BaseChatModel`` that supports ``.with_structured_output``.
        Defaults to ``default_llm()`` (``gpt-4.1-mini`` via project settings).
    """

    def __init__(self, llm: BaseChatModel | None = None) -> None:
        resolved = llm if llm is not None else default_llm()
        self._chain = _EXTRACTION_PROMPT | resolved.with_structured_output(CriteriaExtractionInput)

    def extract(self, brief: str) -> CriteriaExtractionResult:
        """Run the LLM extraction chain and return typed criteria.

        Parameters
        ----------
        brief:
            Natural-language description of the desired product, e.g.
            ``"High-protein powdered smoothie base, vegan, max $12/100g."``.

        Returns
        -------
        CriteriaExtractionResult
            Parsed ``OptimizationCriteria`` together with ``target_moisture_percent``.
        """
        raw: CriteriaExtractionInput = self._chain.invoke({"brief": brief})
        criteria = _to_optimization_criteria(raw)
        return CriteriaExtractionResult(
            criteria=criteria,
            target_moisture_percent=raw.target_moisture_percent,
        )


def _to_optimization_criteria(raw: CriteriaExtractionInput) -> OptimizationCriteria:
    return OptimizationCriteria(
        nutritional_targets=raw.nutritional_targets,
        cost_constraints=raw.cost_constraints,
        objectives=raw.objectives,
        ingredient_constraints=IngredientConstraints(
            min_ingredients=raw.min_ingredients,
            max_ingredients=raw.max_ingredients,
            min_quantity_g=raw.min_quantity_g,
            max_quantity_g=raw.max_quantity_g,
        ),
        target_recipe_weight_g=raw.target_recipe_weight_g,
    )


__all__ = [
    "CriteriaExtractionInput",
    "CriteriaExtractionResult",
    "CriteriaExtractionService",
]
