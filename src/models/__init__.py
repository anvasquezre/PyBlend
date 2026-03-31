"""Data models for food science analysis"""

from .deepsearch import (
                         DeepSearchIngredientIdea,
                         DeepSearchRecipeIdea,
                         DeepSearchRequest,
                         DeepSearchResponse,
                         DeepSearchSource,
)
from .ingredient import (
                         FlavorProfile,
                         Ingredient,
                         MacroNutrients,
                         MicroNutrients,
                         NutritionalProfile,
                         ProcessConstraints,
)
from .optimization import (
                         CostConstraints,
                         FlavorTargets,
                         GeneticAlgorithmConfig,
                         IngredientConstraints,
                         MandatoryIngredient,
                         NutritionalTargets,
                         OptimizationCriteria,
                         OptimizationObjectives,
                         OptimizationResult,
                         RecipeScore,
)
from .recipe import Recipe, RecipeIngredient

__all__ = [
    "Ingredient",
    "NutritionalProfile",
    "FlavorProfile",
    "MacroNutrients",
    "MicroNutrients",
    "Recipe",
    "RecipeIngredient",
    "NutritionalTargets",
    "FlavorTargets",
    "CostConstraints",
    "IngredientConstraints",
    "MandatoryIngredient",
    "OptimizationObjectives",
    "OptimizationCriteria",
    "RecipeScore",
    "OptimizationResult",
    "GeneticAlgorithmConfig",
    "DeepSearchRequest",
    "DeepSearchResponse",
    "DeepSearchIngredientIdea",
    "DeepSearchRecipeIdea",
    "DeepSearchSource",
    "ProcessConstraints"
]
