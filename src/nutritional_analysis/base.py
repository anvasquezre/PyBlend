"""Abstract base class for nutritional analysis operations"""

from abc import ABC, abstractmethod
from typing import Any, Dict

from src.models import MacroNutrients, MicroNutrients, NutritionalProfile, Recipe


class NutritionalAnalyzer(ABC):
    """
    Abstract base class for nutritional analysis.
    Defines the interface for computing nutritional profiles of recipes.
    """

    @abstractmethod
    def calculate_recipe_nutrition(self, recipe: Recipe) -> NutritionalProfile:
        """
        Calculate the complete nutritional profile for a recipe.

        Args:
            recipe: Recipe containing ingredients and quantities

        Returns:
            NutritionalProfile: Complete nutritional data per 100g of recipe
        """
        pass

    @abstractmethod
    def calculate_macronutrients(self, recipe: Recipe) -> MacroNutrients:
        """
        Calculate macronutrient content for a recipe.

        Args:
            recipe: Recipe containing ingredients and quantities

        Returns:
            MacroNutrients: Macronutrient data per 100g of recipe
        """
        pass

    @abstractmethod
    def calculate_micronutrients(self, recipe: Recipe) -> MicroNutrients:
        """
        Calculate micronutrient content for a recipe.

        Args:
            recipe: Recipe containing ingredients and quantities

        Returns:
            MicroNutrients: Micronutrient data per 100g of recipe
        """
        pass

    @abstractmethod
    def get_nutrition_summary(self, recipe: Recipe) -> Dict[str, Any]:
        """
        Generate a comprehensive nutrition summary for a recipe.

        Args:
            recipe: Recipe containing ingredients and quantities

        Returns:
            Dict containing total values, per-100g values, and percentages
        """
        pass

    @abstractmethod
    def compare_recipes(self, recipe1: Recipe, recipe2: Recipe) -> Dict[str, Any]:
        """
        Compare nutritional profiles of two recipes.

        Args:
            recipe1: First recipe to compare
            recipe2: Second recipe to compare

        Returns:
            Dict containing comparative analysis
        """
        pass

    @abstractmethod
    def meets_dietary_requirements(
        self,
        recipe: Recipe,
        min_protein_g: float = 0,
        max_fat_g: float = float("inf"),
        max_carbs_g: float = float("inf"),
        max_calories_kcal: float = float("inf"),
    ) -> bool:
        """
        Check if a recipe meets specific dietary requirements (per 100g).

        Args:
            recipe: Recipe to evaluate
            min_protein_g: Minimum protein requirement
            max_fat_g: Maximum fat allowance
            max_carbs_g: Maximum carbohydrate allowance
            max_calories_kcal: Maximum calorie allowance

        Returns:
            bool: True if recipe meets all requirements
        """
        pass
