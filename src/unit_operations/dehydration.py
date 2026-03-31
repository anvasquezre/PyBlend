"""Dehydration unit operation for recipes"""

from typing import Optional

from src.logger.logger import get_logger
from src.models.ingredient import (
    Ingredient,
    MacroNutrients,
    MicroNutrients,
    NutritionalProfile,
)
from src.models.recipe import Recipe, RecipeIngredient

LOGGER = get_logger(__name__)


class Dehydration:
    """
    Performs water-solid mass balances for recipe dehydration.
    
    This unit operation removes water from ingredients while preserving their
    solid content (proteins, fats, carbohydrates, minerals, etc.).
    """

    def __init__(self, target_moisture_percent: Optional[float] = None):
        """
        Initialize dehydration operation.
        
        Args:
            target_moisture_percent: Target moisture content as percentage of final weight.
                                     If None, removes all water (complete desiccation).
        """
        if target_moisture_percent is not None:
            if not (0 <= target_moisture_percent < 100):
                raise ValueError("Target moisture must be between 0 and 100 percent")
        self.target_moisture_percent = target_moisture_percent

    def _get_concentration_factor(
        self,
        solids_percent: float,
    ) -> tuple[float, float]:
        """Return final moisture percent and solids concentration factor."""
        if solids_percent <= 0:
            raise ValueError("Cannot dehydrate ingredient with zero solids content")

        final_moisture_percent = (
            self.target_moisture_percent if self.target_moisture_percent is not None else 0.0
        )
        final_moisture_percent = max(0.0, min(99.999, final_moisture_percent))
        final_solids_percent = 100.0 - final_moisture_percent
        concentration_factor = final_solids_percent / solids_percent
        return final_moisture_percent, concentration_factor

    def _calculate_dehydrated_macronutrients(
        self,
        original_macros: MacroNutrients,
        original_water_percent: float,
        solids_percent: float,
    ) -> MacroNutrients:
        """
        Calculate macronutrients for dehydrated ingredient.
        
        When water is removed, nutrient concentrations increase per 100g because
        the solids are now more concentrated in a smaller mass.
        
        Args:
            original_macros: Original macronutrient profile
            original_water_percent: Water content in original as % of 100g
            solids_percent: Solids content as % of original 100g
            
        Returns:
            New MacroNutrients with adjusted values
        """
        # Concentration factor keeps solids sum equal to (100 - target moisture)
        final_moisture_percent, concentration_factor = self._get_concentration_factor(
            solids_percent
        )
        
        return MacroNutrients(
            protein_g=original_macros.protein_g * concentration_factor,
            fat_g=original_macros.fat_g * concentration_factor,
            carbohydrate_g=original_macros.carbohydrate_g * concentration_factor,
            fiber_g=original_macros.fiber_g * concentration_factor,
            energy_kcal=original_macros.energy_kcal * concentration_factor,
            water_g=final_moisture_percent,
        )

    def _calculate_dehydrated_micronutrients(
        self,
        original_micros: MicroNutrients,
        solids_percent: float,
    ) -> MicroNutrients:
        """
        Calculate micronutrients for dehydrated ingredient.
        
        Micronutrients become more concentrated as water is removed.
        
        Args:
            original_micros: Original micronutrient profile
            solids_percent: Solids content as % of original 100g
            
        Returns:
            New MicroNutrients with adjusted values
        """
        _, concentration_factor = self._get_concentration_factor(solids_percent)
        
        return MicroNutrients(
            calcium_mg=original_micros.calcium_mg * concentration_factor,
            iron_mg=original_micros.iron_mg * concentration_factor,
            vitamin_a_iu=original_micros.vitamin_a_iu * concentration_factor,
            vitamin_c_mg=original_micros.vitamin_c_mg * concentration_factor,
        )

    def dehydrate_ingredient(
        self, recipe_ingredient: RecipeIngredient
    ) -> RecipeIngredient:
        """
        Dehydrate a single ingredient using water-solid mass balance.
        
        Creates a new Ingredient with adjusted nutritional profile reflecting
        the concentration of nutrients after water removal.
        
        Mass balance equation:
        - Initial: weight_total = weight_water + weight_solids
        - Final: weight_total_dehydrated = weight_water_remaining + weight_solids
        - Since solids don't change: weight_solids = weight_total_dehydrated - weight_water_remaining
        
        Args:
            recipe_ingredient: The ingredient to dehydrate
            
        Returns:
            A new RecipeIngredient with dehydrated Ingredient and quantity
        """
        ingredient = recipe_ingredient.ingredient
        original_quantity_g = recipe_ingredient.quantity_g
        
        # Get water content per 100g
        water_per_100g = ingredient.nutritional_profile.macronutrients.water_g
        solids_per_100g = 100.0 - water_per_100g
        if solids_per_100g <= 0:
            LOGGER.error(
                "Cannot dehydrate ingredient with zero solids: %s (%s) water_g=%.2f",
                ingredient.name,
                ingredient.id,
                water_per_100g,
            )
            raise ValueError(
                "Cannot dehydrate ingredient with zero solids content: "
                f"{ingredient.name} ({ingredient.id}) water_g={water_per_100g:.2f}"
            )
        
        # Calculate absolute water content in original quantity
        water_in_original_g = (original_quantity_g / 100.0) * water_per_100g
        
        # Calculate solid content (protein, fat, carbs, fiber, minerals, etc.)
        solids_in_original_g = original_quantity_g - water_in_original_g
        
        # Calculate final quantity based on target moisture
        if self.target_moisture_percent is None:
            # Complete dehydration - remove all water
            dehydrated_quantity_g = solids_in_original_g
        else:
            # Partial dehydration to target moisture level
            # If moisture % is M, then: moisture_weight / total_weight = M / 100
            # We keep solids constant, so: solids / total = (100 - M) / 100
            # Therefore: total = solids / ((100 - M) / 100) = solids * 100 / (100 - M)
            dehydrated_quantity_g = (
                solids_in_original_g * 100.0 / (100.0 - self.target_moisture_percent)
            )

        # Calculate adjusted nutritional profiles for the dehydrated ingredient
        dehydrated_macros = self._calculate_dehydrated_macronutrients(
            ingredient.nutritional_profile.macronutrients,
            water_per_100g,
            solids_per_100g,
        )
        
        dehydrated_micros = self._calculate_dehydrated_micronutrients(
            ingredient.nutritional_profile.micronutrients,
            solids_per_100g,
        )

        # Scale cost per kg based on concentration
        # The cost of the solids remains the same, but they're now concentrated in less weight
        # concentration_factor = final solids percent / original solids percent
        _, concentration_factor = self._get_concentration_factor(solids_per_100g)
        dehydrated_cost_per_kg_usd = ingredient.cost_per_kg_usd * concentration_factor

        # Create new Ingredient with dehydrated nutritional profile and adjusted cost
        dehydrated_ingredient = Ingredient(
            id=f"{ingredient.id}__dehydrated",
            name=f"{ingredient.name} (Dehydrated)",
            category=ingredient.category,
            nutritional_profile=NutritionalProfile(
                macronutrients=dehydrated_macros,
                micronutrients=dehydrated_micros,
            ),
            flavor_profile=ingredient.flavor_profile,
            cost_per_kg_usd=dehydrated_cost_per_kg_usd,
        )

        # Create new recipe ingredient with dehydrated ingredient and quantity
        return RecipeIngredient(
            ingredient=dehydrated_ingredient,
            quantity_g=dehydrated_quantity_g
        )

    def dehydrate_recipe(self, recipe: Recipe) -> Recipe:
        """
        Dehydrate all ingredients in a recipe using mass balances.
        
        Args:
            recipe: The recipe to dehydrate
            
        Returns:
            A new Recipe with dehydrated ingredients
        """
        dehydrated_ingredients = [
            self.dehydrate_ingredient(ri) for ri in recipe.ingredients
        ]
        
        return Recipe(
            name=f"{recipe.name} (Dehydrated)",
            ingredients=dehydrated_ingredients,
            description=f"{recipe.description} [Dehydrated]" if recipe.description else "Dehydrated recipe"
        )

    def get_dehydration_summary(
        self, original_recipe: Recipe, dehydrated_recipe: Recipe
    ) -> dict:
        """
        Get summary statistics of the dehydration process.
        
        Args:
            original_recipe: The original recipe before dehydration
            dehydrated_recipe: The recipe after dehydration
            
        Returns:
            Dictionary with dehydration metrics
        """
        original_weight = original_recipe.get_total_weight_g()
        dehydrated_weight = dehydrated_recipe.get_total_weight_g()
        water_removed = original_weight - dehydrated_weight
        
        # Calculate water removed per ingredient
        ingredient_details = []
        for orig_ri, dehyd_ri in zip(
            original_recipe.ingredients, dehydrated_recipe.ingredients
        ):
            water_content = (
                (orig_ri.quantity_g / 100.0)
                * orig_ri.ingredient.nutritional_profile.macronutrients.water_g
            )
            ingredient_details.append({
                "ingredient": orig_ri.ingredient.name,
                "original_weight_g": orig_ri.quantity_g,
                "dehydrated_weight_g": dehyd_ri.quantity_g,
                "water_removed_g": water_content,
                "weight_reduction_percent": (
                    (orig_ri.quantity_g - dehyd_ri.quantity_g) / orig_ri.quantity_g * 100
                ),
            })
        
        return {
            "original_total_weight_g": original_weight,
            "dehydrated_total_weight_g": dehydrated_weight,
            "total_water_removed_g": water_removed,
            "weight_reduction_percent": (water_removed / original_weight * 100) if original_weight > 0 else 0,
            "original_total_cost_usd": original_recipe.get_total_cost(),
            "dehydrated_total_cost_usd": dehydrated_recipe.get_total_cost(),
            "target_moisture_percent": self.target_moisture_percent,
            "ingredient_details": ingredient_details,
        }
