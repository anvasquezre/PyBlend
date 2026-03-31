"""Nutritional profile calculator for recipes"""

from typing import Any, Dict, List

from src.models import MacroNutrients, MicroNutrients, NutritionalProfile, Recipe

from .base import NutritionalAnalyzer


class NutritionalProfileCalculator(NutritionalAnalyzer):
    """
    Concrete implementation of nutritional analysis.
    Calculates nutritional profiles by aggregating ingredient data.
    """

    def __init__(self, serving_size_g: float = 100.0):
        """
        Initialize the calculator.

        Args:
            serving_size_g: Default serving size in grams (default: 100g)
        """
        self.serving_size_g = serving_size_g

    def calculate_macronutrients(self, recipe: Recipe) -> MacroNutrients:
        """
        Calculate total macronutrients and normalize to per 100g.

        Args:
            recipe: Recipe containing ingredients and quantities

        Returns:
            MacroNutrients: Macronutrient data per 100g of recipe
        """
        total_weight_g = recipe.get_total_weight_g()

        # Aggregate total macronutrients
        total_protein_g = sum(ri.get_scaled_protein() for ri in recipe.ingredients)
        total_fat_g = sum(ri.get_scaled_fat() for ri in recipe.ingredients)
        total_carbs_g = sum(ri.get_scaled_carbohydrate() for ri in recipe.ingredients)
        total_fiber_g = sum(ri.get_scaled_fiber() for ri in recipe.ingredients)
        total_energy_kcal = sum(ri.get_scaled_energy() for ri in recipe.ingredients)

        # Calculate water content
        total_water_g = 0.0
        for ri in recipe.ingredients:
            scaling = ri.quantity_g / 100.0
            water_content = ri.ingredient.nutritional_profile.macronutrients.water_g
            total_water_g += water_content * scaling

        # Normalize to per 100g
        scaling_factor = 100.0 / total_weight_g if total_weight_g > 0 else 0.0

        return MacroNutrients(
            protein_g=total_protein_g * scaling_factor,
            fat_g=total_fat_g * scaling_factor,
            carbohydrate_g=total_carbs_g * scaling_factor,
            fiber_g=total_fiber_g * scaling_factor,
            energy_kcal=total_energy_kcal * scaling_factor,
            water_g=total_water_g * scaling_factor,
        )

    def calculate_micronutrients(self, recipe: Recipe) -> MicroNutrients:
        """
        Calculate total micronutrients and normalize to per 100g.

        Args:
            recipe: Recipe containing ingredients and quantities

        Returns:
            MicroNutrients: Micronutrient data per 100g of recipe
        """
        total_weight_g = recipe.get_total_weight_g()

        # Aggregate total micronutrients
        total_calcium_mg = 0.0
        total_iron_mg = 0.0
        total_vitamin_a_iu = 0.0
        total_vitamin_c_mg = 0.0

        for ri in recipe.ingredients:
            scaling = ri.quantity_g / 100.0
            micronutrients = ri.ingredient.nutritional_profile.micronutrients

            total_calcium_mg += micronutrients.calcium_mg * scaling
            total_iron_mg += micronutrients.iron_mg * scaling
            total_vitamin_a_iu += micronutrients.vitamin_a_iu * scaling
            total_vitamin_c_mg += micronutrients.vitamin_c_mg * scaling

        # Normalize to per 100g
        scaling_factor = 100.0 / total_weight_g if total_weight_g > 0 else 0.0

        return MicroNutrients(
            calcium_mg=total_calcium_mg * scaling_factor,
            iron_mg=total_iron_mg * scaling_factor,
            vitamin_a_iu=total_vitamin_a_iu * scaling_factor,
            vitamin_c_mg=total_vitamin_c_mg * scaling_factor,
        )

    def calculate_recipe_nutrition(self, recipe: Recipe) -> NutritionalProfile:
        """
        Calculate complete nutritional profile for a recipe.

        Args:
            recipe: Recipe containing ingredients and quantities

        Returns:
            NutritionalProfile: Complete nutritional data per 100g of recipe
        """
        macronutrients = self.calculate_macronutrients(recipe)
        micronutrients = self.calculate_micronutrients(recipe)

        return NutritionalProfile(
            macronutrients=macronutrients,
            micronutrients=micronutrients,
        )

    def get_nutrition_summary(self, recipe: Recipe) -> Dict[str, Any]:
        """
        Generate a comprehensive nutrition summary.

        Args:
            recipe: Recipe containing ingredients and quantities

        Returns:
            Dict containing detailed nutritional information
        """
        nutrition = self.calculate_recipe_nutrition(recipe)
        total_weight = recipe.get_total_weight_g()

        # Calculate total values (for entire recipe)
        macros_per_100g = nutrition.macronutrients
        micros_per_100g = nutrition.micronutrients

        total_scaling = total_weight / 100.0

        return {
            "recipe_name": recipe.name,
            "total_weight_g": total_weight,
            "total_cost_usd": recipe.get_total_cost(),
            "cost_per_100g_usd": recipe.get_cost_per_100g(),
            # Per 100g values
            "per_100g": {
                "macronutrients": {
                    "protein_g": round(macros_per_100g.protein_g, 2),
                    "fat_g": round(macros_per_100g.fat_g, 2),
                    "carbohydrate_g": round(macros_per_100g.carbohydrate_g, 2),
                    "fiber_g": round(macros_per_100g.fiber_g, 2),
                    "energy_kcal": round(macros_per_100g.energy_kcal, 2),
                    "water_g": round(macros_per_100g.water_g, 2),
                },
                "micronutrients": {
                    "calcium_mg": round(micros_per_100g.calcium_mg, 2),
                    "iron_mg": round(micros_per_100g.iron_mg, 2),
                    "vitamin_a_iu": round(micros_per_100g.vitamin_a_iu, 2),
                    "vitamin_c_mg": round(micros_per_100g.vitamin_c_mg, 2),
                },
            },
            # Total values (entire recipe)
            "total": {
                "macronutrients": {
                    "protein_g": round(macros_per_100g.protein_g * total_scaling, 2),
                    "fat_g": round(macros_per_100g.fat_g * total_scaling, 2),
                    "carbohydrate_g": round(
                        macros_per_100g.carbohydrate_g * total_scaling, 2
                    ),
                    "fiber_g": round(macros_per_100g.fiber_g * total_scaling, 2),
                    "energy_kcal": round(
                        macros_per_100g.energy_kcal * total_scaling, 2
                    ),
                    "water_g": round(macros_per_100g.water_g * total_scaling, 2),
                },
                "micronutrients": {
                    "calcium_mg": round(micros_per_100g.calcium_mg * total_scaling, 2),
                    "iron_mg": round(micros_per_100g.iron_mg * total_scaling, 2),
                    "vitamin_a_iu": round(
                        micros_per_100g.vitamin_a_iu * total_scaling, 2
                    ),
                    "vitamin_c_mg": round(
                        micros_per_100g.vitamin_c_mg * total_scaling, 2
                    ),
                },
            },
            # Macronutrient distribution percentages
            "macronutrient_distribution": self._calculate_macro_distribution(
                macros_per_100g
            ),
            # Ingredient breakdown
            "ingredient_contributions": self._calculate_ingredient_contributions(
                recipe
            ),
        }

    def _calculate_macro_distribution(self, macros: MacroNutrients) -> Dict[str, float]:
        """Calculate percentage distribution of macronutrients by calories"""
        protein_kcal = macros.protein_g * 4  # 4 kcal per gram
        fat_kcal = macros.fat_g * 9  # 9 kcal per gram
        carbs_kcal = macros.carbohydrate_g * 4  # 4 kcal per gram

        total_kcal = protein_kcal + fat_kcal + carbs_kcal

        if total_kcal == 0:
            return {"protein_pct": 0.0, "fat_pct": 0.0, "carbohydrate_pct": 0.0}

        return {
            "protein_pct": round((protein_kcal / total_kcal) * 100, 1),
            "fat_pct": round((fat_kcal / total_kcal) * 100, 1),
            "carbohydrate_pct": round((carbs_kcal / total_kcal) * 100, 1),
        }

    def _calculate_ingredient_contributions(
        self, recipe: Recipe
    ) -> List[Dict[str, Any]]:
        """Calculate each ingredient's contribution to the recipe"""
        total_weight = recipe.get_total_weight_g()
        contributions = []

        for ri in recipe.ingredients:
            weight_pct = (ri.quantity_g / total_weight * 100) if total_weight > 0 else 0

            scaling = ri.quantity_g / 100.0
            micros = ri.ingredient.nutritional_profile.micronutrients

            macro_contrib = {
                "protein_g": round(ri.get_scaled_protein(), 2),
                "fat_g": round(ri.get_scaled_fat(), 2),
                "carbohydrate_g": round(ri.get_scaled_carbohydrate(), 2),
                "fiber_g": round(ri.get_scaled_fiber(), 2),
                "water_g": round(ri.get_scaled_water(), 2),
                "energy_kcal": round(ri.get_scaled_energy(), 2),
            }

            micro_contrib = {
                "calcium_mg": round(micros.calcium_mg * scaling, 2),
                "iron_mg": round(micros.iron_mg * scaling, 2),
                "vitamin_a_iu": round(micros.vitamin_a_iu * scaling, 2),
                "vitamin_c_mg": round(micros.vitamin_c_mg * scaling, 2),
            }

            contributions.append(
                {
                    "ingredient_name": ri.ingredient.name,
                    "quantity_g": ri.quantity_g,
                    "weight_percentage": round(weight_pct, 1),
                    "cost_usd": round(ri.get_cost(), 2),
                    "protein_g": macro_contrib["protein_g"],
                    "energy_kcal": macro_contrib["energy_kcal"],
                    "macronutrients": macro_contrib,
                    "micronutrients": micro_contrib,
                }
            )

        return contributions

    def compare_recipes(self, recipe1: Recipe, recipe2: Recipe) -> Dict[str, Any]:
        """
        Compare nutritional profiles of two recipes.

        Args:
            recipe1: First recipe to compare
            recipe2: Second recipe to compare

        Returns:
            Dict containing comparative analysis
        """
        nutrition1 = self.calculate_recipe_nutrition(recipe1)
        nutrition2 = self.calculate_recipe_nutrition(recipe2)

        def calculate_difference(val1: float, val2: float) -> Dict[str, float]:
            """Calculate absolute and percentage difference"""
            abs_diff = val2 - val1
            pct_diff = ((val2 - val1) / val1 * 100) if val1 != 0 else 0.0
            return {
                "recipe1": round(val1, 2),
                "recipe2": round(val2, 2),
                "difference": round(abs_diff, 2),
                "percent_change": round(pct_diff, 1),
            }

        macros1 = nutrition1.macronutrients
        macros2 = nutrition2.macronutrients
        micros1 = nutrition1.micronutrients
        micros2 = nutrition2.micronutrients

        return {
            "recipe1_name": recipe1.name,
            "recipe2_name": recipe2.name,
            "macronutrients_per_100g": {
                "protein_g": calculate_difference(macros1.protein_g, macros2.protein_g),
                "fat_g": calculate_difference(macros1.fat_g, macros2.fat_g),
                "carbohydrate_g": calculate_difference(
                    macros1.carbohydrate_g, macros2.carbohydrate_g
                ),
                "fiber_g": calculate_difference(macros1.fiber_g, macros2.fiber_g),
                "energy_kcal": calculate_difference(
                    macros1.energy_kcal, macros2.energy_kcal
                ),
            },
            "micronutrients_per_100g": {
                "calcium_mg": calculate_difference(
                    micros1.calcium_mg, micros2.calcium_mg
                ),
                "iron_mg": calculate_difference(micros1.iron_mg, micros2.iron_mg),
                "vitamin_a_iu": calculate_difference(
                    micros1.vitamin_a_iu, micros2.vitamin_a_iu
                ),
                "vitamin_c_mg": calculate_difference(
                    micros1.vitamin_c_mg, micros2.vitamin_c_mg
                ),
            },
            "cost_comparison": {
                "recipe1_total_usd": round(recipe1.get_total_cost(), 2),
                "recipe2_total_usd": round(recipe2.get_total_cost(), 2),
                "recipe1_per_100g_usd": round(recipe1.get_cost_per_100g(), 2),
                "recipe2_per_100g_usd": round(recipe2.get_cost_per_100g(), 2),
            },
        }

    def meets_dietary_requirements(
        self,
        recipe: Recipe,
        min_protein_g: float = 0,
        max_fat_g: float = float("inf"),
        max_carbs_g: float = float("inf"),
        max_calories_kcal: float = float("inf"),
    ) -> bool:
        """
        Check if recipe meets dietary requirements (per 100g).

        Args:
            recipe: Recipe to evaluate
            min_protein_g: Minimum protein requirement
            max_fat_g: Maximum fat allowance
            max_carbs_g: Maximum carbohydrate allowance
            max_calories_kcal: Maximum calorie allowance

        Returns:
            bool: True if recipe meets all requirements
        """
        macros = self.calculate_macronutrients(recipe)

        return (
            macros.protein_g >= min_protein_g
            and macros.fat_g <= max_fat_g
            and macros.carbohydrate_g <= max_carbs_g
            and macros.energy_kcal <= max_calories_kcal
        )

    def get_nutrient_density_score(self, recipe: Recipe) -> float:
        """
        Calculate a nutrient density score.
        Higher score = more nutrients per calorie.

        Args:
            recipe: Recipe to evaluate

        Returns:
            float: Nutrient density score
        """
        nutrition = self.calculate_recipe_nutrition(recipe)
        macros = nutrition.macronutrients
        micros = nutrition.micronutrients

        # Avoid division by zero
        if macros.energy_kcal == 0:
            return 0.0

        # Simple scoring: (protein + fiber + micronutrients) / calories
        # Normalize micronutrients to reasonable scale
        micro_score = (
            micros.calcium_mg / 100.0
            + micros.iron_mg * 10.0
            + micros.vitamin_a_iu / 1000.0
            + micros.vitamin_c_mg / 10.0
        )

        nutrient_score = macros.protein_g + macros.fiber_g + micro_score

        return round(nutrient_score / macros.energy_kcal * 100, 2)
        return round(nutrient_score / macros.energy_kcal * 100, 2)
