"""Fitness evaluation for recipe optimization"""

from typing import List, Optional

from src.models import MandatoryIngredient, OptimizationCriteria, Recipe, RecipeScore
from src.nutritional_analysis import NutritionalProfileCalculator

from ..logger.logger import get_logger
from .desirability import (
    CompositeDesirability,
    MaximizeDesirability,
    MinimizeDesirability,
    RangeDesirability,
    TargetDesirability,
)

logger = get_logger(__name__)


class FitnessEvaluator:
    """
    Evaluates recipe fitness based on multi-objective criteria.
    Uses desirability functions to balance trade-offs.
    """

    def __init__(
        self,
        criteria: OptimizationCriteria,
        nutritional_calculator: Optional[NutritionalProfileCalculator] = None,
    ):
        """
        Initialize fitness evaluator.

        Args:
            criteria: Optimization criteria to evaluate against
            nutritional_calculator: Calculator for nutritional analysis
        """
        self.criteria = criteria
        self.nutritional_calculator = (
            nutritional_calculator or NutritionalProfileCalculator()
        )

        # Build desirability functions
        self._build_desirability_functions()

    @staticmethod
    def _range(
        min_value: float | None,
        max_value: float | None,
        soft_margin: float,
    ) -> "RangeDesirability | None":
        """Build a RangeDesirability, returning None when the range is degenerate.

        When both bounds are set but equal (or inverted), drop the tighter bound
        so the remaining single-sided constraint is still useful.
        """
        if min_value is not None and max_value is not None:
            if min_value > max_value:
                min_value, max_value = max_value, min_value
            if min_value == max_value:
                max_value = None  # keep only the min bound
        return RangeDesirability(
            min_value=min_value, max_value=max_value, soft_margin=soft_margin
        )

    def _build_desirability_functions(self):
        """Build desirability functions from criteria"""
        nutrition_funcs = {}
        cost_funcs = {}

        # Nutritional desirability functions
        if self.criteria.nutritional_targets:
            targets = self.criteria.nutritional_targets

            # Protein
            if targets.min_protein_g is not None or targets.max_protein_g is not None:
                nutrition_funcs["protein"] = (
                    self._range(targets.min_protein_g, targets.max_protein_g, 0.15),
                    1.5,
                )

            # Fat
            if targets.min_fat_g is not None or targets.max_fat_g is not None:
                nutrition_funcs["fat"] = (
                    self._range(targets.min_fat_g, targets.max_fat_g, 0.15),
                    1.0,
                )

            # Carbohydrates
            if (
                targets.min_carbohydrate_g is not None
                or targets.max_carbohydrate_g is not None
            ):
                nutrition_funcs["carbohydrate"] = (
                    self._range(targets.min_carbohydrate_g, targets.max_carbohydrate_g, 0.15),
                    1.0,
                )

            # Fiber
            if targets.min_fiber_g is not None or targets.max_fiber_g is not None:
                nutrition_funcs["fiber"] = (
                    self._range(targets.min_fiber_g, targets.max_fiber_g, 0.15),
                    1.2,
                )

            # Water content
            if targets.min_water_g is not None or targets.max_water_g is not None:
                nutrition_funcs["water"] = (
                    self._range(targets.min_water_g, targets.max_water_g, 0.1),
                    1.0,
                )

            # Energy/Calories
            if (
                targets.min_energy_kcal is not None
                or targets.max_energy_kcal is not None
            ):
                nutrition_funcs["energy"] = (
                    self._range(targets.min_energy_kcal, targets.max_energy_kcal, 0.1),
                    1.0,
                )

            # Micronutrients (maximize)
            if targets.min_calcium_mg:
                nutrition_funcs["calcium"] = (
                    MaximizeDesirability(
                        target=targets.min_calcium_mg * 1.5,  # Exceed minimum
                        acceptable=targets.min_calcium_mg,
                        scale=1.5,
                    ),
                    0.8,
                )

            if targets.min_iron_mg:
                nutrition_funcs["iron"] = (
                    MaximizeDesirability(
                        target=targets.min_iron_mg * 1.5,
                        acceptable=targets.min_iron_mg,
                        scale=1.5,
                    ),
                    0.8,
                )

            if targets.min_vitamin_a_iu:
                nutrition_funcs["vitamin_a"] = (
                    MaximizeDesirability(
                        target=targets.min_vitamin_a_iu * 1.5,
                        acceptable=targets.min_vitamin_a_iu,
                        scale=1.5,
                    ),
                    0.8,
                )

            if targets.min_vitamin_c_mg:
                nutrition_funcs["vitamin_c"] = (
                    MaximizeDesirability(
                        target=targets.min_vitamin_c_mg * 1.5,
                        acceptable=targets.min_vitamin_c_mg,
                        scale=1.5,
                    ),
                    0.8,
                )

        # Cost desirability functions
        if self.criteria.cost_constraints:
            cost = self.criteria.cost_constraints

            if cost.target_cost_per_kg is not None:
                # Target specific cost - use absolute error approach
                # Desirability decreases linearly with absolute deviation from target
                # More sensitive to cost variations than Gaussian approach
                target = cost.target_cost_per_kg
                # Define acceptable range: ±50% of target (more generous than before)
                tolerance = target * 0.5

                cost_funcs["cost_per_kg"] = (
                    TargetDesirability(
                        target=target,
                        tolerance=tolerance,
                        scale=1.0,  # Linear decay (was 2.0 for Gaussian)
                    ),
                    cost.cost_weight,
                )
            elif cost.max_cost_per_kg is not None:
                # Minimize cost under maximum
                # Use linear desirability: 1.0 at $0, 0.0 at max_cost
                # This makes the algorithm more sensitive to any cost reduction
                max_cost = cost.max_cost_per_kg
                target = max_cost * 0.5  # Target 50% of max for good desirability
                tolerance = max_cost * 0.5  # Tolerance covers the full range

                cost_funcs["cost_per_kg"] = (
                    MinimizeDesirability(
                        target=target,
                        acceptable=max_cost,
                        scale=1.0,  # Linear instead of quadratic
                    ),
                    cost.cost_weight,
                )

        # Create composite desirability
        self.nutrition_desirability = (
            CompositeDesirability(nutrition_funcs) if nutrition_funcs else None
        )
        self.cost_desirability = (
            CompositeDesirability(cost_funcs) if cost_funcs else None
        )
        
        # Log configured desirability functions
        if self.nutrition_desirability:
            logger.info(
                f"Nutrition desirability configured with {len(nutrition_funcs)} objectives: {list(nutrition_funcs.keys())}"
            )
        if self.cost_desirability:
            logger.info(
                f"Cost desirability configured with {len(cost_funcs)} objectives: {list(cost_funcs.keys())}"
            )

    def evaluate(self, recipe: Recipe) -> RecipeScore:
        """
        Evaluate fitness of a recipe.

        Args:
            recipe: Recipe to evaluate

        Returns:
            RecipeScore with detailed scoring breakdown
        """
        # Check hard constraints first
        violations = self._check_constraints(recipe)
        constraints_met = len(violations) == 0

        # Calculate nutritional profile
        nutrition = self.nutritional_calculator.calculate_recipe_nutrition(recipe)

        # Evaluate nutrition desirability
        nutrition_score = 0.0
        nutrition_details = {}

        if (
            self.nutrition_desirability
            and self.criteria.objectives.nutrition_weight > 0
        ):
            # Use actual water content from nutritional profile
            # Water content is already calculated by aggregating from all ingredients
            all_nutrition_values = {
                "protein": nutrition.macronutrients.protein_g,
                "fat": nutrition.macronutrients.fat_g,
                "carbohydrate": nutrition.macronutrients.carbohydrate_g,
                "fiber": nutrition.macronutrients.fiber_g,
                "water": nutrition.macronutrients.water_g,  # Use actual water content
                "energy": nutrition.macronutrients.energy_kcal,
                "calcium": nutrition.micronutrients.calcium_mg,
                "iron": nutrition.micronutrients.iron_mg,
                "vitamin_a": nutrition.micronutrients.vitamin_a_iu,
                "vitamin_c": nutrition.micronutrients.vitamin_c_mg,
            }

            # CRITICAL: Ensure ALL desirability functions get values
            # Iterate through function keys instead of filtering values
            # This prevents missing desirability scores in the output
            nutrition_values = {}
            for nutrient_name in self.nutrition_desirability.functions.keys():
                if nutrient_name in all_nutrition_values:
                    nutrition_values[nutrient_name] = all_nutrition_values[nutrient_name]
                else:
                    # If somehow a nutrient is missing, default to 0.0
                    logger.warning(
                        f"Nutrient '{nutrient_name}' defined in desirability functions but not found in calculated nutrition. Defaulting to 0.0"
                    )
                    nutrition_values[nutrient_name] = 0.0

            logger.info(
                f"Evaluating nutrition desirability with {len(nutrition_values)} nutrients: {list(nutrition_values.keys())}"
            )

            if nutrition_values:
                nutrition_score, nutrition_details = (
                    self.nutrition_desirability.calculate(nutrition_values)
                )
                logger.info(
                    f"Nutrition score: {nutrition_score:.4f}, details: {nutrition_details}"
                )

        # Evaluate cost desirability
        cost_score = 0.0
        cost_details = {}

        if self.cost_desirability and self.criteria.objectives.cost_weight > 0:
            cost_per_kg = recipe.get_cost_per_100g() * 10.0
            cost_values = {"cost_per_kg": cost_per_kg}

            cost_score, cost_details_dict = self.cost_desirability.calculate(
                cost_values
            )
            cost_details = {
                "cost_per_kg": cost_per_kg,
                "cost_per_100g": recipe.get_cost_per_100g(),
                "total_cost": recipe.get_total_cost(),
                "desirability": cost_details_dict,
            }

        # Placeholder for flavor (future implementation)
        flavor_score = 0.0

        # Calculate weighted overall fitness
        objectives = self.criteria.objectives
        total_weight = (
            objectives.nutrition_weight
            + objectives.cost_weight
            + objectives.flavor_weight
        )

        if total_weight == 0:
            overall_fitness = 0.0
        else:
            overall_fitness = (
                nutrition_score * objectives.nutrition_weight
                + cost_score * objectives.cost_weight
                + flavor_score * objectives.flavor_weight
            ) / total_weight

        # Apply constraint penalty
        constraint_penalty = 0.0
        if not constraints_met:
            # Severe penalty for constraint violations - set fitness to near zero
            # This ensures recipes with violations are heavily penalized
            constraint_penalty = 0.95  # 95% penalty
            overall_fitness *= 1.0 - constraint_penalty

        # Safety check: ensure nutrition_details has values for all defined functions
        if self.nutrition_desirability and not nutrition_details:
            logger.warning(
                f"nutrition_details is empty but desirability functions are defined. "
                f"Expected {len(self.nutrition_desirability.functions)} nutrients."
            )

        return RecipeScore(
            overall_fitness=overall_fitness,
            nutrition_score=nutrition_score,
            cost_score=cost_score,
            flavor_score=flavor_score,
            constraint_penalty=constraint_penalty,
            nutrition_details=nutrition_details,
            cost_details=cost_details,
            constraints_met=constraints_met,
            violations=violations,
        )

    def _check_constraints(self, recipe: Recipe) -> List[str]:
        """
        Check if recipe meets hard constraints.

        Args:
            recipe: Recipe to check

        Returns:
            List of constraint violation messages
        """
        violations = []
        constraints = self.criteria.ingredient_constraints

        # Check ingredient count
        num_ingredients = len(recipe.ingredients)
        if num_ingredients < constraints.min_ingredients:
            violations.append(
                f"Too few ingredients: {num_ingredients} < {constraints.min_ingredients}"
            )
        if num_ingredients > constraints.max_ingredients:
            violations.append(
                f"Too many ingredients: {num_ingredients} > {constraints.max_ingredients}"
            )

        # Check mandatory ingredients
        # Normalize IDs: dehydrated ingredients have an "__dehydrated" suffix appended
        # by the Dehydration unit operation.  Strip it so mandatory/forbidden ID checks
        # work correctly regardless of whether the recipe is raw or dehydrated.
        _DEHYDRATED_SUFFIX = "__dehydrated"

        def _base_id(ingredient_id: str) -> str:
            if ingredient_id.endswith(_DEHYDRATED_SUFFIX):
                return ingredient_id[: -len(_DEHYDRATED_SUFFIX)]
            return ingredient_id

        recipe_ingredient_ids = {_base_id(ri.ingredient.id) for ri in recipe.ingredients}

        # Extract mandatory IDs (handles both str and MandatoryIngredient)
        mandatory_ids = []
        mandatory_qty_constraints = {}
        for item in constraints.mandatory_ingredient_ids:
            if isinstance(item, str):
                mandatory_ids.append(item)
            elif isinstance(item, MandatoryIngredient):
                mandatory_ids.append(item.ingredient_id)
                mandatory_qty_constraints[item.ingredient_id] = (
                    item.min_quantity_g,
                    item.max_quantity_g,
                )

        for mandatory_id in mandatory_ids:
            if mandatory_id not in recipe_ingredient_ids:
                violations.append(f"Missing mandatory ingredient: {mandatory_id}")

        # Check mandatory ingredient quantities
        for ri in recipe.ingredients:
            if _base_id(ri.ingredient.id) in mandatory_qty_constraints:
                min_qty, max_qty = mandatory_qty_constraints[_base_id(ri.ingredient.id)]
                if min_qty is not None and ri.quantity_g < min_qty:
                    violations.append(
                        f"Mandatory ingredient {ri.ingredient.name} quantity too low: "
                        f"{ri.quantity_g:.1f}g < {min_qty}g"
                    )
                if max_qty is not None and ri.quantity_g > max_qty:
                    violations.append(
                        f"Mandatory ingredient {ri.ingredient.name} quantity too high: "
                        f"{ri.quantity_g:.1f}g > {max_qty}g"
                    )

        # Check forbidden ingredients (recipe_ingredient_ids already normalized)
        for forbidden_id in constraints.forbidden_ingredient_ids:
            if forbidden_id in recipe_ingredient_ids:
                violations.append(f"Contains forbidden ingredient: {forbidden_id}")

        # Check allowed categories
        if constraints.allowed_categories:
            for ri in recipe.ingredients:
                if ri.ingredient.category not in constraints.allowed_categories:
                    violations.append(
                        f"Ingredient {ri.ingredient.name} not in allowed categories"
                    )

        # Check ingredient quantities
        for ri in recipe.ingredients:
            if ri.quantity_g < constraints.min_quantity_g:
                violations.append(
                    f"Ingredient {ri.ingredient.name} quantity too low: "
                    f"{ri.quantity_g}g < {constraints.min_quantity_g}g"
                )
            if ri.quantity_g > constraints.max_quantity_g:
                violations.append(
                    f"Ingredient {ri.ingredient.name} quantity too high: "
                    f"{ri.quantity_g}g > {constraints.max_quantity_g}g"
                )

        # Hard checks for macronutrient ranges (per 100g)
        targets = self.criteria.nutritional_targets
        if targets is not None:
            nutrition = self.nutritional_calculator.calculate_recipe_nutrition(recipe)
            macro = nutrition.macronutrients
            macro_checks = [
                ("protein", macro.protein_g, targets.min_protein_g, targets.max_protein_g, "g"),
                ("fat", macro.fat_g, targets.min_fat_g, targets.max_fat_g, "g"),
                ("carbohydrate", macro.carbohydrate_g, targets.min_carbohydrate_g, targets.max_carbohydrate_g, "g"),
                ("fiber", macro.fiber_g, targets.min_fiber_g, targets.max_fiber_g, "g"),
                ("water", macro.water_g, targets.min_water_g, targets.max_water_g, "g"),
                ("energy", macro.energy_kcal, targets.min_energy_kcal, targets.max_energy_kcal, "kcal"),
            ]
            for name, value, min_v, max_v, unit in macro_checks:
                if min_v is not None and value < min_v:
                    violations.append(
                        f"{name.title()} too low: {value:.1f}{unit} < {min_v}{unit}"
                    )
                if max_v is not None and value > max_v:
                    violations.append(
                        f"{name.title()} too high: {value:.1f}{unit} > {max_v}{unit}"
                    )

        return violations

    def evaluate_population(self, recipes: List[Recipe]) -> List[RecipeScore]:
        """
        Evaluate fitness for multiple recipes.

        Args:
            recipes: List of recipes to evaluate

        Returns:
            List of RecipeScore objects
        """
        return [self.evaluate(recipe) for recipe in recipes]
