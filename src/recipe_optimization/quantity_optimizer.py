"""
Numerical optimization for ingredient quantities.
Uses differential_evolution (global) followed by L-BFGS-B polishing.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import Bounds, differential_evolution, minimize  # Bounds kept for L-BFGS-B polish

from src.models import (
    Ingredient,
    MandatoryIngredient,
    OptimizationCriteria,
    Recipe,
    RecipeIngredient,
)


class QuantityOptimizer:
    """
    Optimizes ingredient quantities using numerical optimization.
    Given a fixed set of ingredients, finds the optimal quantities.
    """

    def __init__(self, criteria: OptimizationCriteria):
        """
        Initialize quantity optimizer.

        Args:
            criteria: Optimization criteria including constraints and objectives
        """
        self.criteria = criteria

    def optimize_quantities(
        self,
        ingredients: List[Ingredient],
        fitness_evaluator,
        initial_quantities: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, float]:
        """
        Find optimal quantities for a given set of ingredients.

        Args:
            ingredients: List of ingredients to optimize quantities for
            fitness_evaluator: Fitness evaluator to use for objective function
            initial_quantities: Initial guess for quantities (optional)

        Returns:
            Tuple of (optimal_quantities, fitness_score)
        """
        constraints = self.criteria.ingredient_constraints

        min_positive = self._min_positive_quantity()

        # Get mandatory ingredient constraints
        mandatory_qty_constraints = self._get_mandatory_constraints(ingredients)

        # Set up bounds for each ingredient
        bounds_list = []
        for ing in ingredients:
            if ing.id in mandatory_qty_constraints:
                min_qty, max_qty = mandatory_qty_constraints[ing.id]
                lower = min_qty if min_qty is not None else constraints.min_quantity_g
                upper = max_qty if max_qty is not None else constraints.max_quantity_g
            else:
                lower = constraints.min_quantity_g
                upper = constraints.max_quantity_g
            lower, upper = self._normalize_bounds(lower, upper, min_positive)
            bounds_list.append((lower, upper))

        bounds = Bounds(lb=[b[0] for b in bounds_list], ub=[b[1] for b in bounds_list])

        # Initial guess
        if initial_quantities is None:
            # Start with midpoint of each bound
            initial_quantities = np.array([(b[0] + b[1]) / 2 for b in bounds_list])

        # Objective function: negative fitness (we minimise)
        def objective(quantities: np.ndarray) -> float:
            recipe = self._create_recipe(ingredients, quantities)
            score = fitness_evaluator.evaluate(recipe)
            return -score.overall_fitness

        # --- Phase 1: global search with Differential Evolution ---
        # population-based, gradient-free; handles flat tops and kinks well.
        de_result = differential_evolution(
            objective,
            bounds=bounds_list,
            maxiter=500,
            tol=1e-7,
            seed=42,
            popsize=15,
            mutation=(0.5, 1.5),
            recombination=0.7,
            polish=False,   # we run our own polish step below
            init="latinhypercube",
        )

        de_best = de_result.x
        de_fitness = -de_result.fun

        # --- Phase 2: L-BFGS-B polish from the DE winner ---
        polish_result = minimize(
            objective,
            de_best,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 500, "ftol": 1e-9},
        )

        if polish_result.fun <= de_result.fun:
            optimal_quantities = polish_result.x
            optimal_fitness = -polish_result.fun
        else:
            optimal_quantities = de_best
            optimal_fitness = de_fitness

        return optimal_quantities, optimal_fitness

    def optimize_recipe(
        self, recipe: Recipe, fitness_evaluator
    ) -> Tuple[Recipe, float]:
        """
        Optimize quantities for an existing recipe.

        Args:
            recipe: Recipe to optimize
            fitness_evaluator: Fitness evaluator

        Returns:
            Tuple of (optimized_recipe, fitness_score)
        """
        ingredients = [ri.ingredient for ri in recipe.ingredients]
        initial_quantities = np.array([ri.quantity_g for ri in recipe.ingredients])

        optimal_quantities, optimal_fitness = self.optimize_quantities(
            ingredients, fitness_evaluator, initial_quantities
        )

        # Create optimized recipe
        optimized_recipe = self._create_recipe(ingredients, optimal_quantities)

        return optimized_recipe, optimal_fitness

    def _create_recipe(
        self, ingredients: List[Ingredient], quantities: np.ndarray
    ) -> Recipe:
        """Create a Recipe object from ingredients and quantities."""
        min_positive = self._min_positive_quantity()
        recipe_ingredients = [
            RecipeIngredient(
                ingredient=ing, quantity_g=max(float(qty), min_positive)
            )
            for ing, qty in zip(ingredients, quantities)
        ]
        return Recipe(name="Optimized", ingredients=recipe_ingredients)

    @staticmethod
    def _min_positive_quantity() -> float:
        return 1e-6

    @staticmethod
    def _normalize_bounds(
        lower: float, upper: float, min_positive: float
    ) -> Tuple[float, float]:
        lower = max(lower, min_positive)
        upper = max(upper, lower)
        return lower, upper

    def _get_mandatory_constraints(
        self, ingredients: List[Ingredient]
    ) -> Dict[str, Tuple[Optional[float], Optional[float]]]:
        """
        Extract mandatory ingredient quantity constraints.

        Returns:
            Dict mapping ingredient_id to (min_qty, max_qty) tuple
        """
        constraints = self.criteria.ingredient_constraints
        mandatory_qty_constraints = {}

        for item in constraints.mandatory_ingredient_ids:
            if isinstance(item, MandatoryIngredient):
                mandatory_qty_constraints[item.ingredient_id] = (
                    item.min_quantity_g,
                    item.max_quantity_g,
                )

        return mandatory_qty_constraints


class HybridOptimizer:
    """
    Hybrid optimizer combining genetic algorithm with numerical optimization.
    GA explores ingredient combinations, numerical optimization fine-tunes quantities.
    """

    def __init__(
        self,
        criteria: OptimizationCriteria,
        use_quantity_optimization: bool = True,
    ):
        """
        Initialize hybrid optimizer.

        Args:
            criteria: Optimization criteria
            use_quantity_optimization: Whether to use numerical optimization for quantities
        """
        self.criteria = criteria
        self.use_quantity_optimization = use_quantity_optimization
        self.quantity_optimizer = QuantityOptimizer(criteria)

    def optimize_population(
        self, population: List[Recipe], fitness_evaluator
    ) -> List[Tuple[Recipe, float]]:
        """
        Optimize quantities for all recipes in a population.

        Args:
            population: List of recipes
            fitness_evaluator: Fitness evaluator

        Returns:
            List of (optimized_recipe, fitness) tuples
        """
        if not self.use_quantity_optimization:
            # Return original recipes with their fitness
            return [
                (recipe, fitness_evaluator.evaluate(recipe).overall_fitness)
                for recipe in population
            ]

        optimized = []
        for recipe in population:
            opt_recipe, fitness = self.quantity_optimizer.optimize_recipe(
                recipe, fitness_evaluator
            )
            optimized.append((opt_recipe, fitness))

        return optimized

    def optimize_best_recipes(
        self, recipes: List[Recipe], fitness_evaluator, top_n: int = 5
    ) -> List[Tuple[Recipe, float]]:
        """
        Apply numerical optimization only to the best recipes.

        Args:
            recipes: List of recipes
            fitness_evaluator: Fitness evaluator
            top_n: Number of top recipes to optimize

        Returns:
            List of (optimized_recipe, fitness) tuples
        """
        # Evaluate all recipes
        evaluated = [
            (recipe, fitness_evaluator.evaluate(recipe).overall_fitness)
            for recipe in recipes
        ]

        # Sort by fitness
        evaluated.sort(key=lambda x: x[1], reverse=True)

        # Optimize only top N
        optimized = []
        for i, (recipe, initial_fitness) in enumerate(evaluated):
            if i < top_n and self.use_quantity_optimization:
                opt_recipe, opt_fitness = self.quantity_optimizer.optimize_recipe(
                    recipe, fitness_evaluator
                )
                optimized.append((opt_recipe, opt_fitness))
            else:
                optimized.append((recipe, initial_fitness))

        return optimized
