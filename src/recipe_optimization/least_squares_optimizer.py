"""
Least-squares recipe optimizer for fixed ingredient sets.

This is an alternative to the desirability-function optimizer.  Instead of
mapping each nutritional value through a non-linear desirability curve and
maximising a geometric mean, it treats the problem as non-linear least
squares:

    minimise  Σ wᵢ · ((actual_i − target_i) / scale_i)²

using ``scipy.optimize.least_squares`` (Trust-Region Reflective).  This is
analogous to weighted non-linear regression where the ingredient quantities
are the parameters and the nutritional targets are the observations.

The same ``RecipeOptimizerProtocol`` / ``optimize()`` interface is exposed,
so this class can be swapped in wherever ``RecipeOptimizerDehydratedFixed``
is injected.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import least_squares

from src.models import (
    Ingredient,
    MandatoryIngredient,
    OptimizationCriteria,
    OptimizationResult,
    Recipe,
    RecipeIngredient,
)
from src.nutritional_analysis import NutritionalProfileCalculator
from src.repositories import IngredientRepository
from src.unit_operations import Dehydration

from ..logger.logger import get_logger
from .fitness import FitnessEvaluator
from .optimizer import DehydratedFitnessAdapter

logger = get_logger(__name__)

_MIN_POSITIVE_QTY: float = 1e-6


# ---------------------------------------------------------------------------
# Residual specification
# ---------------------------------------------------------------------------

class _ResidualSpec:
    """One weighted term in the residual vector."""

    __slots__ = ("name", "center", "scale", "weight", "one_sided")

    def __init__(
        self,
        name: str,
        center: float,
        scale: float,
        weight: float,
        one_sided: bool = False,
    ) -> None:
        self.name = name
        self.center = center        # target value (midpoint of acceptable range)
        self.scale = scale          # normalisation factor (half-range or fraction)
        self.weight = weight        # importance weight
        self.one_sided = one_sided  # True → only penalise shortfall (actual < center)


# ---------------------------------------------------------------------------
# Low-level quantity optimizer
# ---------------------------------------------------------------------------

class LeastSquaresQuantityOptimizer:
    """
    Finds ingredient quantities by minimising weighted squared residuals.

    Each nutritional / cost target contributes one or more terms to the
    residual vector.  ``scipy.optimize.least_squares`` (TRF method) then
    minimises ``0.5 · ‖residuals‖²``.

    The returned *pseudo-fitness* is ``1 / (1 + 0.5 · ‖residuals‖²)`` so
    that 1.0 means perfect agreement with all targets.
    """

    def __init__(
        self,
        criteria: OptimizationCriteria,
        nutritional_calculator: Optional[NutritionalProfileCalculator] = None,
    ) -> None:
        self.criteria = criteria
        self.nutritional_calculator = (
            nutritional_calculator or NutritionalProfileCalculator()
        )
        self._specs: List[_ResidualSpec] = self._build_specs()
        logger.info(
            "LeastSquaresQuantityOptimizer: %d residual terms — %s",
            len(self._specs),
            [s.name for s in self._specs],
        )

    # ------------------------------------------------------------------
    # Build residual specs from criteria
    # ------------------------------------------------------------------

    def _build_specs(self) -> List[_ResidualSpec]:
        specs: List[_ResidualSpec] = []
        nt = self.criteria.nutritional_targets
        cc = self.criteria.cost_constraints
        obj = self.criteria.objectives

        if nt and obj.nutrition_weight > 0:
            # Two-sided macronutrient ranges
            macro_targets = [
                ("protein",      nt.min_protein_g,      nt.max_protein_g,      1.5),
                ("fat",          nt.min_fat_g,           nt.max_fat_g,          1.0),
                ("carbohydrate", nt.min_carbohydrate_g,  nt.max_carbohydrate_g, 1.0),
                ("fiber",        nt.min_fiber_g,         nt.max_fiber_g,        1.2),
                ("water",        nt.min_water_g,         nt.max_water_g,        1.0),
                ("energy",       nt.min_energy_kcal,     nt.max_energy_kcal,    1.0),
            ]
            for name, lo, hi, w in macro_targets:
                if lo is None and hi is None:
                    continue
                center = self._midpoint(lo, hi)
                scale = max(self._halfrange(lo, hi, center), 1e-6)
                specs.append(
                    _ResidualSpec(
                        name=name,
                        center=center,
                        scale=scale,
                        weight=w * obj.nutrition_weight,
                    )
                )

            # One-sided micronutrient minimums (penalise shortfall only)
            micro_targets = [
                ("calcium",   nt.min_calcium_mg,   0.8),
                ("iron",      nt.min_iron_mg,       0.8),
                ("vitamin_a", nt.min_vitamin_a_iu,  0.8),
                ("vitamin_c", nt.min_vitamin_c_mg,  0.8),
            ]
            for name, min_v, w in micro_targets:
                if min_v is None:
                    continue
                specs.append(
                    _ResidualSpec(
                        name=name,
                        center=min_v,
                        scale=max(min_v, 1e-6),
                        weight=w * obj.nutrition_weight,
                        one_sided=True,
                    )
                )

        if cc and obj.cost_weight > 0:
            if cc.target_cost_per_kg is not None:
                target = cc.target_cost_per_kg
                specs.append(
                    _ResidualSpec(
                        name="cost_per_kg",
                        center=target,
                        scale=max(target * 0.5, 1e-6),
                        weight=cc.cost_weight * obj.cost_weight,
                    )
                )
            elif cc.max_cost_per_kg is not None:
                max_cost = cc.max_cost_per_kg
                target = max_cost * 0.5
                specs.append(
                    _ResidualSpec(
                        name="cost_per_kg",
                        center=target,
                        scale=max(target, 1e-6),
                        weight=cc.cost_weight * obj.cost_weight,
                    )
                )

        if not specs:
            raise ValueError(
                "LeastSquaresQuantityOptimizer: no optimisation targets found in criteria."
            )

        return specs

    @staticmethod
    def _midpoint(lo: Optional[float], hi: Optional[float]) -> float:
        if lo is not None and hi is not None:
            return (lo + hi) / 2.0
        if lo is not None:
            return lo
        return hi  # type: ignore[return-value]

    @staticmethod
    def _halfrange(
        lo: Optional[float], hi: Optional[float], center: float
    ) -> float:
        if lo is not None and hi is not None:
            return (hi - lo) / 2.0
        return center * 0.5  # only one bound: use 50 % of center as tolerance

    # ------------------------------------------------------------------
    # Residual function evaluated at each iteration
    # ------------------------------------------------------------------

    def _residuals(
        self,
        quantities: np.ndarray,
        ingredients: List[Ingredient],
        dehydrator: Optional[Dehydration],
    ) -> np.ndarray:
        recipe = _make_recipe(ingredients, quantities)
        if dehydrator is not None:
            recipe = dehydrator.dehydrate_recipe(recipe)

        nutrition = self.nutritional_calculator.calculate_recipe_nutrition(recipe)
        macro = nutrition.macronutrients
        micro = nutrition.micronutrients

        nutrient_vals: Dict[str, float] = {
            "protein":      macro.protein_g,
            "fat":          macro.fat_g,
            "carbohydrate": macro.carbohydrate_g,
            "fiber":        macro.fiber_g,
            "water":        macro.water_g,
            "energy":       macro.energy_kcal,
            "calcium":      micro.calcium_mg,
            "iron":         micro.iron_mg,
            "vitamin_a":    micro.vitamin_a_iu,
            "vitamin_c":    micro.vitamin_c_mg,
            "cost_per_kg":  recipe.get_cost_per_100g() * 10.0,
        }

        residuals = np.empty(len(self._specs))
        for i, spec in enumerate(self._specs):
            actual = nutrient_vals.get(spec.name, 0.0)
            r = (actual - spec.center) / spec.scale
            if spec.one_sided:
                r = min(r, 0.0)  # no reward for exceeding the minimum
            residuals[i] = spec.weight * r

        return residuals

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def optimize_recipe(
        self,
        recipe: Recipe,
        dehydrator: Optional[Dehydration] = None,
    ) -> Tuple[Recipe, float]:
        """
        Optimise quantities for a fixed ingredient set.

        Args:
            recipe: Starting recipe (provides ingredients and initial quantities).
            dehydrator: If given, residuals are evaluated on the dehydrated form.

        Returns:
            ``(optimised_recipe, pseudo_fitness)`` where pseudo_fitness ∈ (0, 1].
        """
        ingredients = [ri.ingredient for ri in recipe.ingredients]
        x0 = np.array([ri.quantity_g for ri in recipe.ingredients], dtype=float)

        bounds_lo, bounds_hi = self._build_bounds(ingredients)
        x0 = np.clip(x0, bounds_lo, bounds_hi)

        result = least_squares(
            fun=self._residuals,
            x0=x0,
            bounds=(bounds_lo, bounds_hi),
            args=(ingredients, dehydrator),
            method="trf",
            ftol=1e-9,
            xtol=1e-9,
            gtol=1e-9,
            max_nfev=5000,
        )

        cost = float(0.5 * np.dot(result.fun, result.fun))
        pseudo_fitness = 1.0 / (1.0 + cost)

        logger.debug(
            "least_squares: cost=%.6f  pseudo_fitness=%.6f  nfev=%d  message=%s",
            cost,
            pseudo_fitness,
            result.nfev,
            result.message,
        )

        return _make_recipe(ingredients, result.x), pseudo_fitness

    def _build_bounds(
        self, ingredients: List[Ingredient]
    ) -> Tuple[List[float], List[float]]:
        bounds = self._ingredient_bounds(ingredients)
        return [b[0] for b in bounds], [b[1] for b in bounds]

    def _ingredient_bounds(
        self, ingredients: List[Ingredient]
    ) -> List[Tuple[float, float]]:
        constraints = self.criteria.ingredient_constraints
        mandatory_ctrs = self._mandatory_quantity_constraints()
        min_floor = max(constraints.min_quantity_g, 0.1)
        bounds: List[Tuple[float, float]] = []
        for ing in ingredients:
            pc = getattr(ing, "process_constraints", None)
            pc_min = pc.min_qty_per_100_g if pc else None
            pc_max = pc.max_qty_per_100_g if pc else None
            if pc_min == 0 and pc_max == 0:
                pc_min = None
                pc_max = None
            if ing.id in mandatory_ctrs:
                lo_m, hi_m = mandatory_ctrs[ing.id]
                lo = lo_m if lo_m is not None else min_floor
                hi = hi_m if hi_m is not None else constraints.max_quantity_g
            else:
                lo = min_floor
                hi = constraints.max_quantity_g
            if pc_min is not None:
                lo = max(lo, pc_min)
            if pc_max is not None:
                hi = min(hi, pc_max) if hi >= pc_max else hi
            lo = max(lo, _MIN_POSITIVE_QTY)
            hi = max(hi, lo + _MIN_POSITIVE_QTY)  # scipy requires strictly lo < hi
            bounds.append((lo, hi))
        return bounds

    def _mandatory_quantity_constraints(
        self,
    ) -> Dict[str, Tuple[Optional[float], Optional[float]]]:
        result: Dict[str, Tuple[Optional[float], Optional[float]]] = {}
        for item in self.criteria.ingredient_constraints.mandatory_ingredient_ids:
            if isinstance(item, MandatoryIngredient):
                result[item.ingredient_id] = (item.min_quantity_g, item.max_quantity_g)
        return result


# ---------------------------------------------------------------------------
# High-level optimizer (same interface as RecipeOptimizerDehydratedFixed)
# ---------------------------------------------------------------------------

class LeastSquaresRecipeOptimizerDehydratedFixed:
    """
    Drop-in replacement for ``RecipeOptimizerDehydratedFixed`` that uses
    least-squares residual minimisation instead of desirability functions.

    Constructor signature and ``optimize()`` return type are identical, so
    this class can be injected wherever the desirability-based optimizer is
    used.

    Fitness scoring and constraint checking still use ``FitnessEvaluator``
    (with desirability functions) for the *output* ``RecipeScore``, so the
    dashboard / report values are comparable across both strategies.
    """

    def __init__(
        self,
        ingredient_repository: IngredientRepository,
        criteria: OptimizationCriteria,
        target_moisture_percent: Optional[float] = None,
    ) -> None:
        self.ingredient_repository = ingredient_repository
        self.criteria = criteria
        self.dehydrator = Dehydration(target_moisture_percent)

        # Least-squares quantity optimizer (core of this strategy)
        self.quantity_optimizer = LeastSquaresQuantityOptimizer(criteria)

        # Desirability-based fitness evaluator used only for output scoring
        # and hard-constraint checking — not for driving the optimisation.
        self._fitness_evaluator = FitnessEvaluator(criteria)
        self._dehydrated_fitness_evaluator = DehydratedFitnessAdapter(
            base_evaluator=self._fitness_evaluator,
            dehydrator=self.dehydrator,
        )

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def optimize(
        self,
        *,
        base_recipe: Optional[Recipe] = None,
        ingredient_ids: Optional[List[str]] = None,
    ) -> OptimizationResult:
        """
        Optimise ingredient quantities using least-squares.

        Args:
            base_recipe: Existing recipe (provides ingredients + initial quantities).
            ingredient_ids: List of ingredient IDs to optimise when no
                base_recipe is given.

        Returns:
            ``OptimizationResult`` compatible with the desirability optimizer's output.
        """
        if base_recipe is None and not ingredient_ids:
            raise ValueError(
                "Provide either base_recipe or ingredient_ids for fixed optimisation."
            )

        if base_recipe is not None:
            ingredients = [ri.ingredient for ri in base_recipe.ingredients]
            self._validate_fixed_ingredients(ingredients)
            working_recipe = base_recipe
        else:
            ingredients = self._resolve_ingredients(ingredient_ids or [])
            working_recipe = self._create_default_recipe(ingredients)

        logger.info(
            "Starting least-squares dehydrated optimisation with %d ingredients",
            len(working_recipe.ingredients),
        )

        start_time = time.time()

        baseline_score = self._dehydrated_fitness_evaluator.evaluate(working_recipe)
        logger.debug("Baseline dehydrated fitness: %.4f", baseline_score.overall_fitness)

        optimised_recipe, pseudo_fitness = self.quantity_optimizer.optimize_recipe(
            working_recipe, dehydrator=self.dehydrator
        )
        optimised_recipe.name = working_recipe.name
        optimised_recipe.description = working_recipe.description

        logger.debug(
            "Least-squares pseudo_fitness before scaling: %.4f", pseudo_fitness
        )

        scaled_raw, scaled_dehydrated = self._scale_raw_to_dehydrated_target(
            optimised_recipe
        )
        scaled_score = self._dehydrated_fitness_evaluator.evaluate(scaled_raw)

        if not scaled_score.constraints_met:
            logger.warning(
                "Optimised recipe violates hard constraints: %s",
                "; ".join(scaled_score.violations),
            )

        logger.debug(
            "Desirability fitness after scaling: %.4f", scaled_score.overall_fitness
        )

        result_entry = self._format_dehydrated_result(
            raw_recipe=scaled_raw,
            dehydrated_recipe=scaled_dehydrated,
            score=scaled_score,
        )

        execution_time = time.time() - start_time
        logger.info(
            "Least-squares optimisation completed in %.2f seconds", execution_time
        )

        return OptimizationResult(
            optimized_recipes=[result_entry],
            generations_run=0,
            total_evaluations=2,
            best_fitness=scaled_score.overall_fitness,
            average_fitness=scaled_score.overall_fitness,
            fitness_history=[baseline_score.overall_fitness, scaled_score.overall_fitness],
            diversity_history=[],
            criteria_used=self.criteria,
            execution_time_seconds=execution_time,
        )

    # ------------------------------------------------------------------
    # Private helpers (mirror RecipeOptimizerFixed / DehydratedFixed)
    # ------------------------------------------------------------------

    def _resolve_ingredients(self, ingredient_ids: List[str]) -> List[Ingredient]:
        if not ingredient_ids:
            raise ValueError("ingredient_ids must contain at least one ingredient")
        seen: set = set()
        resolved: List[Ingredient] = []
        for ing_id in ingredient_ids:
            if ing_id in seen:
                continue
            ingredient = self.ingredient_repository.get_by_id(ing_id)
            if ingredient is None:
                raise ValueError(f"Ingredient with ID '{ing_id}' not found")
            resolved.append(ingredient)
            seen.add(ing_id)
        self._validate_fixed_ingredients(resolved)
        return resolved

    def _validate_fixed_ingredients(self, ingredients: List[Ingredient]) -> None:
        constraints = self.criteria.ingredient_constraints

        if len(ingredients) < constraints.min_ingredients:
            raise ValueError(
                f"At least {constraints.min_ingredients} ingredients required; "
                f"received {len(ingredients)}"
            )
        if len(ingredients) > constraints.max_ingredients:
            raise ValueError(
                f"At most {constraints.max_ingredients} ingredients allowed; "
                f"received {len(ingredients)}"
            )

        ingredient_ids = {ing.id for ing in ingredients}
        forbidden = set(constraints.forbidden_ingredient_ids)
        conflicts = ingredient_ids & forbidden
        if conflicts:
            raise ValueError(
                f"Fixed ingredient set contains forbidden ingredients: {sorted(conflicts)}"
            )

        if constraints.allowed_categories:
            disallowed = [
                ing.name
                for ing in ingredients
                if ing.category not in constraints.allowed_categories
            ]
            if disallowed:
                raise ValueError(
                    "Fixed ingredient set includes disallowed categories: "
                    + ", ".join(disallowed)
                )

        mandatory_ids = {
            item if isinstance(item, str) else item.ingredient_id
            for item in constraints.mandatory_ingredient_ids
        }
        missing = mandatory_ids - ingredient_ids
        if missing:
            raise ValueError(
                f"Fixed ingredient set is missing mandatory ingredients: {sorted(missing)}"
            )

    def _create_default_recipe(self, ingredients: List[Ingredient]) -> Recipe:
        constraints = self.criteria.ingredient_constraints
        mandatory_ctrs = self._mandatory_quantity_constraints()
        ris: List[RecipeIngredient] = []
        for ing in ingredients:
            if ing.id in mandatory_ctrs:
                lo_m, hi_m = mandatory_ctrs[ing.id]
                lo = lo_m if lo_m is not None else constraints.min_quantity_g
                hi = hi_m if hi_m is not None else constraints.max_quantity_g
            else:
                lo = constraints.min_quantity_g
                hi = constraints.max_quantity_g
            lo = max(lo, _MIN_POSITIVE_QTY)
            hi = max(hi, lo + _MIN_POSITIVE_QTY)  # ensure lo < hi
            ris.append(RecipeIngredient(ingredient=ing, quantity_g=(lo + hi) / 2.0))
        return Recipe(name="FixedRecipe", ingredients=ris)

    def _mandatory_quantity_constraints(
        self,
    ) -> Dict[str, Tuple[Optional[float], Optional[float]]]:
        result: Dict[str, Tuple[Optional[float], Optional[float]]] = {}
        for item in self.criteria.ingredient_constraints.mandatory_ingredient_ids:
            if isinstance(item, MandatoryIngredient):
                result[item.ingredient_id] = (item.min_quantity_g, item.max_quantity_g)
        return result

    def _scale_raw_to_dehydrated_target(
        self, recipe: Recipe
    ) -> Tuple[Recipe, Recipe]:
        target_weight = self.criteria.target_recipe_weight_g
        dehydrated = self.dehydrator.dehydrate_recipe(recipe)
        current_weight = dehydrated.get_total_weight_g()

        if current_weight <= 0:
            return recipe, dehydrated

        scaling_factor = target_weight / current_weight
        if abs(scaling_factor - 1.0) < 1e-9:
            return recipe, dehydrated

        scaled_ris = [
            RecipeIngredient(
                ingredient=ri.ingredient,
                quantity_g=ri.quantity_g * scaling_factor,
            )
            for ri in recipe.ingredients
        ]
        scaled_raw = Recipe(
            name=recipe.name, ingredients=scaled_ris, description=recipe.description
        )

        adjusted_raw = self._apply_bounds_and_balance(scaled_raw, target_weight)
        adjusted_dehydrated = self.dehydrator.dehydrate_recipe(adjusted_raw)
        return adjusted_raw, adjusted_dehydrated

    def _apply_bounds_and_balance(
        self, recipe: Recipe, target_dehydrated_weight: float
    ) -> Recipe:
        ingredients = [ri.ingredient for ri in recipe.ingredients]
        bounds = self.quantity_optimizer._ingredient_bounds(ingredients)
        quantities = [ri.quantity_g for ri in recipe.ingredients]
        quantities = [max(lo, min(q, hi)) for (lo, hi), q in zip(bounds, quantities)]

        for _ in range(3):
            solids = self._dehydrated_weights(ingredients, quantities)
            total_solids = sum(solids)
            if total_solids <= 0:
                break
            if abs(total_solids - target_dehydrated_weight) < 1e-6:
                break

            fixed = []
            free = []
            for idx, ((lo, hi), q) in enumerate(zip(bounds, quantities)):
                if abs(q - lo) < 1e-6 or abs(q - hi) < 1e-6:
                    fixed.append(idx)
                else:
                    free.append(idx)

            fixed_weight = sum(solids[i] for i in fixed)
            free_weight = sum(solids[i] for i in free)
            remaining = target_dehydrated_weight - fixed_weight
            if free_weight <= 0 or remaining <= 0:
                break

            scale = remaining / free_weight
            if scale <= 0:
                break

            for i in free:
                quantities[i] *= scale
            quantities = [max(lo, min(q, hi)) for (lo, hi), q in zip(bounds, quantities)]

        adjusted_ris = [
            RecipeIngredient(ingredient=ing, quantity_g=q)
            for ing, q in zip(ingredients, quantities)
        ]
        return Recipe(
            name=recipe.name, ingredients=adjusted_ris, description=recipe.description
        )

    @staticmethod
    def _dehydrated_weights(
        ingredients: List[Ingredient], quantities: List[float]
    ) -> List[float]:
        solids = []
        for ing, qty in zip(ingredients, quantities):
            water_g = ing.nutritional_profile.macronutrients.water_g
            solids_ratio = max(0.0, 1.0 - (water_g / 100.0))
            solids.append(qty * solids_ratio)
        return solids

    @staticmethod
    def _format_dehydrated_result(
        raw_recipe: Recipe, dehydrated_recipe: Recipe, score
    ) -> Dict:
        raw_weight = raw_recipe.get_total_weight_g()
        dehydrated_weight = dehydrated_recipe.get_total_weight_g()
        total_cost = raw_recipe.get_total_cost()
        cost_per_100g_final = (
            (total_cost / dehydrated_weight) * 100.0 if dehydrated_weight > 0 else 0.0
        )
        return {
            "rank": 1,
            "recipe": dehydrated_recipe,
            "raw_recipe": raw_recipe,
            "total_weight_g": round(dehydrated_weight, 1),
            "raw_total_weight_g": round(raw_weight, 1),
            "total_cost_usd": round(total_cost, 2),
            "cost_per_100g_usd": round(cost_per_100g_final, 2),
            "scores": {
                "overall_fitness": round(score.overall_fitness, 4),
                "nutrition_score": round(score.nutrition_score, 4),
                "cost_score": round(score.cost_score, 4),
                "flavor_score": round(score.flavor_score, 4),
            },
            "nutrition_details": {
                k: round(v, 4) for k, v in score.nutrition_details.items()
            },
            "cost_details": score.cost_details,
            "constraints_met": score.constraints_met,
            "violations": score.violations,
        }


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _make_recipe(ingredients: List[Ingredient], quantities: np.ndarray) -> Recipe:
    ris = [
        RecipeIngredient(
            ingredient=ing, quantity_g=max(float(q), _MIN_POSITIVE_QTY)
        )
        for ing, q in zip(ingredients, quantities)
    ]
    return Recipe(name="LeastSquaresOptimized", ingredients=ris)
