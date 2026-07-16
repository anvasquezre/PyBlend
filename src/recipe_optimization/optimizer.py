"""Genetic algorithm-based recipe optimizer"""

import copy
import random
import time
from typing import Dict, List, Optional, Tuple

from src.models import (
    GeneticAlgorithmConfig,
    Ingredient,
    MandatoryIngredient,
    OptimizationCriteria,
    OptimizationResult,
    Recipe,
    RecipeIngredient,
    RecipeScore,
)
from src.repositories import IngredientRepository
from src.unit_operations import Dehydration

from ..logger.logger import get_logger
from .fitness import FitnessEvaluator
from .quantity_optimizer import QuantityOptimizer

logger = get_logger(__name__)


class DehydratedFitnessAdapter:
    """Wraps a fitness evaluator to score dehydrated versions of recipes."""

    def __init__(self, base_evaluator: FitnessEvaluator, dehydrator: Dehydration):
        self.base_evaluator = base_evaluator
        self.dehydrator = dehydrator

    def evaluate(self, recipe: Recipe) -> RecipeScore:
        dehydrated_recipe = self.dehydrator.dehydrate_recipe(recipe)
        return self.base_evaluator.evaluate(dehydrated_recipe)

    def evaluate_population(self, population: List[Recipe]) -> List[RecipeScore]:
        dehydrated_population = [self.dehydrator.dehydrate_recipe(r) for r in population]
        return self.base_evaluator.evaluate_population(dehydrated_population)

class RecipeOptimizer:
    """
    Genetic algorithm-based optimizer for recipe formulation.
    Evolves populations of recipes to find optimal ingredient combinations.
    Uses numerical optimization to fine-tune quantities.
    """

    def __init__(
        self,
        ingredient_repository: IngredientRepository,
        criteria: OptimizationCriteria,
        config: Optional[GeneticAlgorithmConfig] = None,
        use_quantity_optimization: bool = False,
    ):
        """
        Initialize recipe optimizer.

        Args:
            ingredient_repository: Repository for accessing ingredients
            criteria: Optimization criteria and constraints
            config: Genetic algorithm configuration (optional)
            use_quantity_optimization: Whether to use numerical optimization for quantities
        """
        self.ingredient_repository = ingredient_repository
        self.criteria = criteria
        self.config = config or GeneticAlgorithmConfig()
        self.use_quantity_optimization = use_quantity_optimization

        # Set random seed if provided
        if self.config.random_seed is not None:
            random.seed(self.config.random_seed)

        # Initialize fitness evaluator
        self.fitness_evaluator = FitnessEvaluator(criteria)

        # Initialize quantity optimizer
        if use_quantity_optimization:
            self.quantity_optimizer = QuantityOptimizer(criteria)
        else:
            self.quantity_optimizer = None

        # Get available ingredients based on constraints
        self.available_ingredients = self._get_available_ingredients()

        if (
            len(self.available_ingredients)
            < criteria.ingredient_constraints.min_ingredients
        ):
            raise ValueError(
                f"Not enough available ingredients: {len(self.available_ingredients)} < "
                f"{criteria.ingredient_constraints.min_ingredients}"
            )

        # Calculate effective population size
        if self.config.population_size is None:
            # Use all available ingredients to create diverse combinations
            # Population size based on available ingredients
            # Use a heuristic: min(2^n, 500) where n is number of available ingredients
            # This creates a reasonable population without explosion
            n = len(self.available_ingredients)
            self.effective_population_size = min(2 ** min(n, 9), 500)
            print(
                f"Auto-calculated population size: {self.effective_population_size} (from {n} available ingredients)"
            )
        else:
            self.effective_population_size = self.config.population_size

        # Tracking
        self.generation = 0
        self.total_evaluations = 0
        self.fitness_history: List[float] = []
        self.diversity_history: List[float] = []

    def _get_available_ingredients(self) -> List[Ingredient]:
        """Get list of ingredients that can be used based on constraints"""
        all_ingredients = self.ingredient_repository.get_all()
        constraints = self.criteria.ingredient_constraints

        available = []
        for ingredient in all_ingredients:
            # Skip forbidden ingredients
            if ingredient.id in constraints.forbidden_ingredient_ids:
                continue

            # Check category constraints
            if (
                constraints.allowed_categories
                and ingredient.category not in constraints.allowed_categories
            ):
                continue

            available.append(ingredient)

        return available

    def _get_mandatory_ingredient_ids(self) -> List[str]:
        """Extract ingredient IDs from mandatory_ingredient_ids (handles both str and MandatoryIngredient)"""
        constraints = self.criteria.ingredient_constraints
        mandatory_ids = []

        for item in constraints.mandatory_ingredient_ids:
            if isinstance(item, str):
                mandatory_ids.append(item)
            elif isinstance(item, MandatoryIngredient):
                mandatory_ids.append(item.ingredient_id)

        return mandatory_ids

    def _get_mandatory_ingredient_constraints(self) -> Dict[str, tuple]:
        """Get min/max quantity constraints for mandatory ingredients"""
        constraints = self.criteria.ingredient_constraints
        quantity_constraints = {}

        for item in constraints.mandatory_ingredient_ids:
            if isinstance(item, MandatoryIngredient):
                quantity_constraints[item.ingredient_id] = (
                    item.min_quantity_g,
                    item.max_quantity_g,
                )

        return quantity_constraints

    def optimize(self) -> OptimizationResult:
        """
        Run genetic algorithm optimization.

        Returns:
            OptimizationResult with optimized recipes and metadata
        """
        start_time = time.time()

        # Initialize population
        population = self._initialize_population()

        # Track best solution
        best_fitness = 0.0
        stagnant_generations = 0

        # Evolution loop
        for generation in range(self.config.num_generations):
            self.generation = generation

            # Evaluate fitness
            fitness_scores = self._evaluate_population(population)

            # Track statistics
            current_best = max(score.overall_fitness for score in fitness_scores)
            diversity = self._calculate_diversity(population)

            self.fitness_history.append(current_best)
            self.diversity_history.append(diversity)

            # Check for improvement
            if current_best > best_fitness:
                best_fitness = current_best
                stagnant_generations = 0
            else:
                stagnant_generations += 1

            # Check termination conditions
            if best_fitness >= self.config.target_fitness:
                print(
                    f"Target fitness {self.config.target_fitness} reached at generation {generation}"
                )
                break

            # if stagnant_generations >= self.config.max_stagnant_generations:
            #     print(
            #         f"No improvement for {self.config.max_stagnant_generations} generations. Stopping."
            #     )
            #     break

            # Create next generation
            population = self._evolve_population(population, fitness_scores)

        # Evaluate final population
        final_fitness_scores = self._evaluate_population(population)

        best_recipes = self._select_best_recipes(population, final_fitness_scores)

        execution_time = time.time() - start_time
        optimization_result = OptimizationResult(
            optimized_recipes=best_recipes,
            generations_run=self.generation + 1,
            total_evaluations=self.total_evaluations,
            best_fitness=best_fitness,
            average_fitness=sum(s.overall_fitness for s in final_fitness_scores)
            / len(final_fitness_scores),
            fitness_history=self.fitness_history,
            diversity_history=self.diversity_history,
            criteria_used=self.criteria,
            execution_time_seconds=execution_time,
        )
        logger.info("Optimization completed in %.2f seconds", execution_time)
        logger.info(optimization_result.model_dump_json(indent=2))
        return optimization_result

    def _initialize_population(self) -> List[Recipe]:
        """Initialize random population of recipes"""
        population = []
        constraints = self.criteria.ingredient_constraints
        min_positive = self._min_positive_quantity()

        # Get mandatory ingredient IDs and their quantity constraints
        mandatory_ids = self._get_mandatory_ingredient_ids()
        mandatory_qty_constraints = self._get_mandatory_ingredient_constraints()

        # Ensure mandatory ingredients are included
        mandatory_ingredients = [
            ing for ing in self.available_ingredients if ing.id in mandatory_ids
        ]

        for _ in range(self.effective_population_size):
            # Random number of ingredients
            num_ingredients = random.randint(
                max(constraints.min_ingredients, len(mandatory_ingredients)),
                constraints.max_ingredients,
            )

            # Start with mandatory ingredients
            selected = list(mandatory_ingredients)

            # Add random ingredients
            remaining_needed = num_ingredients - len(selected)
            if remaining_needed > 0:
                available_for_selection = [
                    ing for ing in self.available_ingredients if ing not in selected
                ]
                if len(available_for_selection) >= remaining_needed:
                    selected.extend(
                        random.sample(available_for_selection, remaining_needed)
                    )

            # Create recipe with random quantities
            recipe_ingredients = []
            for ingredient in selected:
                # Check if this ingredient has specific quantity constraints
                if ingredient.id in mandatory_qty_constraints:
                    min_qty, max_qty = mandatory_qty_constraints[ingredient.id]
                    # Use specific constraints if provided, otherwise use global constraints
                    min_q = (
                        min_qty if min_qty is not None else constraints.min_quantity_g
                    )
                    max_q = (
                        max_qty if max_qty is not None else constraints.max_quantity_g
                    )
                else:
                    min_q = constraints.min_quantity_g
                    max_q = constraints.max_quantity_g

                min_q, max_q = self._normalize_bounds(min_q, max_q, min_positive)
                quantity = random.uniform(min_q, max_q)
                recipe_ingredients.append(
                    RecipeIngredient(ingredient=ingredient, quantity_g=quantity)
                )

            recipe = Recipe(
                name=f"Recipe_{len(population)}",
                ingredients=recipe_ingredients,
            )

            # Apply numerical optimization to refine initial random quantities (if enabled)
            recipe = self._optimize_recipe_quantities(recipe)

            population.append(recipe)

        return population

    def _evaluate_population(self, population: List[Recipe]) -> List[RecipeScore]:
        """Evaluate fitness for all recipes in population"""
        scores = self.fitness_evaluator.evaluate_population(population)
        self.total_evaluations += len(population)
        return scores

    def _calculate_diversity(self, population: List[Recipe]) -> float:
        """Calculate diversity of population (0-1, higher = more diverse)"""
        if len(population) < 2:
            return 0.0

        # Measure diversity based on ingredient usage variety
        all_ingredient_ids = set()
        recipe_ingredient_sets = []

        for recipe in population:
            ingredient_ids = {ri.ingredient.id for ri in recipe.ingredients}
            recipe_ingredient_sets.append(ingredient_ids)
            all_ingredient_ids.update(ingredient_ids)

        if not all_ingredient_ids:
            return 0.0

        # Average pairwise Jaccard distance
        distances = []
        for i in range(len(recipe_ingredient_sets)):
            for j in range(i + 1, len(recipe_ingredient_sets)):
                set1 = recipe_ingredient_sets[i]
                set2 = recipe_ingredient_sets[j]

                intersection = len(set1 & set2)
                union = len(set1 | set2)

                if union > 0:
                    distance = 1.0 - (intersection / union)
                    distances.append(distance)

        return sum(distances) / len(distances) if distances else 0.0

    def _evolve_population(
        self, population: List[Recipe], fitness_scores: List[RecipeScore]
    ) -> List[Recipe]:
        """Create next generation through selection, crossover, and mutation"""
        new_population = []

        # Elitism: keep best individuals
        if self.config.elitism_count > 0:
            elite_indices = sorted(
                range(len(fitness_scores)),
                key=lambda i: fitness_scores[i].overall_fitness,
                reverse=True,
            )[: self.config.elitism_count]

            new_population.extend([copy.deepcopy(population[i]) for i in elite_indices])

        # Generate rest of population
        while len(new_population) < self.effective_population_size:
            # Selection
            parent1 = self._tournament_selection(population, fitness_scores)
            parent2 = self._tournament_selection(population, fitness_scores)

            # Crossover
            if random.random() < self.config.crossover_rate:
                child = self._crossover(parent1, parent2)
            else:
                child = copy.deepcopy(random.choice([parent1, parent2]))

            # Mutation
            if random.random() < self.config.mutation_rate:
                child = self._mutate(child)

            # Numerical optimization of quantities (if enabled)
            # This refines the quantities using the random/inherited quantities as seed
            child = self._optimize_recipe_quantities(child)

            new_population.append(child)

        return new_population[: self.effective_population_size]

    def _tournament_selection(
        self, population: List[Recipe], fitness_scores: List[RecipeScore]
    ) -> Recipe:
        """Select individual using tournament selection"""
        tournament_indices = random.sample(
            range(len(population)), self.config.tournament_size
        )

        best_idx = max(
            tournament_indices, key=lambda i: fitness_scores[i].overall_fitness
        )

        return population[best_idx]

    def _crossover(self, parent1: Recipe, parent2: Recipe) -> Recipe:
        """Combine two parents to create offspring, preserving mandatory ingredients"""
        constraints = self.criteria.ingredient_constraints
        mandatory_ids = self._get_mandatory_ingredient_ids()
        mandatory_qty_constraints = self._get_mandatory_ingredient_constraints()
        min_positive = self._min_positive_quantity()

        # Uniform crossover: randomly select ingredients from both parents
        p1_ingredients = {ri.ingredient.id: ri for ri in parent1.ingredients}
        p2_ingredients = {ri.ingredient.id: ri for ri in parent2.ingredients}

        # Get all unique ingredients
        all_ingredient_ids = set(p1_ingredients.keys()) | set(p2_ingredients.keys())

        child_ingredients = []

        # First, ensure all mandatory ingredients are included
        mandatory_ingredients_in_child = set()
        for ing_id in mandatory_ids:
            if ing_id in p1_ingredients:
                ri = p1_ingredients[ing_id]
            elif ing_id in p2_ingredients:
                ri = p2_ingredients[ing_id]
            else:
                # Mandatory ingredient not in either parent (shouldn't happen, but handle it)
                ing = next(
                    (i for i in self.available_ingredients if i.id == ing_id), None
                )
                if ing:
                    # Get quantity constraints for this mandatory ingredient
                    if ing_id in mandatory_qty_constraints:
                        min_qty, max_qty = mandatory_qty_constraints[ing_id]
                        min_q = (
                            min_qty
                            if min_qty is not None
                            else constraints.min_quantity_g
                        )
                        max_q = (
                            max_qty
                            if max_qty is not None
                            else constraints.max_quantity_g
                        )
                    else:
                        min_q = constraints.min_quantity_g
                        max_q = constraints.max_quantity_g
                    min_q, max_q = self._normalize_bounds(
                        min_q, max_q, min_positive
                    )
                    quantity = random.uniform(min_q, max_q)
                    ri = RecipeIngredient(ingredient=ing, quantity_g=quantity)
                else:
                    continue

            # If both parents have it, interpolate quantity (but respect constraints)
            if ing_id in p1_ingredients and ing_id in p2_ingredients:
                p1_qty = p1_ingredients[ing_id].quantity_g
                p2_qty = p2_ingredients[ing_id].quantity_g
                alpha = random.random()
                quantity = p1_qty * alpha + p2_qty * (1 - alpha)

                # Clamp to mandatory constraints if they exist
                if ing_id in mandatory_qty_constraints:
                    min_qty, max_qty = mandatory_qty_constraints[ing_id]
                    if min_qty is not None:
                        quantity = max(quantity, min_qty)
                    if max_qty is not None:
                        quantity = min(quantity, max_qty)

                child_ingredients.append(
                    RecipeIngredient(ingredient=ri.ingredient, quantity_g=quantity)
                )
            else:
                child_ingredients.append(ri)

            mandatory_ingredients_in_child.add(ing_id)

        # Then add non-mandatory ingredients from parents
        for ing_id in all_ingredient_ids:
            if ing_id in mandatory_ingredients_in_child:
                continue  # Already added

            # Randomly decide to include ingredient (50% chance)
            if random.random() < 0.5:
                continue

            # Choose from which parent to take it
            if ing_id in p1_ingredients and ing_id in p2_ingredients:
                # Both have it - interpolate quantity
                p1_qty = p1_ingredients[ing_id].quantity_g
                p2_qty = p2_ingredients[ing_id].quantity_g
                alpha = random.random()
                quantity = p1_qty * alpha + p2_qty * (1 - alpha)
                ingredient = p1_ingredients[ing_id].ingredient
            elif ing_id in p1_ingredients:
                ri = p1_ingredients[ing_id]
                ingredient = ri.ingredient
                quantity = ri.quantity_g
            else:
                ri = p2_ingredients[ing_id]
                ingredient = ri.ingredient
                quantity = ri.quantity_g

            child_ingredients.append(
                RecipeIngredient(ingredient=ingredient, quantity_g=quantity)
            )

        # Ensure minimum ingredients
        if len(child_ingredients) < constraints.min_ingredients:
            # Add random ingredients (excluding mandatory ones already included)
            existing_ids = {ri.ingredient.id for ri in child_ingredients}
            available = [
                ing for ing in self.available_ingredients if ing.id not in existing_ids
            ]

            num_to_add = constraints.min_ingredients - len(child_ingredients)
            if len(available) >= num_to_add:
                for ingredient in random.sample(available, num_to_add):
                    min_q, max_q = self._normalize_bounds(
                        constraints.min_quantity_g,
                        constraints.max_quantity_g,
                        min_positive,
                    )
                    quantity = random.uniform(min_q, max_q)
                    child_ingredients.append(
                        RecipeIngredient(ingredient=ingredient, quantity_g=quantity)
                    )

        # Limit to max ingredients (but never remove mandatory ones)
        if len(child_ingredients) > constraints.max_ingredients:
            # Separate mandatory and non-mandatory
            mandatory_ris = [
                ri for ri in child_ingredients if ri.ingredient.id in mandatory_ids
            ]
            non_mandatory_ris = [
                ri for ri in child_ingredients if ri.ingredient.id not in mandatory_ids
            ]

            # Keep all mandatory + random selection of non-mandatory
            num_non_mandatory_allowed = constraints.max_ingredients - len(mandatory_ris)
            if (
                num_non_mandatory_allowed > 0
                and len(non_mandatory_ris) > num_non_mandatory_allowed
            ):
                non_mandatory_ris = random.sample(
                    non_mandatory_ris, num_non_mandatory_allowed
                )

            child_ingredients = mandatory_ris + non_mandatory_ris

        return Recipe(
            name=f"Recipe_Gen{self.generation}", ingredients=child_ingredients
        )

    def _mutate(self, recipe: Recipe) -> Recipe:
        """Apply mutation to a recipe, preserving mandatory ingredients"""
        constraints = self.criteria.ingredient_constraints
        mandatory_ids = self._get_mandatory_ingredient_ids()
        min_positive = self._min_positive_quantity()
        mutation_type = random.choice(["add", "remove", "quantity", "replace"])

        ingredients = list(recipe.ingredients)

        if mutation_type == "add" and len(ingredients) < constraints.max_ingredients:
            # Add new random ingredient (non-mandatory only, as mandatory are already in recipe)
            existing_ids = {ri.ingredient.id for ri in ingredients}
            available = [
                ing
                for ing in self.available_ingredients
                if ing.id not in existing_ids and ing.id not in mandatory_ids
            ]
            if available:
                new_ingredient = random.choice(available)
                min_q, max_q = self._normalize_bounds(
                    constraints.min_quantity_g,
                    constraints.max_quantity_g,
                    min_positive,
                )
                quantity = random.uniform(min_q, max_q)
                ingredients.append(
                    RecipeIngredient(ingredient=new_ingredient, quantity_g=quantity)
                )

        elif (
            mutation_type == "remove" and len(ingredients) > constraints.min_ingredients
        ):
            # Remove random non-mandatory ingredient
            removable = [
                ri for ri in ingredients if ri.ingredient.id not in mandatory_ids
            ]
            if removable:
                to_remove = random.choice(removable)
                ingredients.remove(to_remove)

        elif mutation_type == "quantity" and ingredients:
            # Modify quantity of random NON-MANDATORY ingredient only
            non_mandatory = [
                ri for ri in ingredients if ri.ingredient.id not in mandatory_ids
            ]

            if non_mandatory:
                ri_to_modify = random.choice(non_mandatory)
                idx = ingredients.index(ri_to_modify)

                # Use global constraints for non-mandatory ingredients
                min_q, max_q = self._normalize_bounds(
                    constraints.min_quantity_g,
                    constraints.max_quantity_g,
                    min_positive,
                )

                # Gaussian perturbation
                current_qty = ri_to_modify.quantity_g
                delta = random.gauss(0, current_qty * 0.2)  # ±20% std dev
                new_qty = max(min_q, min(max_q, current_qty + delta))

                ingredients[idx] = RecipeIngredient(
                    ingredient=ri_to_modify.ingredient, quantity_g=new_qty
                )

        elif mutation_type == "replace" and ingredients:
            # Replace one non-mandatory ingredient with another
            replaceable = [
                ri for ri in ingredients if ri.ingredient.id not in mandatory_ids
            ]
            if replaceable:
                to_replace = random.choice(replaceable)
                idx = ingredients.index(to_replace)

                existing_ids = {ri.ingredient.id for ri in ingredients}
                # Exclude both existing and mandatory ingredients from replacement pool
                available = [
                    ing
                    for ing in self.available_ingredients
                    if ing.id not in existing_ids and ing.id not in mandatory_ids
                ]
                if available:
                    new_ingredient = random.choice(available)
                    min_q, max_q = self._normalize_bounds(
                        constraints.min_quantity_g,
                        constraints.max_quantity_g,
                        min_positive,
                    )
                    quantity = random.uniform(min_q, max_q)
                    ingredients[idx] = RecipeIngredient(
                        ingredient=new_ingredient, quantity_g=quantity
                    )

        return Recipe(
            name=f"Recipe_Mutated_Gen{self.generation}", ingredients=ingredients
        )

    def _optimize_recipe_quantities(self, recipe: Recipe) -> Recipe:
        """
        Optimize quantities for a recipe using numerical optimization.
        Uses current quantities as starting point (seed).
        Only runs if use_quantity_optimization is True.

        Args:
            recipe: Recipe with ingredient combination to optimize

        Returns:
            Recipe with optimized quantities (or original if optimization fails/disabled)
        """
        if not self.use_quantity_optimization or self.quantity_optimizer is None:
            return recipe

        try:
            # Optimize using current quantities as seed
            optimized_recipe, optimized_fitness = (
                self.quantity_optimizer.optimize_recipe(recipe, self.fitness_evaluator)
            )

            # Evaluate original to compare
            original_score = self.fitness_evaluator.evaluate(recipe)

            # Only return optimized version if it's better
            if optimized_fitness > original_score.overall_fitness:
                return optimized_recipe
            else:
                return recipe

        except Exception:
            # If optimization fails, return original recipe
            return recipe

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

    def _select_best_recipes(
        self, population: List[Recipe], fitness_scores: List[RecipeScore]
    ) -> List[dict]:
        """Select and format top N recipes, scaled to target weight"""
        ranked = sorted(
            zip(population, fitness_scores),
            key=lambda x: x[1].overall_fitness,
            reverse=True,
        )
        feasible = [pair for pair in ranked if pair[1].constraints_met]
        if feasible:
            ranked = feasible

        results = []
        for i, (recipe, score) in enumerate(ranked[: self.config.num_results]):
            # Calculate scaling factor to match target weight
            current_weight = recipe.get_total_weight_g()
            target_weight = self.criteria.target_recipe_weight_g
            scaling_factor = (
                target_weight / current_weight if current_weight > 0 else 1.0
            )

            # Scale the recipe to target weight
            from src.models import RecipeIngredient

            scaled_ingredients = [
                RecipeIngredient(
                    ingredient=ri.ingredient, quantity_g=ri.quantity_g * scaling_factor
                )
                for ri in recipe.ingredients
            ]

            # Create scaled recipe
            scaled_recipe = Recipe(
                name=recipe.name,
                ingredients=scaled_ingredients,
                description=recipe.description,
            )

            # Format recipe for output (using scaled values)
            recipe_dict = {
                "rank": i + 1,
                "recipe": scaled_recipe,
                "total_weight_g": round(scaled_recipe.get_total_weight_g(), 1),
                "total_cost_usd": round(scaled_recipe.get_total_cost(), 2),
                "cost_per_100g_usd": round(scaled_recipe.get_cost_per_100g(), 2),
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
            results.append(recipe_dict)

        return results


class RecipeOptimizerFixed:
    """
    Numerical optimizer for recipes with a fixed ingredient set.
    Adjusts only the ingredient quantities using the same desirability-driven
    fitness evaluation as the genetic algorithm variant.
    """

    def __init__(
        self,
        ingredient_repository: IngredientRepository,
        criteria: OptimizationCriteria,
    ):
        """
        Initialize fixed-ingredient optimizer.

        Args:
            ingredient_repository: Repository for resolving ingredient IDs
            criteria: Optimization criteria and constraints
        """
        self.ingredient_repository = ingredient_repository
        self.criteria = criteria
        self.fitness_evaluator = FitnessEvaluator(criteria)
        self.quantity_optimizer = QuantityOptimizer(criteria)

    def optimize(
        self,
        *,
        base_recipe: Optional[Recipe] = None,
        ingredient_ids: Optional[List[str]] = None,
    ) -> OptimizationResult:
        """
        Optimize quantities for a fixed ingredient list.

        Args:
            base_recipe: Existing recipe providing ingredients and initial quantities
            ingredient_ids: Explicit list of ingredient IDs to optimize. Ignored if
                base_recipe is provided.

        Returns:
            OptimizationResult containing the optimized recipe.
        """
        if base_recipe is None and not ingredient_ids:
            raise ValueError(
                "Provide either base_recipe or ingredient_ids for fixed optimization"
            )

        if base_recipe is not None:
            ingredients = [ri.ingredient for ri in base_recipe.ingredients]
            self._validate_fixed_ingredients(ingredients)
            working_recipe = base_recipe
        else:
            ingredients = self._resolve_ingredients(ingredient_ids or [])
            working_recipe = self._create_default_recipe(ingredients)

        logger.info(
            "Starting fixed-ingredient optimization with %d ingredients",
            len(working_recipe.ingredients),
        )

        start_time = time.time()

        baseline_score = self.fitness_evaluator.evaluate(working_recipe)
        logger.debug(
            "Baseline overall fitness: %.4f", baseline_score.overall_fitness
        )

        optimized_recipe, optimized_fitness = self.quantity_optimizer.optimize_recipe(
            working_recipe, self.fitness_evaluator
        )

        # Preserve original naming/description if available
        optimized_recipe.name = working_recipe.name
        optimized_recipe.description = working_recipe.description

        logger.debug(
            "Optimized overall fitness before scaling: %.4f", optimized_fitness
        )

        scaled_recipe = self._scale_to_target_weight(optimized_recipe)
        scaled_score = self.fitness_evaluator.evaluate(scaled_recipe)

        if not scaled_score.constraints_met:
            logger.warning(
                "Optimized recipe violates hard constraints: %s",
                "; ".join(scaled_score.violations),
            )

        logger.debug(
            "Optimized overall fitness after scaling: %.4f",
            scaled_score.overall_fitness,
        )

        result_entry = self._format_recipe_result(scaled_recipe, scaled_score)

        execution_time = time.time() - start_time
        logger.info(
            "Fixed-ingredient optimization completed in %.2f seconds",
            execution_time,
        )

        optimization_result = OptimizationResult(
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

        return optimization_result

    def _resolve_ingredients(self, ingredient_ids: List[str]) -> List[Ingredient]:
        """Resolve ingredient IDs to Ingredient objects and validate them."""
        if not ingredient_ids:
            raise ValueError("ingredient_ids must contain at least one ingredient")

        seen = set()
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
        """Ensure provided ingredients comply with constraints."""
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
                    "Fixed ingredient set includes categories outside the allowed list: "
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
        """Create a baseline recipe using midpoint quantities within constraints."""
        constraints = self.criteria.ingredient_constraints
        quantity_constraints = self._get_mandatory_quantity_constraints()
        min_positive = self._min_positive_quantity()

        recipe_ingredients: List[RecipeIngredient] = []
        for ingredient in ingredients:
            lower, upper = self._resolve_quantity_bounds(
                ingredient.id, quantity_constraints, constraints.min_quantity_g, constraints.max_quantity_g
            )
            lower, upper = self._normalize_bounds(lower, upper, min_positive)
            default_quantity = (lower + upper) / 2.0
            recipe_ingredients.append(
                RecipeIngredient(ingredient=ingredient, quantity_g=default_quantity)
            )

        return Recipe(name="FixedRecipe", ingredients=recipe_ingredients)

    def _scale_to_target_weight(self, recipe: Recipe) -> Recipe:
        """Scale recipe quantities to match the target weight."""
        current_weight = recipe.get_total_weight_g()
        target_weight = self.criteria.target_recipe_weight_g

        if current_weight <= 0:
            return recipe

        scaling_factor = target_weight / current_weight
        if abs(scaling_factor - 1.0) < 1e-6:
            return recipe

        scaled_ingredients = [
            RecipeIngredient(
                ingredient=ri.ingredient, quantity_g=ri.quantity_g * scaling_factor
            )
            for ri in recipe.ingredients
        ]

        return Recipe(
            name=recipe.name,
            ingredients=scaled_ingredients,
            description=recipe.description,
        )

    def _format_recipe_result(self, recipe: Recipe, score: RecipeScore) -> Dict[str, object]:
        """Format the optimized recipe into the standard result structure."""
        return {
            "rank": 1,
            "recipe": recipe,
            "total_weight_g": round(recipe.get_total_weight_g(), 1),
            "total_cost_usd": round(recipe.get_total_cost(), 2),
            "cost_per_100g_usd": round(recipe.get_cost_per_100g(), 2),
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

    def _get_mandatory_quantity_constraints(self) -> Dict[str, Tuple[Optional[float], Optional[float]]]:
        """Extract quantity constraints for mandatory ingredients."""
        constraints = self.criteria.ingredient_constraints
        quantity_constraints: Dict[str, Tuple[Optional[float], Optional[float]]] = {}

        for item in constraints.mandatory_ingredient_ids:
            if isinstance(item, MandatoryIngredient):
                quantity_constraints[item.ingredient_id] = (
                    item.min_quantity_g,
                    item.max_quantity_g,
                )

        return quantity_constraints

    @staticmethod
    def _resolve_quantity_bounds(
        ingredient_id: str,
        mandatory_constraints: Dict[str, Tuple[Optional[float], Optional[float]]],
        global_min: float,
        global_max: float,
    ) -> Tuple[float, float]:
        """Resolve quantity bounds for an ingredient considering mandatory overrides."""
        if ingredient_id in mandatory_constraints:
            min_qty, max_qty = mandatory_constraints[ingredient_id]
            lower = min_qty if min_qty is not None else global_min
            upper = max_qty if max_qty is not None else global_max
        else:
            lower = global_min
            upper = global_max

        if lower > upper:
            raise ValueError(
                f"Invalid quantity bounds for ingredient '{ingredient_id}': {lower} > {upper}"
            )

        return lower, upper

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


class RecipeOptimizerDehydratedFixed(RecipeOptimizerFixed):
    """
    Optimizes raw ingredient quantities while evaluating dehydrated recipes.

    Raw ingredients are optimized and scaled, but fitness and constraints are
    applied to the dehydrated version of the recipe (after moisture removal).
    """

    def __init__(
        self,
        ingredient_repository: IngredientRepository,
        criteria: OptimizationCriteria,
        target_moisture_percent: Optional[float] = None,
    ):
        super().__init__(ingredient_repository, criteria)
        self.dehydrator = Dehydration(target_moisture_percent)
        self._base_fitness_evaluator = self.fitness_evaluator
        self.fitness_evaluator = DehydratedFitnessAdapter(
            base_evaluator=self._base_fitness_evaluator, dehydrator=self.dehydrator
        )

    def optimize(
        self,
        *,
        base_recipe: Optional[Recipe] = None,
        ingredient_ids: Optional[List[str]] = None,
    ) -> OptimizationResult:
        if base_recipe is None and not ingredient_ids:
            raise ValueError(
                "Provide either base_recipe or ingredient_ids for fixed optimization"
            )

        if base_recipe is not None:
            ingredients = [ri.ingredient for ri in base_recipe.ingredients]
            self._validate_fixed_ingredients(ingredients)
            working_recipe = base_recipe
        else:
            ingredients = self._resolve_ingredients(ingredient_ids or [])
            working_recipe = self._create_default_recipe(ingredients)

        logger.info(
            "Starting dehydrated fixed optimization with %d ingredients",
            len(working_recipe.ingredients),
        )

        start_time = time.time()

        baseline_score = self.fitness_evaluator.evaluate(working_recipe)
        logger.debug(
            "Baseline dehydrated fitness: %.4f", baseline_score.overall_fitness
        )

        optimized_recipe, optimized_fitness = self.quantity_optimizer.optimize_recipe(
            working_recipe, self.fitness_evaluator
        )

        optimized_recipe.name = working_recipe.name
        optimized_recipe.description = working_recipe.description

        logger.debug(
            "Optimized dehydrated fitness before scaling: %.4f", optimized_fitness
        )

        scaled_raw_recipe, scaled_dehydrated_recipe = (
            self._scale_raw_recipe_to_dehydrated_target(optimized_recipe)
        )

        scaled_score = self.fitness_evaluator.evaluate(scaled_raw_recipe)
        if not scaled_score.constraints_met:
            logger.warning(
                "Optimized recipe violates hard constraints: %s",
                "; ".join(scaled_score.violations),
            )
        logger.debug(
            "Optimized dehydrated fitness after scaling: %.4f",
            scaled_score.overall_fitness,
        )

        result_entry = self._format_dehydrated_recipe_result(
            raw_recipe=scaled_raw_recipe,
            dehydrated_recipe=scaled_dehydrated_recipe,
            score=scaled_score,
        )

        execution_time = time.time() - start_time
        logger.info(
            "Dehydrated fixed optimization completed in %.2f seconds",
            execution_time,
        )

        optimization_result = OptimizationResult(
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

        return optimization_result

    def _scale_raw_recipe_to_dehydrated_target(
        self, recipe: Recipe
    ) -> Tuple[Recipe, Recipe]:
        target_weight = self.criteria.target_recipe_weight_g
        dehydrated_recipe = self.dehydrator.dehydrate_recipe(recipe)
        current_weight = dehydrated_recipe.get_total_weight_g()

        if current_weight <= 0:
            return recipe, dehydrated_recipe

        scaling_factor = target_weight / current_weight
        if abs(scaling_factor - 1.0) < 1e-9:
            return recipe, dehydrated_recipe

        scaled_ingredients = [
            RecipeIngredient(
                ingredient=ri.ingredient, quantity_g=ri.quantity_g * scaling_factor
            )
            for ri in recipe.ingredients
        ]

        scaled_recipe = Recipe(
            name=recipe.name,
            ingredients=scaled_ingredients,
            description=recipe.description,
        )

        scaled_dehydrated_recipe = self.dehydrator.dehydrate_recipe(scaled_recipe)
        return scaled_recipe, scaled_dehydrated_recipe

    def _format_dehydrated_recipe_result(
        self, raw_recipe: Recipe, dehydrated_recipe: Recipe, score: RecipeScore
    ) -> Dict[str, object]:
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
