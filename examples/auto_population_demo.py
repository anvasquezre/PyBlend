"""
Demonstration of automatic population sizing in recipe optimization.
When population_size=None, the optimizer automatically calculates an appropriate
population size based on the number of available ingredients.
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import (
    CostConstraints,
    GeneticAlgorithmConfig,
    IngredientConstraints,
    NutritionalTargets,
    OptimizationCriteria,
    OptimizationObjectives,
)
from src.recipe_optimization.optimizer import RecipeOptimizer
from src.repositories import CSVIngredientRepository


def main():
    """Demonstrate automatic population sizing"""

    # Initialize repository
    csv_path = Path(__file__).parent.parent / "data" / "ingredients.csv"
    repository = CSVIngredientRepository(str(csv_path))

    print(f"Total ingredients in database: {len(repository.get_all())}")
    print()

    # Define optimization criteria
    # High-protein, budget-friendly recipe
    criteria = OptimizationCriteria(
        nutritional_targets=NutritionalTargets(
            min_protein_g=20.0,  # Lowered for achievability
            max_energy_kcal=500.0,  # Increased for flexibility
        ),
        cost_constraints=CostConstraints(
            max_cost_per_kg=10.0,  # More reasonable constraint
        ),
        ingredient_constraints=IngredientConstraints(
            min_ingredients=3,
            max_ingredients=6,
            min_quantity_g=20.0,
            max_quantity_g=150.0,
            allowed_categories=[
                "Protein",
                "Grain",
                "Vegetable",
                "Legume",
            ],  # Focus on nutritious categories
        ),
        objectives=OptimizationObjectives(
            nutrition_weight=2.0,
            cost_weight=1.0,
        ),
    )

    # Test 1: With automatic population sizing (population_size=None)
    print("=" * 70)
    print("TEST 1: Automatic Population Sizing (population_size=None)")
    print("=" * 70)

    config_auto = GeneticAlgorithmConfig(
        population_size=None,  # Auto-calculate based on available ingredients
        num_generations=15,
        mutation_rate=0.15,
        crossover_rate=0.7,
        elitism_count=2,
        target_fitness=0.9,
    )

    optimizer_auto = RecipeOptimizer(
        ingredient_repository=repository,
        criteria=criteria,
        config=config_auto,
    )

    print(
        f"Available ingredients after constraints: {len(optimizer_auto.available_ingredients)}"
    )
    print(f"Effective population size: {optimizer_auto.effective_population_size}")
    print()

    result_auto = optimizer_auto.optimize()

    print(
        f"\nOptimization completed in {result_auto.execution_time_seconds:.2f} seconds"
    )
    print(f"Generations run: {result_auto.generations_run}")
    print(f"Total evaluations: {result_auto.total_evaluations}")
    print(f"Best fitness: {result_auto.best_fitness:.4f}")
    print(f"Average fitness: {result_auto.average_fitness:.4f}")

    # Show best recipe
    if result_auto.optimized_recipes:
        best_recipe = result_auto.optimized_recipes[0]
        print(f"\nBest Recipe: {best_recipe['recipe_name']}")
        print(f"  Total weight: {best_recipe['total_weight_g']:.1f}g")
        print(f"  Total cost: ${best_recipe['total_cost_usd']:.2f}")
        print(f"  Fitness score: {best_recipe['scores']['overall_fitness']:.4f}")
        print(f"  Ingredients ({len(best_recipe['ingredients'])}):")
        for ing in best_recipe["ingredients"]:
            print(f"    - {ing['name']}: {ing['quantity_g']:.1f}g")

    print()

    # Test 2: With fixed population size for comparison
    print("=" * 70)
    print("TEST 2: Fixed Population Size (population_size=50)")
    print("=" * 70)

    config_fixed = GeneticAlgorithmConfig(
        population_size=50,  # Fixed size
        num_generations=15,
        mutation_rate=0.15,
        crossover_rate=0.7,
        elitism_count=2,
        target_fitness=0.9,
    )

    optimizer_fixed = RecipeOptimizer(
        ingredient_repository=repository,
        criteria=criteria,
        config=config_fixed,
    )

    print(
        f"Available ingredients after constraints: {len(optimizer_fixed.available_ingredients)}"
    )
    print(f"Effective population size: {optimizer_fixed.effective_population_size}")
    print()

    result_fixed = optimizer_fixed.optimize()

    print(
        f"\nOptimization completed in {result_fixed.execution_time_seconds:.2f} seconds"
    )
    print(f"Generations run: {result_fixed.generations_run}")
    print(f"Total evaluations: {result_fixed.total_evaluations}")
    print(f"Best fitness: {result_fixed.best_fitness:.4f}")
    print(f"Average fitness: {result_fixed.average_fitness:.4f}")

    # Show best recipe
    if result_fixed.optimized_recipes:
        best_recipe = result_fixed.optimized_recipes[0]
        print(f"\nBest Recipe: {best_recipe['recipe_name']}")
        print(f"  Total weight: {best_recipe['total_weight_g']:.1f}g")
        print(f"  Total cost: ${best_recipe['total_cost_usd']:.2f}")
        print(f"  Fitness score: {best_recipe['scores']['overall_fitness']:.4f}")
        print(f"  Ingredients ({len(best_recipe['ingredients'])}):")
        for ing in best_recipe["ingredients"]:
            print(f"    - {ing['name']}: {ing['quantity_g']:.1f}g")

    print()

    # Comparison
    print("=" * 70)
    print("COMPARISON")
    print("=" * 70)
    print(
        f"Auto sizing - Population: {optimizer_auto.effective_population_size}, "
        f"Best fitness: {result_auto.best_fitness:.4f}, "
        f"Time: {result_auto.execution_time_seconds:.2f}s"
    )
    print(
        f"Fixed sizing - Population: {optimizer_fixed.effective_population_size}, "
        f"Best fitness: {result_fixed.best_fitness:.4f}, "
        f"Time: {result_fixed.execution_time_seconds:.2f}s"
    )


if __name__ == "__main__":
    main()
