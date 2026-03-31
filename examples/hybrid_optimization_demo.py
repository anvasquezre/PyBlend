"""
Demonstration of hybrid optimization with numerical quantity refinement.
Compares genetic algorithm alone vs. GA + numerical optimization.
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import (
    CostConstraints,
    GeneticAlgorithmConfig,
    IngredientConstraints,
    MandatoryIngredient,
    NutritionalTargets,
    OptimizationCriteria,
    OptimizationObjectives,
)
from src.recipe_optimization.optimizer import RecipeOptimizer
from src.repositories import CSVIngredientRepository


def main():
    """Demonstrate hybrid optimization"""

    # Initialize repository
    csv_path = Path(__file__).parent.parent / "data" / "ingredients.csv"
    repository = CSVIngredientRepository(str(csv_path))

    # Get specific ingredients
    chicken = repository.get_by_id("1")  # Chicken Breast
    quinoa = repository.get_by_id("4")  # Quinoa
    spinach = repository.get_by_id("5")  # Spinach

    print("=" * 80)
    print(" Hybrid Optimization Demo: GA + Numerical Optimization")
    print("=" * 80)
    print()

    # Define optimization criteria with specific quantity constraints
    criteria = OptimizationCriteria(
        nutritional_targets=NutritionalTargets(
            min_protein_g=25.0,
            max_protein_g=35.0,
            min_fiber_g=5.0,
            max_energy_kcal=400.0,
            min_iron_mg=3.0,
        ),
        cost_constraints=CostConstraints(
            max_cost_per_kg=12.0,
        ),
        ingredient_constraints=IngredientConstraints(
            min_ingredients=3,
            max_ingredients=5,
            mandatory_ingredient_ids=[
                MandatoryIngredient(
                    ingredient_id=chicken.id,
                    min_quantity_g=100.0,
                    max_quantity_g=150.0,
                ),
                MandatoryIngredient(
                    ingredient_id=quinoa.id,
                    min_quantity_g=50.0,
                    max_quantity_g=100.0,
                ),
                spinach.id,  # No specific limits
            ],
            allowed_categories=["Protein", "Grain", "Vegetable", "Legume"],
        ),
        objectives=OptimizationObjectives(
            nutrition_weight=3.0,
            cost_weight=1.0,
        ),
    )

    config = GeneticAlgorithmConfig(
        population_size=30,
        num_generations=20,
        mutation_rate=0.2,
        crossover_rate=0.8,
        random_seed=42,
        num_results=3,
    )

    # Test 1: Genetic Algorithm alone
    print("Test 1: Genetic Algorithm Only")
    print("-" * 80)

    optimizer_ga_only = RecipeOptimizer(
        repository, criteria, config, use_quantity_optimization=False
    )
    result_ga = optimizer_ga_only.optimize()

    print(f"\nOptimization completed in {result_ga.execution_time_seconds:.2f}s")
    print(f"Best fitness: {result_ga.best_fitness:.6f}")
    print(f"Average fitness: {result_ga.average_fitness:.6f}")

    if result_ga.optimized_recipes:
        best = result_ga.optimized_recipes[0]
        print(f"\nBest Recipe: {best['recipe_name']}")
        print(f"  Total weight: {best['total_weight_g']:.1f}g")
        print(f"  Cost: ${best['total_cost_usd']:.2f}")
        print(f"  Fitness: {best['scores']['overall_fitness']:.6f}")
        print(f"  Nutrition score: {best['scores']['nutrition_score']:.6f}")
        print(f"  Cost score: {best['scores']['cost_score']:.6f}")
        print("\n  Ingredients:")
        for ing in best["ingredients"]:
            mandatory_marker = ""
            if ing["name"] == chicken.name:
                mandatory_marker = " (MANDATORY: 100-150g)"
            elif ing["name"] == quinoa.name:
                mandatory_marker = " (MANDATORY: 50-100g)"
            elif ing["name"] == spinach.name:
                mandatory_marker = " (MANDATORY)"
            print(f"    - {ing['name']}: {ing['quantity_g']:.1f}g{mandatory_marker}")

    print()
    print()

    # Test 2: Genetic Algorithm + Numerical Optimization
    print("Test 2: Genetic Algorithm + Numerical Optimization")
    print("-" * 80)

    optimizer_hybrid = RecipeOptimizer(
        repository, criteria, config, use_quantity_optimization=True
    )
    result_hybrid = optimizer_hybrid.optimize()

    print(f"\nOptimization completed in {result_hybrid.execution_time_seconds:.2f}s")
    print(f"Best fitness: {result_hybrid.best_fitness:.6f}")
    print(f"Average fitness: {result_hybrid.average_fitness:.6f}")

    if result_hybrid.optimized_recipes:
        best = result_hybrid.optimized_recipes[0]
        print(f"\nBest Recipe: {best['recipe_name']}")
        print(f"  Total weight: {best['total_weight_g']:.1f}g")
        print(f"  Cost: ${best['total_cost_usd']:.2f}")
        print(f"  Fitness: {best['scores']['overall_fitness']:.6f}")
        print(f"  Nutrition score: {best['scores']['nutrition_score']:.6f}")
        print(f"  Cost score: {best['scores']['cost_score']:.6f}")
        print("\n  Ingredients:")
        for ing in best["ingredients"]:
            mandatory_marker = ""
            if ing["name"] == chicken.name:
                mandatory_marker = " (MANDATORY: 100-150g)"
            elif ing["name"] == quinoa.name:
                mandatory_marker = " (MANDATORY: 50-100g)"
            elif ing["name"] == spinach.name:
                mandatory_marker = " (MANDATORY)"
            print(f"    - {ing['name']}: {ing['quantity_g']:.1f}g{mandatory_marker}")

    print()
    print()

    # Comparison
    print("=" * 80)
    print(" COMPARISON")
    print("=" * 80)
    print("\nGA Only:")
    print(f"  Best Fitness: {result_ga.best_fitness:.6f}")
    print(f"  Time: {result_ga.execution_time_seconds:.2f}s")

    print("\nGA + Numerical Optimization:")
    print(f"  Best Fitness: {result_hybrid.best_fitness:.6f}")
    print(f"  Time: {result_hybrid.execution_time_seconds:.2f}s")

    improvement = (
        (result_hybrid.best_fitness - result_ga.best_fitness)
        / result_ga.best_fitness
        * 100
    )
    print(f"\nImprovement: {improvement:+.2f}%")

    if improvement > 0:
        print("✅ Numerical optimization improved the results!")
    elif improvement < -0.1:
        print("⚠️ Numerical optimization performed worse")
    else:
        print("➡️ Similar performance")

    print()


if __name__ == "__main__":
    main()
