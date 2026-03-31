"""
Quick demo of Recipe Optimization - shortened for testing.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import (
    CostConstraints,
    GeneticAlgorithmConfig,
    IngredientConstraints,
    NutritionalTargets,
    OptimizationCriteria,
    OptimizationObjectives,
)
from src.recipe_optimization import RecipeOptimizer
from src.repositories import CSVIngredientRepository


def print_result(result, title):
    """Print optimization result"""
    print("\n" + "=" * 80)
    print(f" {title}")
    print("=" * 80)

    print("\nStatistics:")
    print(f"  Generations: {result.generations_run}")
    print(f"  Best Fitness: {result.best_fitness:.4f}")
    print(f"  Time: {result.execution_time_seconds:.2f}s")

    print("\n🏆 Top Optimized Recipes:\n")

    for recipe_data in result.optimized_recipes[:2]:  # Show top 2
        print(f"\n  Rank #{recipe_data['rank']}: {recipe_data['recipe_name']}")
        print(f"  Overall Fitness: {recipe_data['scores']['overall_fitness']:.4f} ⭐")
        print(f"  Cost: ${recipe_data['cost_per_100g_usd']:.2f}/100g")
        print(
            f"  Ingredients: {', '.join(i['name'] for i in recipe_data['ingredients'])}"
        )


def main():
    print("=" * 80)
    print(" Recipe Optimization Demo - Genetic Algorithms")
    print("=" * 80)

    data_path = Path(__file__).parent.parent / "data" / "ingredients.csv"
    repository = CSVIngredientRepository(str(data_path))

    # Demo 1: High-protein, low-cost
    print("\n\n>>> Demo 1: High-Protein, Budget-Friendly Recipe")
    criteria1 = OptimizationCriteria(
        nutritional_targets=NutritionalTargets(
            min_protein_g=20.0,
            max_fat_g=15.0,
            max_energy_kcal=300.0,
        ),
        cost_constraints=CostConstraints(max_cost_per_kg=8.0, cost_weight=2.0),
        ingredient_constraints=IngredientConstraints(
            min_ingredients=3,
            max_ingredients=6,
            allowed_categories=["Protein", "Grain", "Vegetable", "Legume"],
        ),
        objectives=OptimizationObjectives(nutrition_weight=2.0, cost_weight=1.5),
    )

    config = GeneticAlgorithmConfig(
        population_size=30,
        num_generations=30,
        num_results=3,
        random_seed=42,
    )

    optimizer = RecipeOptimizer(repository, criteria1, config)
    result1 = optimizer.optimize()
    print_result(result1, "High-Protein Budget Recipe Results")

    # Demo 2: Low-calorie balanced
    print("\n\n>>> Demo 2: Low-Calorie, Balanced Nutrition")
    criteria2 = OptimizationCriteria(
        nutritional_targets=NutritionalTargets(
            min_protein_g=10.0,
            max_protein_g=20.0,
            min_fiber_g=5.0,
            max_energy_kcal=150.0,
            min_vitamin_c_mg=10.0,
        ),
        ingredient_constraints=IngredientConstraints(
            min_ingredients=4,
            max_ingredients=7,
            allowed_categories=["Vegetable", "Fruit", "Protein", "Grain"],
        ),
        objectives=OptimizationObjectives(nutrition_weight=3.0, cost_weight=1.0),
    )

    config2 = GeneticAlgorithmConfig(
        population_size=30,
        num_generations=1000,
        num_results=3,
        random_seed=123,
    )

    optimizer2 = RecipeOptimizer(repository, criteria2, config2)
    result2 = optimizer2.optimize()
    print_result(result2, "Low-Calorie Balanced Recipe Results")

    # Demo 3: Mandatory ingredients
    print("\n\n>>> Demo 3: Recipe with Quinoa & Spinach (Mandatory)")
    quinoa = repository.find_by_name("Quinoa")
    spinach = repository.find_by_name("Spinach")

    criteria3 = OptimizationCriteria(
        nutritional_targets=NutritionalTargets(
            min_protein_g=12.0,
            min_fiber_g=4.0,
            max_energy_kcal=250.0,
        ),
        ingredient_constraints=IngredientConstraints(
            mandatory_ingredient_ids=[quinoa.id, spinach.id],
            min_ingredients=4,
            max_ingredients=6,
        ),
        objectives=OptimizationObjectives(nutrition_weight=2.0, cost_weight=1.0),
    )

    config3 = GeneticAlgorithmConfig(
        population_size=30,
        num_generations=30,
        num_results=3,
        random_seed=456,
    )

    optimizer3 = RecipeOptimizer(repository, criteria3, config3)
    result3 = optimizer3.optimize()
    print_result(result3, "Recipe with Mandatory Ingredients")

    print("\n" + "=" * 80)
    print(" ✓ All Demos Completed Successfully!")
    print("=" * 80)
    print("\nFeatures demonstrated:")
    print("  ✓ Multi-objective optimization (nutrition + cost)")
    print("  ✓ Genetic algorithm with evolutionary operators")
    print("  ✓ Desirability functions for trade-offs")
    print("  ✓ Flexible constraints (mandatory/forbidden ingredients)")
    print("  ✓ Category filtering")
    print("  ✓ Nutritional targets (ranges and minimums)")
    print("=" * 80)


if __name__ == "__main__":
    main()
