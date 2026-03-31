"""
Demonstration of inline numerical optimization during GA iterations.

This demo shows the new approach where numerical optimization runs after
every mutation and crossover operation, using random quantities as seeds.

This is different from the previous "batch" approach where optimization
was applied only at the end to the top recipes.
"""

import sys
import time
from pathlib import Path

# Add parent directory to path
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


def run_optimization(use_inline_optimization: bool):
    """Run optimization with or without inline numerical optimization."""
    # Create repository
    csv_path = Path(__file__).parent.parent / "data" / "ingredients.csv"
    repo = CSVIngredientRepository(str(csv_path))

    # Define nutritional targets (per 100g)
    nutritional_targets = NutritionalTargets(
        min_protein_g=8.0,  # ~40g for 500g recipe
        max_protein_g=12.0,  # ~60g for 500g recipe
        min_carbohydrate_g=10.0,  # ~50g for 500g recipe
        max_carbohydrate_g=15.0,  # ~75g for 500g recipe
        min_fiber_g=1.5,  # ~7.5g for 500g recipe
    )

    # Constraints
    ingredient_constraints = IngredientConstraints(
        mandatory_ingredient_ids=[
            MandatoryIngredient(
                ingredient_id="1", min_quantity_g=100, max_quantity_g=150
            ),  # Chicken
            "5",  # Spinach
        ],
        min_ingredients=4,
        max_ingredients=6,
        min_quantity_g=10,
        max_quantity_g=200,
    )
    cost_constraints = CostConstraints(
        max_cost_per_kg=8.0,  # Target $8/kg
    )

    # Optimization objectives - balanced
    objectives = OptimizationObjectives(
        nutrition_weight=1.0,
        cost_weight=1.0,
    )

    # Optimization criteria
    criteria = OptimizationCriteria(
        nutritional_targets=nutritional_targets,
        ingredient_constraints=ingredient_constraints,
        cost_constraints=cost_constraints,
        objectives=objectives,
        target_recipe_weight_g=500.0,
    )

    # Config - fewer generations since we optimize more frequently
    config = GeneticAlgorithmConfig(
        population_size=20,  # Small population for quick test
        num_generations=10,  # Few generations for quick test
        mutation_rate=0.3,
        elitism_count=2,
        random_seed=42,
    )

    # Create optimizer
    optimizer = RecipeOptimizer(
        ingredient_repository=repo,
        criteria=criteria,
        config=config,
        use_quantity_optimization=use_inline_optimization,
    )

    # Optimize
    start = time.time()
    result = optimizer.optimize()
    elapsed = time.time() - start

    return result, elapsed


def main():
    """Main demo."""
    print("=" * 80)
    print(" Inline Numerical Optimization Demo")
    print("=" * 80)
    print("\nComparing two approaches:")
    print("1. GA Only: Random quantities from genetic operations")
    print("2. GA + Inline Optimization: Quantities optimized after each GA operation")
    print(
        "\nNote: Inline optimization uses random quantities as seeds for scipy.optimize"
    )
    print()

    # Test 1: GA Only
    print("\nTest 1: Genetic Algorithm Only (Random Quantities)")
    print("-" * 80)
    result_ga, time_ga = run_optimization(use_inline_optimization=False)

    print(f"\nOptimization completed in {time_ga:.2f}s")
    print(f"Best fitness: {result_ga.best_fitness:.6f}")
    print(f"Average fitness: {result_ga.average_fitness:.6f}")
    print(f"Generations: {result_ga.generations_run}")
    print(f"Total evaluations: {result_ga.total_evaluations}")
    print(f"Number of recipes found: {len(result_ga.optimized_recipes)}")

    if result_ga.optimized_recipes and len(result_ga.optimized_recipes) > 0:
        best = result_ga.optimized_recipes[0]
        print(f"\nBest Recipe: {best['recipe_name']}")
        print(f"  Total weight: {best['total_weight_g']:.1f}g")
        print(f"  Cost: ${best['total_cost_usd']:.2f}")
        print(f"  Overall fitness: {best['scores']['overall_fitness']:.4f}")
        print(f"  Nutrition score: {best['scores']['nutrition_score']:.4f}")
        print(f"  Cost score: {best['scores']['cost_score']:.4f}")
        print("  Ingredients:")
        for ing in best["ingredients"]:
            print(f"    - {ing['name']}: {ing['quantity_g']:.1f}g")
    else:
        print("\n⚠️ No recipes found!")

    # Test 2: GA + Inline Optimization
    print("\n\nTest 2: GA + Inline Numerical Optimization")
    print("-" * 80)
    print("(Optimizing quantities after every mutation/crossover)")
    result_hybrid, time_hybrid = run_optimization(use_inline_optimization=True)

    print(f"\nOptimization completed in {time_hybrid:.2f}s")
    print(f"Best fitness: {result_hybrid.best_fitness:.6f}")
    print(f"Average fitness: {result_hybrid.average_fitness:.6f}")
    print(f"Generations: {result_hybrid.generations_run}")
    print(f"Total evaluations: {result_hybrid.total_evaluations}")
    print(f"Number of recipes found: {len(result_hybrid.optimized_recipes)}")

    if result_hybrid.optimized_recipes and len(result_hybrid.optimized_recipes) > 0:
        best = result_hybrid.optimized_recipes[0]
        print(f"\nBest Recipe: {best['recipe_name']}")
        print(f"  Total weight: {best['total_weight_g']:.1f}g")
        print(f"  Cost: ${best['total_cost_usd']:.2f}")
        print(f"  Overall fitness: {best['scores']['overall_fitness']:.4f}")
        print(f"  Nutrition score: {best['scores']['nutrition_score']:.4f}")
        print(f"  Cost score: {best['scores']['cost_score']:.4f}")
        print("  Ingredients:")
        for ing in best["ingredients"]:
            print(f"    - {ing['name']}: {ing['quantity_g']:.1f}g")
    else:
        print("\n⚠️ No recipes found!")

    # Comparison
    if not result_ga.optimized_recipes or not result_hybrid.optimized_recipes:
        print("\n⚠️ Cannot compare - one or both optimizations failed to find recipes")
        return
    print("\n\n" + "=" * 80)
    print(" COMPARISON")
    print("=" * 80)
    print("\nGA Only (Random Quantities):")
    print(f"  Best Fitness: {result_ga.best_fitness:.6f}")
    print(
        f"  Nutrition Score: {result_ga.optimized_recipes[0]['scores']['nutrition_score']:.6f}"
    )
    print(f"  Time: {time_ga:.2f}s")
    print(f"  Evaluations: {result_ga.total_evaluations}")

    print("\nGA + Inline Optimization:")
    print(f"  Best Fitness: {result_hybrid.best_fitness:.6f}")
    print(
        f"  Nutrition Score: {result_hybrid.optimized_recipes[0]['scores']['nutrition_score']:.6f}"
    )
    print(f"  Time: {time_hybrid:.2f}s")
    print(f"  Evaluations: {result_hybrid.total_evaluations}")

    fitness_improvement = (
        (result_hybrid.best_fitness - result_ga.best_fitness)
        / max(result_ga.best_fitness, 0.001)
        * 100
    )
    print(f"\nFitness Improvement: {fitness_improvement:+.2f}%")
    print(
        f"Time Overhead: {time_hybrid - time_ga:.2f}s ({(time_hybrid/time_ga - 1)*100:+.1f}%)"
    )

    if fitness_improvement > 5:
        print("\n✅ Significant improvement with inline optimization!")
    elif fitness_improvement > 1:
        print("\n➡️ Modest improvement with inline optimization")
    else:
        print(
            "\n⚠️ Similar performance (problem may not benefit from quantity optimization)"
        )

    print("\n" + "=" * 80)
    print("Key Insight:")
    print("Inline optimization finds better quantities by using scipy.optimize")
    print("at each GA step, effectively creating a memetic algorithm that")
    print("combines global search (GA) with local refinement (numerical opt).")
    print("=" * 80)


if __name__ == "__main__":
    main()
