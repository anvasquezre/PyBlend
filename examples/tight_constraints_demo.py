"""
Advanced demo showing where inline optimization excels.

This uses very tight nutritional constraints where precise quantities matter.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import (
    GeneticAlgorithmConfig,
    IngredientConstraints,
    MandatoryIngredient,
    NutritionalTargets,
    OptimizationCriteria,
    OptimizationObjectives,
)
from src.recipe_optimization.optimizer import RecipeOptimizer
from src.repositories import CSVIngredientRepository


def run_test(use_inline_opt: bool):
    csv_path = Path(__file__).parent.parent / "data" / "ingredients.csv"
    repo = CSVIngredientRepository(str(csv_path))

    # VERY tight nutritional targets - requires precise quantities
    nutritional_targets = NutritionalTargets(
        min_energy_kcal=95,  # Target: ~100 kcal/100g (very tight ±5%)
        max_energy_kcal=105,
        min_protein_g=7.5,  # Target: ~8g/100g (tight ±6%)
        max_protein_g=8.5,
        min_carbohydrate_g=14,  # Target: ~15g/100g (tight ±7%)
        max_carbohydrate_g=16,
        min_fat_g=2.5,  # Target: ~3g/100g (tight ±17%)
        max_fat_g=3.5,
    )

    criteria = OptimizationCriteria(
        nutritional_targets=nutritional_targets,
        ingredient_constraints=IngredientConstraints(
            mandatory_ingredient_ids=[
                MandatoryIngredient(
                    ingredient_id="1", min_quantity_g=80, max_quantity_g=120
                ),
                "5",
            ],
            min_ingredients=5,
            max_ingredients=7,
            min_quantity_g=20,
            max_quantity_g=150,
        ),
        objectives=OptimizationObjectives(nutrition_weight=2.0, cost_weight=1.0),
        target_recipe_weight_g=500.0,
    )

    config = GeneticAlgorithmConfig(
        population_size=25,
        num_generations=15,
        mutation_rate=0.25,
        elitism_count=3,
        random_seed=123,
    )

    optimizer = RecipeOptimizer(
        ingredient_repository=repo,
        criteria=criteria,
        config=config,
        use_quantity_optimization=use_inline_opt,
    )

    start = time.time()
    result = optimizer.optimize()
    elapsed = time.time() - start

    return result, elapsed


def main():
    print("=" * 80)
    print(" Tight Constraints Demo - Where Inline Optimization Shines")
    print("=" * 80)
    print("\nVery tight nutritional targets:")
    print("  Energy: 95-105 kcal/100g (±5%)")
    print("  Protein: 7.5-8.5 g/100g (±6%)")
    print("  Carbs: 14-16 g/100g (±7%)")
    print("  Fat: 2.5-3.5 g/100g (±17%)")
    print("\nThese tight ranges require precise quantity tuning!\n")

    print("Test 1: GA with Random Quantities")
    print("-" * 80)
    result1, time1 = run_test(False)
    print(f"Completed in {time1:.2f}s")
    print(f"Best fitness: {result1.best_fitness:.6f}")
    if result1.optimized_recipes:
        best = result1.optimized_recipes[0]
        print(f"Nutrition score: {best['scores']['nutrition_score']:.6f}")
        print(f"Violations: {best['violations']}")

    print("\n\nTest 2: GA with Inline Numerical Optimization")
    print("-" * 80)
    result2, time2 = run_test(True)
    print(f"Completed in {time2:.2f}s")
    print(f"Best fitness: {result2.best_fitness:.6f}")
    if result2.optimized_recipes:
        best = result2.optimized_recipes[0]
        print(f"Nutrition score: {best['scores']['nutrition_score']:.6f}")
        print(f"Violations: {best['violations']}")

    print("\n\n" + "=" * 80)
    print(" RESULTS")
    print("=" * 80)
    improvement = (
        (result2.best_fitness - result1.best_fitness) / max(result1.best_fitness, 0.001)
    ) * 100
    print(f"\nFitness Improvement: {improvement:+.2f}%")
    print(f"Time: {time1:.2f}s → {time2:.2f}s (overhead: {time2-time1:.2f}s)")

    if improvement > 10:
        print("\n✅ EXCELLENT! Inline optimization provides major improvement!")
        print("   Precise quantity tuning is crucial for tight constraints.")
    elif improvement > 3:
        print("\n✅ GOOD! Inline optimization helps meet tight constraints.")
    else:
        print("\n→ Comparable performance.")


if __name__ == "__main__":
    main()
