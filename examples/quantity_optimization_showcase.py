"""
Showcase the power of numerical quantity optimization.

This demo demonstrates the hybrid optimization approach that combines:
1. Genetic Algorithm (GA): Explores discrete search space (ingredient combinations)
2. Numerical Optimization: Refines continuous search space (ingredient quantities)

The hybrid approach can find better solutions by:
- Using GA to discover promising ingredient combinations
- Using scipy.optimize to fine-tune quantities for optimal nutrition/cost

Note: The effectiveness of numerical optimization depends on the problem constraints.
When the GA already finds near-optimal solutions, numerical refinement may show minimal improvement.
"""

import sys
import time
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.optimization import (
    GeneticAlgorithmConfig,
    IngredientConstraints,
    MandatoryIngredient,
    NutritionalTargets,
    OptimizationCriteria,
    OptimizationObjectives,
)
from src.models.recipe import Recipe
from src.recipe_optimization.optimizer import RecipeOptimizer
from src.repositories import CSVIngredientRepository


def run_optimization(use_quantity_optimization: bool):
    """Run optimization with or without quantity optimization."""
    # Create repository
    csv_path = Path(__file__).parent.parent / "data" / "ingredients.csv"
    repo = CSVIngredientRepository(str(csv_path))

    # Define strict nutritional criteria
    # Target: ~500 calories, ~40g protein, ~50g carbs, ~15g fat
    # Note: NutritionalTargets are per 100g, so we need to scale based on expected total weight
    # For a 500g recipe: 500cal/500g = 100cal/100g, 40g protein/500g = 8g/100g, etc.
    nutritional_targets = NutritionalTargets(
        min_energy_kcal=80,  # 400cal for 500g recipe
        max_energy_kcal=120,  # 600cal for 500g recipe
        min_protein_g=6,  # 30g for 500g recipe
        max_protein_g=10,  # 50g for 500g recipe
        min_carbohydrate_g=8,  # 40g for 500g recipe
        max_carbohydrate_g=12,  # 60g for 500g recipe
        min_fat_g=2,  # 10g for 500g recipe
        max_fat_g=4,  # 20g for 500g recipe
        min_fiber_g=1,  # 5g for 500g recipe
    )

    # Constraints
    ingredient_constraints = IngredientConstraints(
        mandatory_ingredient_ids=[
            MandatoryIngredient(
                ingredient_id="1", min_quantity_g=100, max_quantity_g=150
            ),  # Chicken
            "5",  # Spinach - must include
        ],
        min_ingredients=4,
        max_ingredients=6,
        min_quantity_g=10,
        max_quantity_g=150,
    )

    # Optimization objective - emphasize nutrition
    objectives = OptimizationObjectives(
        nutrition_weight=0.7,  # Higher weight on nutrition
        cost_weight=0.3,
    )

    # Optimization criteria
    criteria = OptimizationCriteria(
        nutritional_targets=nutritional_targets,
        ingredient_constraints=ingredient_constraints,
        objectives=objectives,
        target_recipe_weight_g=500.0,
    )

    # Config
    config = GeneticAlgorithmConfig(
        population_size=30,
        num_generations=20,
        mutation_rate=0.3,
        elitism_count=3,
        random_seed=42,
    )

    # Create optimizer
    optimizer = RecipeOptimizer(
        ingredient_repository=repo,
        criteria=criteria,
        config=config,
        use_quantity_optimization=use_quantity_optimization,
    )

    # Optimize
    start = time.time()
    result = optimizer.optimize()
    elapsed = time.time() - start

    return result, elapsed


def print_recipe_nutrition(recipe: Recipe):
    """Print detailed nutrition for a recipe."""
    total_nutrition = {
        "calories": 0,
        "protein": 0,
        "carbs": 0,
        "fat": 0,
        "fiber": 0,
    }

    print("\n  Ingredients:")
    for ri in recipe.ingredients:
        factor = ri.quantity_g / 100
        nutrition = ri.ingredient.nutrition
        print(f"    - {ri.ingredient.name}: {ri.quantity_g:.1f}g")
        print(
            f"      Nutrition: {nutrition.calories * factor:.0f} cal, "
            f"{nutrition.protein * factor:.1f}g protein, "
            f"{nutrition.carbs * factor:.1f}g carbs, "
            f"{nutrition.fat * factor:.1f}g fat, "
            f"{nutrition.fiber * factor:.1f}g fiber"
        )

        total_nutrition["calories"] += nutrition.calories * factor
        total_nutrition["protein"] += nutrition.protein * factor
        total_nutrition["carbs"] += nutrition.carbs * factor
        total_nutrition["fat"] += nutrition.fat * factor
        total_nutrition["fiber"] += nutrition.fiber * factor

    print("\n  Total Nutrition:")
    print(f"    Calories: {total_nutrition['calories']:.0f} (target: 500)")
    print(f"    Protein:  {total_nutrition['protein']:.1f}g (target: 35-45g)")
    print(f"    Carbs:    {total_nutrition['carbs']:.1f}g (target: 45-55g)")
    print(f"    Fat:      {total_nutrition['fat']:.1f}g (target: 12-18g)")
    print(f"    Fiber:    {total_nutrition['fiber']:.1f}g (min: 5g)")


def main():
    """Main demo."""
    print("=" * 80)
    print(" Quantity Optimization Showcase")
    print("=" * 80)
    print("\nTarget Nutritional Profile:")
    print("  - Calories: 500")
    print("  - Protein: 35-45g")
    print("  - Carbs: 45-55g")
    print("  - Fat: 12-18g")
    print("  - Fiber: ≥5g")
    print("\nConstraints:")
    print("  - Must include: Chicken (100-150g), Spinach")
    print("  - 4-6 ingredients")
    print()

    # Test 1: GA Only
    print("\nTest 1: Genetic Algorithm Only")
    print("-" * 80)
    result_ga, time_ga = run_optimization(use_quantity_optimization=False)

    print(f"\nOptimization completed in {time_ga:.2f}s")
    print(f"Best fitness: {result_ga.best_fitness:.6f}")
    print(f"Average fitness: {result_ga.average_fitness:.6f}")

    if result_ga.optimized_recipes:
        best = result_ga.optimized_recipes[0]
        print(f"\nBest Recipe: {best['recipe_name']}")
        print(f"  Total weight: {best['total_weight_g']:.1f}g")
        print(f"  Cost: ${best['total_cost_usd']:.2f}")
        print("  Ingredients:")
        for ing in best["ingredients"]:
            print(f"    - {ing['name']}: {ing['quantity_g']:.1f}g")

    # Test 2: GA + Numerical Optimization
    print("\n\nTest 2: Genetic Algorithm + Numerical Optimization")
    print("-" * 80)
    result_hybrid, time_hybrid = run_optimization(use_quantity_optimization=True)

    print(f"\nOptimization completed in {time_hybrid:.2f}s")
    print(f"Best fitness: {result_hybrid.best_fitness:.6f}")
    print(f"Average fitness: {result_hybrid.average_fitness:.6f}")

    if result_hybrid.optimized_recipes:
        best = result_hybrid.optimized_recipes[0]
        print(f"\nBest Recipe: {best['recipe_name']}")
        print(f"  Total weight: {best['total_weight_g']:.1f}g")
        print(f"  Cost: ${best['total_cost_usd']:.2f}")
        print("  Ingredients:")
        for ing in best["ingredients"]:
            print(f"    - {ing['name']}: {ing['quantity_g']:.1f}g")

    # Comparison
    print("\n\n" + "=" * 80)
    print(" COMPARISON")
    print("=" * 80)
    print("\nGA Only:")
    print(f"  Best Fitness: {result_ga.best_fitness:.6f}")
    print(f"  Time: {time_ga:.2f}s")
    print("\nGA + Numerical Optimization:")
    print(f"  Best Fitness: {result_hybrid.best_fitness:.6f}")
    print(f"  Time: {time_hybrid:.2f}s")

    improvement = (
        (result_hybrid.best_fitness - result_ga.best_fitness)
        / max(result_ga.best_fitness, 0.001)  # Avoid division by zero
        * 100
    )
    print(f"\nFitness Improvement: {improvement:+.2f}%")

    if improvement > 1:
        print("✅ Significant improvement with numerical optimization!")
    elif improvement > 0:
        print("➡️ Modest improvement with numerical optimization")
    else:
        print("⚠️ No improvement (GA already found optimal solution)")


if __name__ == "__main__":
    main()
