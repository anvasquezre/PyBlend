"""
Demonstration of mandatory ingredient quantity constraints.
Shows how to specify min/max quantities for specific mandatory ingredients.
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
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


def main():
    """Demonstrate mandatory ingredient quantity constraints"""

    # Initialize repository
    csv_path = Path(__file__).parent.parent / "data" / "ingredients.csv"
    repository = CSVIngredientRepository(str(csv_path))

    # Get specific ingredients
    chicken = repository.get_by_id("1")  # Chicken Breast
    quinoa = repository.get_by_id("4")  # Quinoa

    print("=" * 80)
    print(" Mandatory Ingredient Quantity Constraints Demo")
    print("=" * 80)
    print()

    # Test 1: Old style - just ingredient IDs (backward compatible)
    print("Test 1: Traditional mandatory ingredients (just IDs)")
    print("-" * 80)

    criteria1 = OptimizationCriteria(
        nutritional_targets=NutritionalTargets(
            min_protein_g=20.0,
        ),
        ingredient_constraints=IngredientConstraints(
            min_ingredients=3,
            max_ingredients=6,
            mandatory_ingredient_ids=[chicken.id, quinoa.id],  # Old style: just IDs
            allowed_categories=["Protein", "Grain", "Vegetable", "Legume"],
        ),
        objectives=OptimizationObjectives(
            nutrition_weight=2.0,
            cost_weight=1.0,
        ),
    )

    config = GeneticAlgorithmConfig(
        population_size=50,  # Increase population for more diversity
        num_generations=30,  # More generations to find valid solutions
        random_seed=42,
    )

    optimizer1 = RecipeOptimizer(repository, criteria1, config)
    result1 = optimizer1.optimize()

    print(f"Optimization completed: {result1.best_fitness:.4f} fitness")

    if result1.optimized_recipes:
        best = result1.optimized_recipes[0]
        print(f"\nBest Recipe: {best['recipe_name']}")
        print("Ingredients:")
        for ing in best["ingredients"]:
            marker = (
                " (MANDATORY)" if ing["name"] in [chicken.name, quinoa.name] else ""
            )
            print(f"  - {ing['name']}: {ing['quantity_g']:.1f}g{marker}")

    print()
    print()

    # Test 2: New style - MandatoryIngredient with quantity constraints
    print("Test 2: Mandatory ingredients with quantity constraints")
    print("-" * 80)

    criteria2 = OptimizationCriteria(
        nutritional_targets=NutritionalTargets(
            min_protein_g=20.0,
        ),
        ingredient_constraints=IngredientConstraints(
            min_ingredients=3,
            max_ingredients=6,
            mandatory_ingredient_ids=[
                # New style: MandatoryIngredient objects with constraints
                MandatoryIngredient(
                    ingredient_id=chicken.id,
                    min_quantity_g=100.0,  # Must have at least 100g chicken
                    max_quantity_g=150.0,  # But no more than 150g
                ),
                MandatoryIngredient(
                    ingredient_id=quinoa.id,
                    min_quantity_g=50.0,  # Must have at least 50g quinoa
                    max_quantity_g=100.0,  # But no more than 100g
                ),
            ],
            allowed_categories=["Protein", "Grain", "Vegetable", "Legume"],
        ),
        objectives=OptimizationObjectives(
            nutrition_weight=2.0,
            cost_weight=1.0,
        ),
    )

    optimizer2 = RecipeOptimizer(repository, criteria2, config)
    result2 = optimizer2.optimize()

    print(f"Optimization completed: {result2.best_fitness:.4f} fitness")

    if result2.optimized_recipes:
        best = result2.optimized_recipes[0]
        print(f"\nBest Recipe: {best['recipe_name']}")
        print("Ingredients:")
        for ing in best["ingredients"]:
            if ing["name"] == chicken.name:
                print(
                    f"  - {ing['name']}: {ing['quantity_g']:.1f}g (MANDATORY: 100-150g)"
                )
            elif ing["name"] == quinoa.name:
                print(
                    f"  - {ing['name']}: {ing['quantity_g']:.1f}g (MANDATORY: 50-100g)"
                )
            else:
                print(f"  - {ing['name']}: {ing['quantity_g']:.1f}g")

        # Verify constraints are met
        print("\n✓ Constraint Verification:")
        for ing in best["ingredients"]:
            if ing["name"] == chicken.name:
                qty = ing["quantity_g"]
                status = "✓" if 100 <= qty <= 150 else "✗"
                print(f"  {status} Chicken: {qty:.1f}g (expected 100-150g)")
            elif ing["name"] == quinoa.name:
                qty = ing["quantity_g"]
                status = "✓" if 50 <= qty <= 100 else "✗"
                print(f"  {status} Quinoa: {qty:.1f}g (expected 50-100g)")

    print()
    print()

    # Test 3: Mixed style - some with constraints, some without
    print("Test 3: Mixed mandatory ingredients (some with constraints, some without)")
    print("-" * 80)

    spinach = repository.get_by_id("5")  # Spinach

    criteria3 = OptimizationCriteria(
        nutritional_targets=NutritionalTargets(
            min_protein_g=15.0,
            min_iron_mg=3.0,
        ),
        ingredient_constraints=IngredientConstraints(
            min_ingredients=4,
            max_ingredients=7,
            mandatory_ingredient_ids=[
                MandatoryIngredient(
                    ingredient_id=chicken.id,
                    min_quantity_g=80.0,  # Specific constraint
                    max_quantity_g=None,  # No max limit (uses global max)
                ),
                spinach.id,  # Old style: just ID, uses global constraints
                MandatoryIngredient(
                    ingredient_id=quinoa.id,
                    min_quantity_g=None,  # No min limit (uses global min)
                    max_quantity_g=80.0,  # Only max constraint
                ),
            ],
            allowed_categories=["Protein", "Grain", "Vegetable", "Legume"],
        ),
        objectives=OptimizationObjectives(
            nutrition_weight=2.0,
            cost_weight=1.0,
        ),
    )

    config3 = GeneticAlgorithmConfig(
        population_size=50,  # Increase population for more diversity
        num_generations=30,  # More generations to find valid solutions
        random_seed=123,  # Different seed for test 3
    )

    optimizer3 = RecipeOptimizer(repository, criteria3, config3)
    result3 = optimizer3.optimize()

    print(f"Optimization completed: {result3.best_fitness:.4f} fitness")

    if result3.optimized_recipes:
        best = result3.optimized_recipes[0]
        print(f"\nBest Recipe: {best['recipe_name']}")

        # Show violations if any
        if best["violations"]:
            print("\n⚠️  VIOLATIONS DETECTED:")
            for violation in best["violations"]:
                print(f"  - {violation}")
        else:
            print("\n✅ All constraints satisfied!")

        print("\nIngredients:")
        for ing in best["ingredients"]:
            if ing["name"] == chicken.name:
                print(
                    f"  - {ing['name']}: {ing['quantity_g']:.1f}g (MANDATORY: min 80g)"
                )
            elif ing["name"] == quinoa.name:
                print(
                    f"  - {ing['name']}: {ing['quantity_g']:.1f}g (MANDATORY: max 80g)"
                )
            elif ing["name"] == spinach.name:
                print(
                    f"  - {ing['name']}: {ing['quantity_g']:.1f}g (MANDATORY: no specific limits)"
                )
            else:
                print(f"  - {ing['name']}: {ing['quantity_g']:.1f}g")

        # Verify mandatory ingredient constraints
        print("\n✓ Mandatory Ingredient Constraint Verification:")
        chicken_qty = next(
            (
                ing["quantity_g"]
                for ing in best["ingredients"]
                if ing["name"] == chicken.name
            ),
            None,
        )
        quinoa_qty = next(
            (
                ing["quantity_g"]
                for ing in best["ingredients"]
                if ing["name"] == quinoa.name
            ),
            None,
        )
        spinach_qty = next(
            (
                ing["quantity_g"]
                for ing in best["ingredients"]
                if ing["name"] == spinach.name
            ),
            None,
        )

        if chicken_qty:
            status = "✅" if chicken_qty >= 80.0 else "❌"
            print(f"  {status} Chicken: {chicken_qty:.1f}g (required: >= 80g)")
        else:
            print("  ❌ Chicken: MISSING (required: >= 80g)")

        if quinoa_qty:
            status = "✅" if quinoa_qty <= 80.0 else "❌"
            print(f"  {status} Quinoa: {quinoa_qty:.1f}g (required: <= 80g)")
        else:
            print("  ❌ Quinoa: MISSING (required: <= 80g)")

        if spinach_qty:
            print(f"  ✅ Spinach: {spinach_qty:.1f}g (required: present)")
        else:
            print("  ❌ Spinach: MISSING (required: present)")

    print()
    print("=" * 80)
    print(" Demo Complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()
