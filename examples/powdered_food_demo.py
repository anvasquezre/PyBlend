"""
Demonstration of water content optimization for powdered food design.

This demo shows how to use the water content constraints to design
powdered food products with controlled moisture levels.

Water content is calculated as: 100g - (protein + fat + carbohydrate + fiber)
This is useful for:
- Dehydrated food products
- Powdered meal replacements
- Shelf-stable food formulations
"""

import sys
from pathlib import Path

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
from src.nutritional_analysis import NutritionalProfileCalculator
from src.recipe_optimization.optimizer import RecipeOptimizer, RecipeOptimizerFixed
from src.repositories import CSVIngredientRepository


def main():
    print("=" * 80)
    print(" Powdered Food Formulation Demo")
    print("=" * 80)
    print("\nDesigning a low-moisture powdered food product")
    print("Target: High protein, low water content for shelf stability")
    print()

    # Create repository
    csv_path = Path(__file__).parent.parent / "data" / "ingredients.csv"
    repo = CSVIngredientRepository(str(csv_path))

    # Nutritional targets for powdered food (per 100g)
    # Focus on high protein, low water for shelf-stable powder
    nutritional_targets = NutritionalTargets(
        # High protein content
        min_protein_g=80.0,  # At least 80% protein
        max_protein_g=85.0,  # Up to 85% protein
        # Moderate carbs for energy
        min_carbohydrate_g=0.1,
        max_carbohydrate_g=50.0,
        # Moderate fat
        min_fat_g=0.1,
        max_fat_g=5.0,
        # Some fiber
        min_fiber_g=3.0,
        max_fiber_g=15.0,
        # LOW WATER CONTENT - Key for powdered food!
        # Water = 100g - (protein + fat + carbs + fiber)
        # Target: 0-5% water for good shelf stability
        min_water_g=0.0,  # Ideally very dry
        max_water_g=8.0,  # Max 5% moisture content
        # High energy density
        min_energy_kcal=100,
        max_energy_kcal=450,
    )

    # Constraints
    ingredient_constraints = IngredientConstraints(
        min_ingredients=4,
        max_ingredients=8,
        min_quantity_g=0.1,
        max_quantity_g=200,
    )

    # Cost constraints
    cost_constraints = CostConstraints(
        max_cost_per_kg=40.0,  # $40/kg max for premium powdered food
    )

    # Optimization objectives - emphasize nutrition (including water content)
    objectives = OptimizationObjectives(
        nutrition_weight=2.0,  # Higher weight on nutrition (includes water target)
        cost_weight=1.0,
    )

    # Optimization criteria
    criteria = OptimizationCriteria(
        nutritional_targets=nutritional_targets,
        ingredient_constraints=ingredient_constraints,
        cost_constraints=cost_constraints,
        objectives=objectives,
        target_recipe_weight_g=100.0,
    )

    # Config
    config = GeneticAlgorithmConfig(
        population_size=30,
        num_generations=200,
        mutation_rate=0.8,
        elitism_count=3,
        random_seed=42,
    )

    # Create optimizer
    print("Optimizing powdered food formulation...")
    print("-" * 80)
    optimizer = RecipeOptimizer(
        ingredient_repository=repo,
        criteria=criteria,
        config=config,
        use_quantity_optimization=False,  # GA only for faster demo
    )

    # Create analyzer for nutritional calculations
    analyzer = NutritionalProfileCalculator()

    # Optimize
    result = optimizer.optimize()

    print("\nOptimization completed!")
    print(f"Best fitness: {result.best_fitness:.4f}")
    print(f"Generations run: {result.generations_run}")
    print()

    # Display top recipes
    print("=" * 80)
    print(" TOP POWDERED FOOD FORMULATIONS")
    print("=" * 80)

    for i, recipe_data in enumerate(result.optimized_recipes[:1], 1):
        # Get the recipe object
        recipe = recipe_data["recipe"]
        print(f"\n{i}. {recipe.name}")
        print("-" * 80)

        total_weight = recipe_data["total_weight_g"]

        # Print ingredients as a table
        print("\nIngredients:")
        print(f"  {'Name':<30s} {'Quantity':>10s} {'%':>8s}")
        print(f"  {'-'*30} {'-'*10} {'-'*8}")

        # Get nutrition from the recipe object
        nutrition = analyzer.get_nutrition_summary(recipe)
        macros_per_100g = nutrition["per_100g"]["macronutrients"]

        for ing in recipe.ingredients:
            percentage = (ing.quantity_g / total_weight) * 100
            print(
                f"  {ing.ingredient.name:<30s} {ing.quantity_g:>8.1f}g {percentage:>7.1f}%"
            )
        print(f"  {'-'*30} {'-'*10} {'-'*8}")
        print(f"  {'TOTAL':<30s} {total_weight:>8.1f}g {100.0:>7.1f}%")

        print("\nIngredient macronutrient contributions (recipe totals):")
        print(f"  {'Ingredient':<30s} {'Protein':>8s} {'Fat':>8s} {'Carbs':>8s} {'Fiber':>8s} {'Water':>8s}")
        print(f"  {'-'*30} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
        for contrib in nutrition["ingredient_contributions"]:
            macros = contrib["macronutrients"]
            print(
                "  "
                + contrib["ingredient_name"].ljust(30)
                + f" {macros['protein_g']:>7.2f} {macros['fat_g']:>7.2f} {macros['carbohydrate_g']:>7.2f} {macros['fiber_g']:>7.2f} {macros['water_g']:>7.2f}"
            )

        print(f"\nTotal weight: {total_weight:.1f}g")
        print(f"Total cost: ${recipe_data['total_cost_usd']:.2f}")
        print(f"Cost per kg: ${recipe_data['cost_per_100g_usd'] * 10:.2f}")

        print("\nScores:")
        print(f"  Overall Fitness:  {recipe_data['scores']['overall_fitness']:.4f}")
        print(f"  Nutrition Score:  {recipe_data['scores']['nutrition_score']:.4f}")
        print(f"  Cost Score:       {recipe_data['scores']['cost_score']:.4f}")

        print("\nNutritional Profile (per 100g):")
        print(f"  {'Nutrient':<15s} {'Value':>12s} {'Desirability':>15s}")
        print(f"  {'-'*15} {'-'*12} {'-'*15}")

        # Map nutrient names to display values
        nutrient_map = {
            "protein": ("Protein", f"{macros_per_100g['protein_g']:.1f}g"),
            "fat": ("Fat", f"{macros_per_100g['fat_g']:.1f}g"),
            "carbohydrate": (
                "Carbohydrate",
                f"{macros_per_100g['carbohydrate_g']:.1f}g",
            ),
            "fiber": ("Fiber", f"{macros_per_100g['fiber_g']:.1f}g"),
            "water": ("Water", f"{macros_per_100g['water_g']:.1f}g"),
            "energy": ("Energy", f"{macros_per_100g['energy_kcal']:.0f} kcal"),
        }

        if recipe_data["nutrition_details"]:
            for nutrient, score in recipe_data["nutrition_details"].items():
                if nutrient in nutrient_map:
                    name, value = nutrient_map[nutrient]
                    print(f"  {name:<15s} {value:>12s} {score:>14.4f}")

        # Check if water content is in acceptable range
        if "water" in recipe_data["nutrition_details"]:
            water_score = recipe_data["nutrition_details"]["water"]
            if water_score > 0.8:
                print("\n  ✅ Excellent water content for powdered food!")
            elif water_score > 0.5:
                print("\n  ✓ Acceptable water content")
            else:
                print("\n  ⚠ Water content may be too high for optimal shelf stability")

    print("\n" + "=" * 80)
    print(" FIXED INGREDIENT: PLANT PROTEIN POWDER")
    print("=" * 80)

    plant_protein_ids = [
        "32",  # Soy Protein Isolate
        "33",  # Pea Protein Isolate
        "37",  # Oat Flour
        "40",  # Psyllium Husk Powder
        "45",  # Spirulina Powder
    ]

    plant_constraints = IngredientConstraints(
        mandatory_ingredient_ids=[
            MandatoryIngredient(ingredient_id="32", min_quantity_g=15.0, max_quantity_g=100.0),
            MandatoryIngredient(ingredient_id="33", min_quantity_g=15.0, max_quantity_g=100.0),
            MandatoryIngredient(ingredient_id="37", min_quantity_g=0, max_quantity_g=10.0),
            MandatoryIngredient(ingredient_id="40", min_quantity_g=0.1, max_quantity_g=2.0),
            MandatoryIngredient(ingredient_id="45", min_quantity_g=0.1, max_quantity_g=10.0),
        ],
        min_ingredients=len(plant_protein_ids),
        max_ingredients=len(plant_protein_ids),
        min_quantity_g=0,
        max_quantity_g=100.0,
    )

    plant_criteria = criteria.model_copy(update={"ingredient_constraints": plant_constraints})

    fixed_optimizer = RecipeOptimizerFixed(
        ingredient_repository=repo,
        criteria=plant_criteria,
    )

    fixed_result = fixed_optimizer.optimize(ingredient_ids=plant_protein_ids)
    fixed_recipe_data = fixed_result.optimized_recipes[0]
    fixed_recipe = fixed_recipe_data["recipe"]
    fixed_summary = analyzer.get_nutrition_summary(fixed_recipe)

    print("Selected ingredients:")
    for ing in fixed_recipe.ingredients:
        print(f"  - {ing.ingredient.name}")

    print("\nMandatory quantity bounds (g):")
    for constraint in plant_constraints.mandatory_ingredient_ids:
        print(
            "  "
            + repo.get_by_id(constraint.ingredient_id).name.ljust(30)
            + f" min {constraint.min_quantity_g or plant_constraints.min_quantity_g:.1f}"
            + f" / max {constraint.max_quantity_g or plant_constraints.max_quantity_g:.1f}"
        )

    print("\nOptimized formulation (target weight):")
    print(f"  Total weight: {fixed_recipe_data['total_weight_g']:.1f}g")
    print(f"  Total cost: ${fixed_recipe_data['total_cost_usd']:.2f}")
    print(f"  Cost per kg: ${fixed_recipe_data['cost_per_100g_usd'] * 10:.2f}")

    print("\nIngredient breakdown:")
    print(f"  {'Name':<30s} {'Quantity':>10s} {'%':>8s}")
    print(f"  {'-'*30} {'-'*10} {'-'*8}")
    for ing in fixed_recipe.ingredients:
        pct = (ing.quantity_g / fixed_recipe_data["total_weight_g"]) * 100
        print(f"  {ing.ingredient.name:<30s} {ing.quantity_g:>8.1f}g {pct:>7.1f}%")

    print("\nIngredient macronutrient contributions (recipe totals):")
    print(f"  {'Ingredient':<30s} {'Protein':>8s} {'Fat':>8s} {'Carbs':>8s} {'Fiber':>8s} {'Water':>8s}")
    print(f"  {'-'*30} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
    for contrib in fixed_summary["ingredient_contributions"]:
        macros = contrib["macronutrients"]
        print(
            "  "
            + contrib["ingredient_name"].ljust(30)
            + f" {macros['protein_g']:>7.2f} {macros['fat_g']:>7.2f} {macros['carbohydrate_g']:>7.2f} {macros['fiber_g']:>7.2f} {macros['water_g']:>7.2f}"
        )

    fixed_macros = fixed_summary["per_100g"]["macronutrients"]

    print("\nNutritional profile (per 100g):")
    print(f"  Protein:       {fixed_macros['protein_g']:.1f}g")
    print(f"  Fat:           {fixed_macros['fat_g']:.1f}g")
    print(f"  Carbohydrate:  {fixed_macros['carbohydrate_g']:.1f}g")
    print(f"  Fiber:         {fixed_macros['fiber_g']:.1f}g")
    print(f"  Water:         {fixed_macros['water_g']:.1f}g")
    print(f"  Energy:        {fixed_macros['energy_kcal']:.0f} kcal")

    print("\nDesirability scores:")
    for nutrient, score in fixed_recipe_data["nutrition_details"].items():
        print(f"  {nutrient:<15s}: {score:>.4f}")

    print("\n" + "=" * 80)
    print("Key Insight:")
    print("Water content = 100g - (protein + fat + carbs + fiber)")
    print("Low water content (0-10g/100g) ensures:")
    print("  - Long shelf life without refrigeration")
    print("  - Reduced microbial growth")
    print("  - Lower shipping weight")
    print("  - Easy reconstitution with water when ready to use")
    print("=" * 80)


if __name__ == "__main__":
    main()
