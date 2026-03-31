"""
Demonstration of the Nutritional Analysis Module.
Shows how to calculate and analyze nutritional profiles of recipes.
"""

import json
import sys
from pathlib import Path

# Add parent directory to path to import src module
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import Recipe, RecipeIngredient
from src.nutritional_analysis import NutritionalProfileCalculator
from src.repositories import CSVIngredientRepository


def print_section(title: str):
    """Print a formatted section header"""
    print("\n" + "=" * 80)
    print(f" {title}")
    print("=" * 80)


def print_subsection(title: str):
    """Print a formatted subsection header"""
    print(f"\n{title}")
    print("-" * 80)


def create_sample_recipes(repository: CSVIngredientRepository):
    """Create sample recipes for demonstration"""

    # Recipe 1: Protein Smoothie Bowl
    protein_smoothie = Recipe(
        name="High-Protein Smoothie Bowl",
        description="Nutritious breakfast smoothie bowl",
        ingredients=[
            RecipeIngredient(
                ingredient=repository.find_by_name("Greek Yogurt"), quantity_g=200.0
            ),
            RecipeIngredient(
                ingredient=repository.find_by_name("Banana"), quantity_g=100.0
            ),
            RecipeIngredient(
                ingredient=repository.find_by_name("Blueberries"), quantity_g=50.0
            ),
            RecipeIngredient(
                ingredient=repository.find_by_name("Almonds"), quantity_g=30.0
            ),
            RecipeIngredient(
                ingredient=repository.find_by_name("Honey"), quantity_g=20.0
            ),
        ],
    )

    # Recipe 2: Quinoa Buddha Bowl
    buddha_bowl = Recipe(
        name="Quinoa Buddha Bowl",
        description="Balanced vegan bowl with quinoa and vegetables",
        ingredients=[
            RecipeIngredient(
                ingredient=repository.find_by_name("Quinoa"), quantity_g=100.0
            ),
            RecipeIngredient(
                ingredient=repository.find_by_name("Chickpeas"), quantity_g=100.0
            ),
            RecipeIngredient(
                ingredient=repository.find_by_name("Spinach"), quantity_g=80.0
            ),
            RecipeIngredient(
                ingredient=repository.find_by_name("Avocado"), quantity_g=60.0
            ),
            RecipeIngredient(
                ingredient=repository.find_by_name("Sweet Potato"), quantity_g=120.0
            ),
            RecipeIngredient(
                ingredient=repository.find_by_name("Olive Oil"), quantity_g=15.0
            ),
        ],
    )

    # Recipe 3: Grilled Salmon with Vegetables
    salmon_dinner = Recipe(
        name="Grilled Salmon Dinner",
        description="Healthy dinner with salmon and roasted vegetables",
        ingredients=[
            RecipeIngredient(
                ingredient=repository.find_by_name("Salmon Fillet"), quantity_g=150.0
            ),
            RecipeIngredient(
                ingredient=repository.find_by_name("Broccoli"), quantity_g=100.0
            ),
            RecipeIngredient(
                ingredient=repository.find_by_name("Sweet Potato"), quantity_g=150.0
            ),
            RecipeIngredient(
                ingredient=repository.find_by_name("Olive Oil"), quantity_g=10.0
            ),
            RecipeIngredient(
                ingredient=repository.find_by_name("Garlic"), quantity_g=5.0
            ),
        ],
    )

    return [protein_smoothie, buddha_bowl, salmon_dinner]


def main():
    """Demonstrate nutritional analysis functionality"""

    print_section("Food Science AI Tool - Nutritional Analysis Demo")

    # Initialize repository and calculator
    data_path = Path(__file__).parent.parent / "data" / "ingredients.csv"
    repository = CSVIngredientRepository(str(data_path))
    calculator = NutritionalProfileCalculator()

    # Create sample recipes
    recipes = create_sample_recipes(repository)

    # Demo 1: Basic Nutritional Profile Calculation
    print_section("1. Basic Nutritional Profile Calculation")

    for recipe in recipes:
        print_subsection(f"Recipe: {recipe.name}")
        nutrition = calculator.calculate_recipe_nutrition(recipe)

        print(f"Total Weight: {recipe.get_total_weight_g()}g")
        print(f"Total Cost: ${recipe.get_total_cost():.2f}")

        print("\nMacronutrients (per 100g):")
        macros = nutrition.macronutrients
        print(f"  Protein:      {macros.protein_g:.1f}g")
        print(f"  Fat:          {macros.fat_g:.1f}g")
        print(f"  Carbohydrate: {macros.carbohydrate_g:.1f}g")
        print(f"  Fiber:        {macros.fiber_g:.1f}g")
        print(f"  Energy:       {macros.energy_kcal:.0f} kcal")

        print("\nMicronutrients (per 100g):")
        micros = nutrition.micronutrients
        print(f"  Calcium:    {micros.calcium_mg:.1f}mg")
        print(f"  Iron:       {micros.iron_mg:.1f}mg")
        print(f"  Vitamin A:  {micros.vitamin_a_iu:.0f}IU")
        print(f"  Vitamin C:  {micros.vitamin_c_mg:.1f}mg")

    # Demo 2: Detailed Nutrition Summary
    print_section("2. Detailed Nutrition Summary")

    recipe = recipes[0]  # Protein Smoothie
    summary = calculator.get_nutrition_summary(recipe)

    print(f"Recipe: {summary['recipe_name']}")
    print(f"Total Weight: {summary['total_weight_g']}g")
    print(f"Total Cost: ${summary['total_cost_usd']:.2f}")
    print(f"Cost per 100g: ${summary['cost_per_100g_usd']:.2f}")

    print("\nMacronutrient Distribution:")
    dist = summary["macronutrient_distribution"]
    print(f"  Protein:      {dist['protein_pct']}%")
    print(f"  Fat:          {dist['fat_pct']}%")
    print(f"  Carbohydrate: {dist['carbohydrate_pct']}%")

    print("\nIngredient Contributions:")
    for contrib in summary["ingredient_contributions"]:
        print(f"  {contrib['ingredient_name']}:")
        print(f"    Amount: {contrib['quantity_g']}g ({contrib['weight_percentage']}%)")
        print(f"    Cost: ${contrib['cost_usd']:.2f}")
        print(f"    Protein: {contrib['protein_g']}g")
        print(f"    Energy: {contrib['energy_kcal']} kcal")

    # Demo 3: Recipe Comparison
    print_section("3. Recipe Comparison")

    comparison = calculator.compare_recipes(recipes[0], recipes[1])

    print(f"Comparing: {comparison['recipe1_name']} vs {comparison['recipe2_name']}")

    print("\nMacronutrient Comparison (per 100g):")
    for nutrient, data in comparison["macronutrients_per_100g"].items():
        print(f"  {nutrient}:")
        print(f"    Recipe 1: {data['recipe1']}")
        print(f"    Recipe 2: {data['recipe2']}")
        print(
            f"    Difference: {data['difference']:+.2f} ({data['percent_change']:+.1f}%)"
        )

    print("\nCost Comparison:")
    cost = comparison["cost_comparison"]
    print("  Total Cost:")
    print(f"    Recipe 1: ${cost['recipe1_total_usd']:.2f}")
    print(f"    Recipe 2: ${cost['recipe2_total_usd']:.2f}")
    print("  Per 100g:")
    print(f"    Recipe 1: ${cost['recipe1_per_100g_usd']:.2f}")
    print(f"    Recipe 2: ${cost['recipe2_per_100g_usd']:.2f}")

    # Demo 4: Dietary Requirements Check
    print_section("4. Dietary Requirements Check")

    requirements = [
        ("High Protein (>15g/100g)", {"min_protein_g": 15.0}),
        ("Low Fat (<10g/100g)", {"max_fat_g": 10.0}),
        ("Low Carb (<30g/100g)", {"max_carbs_g": 30.0}),
        ("Low Calorie (<200 kcal/100g)", {"max_calories_kcal": 200.0}),
    ]

    for recipe in recipes:
        print_subsection(f"Recipe: {recipe.name}")

        for req_name, req_params in requirements:
            meets = calculator.meets_dietary_requirements(recipe, **req_params)
            status = "✓ MEETS" if meets else "✗ DOES NOT MEET"
            print(f"  {status} {req_name}")

    # Demo 5: Nutrient Density Score
    print_section("5. Nutrient Density Analysis")

    print("Nutrient Density Score (higher = more nutrients per calorie):\n")

    scores = []
    for recipe in recipes:
        score = calculator.get_nutrient_density_score(recipe)
        scores.append((recipe.name, score))
        print(f"  {recipe.name}: {score:.2f}")

    # Find best and worst
    best = max(scores, key=lambda x: x[1])
    print(f"\n  🏆 Highest Nutrient Density: {best[0]} ({best[1]:.2f})")

    # Demo 6: JSON Export Example
    print_section("6. JSON Export Example")

    recipe = recipes[2]  # Salmon Dinner
    summary = calculator.get_nutrition_summary(recipe)

    print(f"Recipe: {recipe.name}")
    print("\nJSON Export (formatted):")
    print(json.dumps(summary, indent=2))

    print_section("Demo Completed Successfully!")
    print("\nThe nutritional analysis module provides:")
    print("  ✓ Accurate macronutrient and micronutrient calculations")
    print("  ✓ Detailed nutrition summaries with ingredient contributions")
    print("  ✓ Recipe comparison capabilities")
    print("  ✓ Dietary requirement validation")
    print("  ✓ Nutrient density scoring")
    print("  ✓ Easy JSON export for integration with other tools")
    print("=" * 80)


if __name__ == "__main__":
    main()
