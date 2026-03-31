"""
Demonstration of a dehydrated fruit + vegetable protein blend.

This example starts from raw produce and plant proteins, then uses the
RecipeOptimizerDehydratedFixed to hit nutritional targets on the dehydrated
powder while still reasoning about the heavier raw inputs.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import (
    CostConstraints,
    IngredientConstraints,
    MandatoryIngredient,
    NutritionalTargets,
    OptimizationCriteria,
    OptimizationObjectives,
    Recipe,
    RecipeIngredient,
)
from src.nutritional_analysis import NutritionalProfileCalculator
from src.recipe_optimization.optimizer import RecipeOptimizerDehydratedFixed
from src.repositories import CSVIngredientRepository

BLEND_INGREDIENT_IDS = ["32", "33", "37", "5", "22", "23", "45"]
MANDATORY_RANGES = {
    "32": (60.0, 180.0),
    "33": (40.0, 140.0),
    "37": (20.0, 90.0),
    "5": (120.0, 320.0),
    "22": (80.0, 260.0),
    "23": (60.0, 200.0),
    "45": (5.0, 25.0),
}
TARGET_MOISTURE_PERCENT = 5.0
TARGET_DEHYDRATED_WEIGHT_G = 100.0


def print_section(title: str) -> None:
    print("\n" + "=" * 80)
    print(f" {title}")
    print("=" * 80)


def describe_candidate_ingredients(repo: CSVIngredientRepository) -> None:
    print_section("Candidate raw ingredients from CSV repository")
    header = f"{'Name':<25}{'Category':<18}{'Protein':>10}{'Water':>10}{'Cost/kg':>12}"
    print(header)
    print("-" * len(header))

    for ingredient_id in BLEND_INGREDIENT_IDS:
        ingredient = repo.get_by_id(ingredient_id)
        macros = ingredient.nutritional_profile.macronutrients
        line = (
            f"{ingredient.name:<25}{ingredient.category:<18}"
            f"{macros.protein_g:>9.1f}g{macros.water_g:>9.1f}g"
            f"${ingredient.cost_per_kg_usd:>11.2f}"
        )
        print(line)


def build_seed_recipe(repo: CSVIngredientRepository) -> Recipe:
    """Create a reasonable starting point for the optimizer to refine."""
    planned_loads = {
        "32": 150.0,
        "33": 90.0,
        "37": 60.0,
        "5": 220.0,
        "22": 180.0,
        "23": 140.0,
        "45": 15.0,
    }

    recipe_ingredients = [
        RecipeIngredient(ingredient=repo.get_by_id(ing_id), quantity_g=qty)
        for ing_id, qty in planned_loads.items()
    ]

    return Recipe(
        name="Raw Garden Protein Blend",
        ingredients=recipe_ingredients,
        description=(
            "Raw produce plus plant proteins prior to the dehydration step"
        ),
    )


def build_criteria() -> OptimizationCriteria:
    nutritional_targets = NutritionalTargets(
        min_protein_g=55.0,
        max_protein_g=80.0,
        min_carbohydrate_g=15.0,
        max_carbohydrate_g=35.0,
        min_fiber_g=8.0,
        max_fiber_g=18.0,
        min_fat_g=3.0,
        max_fat_g=12.0,
        min_water_g=0.0,
        max_water_g=8.0,
        min_energy_kcal=320.0,
        max_energy_kcal=450.0,
    )

    mandatory = [
        MandatoryIngredient(ingredient_id=ing_id, min_quantity_g=ranges[0], max_quantity_g=ranges[1])
        for ing_id, ranges in MANDATORY_RANGES.items()
    ]

    ingredient_constraints = IngredientConstraints(
        mandatory_ingredient_ids=mandatory,
        min_ingredients=len(BLEND_INGREDIENT_IDS),
        max_ingredients=len(BLEND_INGREDIENT_IDS),
        min_quantity_g=0.1,
        max_quantity_g=400.0,
    )

    cost_constraints = CostConstraints(max_cost_per_kg=80.0)

    objectives = OptimizationObjectives(
        nutrition_weight=2.5,
        cost_weight=1.0,
        flavor_weight=0.5,
    )

    return OptimizationCriteria(
        nutritional_targets=nutritional_targets,
        ingredient_constraints=ingredient_constraints,
        cost_constraints=cost_constraints,
        objectives=objectives,
        target_recipe_weight_g=TARGET_DEHYDRATED_WEIGHT_G,
    )


def print_recipe_table(label: str, recipe: Recipe) -> None:
    print_section(label)
    total_weight = recipe.get_total_weight_g()
    print(f"Total weight: {total_weight:.1f} g")
    print(f"Total cost: ${recipe.get_total_cost():.2f}")
    print(f"Cost per 100 g: ${recipe.get_cost_per_100g():.2f}")
    print(f"{'Ingredient':<25}{'Quantity':>12}{'%':>8}")
    print("-" * 45)
    for ri in recipe.ingredients:
        pct = (ri.quantity_g / total_weight) * 100 if total_weight else 0.0
        print(f"{ri.ingredient.name:<25}{ri.quantity_g:>10.1f} g{pct:>7.1f}%")


def print_nutrition_summary(analyzer: NutritionalProfileCalculator, recipe: Recipe, label: str) -> None:
    summary = analyzer.get_nutrition_summary(recipe)
    per_100g = summary["per_100g"]["macronutrients"]
    print_section(label)
    print(f"Protein:      {per_100g['protein_g']:.1f} g/100 g")
    print(f"Fat:          {per_100g['fat_g']:.1f} g/100 g")
    print(f"Carbohydrate: {per_100g['carbohydrate_g']:.1f} g/100 g")
    print(f"Fiber:        {per_100g['fiber_g']:.1f} g/100 g")
    print(f"Water:        {per_100g['water_g']:.1f} g/100 g")
    print(f"Energy:       {per_100g['energy_kcal']:.0f} kcal/100 g")

    print("\nIngredient contributions (total grams):")
    print(f"{'Ingredient':<25}{'Protein':>10}{'Carbs':>10}{'Water':>10}")
    for contrib in summary["ingredient_contributions"]:
        macros = contrib["macronutrients"]
        print(
            f"{contrib['ingredient_name']:<25}"
            f"{macros['protein_g']:>9.1f}g"
            f"{macros['carbohydrate_g']:>9.1f}g"
            f"{macros['water_g']:>9.1f}g"
        )


def main() -> None:
    print("=" * 80)
    print(" RAW FRUIT + VEGETABLE PROTEIN BLEND (DEHYDRATED)")
    print("=" * 80)

    csv_path = Path(__file__).parent.parent / "data" / "ingredients.csv"
    repo = CSVIngredientRepository(str(csv_path))

    describe_candidate_ingredients(repo)

    criteria = build_criteria()
    analyzer = NutritionalProfileCalculator()

    optimizer = RecipeOptimizerDehydratedFixed(
        ingredient_repository=repo,
        criteria=criteria,
        target_moisture_percent=TARGET_MOISTURE_PERCENT,
    )

    seed_recipe = build_seed_recipe(repo)
    print_recipe_table("Seed raw recipe before optimization", seed_recipe)

    result = optimizer.optimize(base_recipe=seed_recipe)
    blend_entry = result.optimized_recipes[0]
    dehydrated_recipe = blend_entry["recipe"]
    raw_recipe = blend_entry["raw_recipe"]

    print("\nOptimization complete!")
    print(f"Best fitness (dehydrated): {blend_entry['scores']['overall_fitness']:.4f}")
    print(f"Raw input weight: {blend_entry['raw_total_weight_g']:.1f} g")
    print(f"Dehydrated output weight: {blend_entry['total_weight_g']:.1f} g")
    print(f"Total raw cost: ${blend_entry['total_cost_usd']:.2f}")
    print(f"Cost per 100 g dehydrated: ${blend_entry['cost_per_100g_usd']:.2f}")

    print_recipe_table("Optimized raw loading", raw_recipe)
    print_recipe_table("Optimized dehydrated recipe", dehydrated_recipe)

    print_nutrition_summary(analyzer, raw_recipe, "Raw recipe nutritional profile")
    print_nutrition_summary(
        analyzer,
        dehydrated_recipe,
        "Dehydrated blend nutritional profile",
    )

    dehydration_summary = optimizer.dehydrator.get_dehydration_summary(
        raw_recipe, dehydrated_recipe
    )
    print_section("Dehydration mass balance")
    print(
        f"Original weight: {dehydration_summary['original_total_weight_g']:.1f} g\n"
        f"Dehydrated weight: {dehydration_summary['dehydrated_total_weight_g']:.1f} g\n"
        f"Water removed: {dehydration_summary['total_water_removed_g']:.1f} g\n"
        f"Weight reduction: {dehydration_summary['weight_reduction_percent']:.1f}%\n"
        f"Original cost: ${dehydration_summary['original_total_cost_usd']:.2f}\n"
        f"Cost after dehydration: ${dehydration_summary['dehydrated_total_cost_usd']:.2f}"
    )

    print("\nKey takeaway: Optimize raw loads, but evaluate the finished powder against the \n"
          "nutritional and cost targets that matter for packaging.")


if __name__ == "__main__":
    main()
