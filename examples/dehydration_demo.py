"""
Demonstration of Recipe Dehydration using Mass Balances.
Shows how to dehydrate ingredients while preserving solids and adjusting nutritional profiles.
"""

import sys
from pathlib import Path

# Add parent directory to path to import src module
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import (
    FlavorProfile,
    Ingredient,
    MacroNutrients,
    MicroNutrients,
    NutritionalProfile,
    Recipe,
    RecipeIngredient,
)
from src.unit_operations import Dehydration


def print_section(title: str):
    """Print a formatted section header"""
    print("\n" + "=" * 80)
    print(f" {title}")
    print("=" * 80)


def print_ingredient_details(ingredient: Ingredient, label: str = ""):
    """Print detailed ingredient information"""
    if label:
        print(f"\n{label}")
    print(f"  Name: {ingredient.name}")
    print(f"  ID: {ingredient.id}")
    print(f"  Category: {ingredient.category}")
    print(f"  Cost/kg: ${ingredient.cost_per_kg_usd:.2f}")
    
    macros = ingredient.nutritional_profile.macronutrients
    micros = ingredient.nutritional_profile.micronutrients
    print(f"  Protein: {macros.protein_g:.1f}g | Fat: {macros.fat_g:.1f}g | Carbs: {macros.carbohydrate_g:.1f}g | Water: {macros.water_g:.1f}g")
    print(f"  Energy: {macros.energy_kcal:.1f} kcal | Fiber: {macros.fiber_g:.1f}g")
    print(f"  Calcium: {micros.calcium_mg:.1f}mg | Iron: {micros.iron_mg:.1f}mg")


def print_recipe_summary(recipe: Recipe, label: str = ""):
    """Print recipe summary information"""
    if label:
        print(f"\n{label}")
    print(f"  Recipe: {recipe.name}")
    if recipe.description:
        print(f"  Description: {recipe.description}")
    print(f"  Total Weight: {recipe.get_total_weight_g():.1f}g")
    print(f"  Total Cost: ${recipe.get_total_cost():.2f}")
    print(f"  Cost per 100g: ${recipe.get_cost_per_100g():.2f}")
    
    # Print macronutrient totals
    total_protein = sum(ri.get_scaled_protein() for ri in recipe.ingredients)
    total_fat = sum(ri.get_scaled_fat() for ri in recipe.ingredients)
    total_carbs = sum(ri.get_scaled_carbohydrate() for ri in recipe.ingredients)
    total_energy = sum(ri.get_scaled_energy() for ri in recipe.ingredients)
    
    print(f"  Total Protein: {total_protein:.1f}g | Fat: {total_fat:.1f}g | Carbs: {total_carbs:.1f}g")
    print(f"  Total Energy: {total_energy:.1f} kcal")


def create_sample_ingredients():
    """Create sample ingredients for demonstration"""
    
    apple = Ingredient(
        id="apple_001",
        name="Apple",
        category="Fruit",
        nutritional_profile=NutritionalProfile(
            macronutrients=MacroNutrients(
                protein_g=0.3,
                fat_g=0.2,
                carbohydrate_g=13.8,
                fiber_g=2.4,
                energy_kcal=52.0,
                water_g=85.6,
            ),
            micronutrients=MicroNutrients(
                calcium_mg=5.0,
                iron_mg=0.1,
                vitamin_a_iu=54.0,
                vitamin_c_mg=4.6,
            ),
        ),
        flavor_profile=FlavorProfile(
            sweetness_score=7,
            bitterness_score=1,
            umami_score=0,
            sourness_score=3,
            saltiness_score=0,
            aroma_intensity=5,
            texture_profile="Crisp",
        ),
        cost_per_kg_usd=1.50,
    )

    spinach = Ingredient(
        id="spinach_001",
        name="Spinach",
        category="Vegetable",
        nutritional_profile=NutritionalProfile(
            macronutrients=MacroNutrients(
                protein_g=2.7,
                fat_g=0.4,
                carbohydrate_g=3.6,
                fiber_g=2.2,
                energy_kcal=23.0,
                water_g=91.4,
            ),
            micronutrients=MicroNutrients(
                calcium_mg=99.0,
                iron_mg=2.7,
                vitamin_a_iu=6694.0,
                vitamin_c_mg=8.4,
            ),
        ),
        flavor_profile=FlavorProfile(
            sweetness_score=2,
            bitterness_score=4,
            umami_score=3,
            sourness_score=1,
            saltiness_score=1,
            aroma_intensity=3,
            texture_profile="Tender",
        ),
        cost_per_kg_usd=3.00,
    )

    honey = Ingredient(
        id="honey_001",
        name="Honey",
        category="Sweetener",
        nutritional_profile=NutritionalProfile(
            macronutrients=MacroNutrients(
                protein_g=0.3,
                fat_g=0.0,
                carbohydrate_g=82.4,
                fiber_g=0.2,
                energy_kcal=304.0,
                water_g=17.1,
            ),
            micronutrients=MicroNutrients(
                calcium_mg=6.0,
                iron_mg=0.4,
                vitamin_a_iu=0.0,
                vitamin_c_mg=0.5,
            ),
        ),
        flavor_profile=FlavorProfile(
            sweetness_score=10,
            bitterness_score=0,
            umami_score=0,
            sourness_score=0,
            saltiness_score=0,
            aroma_intensity=6,
            texture_profile="Viscous",
        ),
        cost_per_kg_usd=8.00,
    )

    return apple, spinach, honey


def demo_complete_dehydration():
    """Demonstrate complete dehydration (removing all water)"""
    print_section("DEMO 1: Complete Dehydration (All Water Removed)")
    
    apple, spinach, honey = create_sample_ingredients()
    
    # Create a simple recipe
    recipe = Recipe(
        name="Fresh Fruit and Spinach Blend",
        ingredients=[
            RecipeIngredient(ingredient=apple, quantity_g=100.0),
            RecipeIngredient(ingredient=spinach, quantity_g=50.0),
            RecipeIngredient(ingredient=honey, quantity_g=30.0),
        ],
        description="A fresh blend with apple, spinach, and honey"
    )
    
    print_recipe_summary(recipe, "Original Recipe:")
    
    # Perform complete dehydration
    dehydrator = Dehydration(target_moisture_percent=None)
    dehydrated_recipe = dehydrator.dehydrate_recipe(recipe)
    
    print_recipe_summary(dehydrated_recipe, "Dehydrated Recipe (Complete):")
    
    # Get summary
    summary = dehydrator.get_dehydration_summary(recipe, dehydrated_recipe)
    
    print("\n" + "─" * 80)
    print("Dehydration Summary:")
    print("─" * 80)
    print(f"  Original Total Weight: {summary['original_total_weight_g']:.1f}g")
    print(f"  Dehydrated Total Weight: {summary['dehydrated_total_weight_g']:.1f}g")
    print(f"  Total Water Removed: {summary['total_water_removed_g']:.1f}g")
    print(f"  Weight Reduction: {summary['weight_reduction_percent']:.1f}%")
    print(f"  Original Total Cost: ${summary['original_total_cost_usd']:.2f}")
    print(f"  Dehydrated Total Cost: ${summary['dehydrated_total_cost_usd']:.2f}")
    
    print("\nPer-Ingredient Details:")
    for detail in summary['ingredient_details']:
        print(f"\n  {detail['ingredient']}:")
        print(f"    Original: {detail['original_weight_g']:.1f}g")
        print(f"    Dehydrated: {detail['dehydrated_weight_g']:.1f}g")
        print(f"    Water Removed: {detail['water_removed_g']:.1f}g ({detail['weight_reduction_percent']:.1f}%)")


def demo_partial_dehydration():
    """Demonstrate partial dehydration (target moisture level)"""
    print_section("DEMO 2: Partial Dehydration (Target 5% Moisture)")
    
    apple, spinach, honey = create_sample_ingredients()
    
    # Create a recipe
    recipe = Recipe(
        name="Vegetable Chips Mix",
        ingredients=[
            RecipeIngredient(ingredient=apple, quantity_g=200.0),
            RecipeIngredient(ingredient=spinach, quantity_g=100.0),
        ],
        description="Ingredients for vegetable chips"
    )
    
    print_recipe_summary(recipe, "Original Recipe:")
    
    # Perform partial dehydration to 5% moisture
    dehydrator = Dehydration(target_moisture_percent=5.0)
    dehydrated_recipe = dehydrator.dehydrate_recipe(recipe)
    
    print_recipe_summary(dehydrated_recipe, "Dehydrated Recipe (5% Moisture):")
    
    # Get summary
    summary = dehydrator.get_dehydration_summary(recipe, dehydrated_recipe)
    
    print("\n" + "─" * 80)
    print("Dehydration Summary:")
    print("─" * 80)
    print(f"  Target Moisture: {summary['target_moisture_percent']:.1f}%")
    print(f"  Original Total Weight: {summary['original_total_weight_g']:.1f}g")
    print(f"  Dehydrated Total Weight: {summary['dehydrated_total_weight_g']:.1f}g")
    print(f"  Total Water Removed: {summary['total_water_removed_g']:.1f}g")
    print(f"  Weight Reduction: {summary['weight_reduction_percent']:.1f}%")
    print(f"  Original Total Cost: ${summary['original_total_cost_usd']:.2f}")
    print(f"  Dehydrated Total Cost: ${summary['dehydrated_total_cost_usd']:.2f}")
    print(f"  Cost per kg increase: {(summary['dehydrated_total_cost_usd']/summary['original_total_cost_usd']-1)*100:.1f}%")


def demo_nutritional_concentration():
    """Demonstrate how nutrients concentrate during dehydration"""
    print_section("DEMO 3: Nutrient Concentration During Dehydration")
    
    apple, spinach, honey = create_sample_ingredients()
    
    # Create recipe with spinach (high water content)
    recipe = Recipe(
        name="Spinach Powder Preparation",
        ingredients=[
            RecipeIngredient(ingredient=spinach, quantity_g=500.0),
        ],
        description="Raw spinach for powder production"
    )
    
    print_recipe_summary(recipe, "Original Recipe (Raw Spinach):")
    print_ingredient_details(spinach, "Original Spinach per 100g:")
    
    # Dehydrate completely
    dehydrator = Dehydration(target_moisture_percent=None)
    dehydrated_recipe = dehydrator.dehydrate_recipe(recipe)
    
    print_recipe_summary(dehydrated_recipe, "Dehydrated Recipe (Spinach Powder):")
    
    # Get the dehydrated ingredient to show concentration
    dehydrated_spinach = dehydrated_recipe.ingredients[0].ingredient
    print_ingredient_details(dehydrated_spinach, "Dehydrated Spinach per 100g:")
    
    print("\n" + "─" * 80)
    print("Nutrient Concentration Analysis:")
    print("─" * 80)
    
    orig_macros = spinach.nutritional_profile.macronutrients
    dehyd_macros = dehydrated_spinach.nutritional_profile.macronutrients
    
    print("\nProtein Concentration:")
    print(f"  Original: {orig_macros.protein_g:.1f}g per 100g")
    print(f"  Dehydrated: {dehyd_macros.protein_g:.1f}g per 100g")
    print(f"  Increase Factor: {dehyd_macros.protein_g / orig_macros.protein_g:.2f}x")
    
    print("\nCalcium Concentration:")
    orig_ca = spinach.nutritional_profile.micronutrients.calcium_mg
    dehyd_ca = dehydrated_spinach.nutritional_profile.micronutrients.calcium_mg
    print(f"  Original: {orig_ca:.1f}mg per 100g")
    print(f"  Dehydrated: {dehyd_ca:.1f}mg per 100g")
    print(f"  Increase Factor: {dehyd_ca / orig_ca:.2f}x")
    
    print("\nCost per Kilogram:")
    print(f"  Original: ${spinach.cost_per_kg_usd:.2f}/kg")
    print(f"  Dehydrated: ${dehydrated_spinach.cost_per_kg_usd:.2f}/kg")
    print(f"  Increase Factor: {dehydrated_spinach.cost_per_kg_usd / spinach.cost_per_kg_usd:.2f}x")


def main():
    """Run all demonstrations"""
    print("\n" + "=" * 80)
    print(" DEHYDRATION UNIT OPERATION DEMONSTRATIONS")
    print("=" * 80)
    
    demo_complete_dehydration()
    demo_partial_dehydration()
    demo_nutritional_concentration()
    
    print_section("DEMONSTRATIONS COMPLETE")
    print("\nKey Insights:")
    print("  • Dehydration removes water while preserving solids")
    print("  • Nutrients become more concentrated per unit weight")
    print("  • Cost per kg increases due to concentration")
    print("  • Target moisture allows for intermediate dehydration levels")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
