

"""
Example usage of the ingredient repository system.
Demonstrates how to use the repository pattern to access ingredient data.
"""

import sys
from pathlib import Path

# Add parent directory to path to import src module
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.repositories import CSVIngredientRepository


def main():
    """Demonstrate the ingredient repository functionality"""

    # Initialize the repository
    data_path = Path(__file__).parent.parent / "data" / "usda_foundation_foods_standardized.csv"
    repository = CSVIngredientRepository(str(data_path))

    print("=" * 80)
    print("Food Science AI Tool - Ingredient Repository Demo")
    print("=" * 80)

    # Example 1: Get all ingredients
    print("\n1. All Ingredients:")
    print("-" * 80)
    all_ingredients = repository.get_all()
    print(f"Total ingredients loaded: {len(all_ingredients)}")

    # Example 2: Get ingredient by ID
    print("\n2. Get Ingredient by ID (id='321358'):")
    print("-" * 80)
    ingredient = repository.get_by_id("321358")
    if ingredient:
        print(f"Name: {ingredient.name}")
        print(f"Category: {ingredient.category}")
        print(
            f"Protein: {ingredient.nutritional_profile.macronutrients.protein_g}g per 100g"
        )
        print(f"Cost: ${ingredient.cost_per_kg_usd}/kg")

    # Example 3: Get ingredients by category
    print("\n3. Protein Category Ingredients:")
    print("-" * 80)
    proteins = repository.get_by_category("Legumes and Legume Products")
    for ing in proteins:
        print(
            f"  - {ing.name}: {ing.nutritional_profile.macronutrients.protein_g}g protein per 100g"
        )

    # Example 4: Find by name
    print("\n4. Find Ingredient by Name ('Hummus, commercial'):")
    print("-" * 80)
    quinoa = repository.find_by_name("Hummus, commercial")
    if quinoa:
        print(f"Name: {quinoa.name}")
        print(f"Category: {quinoa.category}")
        print(f"High Protein: {quinoa.is_high_protein()}")
        print(f"Low Calorie: {quinoa.is_low_calorie()}")

    # Example 5: Filter by criteria
    print("\n5. Filter Ingredients (max cost $5/kg, min protein 10g):")
    print("-" * 80)
    affordable_proteins = repository.filter_by_criteria(
        max_cost_per_kg=5.0, min_protein=10.0
    )
    for ing in affordable_proteins:
        print(
            f"  - {ing.name}: ${ing.cost_per_kg_usd}/kg, "
            f"{ing.nutritional_profile.macronutrients.protein_g}g protein"
        )

    # Example 6: Filter by multiple categories
    print("\n6. Vegetables and Fruits:")
    print("-" * 80)
    produce = repository.filter_by_criteria(categories=["Legumes and Legume Products", "Fruits and Fruit Juices"])
    for ing in produce:
        print(
            f"  - {ing.name} ({ing.category}): "
            f"{ing.nutritional_profile.macronutrients.energy_kcal} kcal/100g"
        )

    # Example 7: Flavor profile analysis
    print("\n7. High Umami Ingredients (score > 3):")
    print("-" * 80)
    all_ing = repository.get_all()
    high_umami = [ing for ing in all_ing if ing.flavor_profile.umami_score > 3.0]
    for ing in high_umami:
        print(
            f"  - {ing.name}: umami={ing.flavor_profile.umami_score}, "
            f"aroma={ing.flavor_profile.aroma_intensity}"
        )

    print("\n" + "=" * 80)
    print("Demo completed successfully!")
    print("=" * 80)


if __name__ == "__main__":
    main()
