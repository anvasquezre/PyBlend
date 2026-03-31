"""
Demonstration of Recipe Optimization using Genetic Algorithms.
Shows multi-objective optimization with various constraints and criteria.
"""

import sys
from pathlib import Path

# Add parent directory to path to import src module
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


def print_section(title: str):
    """Print a formatted section header"""
    print("\n" + "=" * 80)
    print(f" {title}")
    print("=" * 80)


def print_optimization_result(result, title="Optimization Result"):
    """Pretty print optimization result"""
    print_section(title)

    print("\nOptimization Statistics:")
    print(f"  Generations: {result.generations_run}")
    print(f"  Total Evaluations: {result.total_evaluations}")
    print(f"  Best Fitness: {result.best_fitness:.4f}")
    print(f"  Average Final Fitness: {result.average_fitness:.4f}")
    print(f"  Execution Time: {result.execution_time_seconds:.2f} seconds")

    print("\n📊 Convergence:")
    print(f"  Initial Best Fitness: {result.fitness_history[0]:.4f}")
    print(f"  Final Best Fitness: {result.fitness_history[-1]:.4f}")
    print(
        f"  Improvement: {(result.fitness_history[-1] - result.fitness_history[0]):.4f}"
    )

    print(f"\n🏆 Top {len(result.optimized_recipes)} Optimized Recipes:\n")

    for recipe_data in result.optimized_recipes:
        recipe = recipe_data["recipe"]
        print(f"\n{'─' * 80}")
        print(f"Rank #{recipe_data['rank']}: {recipe.name}")
        print(f"{'─' * 80}")

        print("\nScores:")
        scores = recipe_data["scores"]
        print(f"  Overall Fitness:  {scores['overall_fitness']:.4f} ⭐")
        print(f"  Nutrition Score:  {scores['nutrition_score']:.4f}")
        print(f"  Cost Score:       {scores['cost_score']:.4f}")

        print("\nRecipe Details:")
        print(f"  Total Weight: {recipe_data['total_weight_g']}g")
        print(f"  Total Cost: ${recipe_data['total_cost_usd']:.2f}")
        print(f"  Cost per 100g: ${recipe_data['cost_per_100g_usd']:.2f}")

        print(f"\nIngredients ({len(recipe.ingredients)}):")
        for ing in recipe.ingredients:
            print(f"  • {ing.quantity_g}g {ing.ingredient.name} ({ing.ingredient.category})")

        if recipe_data.get("nutrition_details"):
            print("\nNutrition Desirability Scores:")
            for nutrient, score in sorted(recipe_data["nutrition_details"].items()):
                print(f"  {nutrient}: {score:.4f}")

        if not recipe_data.get("constraints_met", True):
            print("\n⚠️  Constraint Violations:")
            for violation in recipe_data.get("violations", []):
                print(f"  • {violation}")


def demo_1_high_protein_low_cost():
    """Demo 1: High-protein, affordable recipe"""
    print_section("Demo 1: High-Protein, Budget-Friendly Recipe")
    print("Objective: Create a high-protein recipe while minimizing cost")

    # Setup
    data_path = Path(__file__).parent.parent / "data" / "ingredients.csv"
    repository = CSVIngredientRepository(str(data_path))

    # Define criteria
    criteria = OptimizationCriteria(
        nutritional_targets=NutritionalTargets(
            min_protein_g=20.0,  # At least 20g protein per 100g
            max_fat_g=15.0,  # Max 15g fat
            max_energy_kcal=300.0,  # Max 300 kcal
        ),
        cost_constraints=CostConstraints(
            max_cost_per_kg=8.0,  # Budget constraint
            cost_weight=2.0,  # Cost is important
        ),
        ingredient_constraints=IngredientConstraints(
            min_ingredients=3,
            max_ingredients=6,
            allowed_categories=["Protein", "Grain", "Vegetable", "Legume"],
        ),
        objectives=OptimizationObjectives(
            nutrition_weight=2.0,  # Nutrition is more important
            cost_weight=1.5,
        ),
        target_recipe_weight_g=400.0,
    )

    # Configure GA
    config = GeneticAlgorithmConfig(
        population_size=30,
        num_generations=50,
        crossover_rate=0.8,
        mutation_rate=0.2,
        num_results=3,
        random_seed=42,
    )

    # Optimize
    optimizer = RecipeOptimizer(repository, criteria, config)
    result = optimizer.optimize()

    print_optimization_result(result, "Demo 1 Results: High-Protein, Budget Recipe")


def demo_2_low_calorie_balanced():
    """Demo 2: Low-calorie, nutritionally balanced recipe"""
    print_section("Demo 2: Low-Calorie, Balanced Nutrition")
    print("Objective: Create a low-calorie recipe with balanced macronutrients")

    data_path = Path(__file__).parent.parent / "data" / "ingredients.csv"
    repository = CSVIngredientRepository(str(data_path))

    criteria = OptimizationCriteria(
        nutritional_targets=NutritionalTargets(
            min_protein_g=10.0,
            max_protein_g=20.0,
            min_fiber_g=5.0,
            max_energy_kcal=150.0,  # Low calorie target
            min_vitamin_c_mg=10.0,  # Good vitamin C
        ),
        cost_constraints=CostConstraints(
            max_cost_per_kg=10.0,
        ),
        ingredient_constraints=IngredientConstraints(
            min_ingredients=4,
            max_ingredients=7,
            allowed_categories=["Vegetable", "Fruit", "Protein", "Grain"],
        ),
        objectives=OptimizationObjectives(
            nutrition_weight=3.0,  # Nutrition is priority
            cost_weight=1.0,
        ),
    )

    config = GeneticAlgorithmConfig(
        population_size=40,
        num_generations=60,
        num_results=3,
        random_seed=123,
    )

    optimizer = RecipeOptimizer(repository, criteria, config)
    result = optimizer.optimize()

    print_optimization_result(result, "Demo 2 Results: Low-Calorie, Balanced Recipe")


def demo_3_mandatory_ingredients():
    """Demo 3: Recipe with mandatory ingredients"""
    print_section("Demo 3: Recipe with Mandatory Ingredients")
    print("Objective: Create recipe that MUST include specific ingredients")

    data_path = Path(__file__).parent.parent / "data" / "ingredients.csv"
    repository = CSVIngredientRepository(str(data_path))

    # Find specific ingredients to make mandatory
    quinoa = repository.find_by_name("Quinoa")
    spinach = repository.find_by_name("Spinach")

    criteria = OptimizationCriteria(
        nutritional_targets=NutritionalTargets(
            min_protein_g=12.0,
            min_fiber_g=4.0,
            max_energy_kcal=250.0,
        ),
        ingredient_constraints=IngredientConstraints(
            mandatory_ingredient_ids=[quinoa.id, spinach.id],  # Must include these!
            forbidden_ingredient_ids=[repository.find_by_name("Honey").id],  # No honey
            min_ingredients=4,
            max_ingredients=6,
        ),
        objectives=OptimizationObjectives(
            nutrition_weight=2.0,
            cost_weight=1.0,
        ),
    )

    config = GeneticAlgorithmConfig(
        population_size=35,
        num_generations=50,
        num_results=3,
        random_seed=456,
    )

    optimizer = RecipeOptimizer(repository, criteria, config)
    result = optimizer.optimize()

    print_optimization_result(result, "Demo 3 Results: Recipe with Quinoa & Spinach")


def demo_4_cost_optimized():
    """Demo 4: Minimize cost while meeting minimum nutrition"""
    print_section("Demo 4: Cost-Optimized Recipe")
    print("Objective: Minimize cost while meeting basic nutritional requirements")

    data_path = Path(__file__).parent.parent / "data" / "ingredients.csv"
    repository = CSVIngredientRepository(str(data_path))

    criteria = OptimizationCriteria(
        nutritional_targets=NutritionalTargets(
            min_protein_g=8.0,  # Minimum requirements
            min_fiber_g=3.0,
        ),
        cost_constraints=CostConstraints(
            target_cost_per_kg=4.0,  # Target $4/kg
            cost_weight=3.0,  # Cost is highest priority
        ),
        ingredient_constraints=IngredientConstraints(
            min_ingredients=3,
            max_ingredients=5,
        ),
        objectives=OptimizationObjectives(
            nutrition_weight=1.0,
            cost_weight=3.0,  # Heavily weight cost
        ),
    )

    config = GeneticAlgorithmConfig(
        population_size=30,
        num_generations=50,
        num_results=5,
        random_seed=789,
    )

    optimizer = RecipeOptimizer(repository, criteria, config)
    result = optimizer.optimize()

    print_optimization_result(result, "Demo 4 Results: Most Cost-Effective Recipes")


def demo_5_comparison():
    """Demo 5: Compare different optimization strategies"""
    print_section("Demo 5: Strategy Comparison")
    print("Compare: Nutrition-Focused vs Cost-Focused vs Balanced")

    data_path = Path(__file__).parent.parent / "data" / "ingredients.csv"
    repository = CSVIngredientRepository(str(data_path))

    base_nutritional_targets = NutritionalTargets(
        min_protein_g=15.0,
        max_fat_g=20.0,
        max_energy_kcal=300.0,
    )

    base_cost = CostConstraints(max_cost_per_kg=10.0)
    base_constraints = IngredientConstraints(min_ingredients=3, max_ingredients=6)

    config = GeneticAlgorithmConfig(
        population_size=30,
        num_generations=40,
        num_results=1,
        random_seed=100,
    )

    strategies = [
        (
            "Nutrition-Focused",
            OptimizationObjectives(nutrition_weight=3.0, cost_weight=1.0),
        ),
        ("Cost-Focused", OptimizationObjectives(nutrition_weight=1.0, cost_weight=3.0)),
        ("Balanced", OptimizationObjectives(nutrition_weight=2.0, cost_weight=2.0)),
    ]

    results = []

    for strategy_name, objectives in strategies:
        print(f"\n\nOptimizing with {strategy_name} strategy...")

        criteria = OptimizationCriteria(
            nutritional_targets=base_nutritional_targets,
            cost_constraints=base_cost,
            ingredient_constraints=base_constraints,
            objectives=objectives,
        )

        optimizer = RecipeOptimizer(repository, criteria, config)
        result = optimizer.optimize()
        results.append((strategy_name, result))

    # Compare results
    print_section("Strategy Comparison Results")

    for strategy_name, result in results:
        print(f"\n{strategy_name} Strategy:")
        best_recipe = result.optimized_recipes[0]
        recipe = best_recipe["recipe"]
        print(f"  Overall Fitness: {best_recipe['scores']['overall_fitness']:.4f}")
        print(f"  Nutrition Score: {best_recipe['scores']['nutrition_score']:.4f}")
        print(f"  Cost Score: {best_recipe['scores']['cost_score']:.4f}")
        print(f"  Cost per 100g: ${best_recipe['cost_per_100g_usd']:.2f}")
        print(
            f"  Ingredients: {', '.join(i.ingredient.name for i in recipe.ingredients)}"
        )


def demo_6_standardized_ingredients():
    """Demo 6: Recipe optimization using USDA standardized ingredients"""
    print_section("Demo 6: USDA Standardized Ingredients Optimization")
    print("Objective: Create nutritionally optimized recipes from USDA Foundation Foods")
    print("Uses: usda_foundation_foods_standardized.csv with 365 real foods")

    data_path = Path(__file__).parent.parent / "data" / "usda_foundation_foods_standardized.csv"
    
    # Check if standardized ingredients file exists
    if not data_path.exists():
        print(f"⚠️  Warning: Standardized ingredients file not found at {data_path}")
        print("   Please ensure usda_foundation_foods_standardized.csv has been created")
        return
    
    repository = CSVIngredientRepository(str(data_path))

    criteria = OptimizationCriteria(
        nutritional_targets=NutritionalTargets(
            min_protein_g=15.0,  # Target 15g+ protein per 100g
            min_fiber_g=3.0,
            max_energy_kcal=200.0,  # Moderate calorie content
            min_vitamin_c_mg=5.0,  # Some vitamin C
            min_calcium_mg=50.0,  # Good calcium
        ),
        cost_constraints=CostConstraints(
            max_cost_per_kg=15.0,
        ),
        ingredient_constraints=IngredientConstraints(
            min_ingredients=4,
            max_ingredients=8,
            allowed_categories=[
                "Legumes and Legume Products",
                "Fruits and Fruit Juices",
                "Vegetables and Vegetable Products",
                "Cereal Grains and Pasta",
                "Dairy and Egg Products",
                "Spices and Herbs",
            ],
        ),
        objectives=OptimizationObjectives(
            nutrition_weight=2.5,
            cost_weight=1.0,
        ),
        target_recipe_weight_g=350.0,
    )

    config = GeneticAlgorithmConfig(
        population_size=50,
        num_generations=80,
        crossover_rate=0.85,
        mutation_rate=0.25,
        num_results=5,
        random_seed=999,
    )

    optimizer = RecipeOptimizer(repository, criteria, config)
    result = optimizer.optimize()

    print_optimization_result(result, "Demo 6 Results: USDA Standardized Recipes")

    # Additional statistics
    print("\n📈 USDA Ingredient Statistics:")
    print(f"  Total ingredients available: {len(repository.get_all())}")
    
    all_categories = set()
    for ing in repository.get_all():
        all_categories.add(ing.category)
    print(f"  Total categories: {len(all_categories)}")
    
    # Extract categories used in optimized recipes
    used_categories = set()
    for recipe_data in result.optimized_recipes:
        recipe = recipe_data["recipe"]
        for ing in recipe.ingredients:
            used_categories.add(ing.ingredient.category)
    print(f"  Categories used: {', '.join(sorted(used_categories))}")


def main():
    """Run all demos"""
    print("=" * 80)
    print(" Food Science AI - Recipe Optimization with Genetic Algorithms")
    print("=" * 80)
    print("\nThis demo showcases multi-objective optimization using:")
    print("  • Genetic algorithms for recipe evolution")
    print("  • Desirability functions for balanced trade-offs")
    print("  • Multi-objective fitness evaluation")
    print("  • Various constraints and criteria")

    try:
        demo_1_high_protein_low_cost()
        demo_2_low_calorie_balanced()
        demo_3_mandatory_ingredients()
        demo_4_cost_optimized()
        demo_5_comparison()
        demo_6_standardized_ingredients()

        print_section("All Demos Completed Successfully!")
        print("\nThe recipe optimization module provides:")
        print("  ✓ Multi-objective optimization (nutrition + cost + flavor)")
        print("  ✓ Genetic algorithm with selection, crossover, and mutation")
        print("  ✓ Desirability functions for balanced trade-offs")
        print("  ✓ Flexible constraints (mandatory/forbidden ingredients, categories)")
        print("  ✓ Convergence tracking and diversity maintenance")
        print("  ✓ Configurable GA parameters")
        print("=" * 80)

    except Exception as e:
        print(f"\n❌ Error during demo: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    main()
