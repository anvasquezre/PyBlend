# Nutritional Analysis Module

The nutritional analysis module provides comprehensive tools for calculating and analyzing the nutritional profiles of recipes based on their ingredient compositions. It implements OOP principles with abstract base classes and concrete implementations.

## Architecture

### 1. Recipe Models (`src/models/recipe.py`)

**`RecipeIngredient`**: Represents an ingredient with a specific quantity
- Immutable Pydantic model
- Stores ingredient reference and quantity in grams
- Helper methods for scaled nutritional values:
  - `get_cost()`: Calculate cost for the quantity
  - `get_scaled_protein()`, `get_scaled_fat()`, etc.

**`Recipe`**: Represents a complete recipe
- Collection of `RecipeIngredient` objects
- Methods for:
  - `get_total_weight_g()`: Total recipe weight
  - `get_total_cost()`: Total ingredient cost
  - `get_cost_per_100g()`: Normalized cost
  - `get_ingredient_percentage()`: Ingredient proportion
  - `has_ingredient()`, `get_ingredient_by_name()`: Searching

### 2. Abstract Interface (`src/nutritional_analysis/base.py`)

**`NutritionalAnalyzer`**: Abstract base class defining the contract
- `calculate_recipe_nutrition()`: Complete nutritional profile
- `calculate_macronutrients()`: Macronutrient calculation
- `calculate_micronutrients()`: Micronutrient calculation
- `get_nutrition_summary()`: Detailed analysis with breakdowns
- `compare_recipes()`: Side-by-side comparison
- `meets_dietary_requirements()`: Validation against criteria

### 3. Concrete Implementation (`src/nutritional_analysis/analyzer.py`)

**`NutritionalProfileCalculator`**: Full implementation of nutritional analysis

Key features:
- **Accurate aggregation**: Sums ingredient contributions scaled by quantity
- **Normalization**: All values reported per 100g for consistency
- **Comprehensive summaries**: Total values, per-100g values, percentages
- **Ingredient contributions**: Breakdown by individual ingredient
- **Macronutrient distribution**: Calorie percentages from protein/fat/carbs
- **Recipe comparison**: Absolute and percentage differences
- **Dietary validation**: Check against requirements
- **Nutrient density**: Quality score (nutrients per calorie)

## Key Algorithms

### Macronutrient Calculation

For each ingredient in a recipe:
1. Scale nutrient values by quantity: `(quantity_g / 100.0) × nutrient_per_100g`
2. Sum all scaled values across ingredients
3. Normalize to per 100g: `total × (100.0 / total_recipe_weight_g)`

Example:
```
Recipe: 200g Greek Yogurt + 100g Banana
- Yogurt protein: (200/100) × 10g = 20g
- Banana protein: (100/100) × 1.1g = 1.1g
- Total: 21.1g for 300g recipe
- Per 100g: 21.1 × (100/300) = 7.03g per 100g
```

### Macronutrient Distribution (Calorie %)

```
Protein calories = protein_g × 4 kcal/g
Fat calories = fat_g × 9 kcal/g
Carb calories = carbohydrate_g × 4 kcal/g

Protein % = (Protein calories / Total calories) × 100
```

### Nutrient Density Score

Higher score indicates more nutrients per calorie (better nutritional value):

```
micro_score = (calcium_mg/100) + (iron_mg×10) + 
              (vitamin_a_iu/1000) + (vitamin_c_mg/10)

nutrient_score = protein_g + fiber_g + micro_score

density = (nutrient_score / energy_kcal) × 100
```

## Usage Examples

### Basic Nutritional Calculation

```python
from src.repositories import CSVIngredientRepository
from src.models import Recipe, RecipeIngredient
from src.nutritional_analysis import NutritionalProfileCalculator

# Load ingredients
repo = CSVIngredientRepository("data/ingredients.csv")
calculator = NutritionalProfileCalculator()

# Create a recipe
recipe = Recipe(
    name="Protein Smoothie",
    ingredients=[
        RecipeIngredient(
            ingredient=repo.find_by_name("Greek Yogurt"),
            quantity_g=200.0
        ),
        RecipeIngredient(
            ingredient=repo.find_by_name("Banana"),
            quantity_g=100.0
        ),
    ]
)

# Calculate nutrition
nutrition = calculator.calculate_recipe_nutrition(recipe)

print(f"Protein: {nutrition.macronutrients.protein_g:.1f}g per 100g")
print(f"Energy: {nutrition.macronutrients.energy_kcal:.0f} kcal per 100g")
```

### Detailed Nutrition Summary

```python
summary = calculator.get_nutrition_summary(recipe)

# Access different sections
print(f"Total Weight: {summary['total_weight_g']}g")
print(f"Total Cost: ${summary['total_cost_usd']:.2f}")

# Per 100g values
per_100g = summary['per_100g']['macronutrients']
print(f"Protein per 100g: {per_100g['protein_g']}g")

# Macronutrient distribution
dist = summary['macronutrient_distribution']
print(f"Calories from protein: {dist['protein_pct']}%")

# Ingredient contributions
for contrib in summary['ingredient_contributions']:
    print(f"{contrib['ingredient_name']}: {contrib['weight_percentage']}%")
```

### Recipe Comparison

```python
recipe1 = Recipe(name="High Protein", ingredients=[...])
recipe2 = Recipe(name="Low Fat", ingredients=[...])

comparison = calculator.compare_recipes(recipe1, recipe2)

# Access comparison data
protein_diff = comparison['macronutrients_per_100g']['protein_g']
print(f"Protein difference: {protein_diff['difference']}g")
print(f"Percentage change: {protein_diff['percent_change']}%")
```

### Dietary Requirements Validation

```python
# Check if recipe meets high-protein, low-carb criteria
meets_requirements = calculator.meets_dietary_requirements(
    recipe,
    min_protein_g=20.0,      # At least 20g protein per 100g
    max_carbs_g=30.0,        # Max 30g carbs per 100g
    max_calories_kcal=300.0  # Max 300 kcal per 100g
)

if meets_requirements:
    print("✓ Recipe meets dietary requirements")
```

### Nutrient Density Analysis

```python
recipes = [recipe1, recipe2, recipe3]

for recipe in recipes:
    score = calculator.get_nutrient_density_score(recipe)
    print(f"{recipe.name}: {score:.2f}")

# Higher score = more nutrients per calorie
```

## Output Formats

### Nutrition Summary Structure

```python
{
    "recipe_name": str,
    "total_weight_g": float,
    "total_cost_usd": float,
    "cost_per_100g_usd": float,
    
    "per_100g": {
        "macronutrients": {
            "protein_g": float,
            "fat_g": float,
            "carbohydrate_g": float,
            "fiber_g": float,
            "energy_kcal": float
        },
        "micronutrients": {
            "calcium_mg": float,
            "iron_mg": float,
            "vitamin_a_iu": float,
            "vitamin_c_mg": float
        }
    },
    
    "total": {
        "macronutrients": {...},  # Total for entire recipe
        "micronutrients": {...}
    },
    
    "macronutrient_distribution": {
        "protein_pct": float,     # % of calories from protein
        "fat_pct": float,         # % of calories from fat
        "carbohydrate_pct": float # % of calories from carbs
    },
    
    "ingredient_contributions": [
        {
            "ingredient_name": str,
            "quantity_g": float,
            "weight_percentage": float,
            "cost_usd": float,
            "protein_g": float,
            "energy_kcal": float
        },
        ...
    ]
}
```

## Benefits

### ✅ Precision & Accuracy
- Proper scaling of nutritional values by quantity
- Normalization to standard serving size (100g)
- Accurate aggregation across multiple ingredients

### ✅ Comprehensive Analysis
- Macronutrients and micronutrients
- Cost analysis integrated with nutrition
- Ingredient-level contributions
- Macronutrient distribution by calories

### ✅ Flexibility
- Abstract interface allows for alternative implementations
- Easy to extend with new analysis methods
- Supports comparison and validation

### ✅ Integration Ready
- JSON-compatible output format
- Works seamlessly with repository pattern
- Ready for optimization algorithms

## Use Cases

1. **Product Formulation**: Ensure recipes meet nutritional targets
2. **Cost Optimization**: Balance nutrition with cost constraints
3. **Dietary Compliance**: Validate against dietary requirements (keto, high-protein, etc.)
4. **Recipe Comparison**: Compare nutritional profiles of alternatives
5. **Quality Control**: Monitor nutritional consistency
6. **Label Generation**: Export data for nutrition labels
7. **Optimization Input**: Feed data to genetic algorithms for recipe optimization

## Running the Demo

```bash
python examples/nutritional_analysis_demo.py
```

The demo showcases:
- Basic nutritional calculations for 3 sample recipes
- Detailed nutrition summaries with ingredient contributions
- Side-by-side recipe comparisons
- Dietary requirement validation
- Nutrient density scoring
- JSON export capabilities

## Dependencies

- **Pydantic**: Data validation and immutable models
- **Python** 3.10+: Modern type hints and features

## Next Steps

This module integrates with:
- **Cost Analysis Module**: Combined nutrition/cost optimization
- **Flavor Profile Module**: Multi-objective formulation
- **Recipe Optimization**: Genetic algorithm fitness functions
