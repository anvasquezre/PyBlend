# Ingredient Repository System

This module implements a clean, maintainable data access layer for ingredient information using the **Repository Pattern**. The implementation follows object-oriented principles and ensures the domain logic is decoupled from the storage mechanism.

## Architecture

### 1. Domain Models (`src/models/`)

Pydantic-based immutable models representing the domain:

- **`MacroNutrients`**: Proteins, fats, carbohydrates, fiber, and energy content
- **`MicroNutrients`**: Vitamins and minerals (calcium, iron, vitamin A & C)
- **`FlavorProfile`**: Taste characteristics (sweetness, bitterness, umami, sourness, saltiness, aroma, texture)
- **`NutritionalProfile`**: Combines macro and micronutrients
- **`Ingredient`**: Main domain entity with complete nutritional and flavor data

### 2. Repository Abstraction (`src/repositories/base.py`)

Abstract base class `IngredientRepository` defining the interface for data access:

- `get_all()`: Retrieve all ingredients
- `get_by_id(ingredient_id)`: Find by unique ID
- `get_by_category(category)`: Filter by category
- `find_by_name(name)`: Search by name
- `filter_by_criteria(...)`: Multi-criteria filtering

### 3. CSV Implementation (`src/repositories/csv_repository.py`)

Concrete implementation `CSVIngredientRepository` that:

- Loads data from CSV files
- Maps CSV columns to domain models (abstraction layer)
- Caches data in memory for performance
- Implements all repository interface methods

## Benefits of This Architecture

### ✅ Separation of Concerns
- **Domain models** are independent of data storage format
- **Business logic** doesn't know about CSV structure
- Easy to swap CSV for database, API, or any other source

### ✅ Type Safety
- Pydantic validates all data at load time
- Immutable models prevent accidental modifications
- IDE autocomplete and type checking

### ✅ Testability
- Mock implementations can be created easily
- Unit tests don't need real CSV files
- Repository pattern enables dependency injection

### ✅ Maintainability
- Single Responsibility: each class has one job
- Open/Closed: extend without modifying existing code
- CSV schema changes isolated to `_map_row_to_ingredient()`

## Data Structure

The `ingredients.csv` includes 30 sample ingredients with:

- **Identification**: ID, name, category
- **Macronutrients**: protein, fat, carbs, fiber, calories (per 100g)
- **Micronutrients**: calcium, iron, vitamin A, vitamin C (per 100g)
- **Cost**: price per kilogram in USD
- **Flavor Profile**: sweetness, bitterness, umami, sourness, saltiness, aroma intensity, texture

## Usage Example

```python
from pathlib import Path
from src.repositories import CSVIngredientRepository

# Initialize repository
csv_path = Path("data/ingredients.csv")
repo = CSVIngredientRepository(str(csv_path))

# Get all ingredients
all_ingredients = repo.get_all()
print(f"Loaded {len(all_ingredients)} ingredients")

# Find specific ingredient
spinach = repo.find_by_name("Spinach")
print(f"Protein: {spinach.nutritional_profile.macronutrients.protein_g}g")
print(f"Cost: ${spinach.cost_per_kg_usd}/kg")

# Filter by criteria
affordable_proteins = repo.filter_by_criteria(
    max_cost_per_kg=5.0,
    min_protein=10.0
)

# Get by category
vegetables = repo.get_by_category("Vegetable")
```

## Running the Demo

```bash
python examples/repository_demo.py
```

This demonstrates all repository capabilities including filtering, searching, and accessing nutritional data.

## Future Extensions

To add a database implementation:

1. Create `DatabaseIngredientRepository` implementing `IngredientRepository`
2. Implement the same interface methods using SQL queries
3. Business logic remains unchanged!

```python
# Future example
from src.repositories import DatabaseIngredientRepository

repo = DatabaseIngredientRepository(connection_string="postgresql://...")
# Same interface, different storage!
```

## Dependencies

- **Pydantic** (v2.x): Data validation and settings management
- **Python** 3.10+: For modern type hints

Install dependencies:
```bash
pip install pydantic
```
