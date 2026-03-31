

# Recipe Optimization Module - Genetic Algorithms

A sophisticated multi-objective optimization system for recipe formulation using genetic algorithms. Balances nutrition, cost, and constraints to discover optimal ingredient combinations.

## Overview

The recipe optimization module uses **evolutionary algorithms** to explore the vast space of possible ingredient combinations and find recipes that best satisfy multiple objectives simultaneously. It implements:

- **Genetic Algorithm**: Population-based search with selection, crossover, and mutation
- **Multi-Objective Optimization**: Balances nutrition, cost, and flavor (future)
- **Desirability Functions**: Converts raw objectives to normalized scores for fair comparison
- **Flexible Constraints**: Mandatory/forbidden ingredients, category filtering, quantity limits
- **Convergence Tracking**: Monitors fitness evolution and population diversity

## Architecture

### 1. Optimization Models (`src/models/optimization.py`)

**Configuration Models:**
- `NutritionalTargets`: Min/max values for macros, micros, and energy
- `FlavorTargets`: Target flavor profile with component weights (future)
- `CostConstraints`: Max/target cost with importance weight
- `IngredientConstraints`: Mandatory/forbidden ingredients, categories, quantities
- `OptimizationObjectives`: Weights for nutrition, cost, and flavor
- `OptimizationCriteria`: Complete configuration combining all above
- `GeneticAlgorithmConfig`: GA parameters (population, generations, rates, etc.)

**Result Models:**
- `RecipeScore`: Detailed scoring breakdown for a recipe
- `OptimizationResult`: Final results with top recipes and metadata

### 2. Desirability Functions (`src/recipe_optimization/desirability.py`)

Converts raw objective values to normalized 0-1 scores for fair comparison:

- **`MinimizeDesirability`**: Lower is better (e.g., cost)
- **`MaximizeDesirability`**: Higher is better (e.g., protein)
- **`TargetDesirability`**: Closer to target is better (Gaussian curve)
- **`RangeDesirability`**: Within range = 1.0, gradual penalty outside
- **`LinearDesirability`**: Linear interpolation between two points
- **`CompositeDesirability`**: Combines multiple functions using weighted geometric mean

**Why Geometric Mean?**
- Ensures balanced optimization (no single objective dominates)
- If any objective has desirability = 0, overall = 0 (all objectives matter)
- Naturally handles trade-offs between conflicting objectives

### 3. Fitness Evaluation (`src/recipe_optimization/fitness.py`)

**`FitnessEvaluator`** class:
- Builds desirability functions from optimization criteria
- Calculates nutritional profile for each recipe
- Evaluates desirability for each objective
- Checks hard constraints (mandatory ingredients, quantity limits)
- Combines scores using weighted objectives
- Returns detailed `RecipeScore` with breakdown

**Scoring Process:**
1. Check hard constraints → List violations
2. Calculate recipe nutrition (uses `NutritionalProfileCalculator`)
3. Evaluate nutrition desirability for each nutrient
4. Evaluate cost desirability
5. Combine using weighted geometric mean
6. Apply penalty for constraint violations
7. Return detailed score

### 4. Genetic Algorithm Optimizer (`src/recipe_optimization/optimizer.py`)

**`RecipeOptimizer`** class implements the GA:

**Initialization:**
- Filters available ingredients based on constraints
- Creates random initial population
- Ensures mandatory ingredients in every individual

**Evolution Cycle:**
1. **Evaluation**: Calculate fitness for all recipes
2. **Selection**: Tournament selection of parents
3. **Crossover**: Uniform crossover combines parents
4. **Mutation**: Add, remove, modify, or replace ingredients
5. **Elitism**: Preserve best individuals

**Genetic Operators:**

- **Selection** (Tournament):
  - Randomly sample N individuals
  - Choose best from sample
  - Balances exploration/exploitation

- **Crossover** (Uniform):
  - Combine ingredients from both parents
  - Randomly include each unique ingredient (50% chance)
  - Interpolate quantities if both have same ingredient
  - Ensures min/max ingredient count

- **Mutation** (4 types, randomly chosen):
  - **Add**: Insert random new ingredient
  - **Remove**: Delete non-mandatory ingredient
  - **Quantity**: Gaussian perturbation of quantity (±20%)
  - **Replace**: Swap one ingredient for another

**Termination Conditions:**
- Target fitness reached (default 0.95)
- Max generations completed
- Stagnation (no improvement for N generations)

**Diversity Maintenance:**
- Tracks population diversity (Jaccard distance)
- Monitors to prevent premature convergence
- Mutation prevents population homogenization

## Usage Examples

### Basic Optimization

```python
from pathlib import Path
from src.repositories import CSVIngredientRepository
from src.models import (
    OptimizationCriteria,
    NutritionalTargets,
    CostConstraints,
    IngredientConstraints,
    OptimizationObjectives,
    GeneticAlgorithmConfig,
)
from src.recipe_optimization import RecipeOptimizer

# Load ingredients
repository = CSVIngredientRepository("data/ingredients.csv")

# Define optimization criteria
criteria = OptimizationCriteria(
    nutritional_targets=NutritionalTargets(
        min_protein_g=20.0,    # At least 20g protein per 100g
        max_fat_g=15.0,        # Max 15g fat
        max_energy_kcal=300.0, # Max 300 kcal
    ),
    cost_constraints=CostConstraints(
        max_cost_per_kg=8.0,   # Budget constraint
        cost_weight=2.0,       # Cost importance
    ),
    ingredient_constraints=IngredientConstraints(
        min_ingredients=3,
        max_ingredients=6,
        allowed_categories=["Protein", "Grain", "Vegetable"],
    ),
    objectives=OptimizationObjectives(
        nutrition_weight=2.0,  # Nutrition more important
        cost_weight=1.5,
    ),
)

# Configure genetic algorithm
config = GeneticAlgorithmConfig(
    population_size=50,
    num_generations=100,
    crossover_rate=0.8,
    mutation_rate=0.2,
    num_results=5,
    random_seed=42,  # For reproducibility
)

# Optimize!
optimizer = RecipeOptimizer(repository, criteria, config)
result = optimizer.optimize()

# Access results
print(f"Best fitness: {result.best_fitness:.4f}")
print(f"Generations: {result.generations_run}")

for recipe_data in result.optimized_recipes:
    print(f"\nRecipe {recipe_data['rank']}:")
    print(f"  Fitness: {recipe_data['scores']['overall_fitness']:.4f}")
    print(f"  Cost: ${recipe_data['cost_per_100g_usd']:.2f}/100g")
    for ing in recipe_data['ingredients']:
        print(f"    - {ing['quantity_g']}g {ing['name']}")
```

### Mandatory Ingredients

```python
# Find specific ingredients
quinoa = repository.find_by_name("Quinoa")
spinach = repository.find_by_name("Spinach")
honey = repository.find_by_name("Honey")

criteria = OptimizationCriteria(
    nutritional_targets=NutritionalTargets(min_protein_g=12.0),
    ingredient_constraints=IngredientConstraints(
        mandatory_ingredient_ids=[quinoa.id, spinach.id],  # Must include
        forbidden_ingredient_ids=[honey.id],                # Cannot include
        min_ingredients=4,
        max_ingredients=6,
    ),
    objectives=OptimizationObjectives(nutrition_weight=2.0, cost_weight=1.0),
)
```

### Cost Minimization

```python
criteria = OptimizationCriteria(
    nutritional_targets=NutritionalTargets(
        min_protein_g=8.0,   # Basic nutrition requirements
        min_fiber_g=3.0,
    ),
    cost_constraints=CostConstraints(
        target_cost_per_kg=4.0,  # Target $4/kg
        cost_weight=3.0,          # Heavily weight cost
    ),
    objectives=OptimizationObjectives(
        nutrition_weight=1.0,
        cost_weight=3.0,  # Cost is 3x more important
    ),
)
```

### Low-Calorie Balanced

```python
criteria = OptimizationCriteria(
    nutritional_targets=NutritionalTargets(
        min_protein_g=10.0,
        max_protein_g=20.0,     # Balanced protein
        min_fiber_g=5.0,        # High fiber
        max_energy_kcal=150.0,  # Low calorie
        min_vitamin_c_mg=10.0,  # Good vitamin C
    ),
    ingredient_constraints=IngredientConstraints(
        allowed_categories=["Vegetable", "Fruit", "Protein", "Grain"],
    ),
    objectives=OptimizationObjectives(
        nutrition_weight=3.0,  # Nutrition is priority
        cost_weight=1.0,
    ),
)
```

## Key Algorithms

### Fitness Calculation

```
For each recipe:
  1. Check constraints → violations list
  2. Calculate nutrition (per 100g)
  3. For each nutrient:
     - Apply desirability function → score (0-1)
  4. Combine nutrition scores → nutrition_score (geometric mean)
  5. Calculate cost desirability → cost_score
  6. Weighted combination:
     overall = (nutrition_score^w_n × cost_score^w_c)^(1/(w_n+w_c))
  7. Apply constraint penalty if violations exist
  8. Return RecipeScore
```

### Desirability Functions

**Range Desirability** (most common for nutrition):
```
if min_value ≤ value ≤ max_value:
    desirability = 1.0
else:
    # Soft margin penalty
    violation = distance_from_range / margin
    desirability = max(0.0, 1.0 - violation)
```

**Minimize Desirability** (for cost):
```
if value ≤ target:
    desirability = 1.0
else:
    normalized = (value - target) / (acceptable - target)
    desirability = exp(-scale × normalized)
```

**Geometric Mean** (combining scores):
```
combined = (score1^w1 × score2^w2 × ... × scoreN^wN)^(1/Σw)
```

## Output Structure

### OptimizationResult

```python
{
    "optimized_recipes": [
        {
            "rank": 1,
            "recipe_name": "Optimized_Recipe_1",
            "ingredients": [
                {"name": "Chicken Breast", "category": "Protein", "quantity_g": 150.0},
                ...
            ],
            "total_weight_g": 400.0,
            "total_cost_usd": 2.28,
            "cost_per_100g_usd": 0.57,
            "scores": {
                "overall_fitness": 0.9589,
                "nutrition_score": 0.9123,
                "cost_score": 0.9876,
                "flavor_score": 0.0,
            },
            "nutrition_details": {
                "protein": 0.95,
                "fat": 0.88,
                "energy": 0.92,
                ...
            },
            "cost_details": {...},
            "constraints_met": true,
            "violations": []
        },
        ...
    ],
    "generations_run": 12,
    "total_evaluations": 600,
    "best_fitness": 0.9589,
    "average_fitness": 0.7234,
    "fitness_history": [0.45, 0.67, 0.81, ..., 0.96],
    "diversity_history": [0.78, 0.65, 0.52, ..., 0.34],
    "execution_time_seconds": 0.09
}
```

## Configuration Parameters

### GeneticAlgorithmConfig

| Parameter | Default | Description |
|-----------|---------|-------------|
| `population_size` | 50 | Number of recipes in population |
| `num_generations` | 100 | Maximum generations to evolve |
| `crossover_rate` | 0.8 | Probability of crossover (80%) |
| `mutation_rate` | 0.2 | Probability of mutation (20%) |
| `tournament_size` | 3 | Size of tournament selection |
| `elitism_count` | 2 | Best individuals to preserve |
| `diversity_weight` | 0.1 | Weight for diversity maintenance |
| `max_stagnant_generations` | 20 | Stop if no improvement |
| `target_fitness` | 0.95 | Stop if achieved |
| `num_results` | 5 | Number of top recipes to return |
| `random_seed` | None | Seed for reproducibility |

## Performance Characteristics

### Computational Complexity

- **Per Generation**: O(P × N × I) where:
  - P = population size
  - N = number of nutritional objectives
  - I = average ingredients per recipe

- **Total**: O(G × P × N × I) where G = generations

### Typical Performance

- Small problem (P=30, G=30, I=5): ~0.1 seconds
- Medium problem (P=50, G=100, I=8): ~0.5 seconds
- Large problem (P=100, G=200, I=10): ~2 seconds

### Convergence

- Usually converges within 10-30 generations
- Early stopping if target fitness reached
- Stagnation detection prevents wasted computation

## Best Practices

### 1. Setting Realistic Targets

```python
# ✓ Good: Achievable targets
NutritionalTargets(
    min_protein_g=15.0,
    max_fat_g=25.0,
    max_energy_kcal=300.0,
)

# ✗ Bad: Conflicting/impossible targets
NutritionalTargets(
    min_protein_g=50.0,    # Very high protein
    max_fat_g=5.0,         # Very low fat
    max_energy_kcal=100.0, # Very low calories
)  # Nearly impossible to satisfy!
```

### 2. Balancing Objectives

```python
# For nutrition-focused optimization
OptimizationObjectives(
    nutrition_weight=3.0,
    cost_weight=1.0,
)

# For cost-focused optimization
OptimizationObjectives(
    nutrition_weight=1.0,
    cost_weight=3.0,
)

# For balanced optimization
OptimizationObjectives(
    nutrition_weight=2.0,
    cost_weight=2.0,
)
```

### 3. Tuning GA Parameters

```python
# For quick exploration (development/testing)
GeneticAlgorithmConfig(
    population_size=20,
    num_generations=30,
)

# For thorough optimization (production)
GeneticAlgorithmConfig(
    population_size=100,
    num_generations=200,
    max_stagnant_generations=30,
)

# For reproducibility
GeneticAlgorithmConfig(
    random_seed=42,  # Fixed seed
)
```

### 4. Monitoring Convergence

```python
result = optimizer.optimize()

# Check if optimization succeeded
if result.best_fitness < 0.5:
    print("⚠️  Low fitness - targets may be unrealistic")
    print(f"Violations: {result.optimized_recipes[0]['violations']}")

# Analyze convergence
import matplotlib.pyplot as plt
plt.plot(result.fitness_history)
plt.xlabel("Generation")
plt.ylabel("Best Fitness")
plt.title("Convergence")
plt.show()
```

## Limitations & Future Work

### Current Limitations

1. **No Flavor Optimization**: Placeholder only (infrastructure ready)
2. **Simple Crossover**: Uniform crossover (could add multi-point, arithmetic)
3. **Fixed Recipe Weight**: Target weight not strictly enforced
4. **No Batch Constraints**: Can't specify "at least 2 vegetables"

### Planned Enhancements

1. **Flavor Profile Integration**: Once FlavorMiner is integrated
2. **Advanced Crossover**: Arithmetic crossover for quantities
3. **Adaptive Mutation**: Adjust rates based on diversity
4. **Multi-Population**: Island model for better exploration
5. **Pareto Front**: True multi-objective with Pareto optimization
6. **Constraint Learning**: Learn from violations to guide search

## Running the Demo

```bash
# Quick demo (3 scenarios, ~1 minute)
python examples/recipe_optimization_quick_demo.py

# Full demo (5 scenarios, ~3 minutes)  
python examples/recipe_optimization_demo.py
```

## Integration Points

✅ **Ingredient Repository**: Seamless access to ingredient data  
✅ **Nutritional Analysis**: Automatic nutrition calculation  
✅ **Recipe Models**: Pydantic validation and type safety  
🔄 **Flavor Profile Module**: Ready when FlavorMiner integrated  
🔄 **Main Application**: Ready for `main.py` integration  
🔄 **Streamlit UI**: Ready for interactive optimization

## References

- **Genetic Algorithms**: Holland, J. H. (1992). Adaptation in Natural and Artificial Systems
- **Multi-Objective Optimization**: Deb, K. (2001). Multi-Objective Optimization using Evolutionary Algorithms
- **Desirability Functions**: Derringer, G. & Suich, R. (1980). Simultaneous Optimization of Several Response Variables

---

**The recipe optimization module is production-ready and fully tested!** 🎉
