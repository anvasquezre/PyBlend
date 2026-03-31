# Recipe Optimization Web App

A beautiful web interface for optimizing recipes using Reflex framework.

## Features

- 🎯 **Nutritional Targets**: Set min/max values for protein, fat, carbs, fiber, water, and energy
- ⚙️ **Ingredient Constraints**: Control the number of ingredients and quantities
- 💰 **Cost Optimization**: Set maximum cost constraints
- 🧬 **Genetic Algorithm**: Configurable population size, generations, mutation rate
- ⚖️ **Multi-Objective**: Balance nutrition and cost priorities
- 📊 **Real-time Results**: View optimized recipes with detailed nutritional breakdowns
- 🔍 **Water Content**: Special support for powdered food formulations

## Installation

Make sure you have Reflex installed:

```bash
pip install reflex
```

## Running the App

1. Initialize Reflex (first time only):
```bash
reflex init
```

2. Run the development server:
```bash
reflex run
```

3. Open your browser to:
```
http://localhost:3000
```

## Usage

### 1. Set Nutritional Targets
Configure the desired range for each macronutrient per 100g:
- **Protein**: Minimum and maximum protein content
- **Fat**: Minimum and maximum fat content
- **Carbohydrate**: Minimum and maximum carbohydrate content
- **Fiber**: Minimum and maximum fiber content
- **Water**: Minimum and maximum water content (useful for powdered foods)
- **Energy**: Minimum and maximum calories

### 2. Configure Constraints
- **Ingredient Count**: Minimum and maximum number of ingredients
- **Quantity Range**: Minimum and maximum quantity per ingredient (in grams)
- **Max Cost**: Maximum cost per kilogram
- **Target Weight**: Total recipe weight target

### 3. Tune the Genetic Algorithm
- **Population Size**: Number of recipes per generation (30 recommended)
- **Generations**: Number of evolution cycles (20 recommended)
- **Mutation Rate**: Probability of random changes (0.2 recommended)
- **Elitism**: Number of best recipes to preserve each generation
- **Quantity Optimization**: Enable numerical optimization for better results (slower)

### 4. Set Optimization Weights
Balance the importance of different objectives:
- **Nutrition Weight**: How much to prioritize nutritional targets
- **Cost Weight**: How much to prioritize cost minimization

### 5. Run Optimization
Click "🚀 Optimize Recipes" and wait for results. The app will display:
- Overall fitness score
- Number of generations completed
- Top optimized recipes with:
  - Ingredient list with quantities
  - Total weight and cost
  - Nutritional breakdown
  - Desirability scores for each nutrient

## Example Use Cases

### High-Protein Meal
- Protein: 30-40g
- Cost: < $20/kg
- 4-6 ingredients

### Powdered Food Formulation
- Protein: 25-40g
- Water: 0-10g (very dry)
- Energy: 350-450 kcal
- Ideal for shelf-stable products

### Budget-Friendly Recipe
- Balanced macros
- Cost: < $10/kg
- Maximize cost weight

### High-Fiber Recipe
- Fiber: 10-20g
- Carbohydrate: 40-60g
- 5-8 ingredients

## Tips

1. **Start Simple**: Use default values first, then adjust based on results
2. **Balance Weights**: Equal weights (1.0, 1.0) work well for most cases
3. **Generations**: More generations = better results but slower
4. **Quantity Optimization**: Enable for final optimizations, disable for quick tests
5. **Water Content**: Set low (0-10g) for powdered foods, high (60-90g) for fresh recipes

## Troubleshooting

**App won't start:**
- Make sure Reflex is installed: `pip install reflex`
- Check that `data/ingredients.csv` exists

**No results found:**
- Relax some constraints (wider ranges)
- Increase population size or generations
- Check that targets are achievable with available ingredients

**Slow optimization:**
- Reduce population size
- Reduce number of generations
- Disable quantity optimization
- Close other applications

## Project Structure

```
.
├── recipe_optimizer_app.py  # Main Reflex application
├── rxconfig.py             # Reflex configuration
├── src/                    # Recipe optimization library
└── data/
    └── ingredients.csv     # Ingredient database
```

## Technology Stack

- **Reflex**: Full-stack Python web framework
- **Pydantic**: Data validation
- **scipy**: Numerical optimization
- **Genetic Algorithm**: Recipe evolution
- **Desirability Functions**: Multi-objective optimization

## Vector Database Module

The ingestion toolkit now lives in [src/repositories/vector_databases.py](src/repositories/vector_databases.py). It standardizes USDA branded foods, creates LangChain `Document` objects, and materializes three vector-store implementations:

- Granite embeddings for dense semantic retrieval
- TF-IDF embeddings for lexical reranking
- Numeric nutrition vectors for precise macro filtering

Example usage:

```python
from pathlib import Path
import pandas as pd

from src.repositories.vector_databases import build_branded_food_vector_databases

df = pd.read_csv("data/standardized_branded_foods.csv")
artifacts = build_branded_food_vector_databases(
  df,
  persist_root=Path("data"),
)

granite = artifacts.granite_index
tfidf = artifacts.tfidf_index
nutrition = artifacts.nutrition_index
```
