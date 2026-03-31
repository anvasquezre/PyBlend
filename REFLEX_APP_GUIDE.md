# Recipe Optimization Application - Complete Guide

## 🎉 Your Reflex Web App is Ready!

I've created a complete web application for recipe optimization using the Reflex framework.

## 📁 Files Created

1. **recipe_optimizer_app.py** - Main Reflex application with full UI
2. **rxconfig.py** - Reflex configuration
3. **launch_app.py** - Python launcher script
4. **main.py** - Interactive menu system
5. **WEB_APP_README.md** - Detailed documentation
6. **start_web_app.sh** - Bash startup script

## 🚀 Quick Start

### Option 1: Interactive Menu (Recommended for first-time users)
```bash
python main.py
```
Then select option 1 to launch the web app.

### Option 2: Direct Launch
```bash
python launch_app.py
```

### Option 3: Using Reflex CLI
```bash
reflex run recipe_optimizer_app.py
```

## 🌐 Accessing the Web App

Once running, open your browser to:
```
http://localhost:3000
```

## ✨ Features

### 1. **Nutritional Targets Configuration**
Set min/max values for:
- Protein (g/100g)
- Fat (g/100g)
- Carbohydrate (g/100g)
- Fiber (g/100g)
- **Water (g/100g)** - NEW! For powdered food formulations
- Energy (kcal/100g)

### 2. **Ingredient & Cost Constraints**
- Number of ingredients (min/max)
- Quantity per ingredient (g)
- Maximum cost per kilogram
- Target recipe weight

### 3. **Genetic Algorithm Configuration**
- Population size (number of recipes per generation)
- Number of generations
- Mutation rate
- Elitism count
- Toggle numerical quantity optimization

### 4. **Multi-Objective Weights**
- Nutrition weight
- Cost weight

### 5. **Real-Time Results**
- Best fitness score
- Generations completed
- Top optimized recipes with:
  - Ingredient breakdown
  - Nutritional profile per 100g
  - Desirability scores for each nutrient
  - Total cost and weight

## 💡 Example Use Cases

### High-Protein Meal
```
Protein: 30-40g
Fat: 15-25g
Carbs: 30-50g
Cost: <$20/kg
Ingredients: 4-7
```

### Powdered Food (Shelf-Stable)
```
Protein: 25-40g
Water: 0-10g ← Very low for shelf stability
Energy: 350-450 kcal
Cost: <$40/kg
Uses: Egg white powder, protein isolates, milk powder, etc.
```

### Budget Recipe
```
Balanced macros
Cost: <$10/kg
Cost weight: 2.0 (prioritize cost)
Nutrition weight: 1.0
```

## 🎨 UI Features

- **Beautiful Gradient Header** with app title
- **Organized Sections** with cards for each configuration area
- **Real-time Input Validation** with proper number types
- **Loading States** with spinner during optimization
- **Results Tables** showing ingredients and nutrition
- **Badge System** for scores and categories
- **Responsive Layout** works on desktop and mobile

## 🔧 Technical Stack

- **Reflex**: Full-stack Python web framework (no JavaScript needed!)
- **Pydantic**: Data validation and settings management
- **scipy**: Numerical optimization (L-BFGS-B)
- **Genetic Algorithm**: Population-based search
- **Desirability Functions**: Multi-objective optimization

## 📊 How It Works

1. **User Input**: Configure targets and constraints via web form
2. **Repository**: Load 45+ ingredients from CSV
3. **Genetic Algorithm**: 
   - Initialize random population
   - Evaluate fitness (nutrition + cost)
   - Select best recipes
   - Crossover and mutate
   - Optionally refine with numerical optimization
4. **Results**: Display top recipes ranked by fitness

## 🎯 Water Content Feature

The water content optimization is perfect for:
- **Powdered meal replacements**
- **Dehydrated food products**
- **Shelf-stable formulations**
- **Reduced shipping weight**
- **Long-term storage**

Water is calculated as: `100g - (protein + fat + carbs + fiber)`

## 🐛 Troubleshooting

**App won't start:**
```bash
# Reinstall Reflex
pip install --upgrade reflex
```

**Port 3000 already in use:**
```bash
# Kill the process using port 3000
lsof -ti:3000 | xargs kill -9
```

**No results found:**
- Relax constraints (wider ranges)
- Increase population size
- Increase generations
- Check ingredient availability

**Slow performance:**
- Decrease population size
- Decrease generations
- Disable quantity optimization
- Use fewer ingredients

## 📚 Additional Resources

- **examples/powdered_food_demo.py** - Command-line demo for powdered foods
- **examples/inline_optimization_demo.py** - Memetic algorithm comparison
- **WEB_APP_README.md** - Detailed web app documentation
- **data/ingredients.csv** - Ingredient database (45 ingredients)

## 🎓 Learning Path

1. **Start Simple**: Use default values, run optimization
2. **Experiment**: Adjust one parameter at a time
3. **Compare**: Run multiple optimizations with different weights
4. **Specialize**: Create use-case specific configurations
5. **Extend**: Add more ingredients to the CSV

## 🔜 Future Enhancements

Potential features to add:
- [ ] Save/load optimization configurations
- [ ] Export recipes to PDF
- [ ] Ingredient substitution suggestions
- [ ] Allergen filtering
- [ ] Flavor profile optimization
- [ ] Batch recipe scaling
- [ ] Cost trend analysis
- [ ] Shopping list generation

## 💻 Development

To modify the app:

1. Edit `recipe_optimizer_app.py`
2. Reflex auto-reloads on save
3. View changes instantly in browser

The app uses:
- **State Management**: `RecipeOptimizerState` class
- **Components**: Reusable UI functions
- **Event Handlers**: Async methods for optimization
- **Reactive UI**: Automatically updates on state changes

## 🎉 Enjoy!

You now have a complete, production-ready web application for recipe optimization!

To run: `python main.py` → Select option 1 → Open browser

Happy optimizing! 🍳
