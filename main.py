"""
Recipe Optimization Application - Main Entry Point

This application provides multiple interfaces for recipe optimization:

1. **Web Application (Reflex UI)** - RECOMMENDED
   Interactive web interface with real-time optimization

   To run:
   ```
   python launch_app.py
   ```
   Then open http://localhost:3000 in your browser

   Features:
   - Beautiful, responsive UI
   - Real-time parameter adjustment
   - Visual results display
   - Easy to use for non-technical users

2. **Command Line Examples**
   Run pre-configured optimization scenarios

   Available demos:
   - examples/inline_optimization_demo.py  # Memetic algorithm demo
   - examples/powdered_food_demo.py       # Low-water formulation

3. **Python API**
   Use the optimization library in your own code

   Example:
   ```python
   from src.models import *
   from src.recipe_optimization.optimizer import RecipeOptimizer
   from src.repositories import CSVIngredientRepository

   # Load ingredients
   repo = CSVIngredientRepository("data/ingredients.csv")

   # Define targets and constraints
   targets = NutritionalTargets(
       min_protein_g=20.0,
       max_protein_g=35.0,
       # ... more targets
   )

   # Run optimization
   optimizer = RecipeOptimizer(repo, criteria, config)
   result = optimizer.optimize()

   # Access results
   for recipe in result.optimized_recipes:
       print(recipe)
   ```

Quick Start Guide:
==================

1. Install dependencies:
   pip install reflex scipy pydantic

2. Launch the web app:
   python launch_app.py

3. Configure your recipe preferences in the browser

4. Click "Optimize Recipes" and view results

For detailed documentation, see:
- WEB_APP_README.md  # Web app guide
- README.md          # Library documentation
- examples/          # Code examples

"""

import sys
from pathlib import Path


def print_menu():
    """Display main menu."""
    print("=" * 70)
    print("🍳 Recipe Optimization Application")
    print("=" * 70)
    print()
    print("Choose how you want to run the application:")
    print()
    print("1. 🌐 Launch Web App (Recommended)")
    print("   Interactive browser-based interface")
    print()
    print("2. 💊 Run Powdered Food Demo")
    print("   Optimize low-water content recipes for shelf-stable products")
    print()
    print("3. 🧬 Run Inline Optimization Demo")
    print("   Compare GA-only vs Memetic algorithm (GA + numerical optimization)")
    print()
    print("4. 📚 Show Documentation")
    print("   Display quick start guide and API examples")
    print()
    print("5. ❌ Exit")
    print()


def launch_web_app():
    """Launch the Reflex web application."""
    import subprocess

    print("\n🚀 Launching web application...")
    print("This will open the app at http://localhost:3000")
    print("\nPress Ctrl+C to stop the server\n")
    try:
        subprocess.run([sys.executable, "launch_app.py"])
    except KeyboardInterrupt:
        print("\n\n👋 Web app stopped")


def run_powdered_food_demo():
    """Run the powdered food optimization demo."""
    print("\n🔬 Running Powdered Food Optimization Demo...")
    print("-" * 70)
    import subprocess

    subprocess.run([sys.executable, "examples/powdered_food_demo.py"])


def run_inline_demo():
    """Run the inline optimization demo."""
    print("\n🧬 Running Inline Optimization Demo...")
    print("-" * 70)
    import subprocess

    subprocess.run([sys.executable, "examples/inline_optimization_demo.py"])


def show_documentation():
    """Display documentation."""
    print("\n" + "=" * 70)
    print("📚 Documentation")
    print("=" * 70)
    print()

    readme_path = Path(__file__).parent / "WEB_APP_README.md"
    if readme_path.exists():
        with open(readme_path, "r") as f:
            content = f.read()
            # Show first 50 lines
            lines = content.split("\n")[:50]
            print("\n".join(lines))
            if len(content.split("\n")) > 50:
                print("\n... (see WEB_APP_README.md for full documentation)")
    else:
        print("Documentation file not found.")

    print("\n" + "=" * 70)
    print("\nKey Features:")
    print("  • Multi-objective optimization (nutrition + cost)")
    print("  • Genetic algorithm with optional numerical refinement")
    print("  • Support for 45+ ingredients")
    print("  • Water content tracking for powdered foods")
    print("  • Customizable desirability functions")
    print("  • Real-time web interface")
    print()


def main():
    """Main entry point."""
    while True:
        print_menu()
        choice = input("Enter your choice (1-5): ").strip()

        if choice == "1":
            launch_web_app()
        elif choice == "2":
            run_powdered_food_demo()
        elif choice == "3":
            run_inline_demo()
        elif choice == "4":
            show_documentation()
        elif choice == "5":
            print("\n👋 Goodbye! Happy optimizing!")
            sys.exit(0)
        else:
            print("\n❌ Invalid choice. Please enter 1-5.")

        input("\n\nPress Enter to return to menu...")
        print("\n" * 2)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 Interrupted. Goodbye!")
        sys.exit(0)
