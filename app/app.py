"""
Recipe Optimization Web Application using Reflex.

This application provides a user-friendly interface for optimizing recipes
based on nutritional targets, cost constraints, and ingredient preferences.
"""

from pathlib import Path
from typing import Any, Dict, List

import reflex as rx

from src.models import (
    CostConstraints,
    GeneticAlgorithmConfig,
    IngredientConstraints,
    NutritionalTargets,
    OptimizationCriteria,
    OptimizationObjectives,
    Recipe,
    RecipeIngredient,
)
from src.nutritional_analysis import NutritionalProfileCalculator
from src.recipe_optimization.optimizer import RecipeOptimizer
from src.repositories import CSVIngredientRepository


class RecipeOptimizerState(rx.State):
    """State management for the recipe optimizer application."""

    # Nutritional Targets
    min_protein: float = 20.0
    max_protein: float = 35.0
    min_fat: float = 10.0
    max_fat: float = 30.0
    min_carbohydrate: float = 30.0
    max_carbohydrate: float = 60.0
    min_fiber: float = 5.0
    max_fiber: float = 15.0
    min_water: float = 0.0
    max_water: float = 80.0
    min_energy: float = 200.0
    max_energy: float = 500.0

    # Ingredient Constraints
    min_ingredients: int = 3
    max_ingredients: int = 10
    min_quantity_g: float = 10.0
    max_quantity_g: float = 300.0

    # Cost Constraints
    max_cost_per_kg: float = 30.0

    # Optimization Objectives
    nutrition_weight: float = 1.0
    cost_weight: float = 1.0

    # GA Configuration
    population_size: int = 30
    num_generations: int = 20
    mutation_rate: float = 0.2
    elitism_count: int = 3
    use_quantity_optimization: bool = False

    # Recipe Target
    target_recipe_weight_g: float = 500.0

    # Results
    is_optimizing: bool = False
    optimization_complete: bool = False
    best_fitness: float = 0.0
    generations_run: int = 0
    optimized_recipes: List[Dict[str, Any]] = []
    error_message: str = ""

    # Selected recipe for detailed view
    selected_recipe_index: int = 0

    # Expanded recipes (for accordion/toggle)
    expanded_recipes: List[int] = []

    @rx.var
    def num_recipes(self) -> int:
        """Get the number of optimized recipes."""
        return len(self.optimized_recipes)

    def toggle_recipe(self, recipe_index: int):
        """Toggle recipe expansion."""
        if recipe_index in self.expanded_recipes:
            self.expanded_recipes.remove(recipe_index)
        else:
            self.expanded_recipes.append(recipe_index)

    def set_nutritional_target(self, field: str, value: str):
        """Update nutritional target value."""
        try:
            setattr(self, field, float(value))
        except ValueError:
            pass

    def set_ingredient_constraint(self, field: str, value: str):
        """Update ingredient constraint value."""
        try:
            if field in ["min_ingredients", "max_ingredients"]:
                setattr(self, field, int(value))
            else:
                setattr(self, field, float(value))
        except ValueError:
            pass

    def set_cost_constraint(self, value: str):
        """Update cost constraint."""
        try:
            self.max_cost_per_kg = float(value)
        except ValueError:
            pass

    def set_objective_weight(self, field: str, value: str):
        """Update objective weight."""
        try:
            setattr(self, field, float(value))
        except ValueError:
            pass

    def set_ga_config(self, field: str, value: str):
        """Update GA configuration."""
        try:
            if field in ["population_size", "num_generations", "elitism_count"]:
                setattr(self, field, int(value))
            elif field == "mutation_rate":
                setattr(self, field, float(value))
        except ValueError:
            pass

    def toggle_quantity_optimization(self, value: bool):
        """Toggle quantity optimization."""
        self.use_quantity_optimization = value

    def set_selected_recipe(self, index: int):
        """Set the selected recipe for detailed view."""
        self.selected_recipe_index = index

    async def run_optimization(self):
        """Run the recipe optimization process."""
        self.is_optimizing = True
        self.optimization_complete = False
        self.error_message = ""
        yield

        # Run optimization in background using asyncio
        import asyncio

        def _optimize():
            """Internal optimization function to run in thread."""
            try:
                # Load ingredients
                csv_path = Path(__file__).parent.parent / "data" / "ingredients.csv"
                repo = CSVIngredientRepository(str(csv_path))

                # Create nutritional targets
                nutritional_targets = NutritionalTargets(
                    min_protein_g=self.min_protein,
                    max_protein_g=self.max_protein,
                    min_fat_g=self.min_fat,
                    max_fat_g=self.max_fat,
                    min_carbohydrate_g=self.min_carbohydrate,
                    max_carbohydrate_g=self.max_carbohydrate,
                    min_fiber_g=self.min_fiber,
                    max_fiber_g=self.max_fiber,
                    min_water_g=self.min_water,
                    max_water_g=self.max_water,
                    min_energy_kcal=self.min_energy,
                    max_energy_kcal=self.max_energy,
                )

                # Create ingredient constraints
                ingredient_constraints = IngredientConstraints(
                    min_ingredients=self.min_ingredients,
                    max_ingredients=self.max_ingredients,
                    min_quantity_g=self.min_quantity_g,
                    max_quantity_g=self.max_quantity_g,
                )

                # Create cost constraints
                cost_constraints = CostConstraints(
                    max_cost_per_kg=self.max_cost_per_kg,
                )

                # Create optimization objectives
                objectives = OptimizationObjectives(
                    nutrition_weight=self.nutrition_weight,
                    cost_weight=self.cost_weight,
                )

                # Create optimization criteria
                criteria = OptimizationCriteria(
                    nutritional_targets=nutritional_targets,
                    ingredient_constraints=ingredient_constraints,
                    cost_constraints=cost_constraints,
                    objectives=objectives,
                    target_recipe_weight_g=self.target_recipe_weight_g,
                )

                # Create GA config
                config = GeneticAlgorithmConfig(
                    population_size=self.population_size,
                    num_generations=self.num_generations,
                    mutation_rate=self.mutation_rate,
                    elitism_count=self.elitism_count,
                    random_seed=None,  # Random seed for variety
                )

                # Create optimizer
                optimizer = RecipeOptimizer(
                    ingredient_repository=repo,
                    criteria=criteria,
                    config=config,
                    use_quantity_optimization=self.use_quantity_optimization,
                )

                # Run optimization
                result = optimizer.optimize()

                return result

            except Exception as e:
                return {"error": str(e)}

        try:
            # Run optimization in executor to avoid blocking
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(None, _optimize)

            if isinstance(result, dict) and "error" in result:
                self.error_message = f"Optimization error: {result['error']}"
                self.optimization_complete = False
            else:
                # Add nutritional profiles to each recipe
                analyzer = NutritionalProfileCalculator()
                enriched_recipes = []

                for recipe_dict in result.optimized_recipes:
                    recipe_obj = recipe_dict["recipe"]
                    nutrition = analyzer.calculate_recipe_nutrition(recipe_obj)

                    # Add per-100g nutritional values
                    recipe_dict["nutrition_per_100g"] = {
                        "protein_g": round(nutrition.macronutrients.protein_g, 2),
                        "fat_g": round(nutrition.macronutrients.fat_g, 2),
                        "carbohydrate_g": round(
                            nutrition.macronutrients.carbohydrate_g, 2
                        ),
                        "fiber_g": round(nutrition.macronutrients.fiber_g, 2),
                        "water_g": round(nutrition.macronutrients.water_g, 2),
                        "energy_kcal": round(nutrition.macronutrients.energy_kcal, 2),
                    }
                    enriched_recipes.append(recipe_dict)

                # Store results
                self.best_fitness = result.best_fitness
                self.generations_run = result.generations_run
                self.optimized_recipes = enriched_recipes
                self.optimization_complete = True

        except Exception as e:
            self.error_message = f"Optimization error: {str(e)}"
            self.optimization_complete = False

        finally:
            self.is_optimizing = False
            yield


def header() -> rx.Component:
    """Create the application header."""
    return rx.box(
        rx.heading("🍳 Recipe Optimization App", size="9", weight="bold"),
        rx.text(
            "Optimize recipes based on nutritional targets, cost, and ingredients",
            size="4",
            color="gray",
        ),
        padding="2em",
        background="linear-gradient(135deg, #667eea 0%, #764ba2 100%)",
        color="white",
        border_radius="10px",
        margin_bottom="2em",
    )


def nutritional_targets_section() -> rx.Component:
    """Create the nutritional targets input section."""
    return rx.card(
        rx.heading("🎯 Nutritional Targets (per 100g)", size="6", margin_bottom="1em"),
        rx.grid(
            rx.box(
                rx.text("Protein (g)", weight="bold", size="2"),
                rx.hstack(
                    rx.input(
                        placeholder="Min",
                        value=RecipeOptimizerState.min_protein,
                        on_change=lambda v: RecipeOptimizerState.set_nutritional_target(
                            "min_protein", v
                        ),
                        type="number",
                        width="100%",
                    ),
                    rx.text("to", size="2"),
                    rx.input(
                        placeholder="Max",
                        value=RecipeOptimizerState.max_protein,
                        on_change=lambda v: RecipeOptimizerState.set_nutritional_target(
                            "max_protein", v
                        ),
                        type="number",
                        width="100%",
                    ),
                    spacing="2",
                ),
            ),
            rx.box(
                rx.text("Fat (g)", weight="bold", size="2"),
                rx.hstack(
                    rx.input(
                        placeholder="Min",
                        value=RecipeOptimizerState.min_fat,
                        on_change=lambda v: RecipeOptimizerState.set_nutritional_target(
                            "min_fat", v
                        ),
                        type="number",
                        width="100%",
                    ),
                    rx.text("to", size="2"),
                    rx.input(
                        placeholder="Max",
                        value=RecipeOptimizerState.max_fat,
                        on_change=lambda v: RecipeOptimizerState.set_nutritional_target(
                            "max_fat", v
                        ),
                        type="number",
                        width="100%",
                    ),
                    spacing="2",
                ),
            ),
            rx.box(
                rx.text("Carbohydrate (g)", weight="bold", size="2"),
                rx.hstack(
                    rx.input(
                        placeholder="Min",
                        value=RecipeOptimizerState.min_carbohydrate,
                        on_change=lambda v: RecipeOptimizerState.set_nutritional_target(
                            "min_carbohydrate", v
                        ),
                        type="number",
                        width="100%",
                    ),
                    rx.text("to", size="2"),
                    rx.input(
                        placeholder="Max",
                        value=RecipeOptimizerState.max_carbohydrate,
                        on_change=lambda v: RecipeOptimizerState.set_nutritional_target(
                            "max_carbohydrate", v
                        ),
                        type="number",
                        width="100%",
                    ),
                    spacing="2",
                ),
            ),
            rx.box(
                rx.text("Fiber (g)", weight="bold", size="2"),
                rx.hstack(
                    rx.input(
                        placeholder="Min",
                        value=RecipeOptimizerState.min_fiber,
                        on_change=lambda v: RecipeOptimizerState.set_nutritional_target(
                            "min_fiber", v
                        ),
                        type="number",
                        width="100%",
                    ),
                    rx.text("to", size="2"),
                    rx.input(
                        placeholder="Max",
                        value=RecipeOptimizerState.max_fiber,
                        on_change=lambda v: RecipeOptimizerState.set_nutritional_target(
                            "max_fiber", v
                        ),
                        type="number",
                        width="100%",
                    ),
                    spacing="2",
                ),
            ),
            rx.box(
                rx.text("Water (g)", weight="bold", size="2"),
                rx.hstack(
                    rx.input(
                        placeholder="Min",
                        value=RecipeOptimizerState.min_water,
                        on_change=lambda v: RecipeOptimizerState.set_nutritional_target(
                            "min_water", v
                        ),
                        type="number",
                        width="100%",
                    ),
                    rx.text("to", size="2"),
                    rx.input(
                        placeholder="Max",
                        value=RecipeOptimizerState.max_water,
                        on_change=lambda v: RecipeOptimizerState.set_nutritional_target(
                            "max_water", v
                        ),
                        type="number",
                        width="100%",
                    ),
                    spacing="2",
                ),
            ),
            rx.box(
                rx.text("Energy (kcal)", weight="bold", size="2"),
                rx.hstack(
                    rx.input(
                        placeholder="Min",
                        value=RecipeOptimizerState.min_energy,
                        on_change=lambda v: RecipeOptimizerState.set_nutritional_target(
                            "min_energy", v
                        ),
                        type="number",
                        width="100%",
                    ),
                    rx.text("to", size="2"),
                    rx.input(
                        placeholder="Max",
                        value=RecipeOptimizerState.max_energy,
                        on_change=lambda v: RecipeOptimizerState.set_nutritional_target(
                            "max_energy", v
                        ),
                        type="number",
                        width="100%",
                    ),
                    spacing="2",
                ),
            ),
            columns="2",
            spacing="4",
        ),
        margin_bottom="1em",
    )


def constraints_section() -> rx.Component:
    """Create the constraints input section."""
    return rx.card(
        rx.heading("⚙️ Constraints & Settings", size="6", margin_bottom="1em"),
        rx.grid(
            rx.box(
                rx.text("Ingredient Count", weight="bold", size="2"),
                rx.hstack(
                    rx.input(
                        placeholder="Min",
                        value=RecipeOptimizerState.min_ingredients,
                        on_change=lambda v: RecipeOptimizerState.set_ingredient_constraint(
                            "min_ingredients", v
                        ),
                        type="number",
                        width="100%",
                    ),
                    rx.text("to", size="2"),
                    rx.input(
                        placeholder="Max",
                        value=RecipeOptimizerState.max_ingredients,
                        on_change=lambda v: RecipeOptimizerState.set_ingredient_constraint(
                            "max_ingredients", v
                        ),
                        type="number",
                        width="100%",
                    ),
                    spacing="2",
                ),
            ),
            rx.box(
                rx.text("Quantity per Ingredient (g)", weight="bold", size="2"),
                rx.hstack(
                    rx.input(
                        placeholder="Min",
                        value=RecipeOptimizerState.min_quantity_g,
                        on_change=lambda v: RecipeOptimizerState.set_ingredient_constraint(
                            "min_quantity_g", v
                        ),
                        type="number",
                        width="100%",
                    ),
                    rx.text("to", size="2"),
                    rx.input(
                        placeholder="Max",
                        value=RecipeOptimizerState.max_quantity_g,
                        on_change=lambda v: RecipeOptimizerState.set_ingredient_constraint(
                            "max_quantity_g", v
                        ),
                        type="number",
                        width="100%",
                    ),
                    spacing="2",
                ),
            ),
            rx.box(
                rx.text("Max Cost ($/kg)", weight="bold", size="2"),
                rx.input(
                    placeholder="Max cost",
                    value=RecipeOptimizerState.max_cost_per_kg,
                    on_change=RecipeOptimizerState.set_cost_constraint,
                    type="number",
                    width="100%",
                ),
            ),
            rx.box(
                rx.text("Target Recipe Weight (g)", weight="bold", size="2"),
                rx.input(
                    placeholder="Target weight",
                    value=RecipeOptimizerState.target_recipe_weight_g,
                    on_change=lambda v: RecipeOptimizerState.set_nutritional_target(
                        "target_recipe_weight_g", v
                    ),
                    type="number",
                    width="100%",
                ),
            ),
            columns="2",
            spacing="4",
        ),
        margin_bottom="1em",
    )


def optimization_config_section() -> rx.Component:
    """Create the optimization configuration section."""
    return rx.card(
        rx.heading("🧬 Genetic Algorithm Settings", size="6", margin_bottom="1em"),
        rx.grid(
            rx.box(
                rx.text("Population Size", weight="bold", size="2"),
                rx.input(
                    value=RecipeOptimizerState.population_size,
                    on_change=lambda v: RecipeOptimizerState.set_ga_config(
                        "population_size", v
                    ),
                    type="number",
                    width="100%",
                ),
            ),
            rx.box(
                rx.text("Generations", weight="bold", size="2"),
                rx.input(
                    value=RecipeOptimizerState.num_generations,
                    on_change=lambda v: RecipeOptimizerState.set_ga_config(
                        "num_generations", v
                    ),
                    type="number",
                    width="100%",
                ),
            ),
            rx.box(
                rx.text("Mutation Rate", weight="bold", size="2"),
                rx.input(
                    value=RecipeOptimizerState.mutation_rate,
                    on_change=lambda v: RecipeOptimizerState.set_ga_config(
                        "mutation_rate", v
                    ),
                    type="number",
                    step="0.01",
                    width="100%",
                ),
            ),
            rx.box(
                rx.text("Elitism Count", weight="bold", size="2"),
                rx.input(
                    value=RecipeOptimizerState.elitism_count,
                    on_change=lambda v: RecipeOptimizerState.set_ga_config(
                        "elitism_count", v
                    ),
                    type="number",
                    width="100%",
                ),
            ),
            columns="2",
            spacing="4",
        ),
        rx.hstack(
            rx.switch(
                checked=RecipeOptimizerState.use_quantity_optimization,
                on_change=RecipeOptimizerState.toggle_quantity_optimization,
            ),
            rx.text(
                "Use Numerical Quantity Optimization (slower but better results)",
                size="2",
            ),
            margin_top="1em",
        ),
        margin_bottom="1em",
    )


def weights_section() -> rx.Component:
    """Create the objective weights section."""
    return rx.card(
        rx.heading("⚖️ Optimization Weights", size="6", margin_bottom="1em"),
        rx.grid(
            rx.box(
                rx.text("Nutrition Weight", weight="bold", size="2"),
                rx.input(
                    value=RecipeOptimizerState.nutrition_weight,
                    on_change=lambda v: RecipeOptimizerState.set_objective_weight(
                        "nutrition_weight", v
                    ),
                    type="number",
                    step="0.1",
                    width="100%",
                ),
            ),
            rx.box(
                rx.text("Cost Weight", weight="bold", size="2"),
                rx.input(
                    value=RecipeOptimizerState.cost_weight,
                    on_change=lambda v: RecipeOptimizerState.set_objective_weight(
                        "cost_weight", v
                    ),
                    type="number",
                    step="0.1",
                    width="100%",
                ),
            ),
            columns="2",
            spacing="4",
        ),
        margin_bottom="1em",
    )


def optimize_button() -> rx.Component:
    """Create the optimization button."""
    return rx.center(
        rx.button(
            rx.cond(
                RecipeOptimizerState.is_optimizing,
                rx.hstack(
                    rx.spinner(size="3"),
                    rx.text("Optimizing...", size="4"),
                    spacing="2",
                ),
                rx.text("🚀 Optimize Recipes", size="4"),
            ),
            on_click=RecipeOptimizerState.run_optimization,
            disabled=RecipeOptimizerState.is_optimizing,
            size="4",
            width="100%",
            max_width="400px",
        ),
        margin_y="2em",
    )


def render_ingredient_row(ing: RecipeIngredient) -> rx.Component:
    """Render a single ingredient row in the table."""
    return rx.table.row(
        rx.table.cell(ing.to(RecipeIngredient).ingredient.name.to(str)),
        rx.table.cell(ing.to(RecipeIngredient).quantity_g.to(str)),
        rx.table.cell(
            rx.badge(ing.to(RecipeIngredient).ingredient.category.to(str), size="1")
        ),
    )


def render_nutrition_detail_row(item: tuple) -> rx.Component:
    """Render a single nutrition desirability score row."""
    nutrient_name = item.to(tuple)[0].to(str)
    score = item.to(tuple)[1].to(float)
    
    return rx.table.row(
        rx.table.cell(nutrient_name.capitalize()),
        rx.table.cell(
            score.to(str).to(lambda s: f"{float(s):.4f}"),
            justify="end",
        ),
        rx.table.cell(
            rx.cond(
                score >= 0.8,
                rx.badge("Excellent", color_scheme="green", size="1"),
                rx.cond(
                    score >= 0.6,
                    rx.badge("Good", color_scheme="blue", size="1"),
                    rx.cond(
                        score >= 0.4,
                        rx.badge("Fair", color_scheme="yellow", size="1"),
                        rx.badge("Poor", color_scheme="red", size="1"),
                    ),
                ),
            ),
            justify="end",
        ),
    )


def render_recipe_card(recipe: Dict[str, Any]) -> rx.Component:
    """Render a single recipe card with toggle."""
    recipe_rank = recipe.to(dict)["rank"].to(int)
    is_expanded = RecipeOptimizerState.expanded_recipes.contains(recipe_rank)

    return rx.card(
        # Header with toggle
        rx.hstack(
            rx.heading(
                recipe.to(dict)["recipe"].to(Recipe).name.to(str),
                size="5",
            ),
            rx.spacer(),
            rx.button(
                rx.cond(
                    is_expanded,
                    rx.icon("chevron-up", size=20),
                    rx.icon("chevron-down", size=20),
                ),
                on_click=lambda: RecipeOptimizerState.toggle_recipe(recipe_rank),
                variant="ghost",
                size="2",
            ),
            width="100%",
            align="center",
        ),
        rx.divider(margin_y="0.5em"),
        # Scores (always visible)
        rx.hstack(
            rx.badge(
                recipe.to(dict)["scores"]
                .to(dict)["overall_fitness"]
                .to(str)
                .to(lambda f: f"Fitness: {float(f):.4f}"),
                color_scheme="green",
                size="2",
            ),
            rx.badge(
                recipe.to(dict)["scores"]
                .to(dict)["nutrition_score"]
                .to(str)
                .to(lambda f: f"Nutrition: {float(f):.4f}"),
                color_scheme="blue",
                size="2",
            ),
            rx.badge(
                recipe.to(dict)["scores"]
                .to(dict)["cost_score"]
                .to(str)
                .to(lambda f: f"Cost: {float(f):.4f}"),
                color_scheme="orange",
                size="2",
            ),
            spacing="2",
            margin_bottom="1em",
        ),
        # Quick summary (always visible)
        rx.hstack(
            rx.text(
                recipe["total_weight_g"]
                .to(str)
                .to(lambda w: f"Weight: {float(w):.0f}g"),
                size="2",
                color="gray",
            ),
            rx.text("•", size="2", color="gray"),
            rx.text(
                recipe["total_cost_usd"].to(str).to(lambda c: f"Cost: ${float(c):.2f}"),
                size="2",
                color="gray",
            ),
            rx.text("•", size="2", color="gray"),
            rx.text(
                recipe["cost_per_100g_usd"]
                .to(str)
                .to(lambda c: f"${float(c) * 10:.2f}/kg"),
                size="2",
                color="gray",
            ),
            spacing="2",
            margin_bottom="1em",
        ),
        # Expandable details
        rx.cond(
            is_expanded,
            rx.box(
                rx.divider(margin_y="1em"),
                # Recipe info grid
                rx.grid(
                    rx.box(
                        rx.text("Total Weight:", weight="bold", size="2"),
                        rx.text(
                            recipe["total_weight_g"]
                            .to(str)
                            .to(lambda w: f"{float(w):.1f}g"),
                            size="3",
                        ),
                    ),
                    rx.box(
                        rx.text("Total Cost:", weight="bold", size="2"),
                        rx.text(
                            recipe["total_cost_usd"]
                            .to(str)
                            .to(lambda c: f"${float(c):.2f}"),
                            size="3",
                        ),
                    ),
                    rx.box(
                        rx.text("Cost per 100g:", weight="bold", size="2"),
                        rx.text(
                            recipe["cost_per_100g_usd"]
                            .to(str)
                            .to(lambda c: f"${float(c):.2f}/100g"),
                            size="3",
                        ),
                    ),
                    columns="3",
                    spacing="4",
                    margin_bottom="1em",
                ),
                # Ingredients
                rx.heading("Ingredients", size="4", margin_bottom="0.5em"),
                rx.table.root(
                    rx.table.header(
                        rx.table.row(
                            rx.table.column_header_cell("Ingredient"),
                            rx.table.column_header_cell("Quantity"),
                            rx.table.column_header_cell("Category"),
                        ),
                    ),
                    rx.table.body(
                        rx.foreach(
                            recipe["recipe"].to(Recipe).ingredients.to(list),
                            render_ingredient_row,
                        ),
                    ),
                    width="100%",
                    margin_bottom="1em",
                ),
                # Nutrition Facts Table
                rx.heading("Nutrition Facts", size="4", margin_bottom="0.5em"),
                rx.text(
                    "Per 100g serving", size="2", color="gray", margin_bottom="0.5em"
                ),
                rx.table.root(
                    rx.table.header(
                        rx.table.row(
                            rx.table.column_header_cell("Nutrient"),
                            rx.table.column_header_cell("Amount", justify="end"),
                            rx.table.column_header_cell("% DV*", justify="end"),
                        ),
                    ),
                    rx.table.body(
                        rx.table.row(
                            rx.table.cell(rx.text("Protein", weight="bold")),
                            rx.table.cell(
                                recipe.to(dict)["nutrition_per_100g"]
                                .to(dict)["protein_g"]
                                .to(str)
                                .to(lambda v: f"{float(v):.1f}g"),
                                justify="end",
                            ),
                            rx.table.cell(
                                recipe.to(dict)["nutrition_per_100g"]
                                .to(dict)["protein_g"]
                                .to(str)
                                .to(
                                    lambda v: f"{float(v) * 2:.0f}%"
                                ),  # Assuming 50g DV
                                justify="end",
                            ),
                        ),
                        rx.table.row(
                            rx.table.cell(rx.text("Fat", weight="bold")),
                            rx.table.cell(
                                recipe.to(dict)["nutrition_per_100g"]
                                .to(dict)["fat_g"]
                                .to(str)
                                .to(lambda v: f"{float(v):.1f}g"),
                                justify="end",
                            ),
                            rx.table.cell(
                                recipe.to(dict)["nutrition_per_100g"]
                                .to(dict)["fat_g"]
                                .to(str)
                                .to(
                                    lambda v: f"{float(v) * 100 / 78:.0f}%"
                                ),  # Assuming 78g DV
                                justify="end",
                            ),
                        ),
                        rx.table.row(
                            rx.table.cell(rx.text("Carbohydrate", weight="bold")),
                            rx.table.cell(
                                recipe.to(dict)["nutrition_per_100g"]
                                .to(dict)["carbohydrate_g"]
                                .to(str)
                                .to(lambda v: f"{float(v):.1f}g"),
                                justify="end",
                            ),
                            rx.table.cell(
                                recipe.to(dict)["nutrition_per_100g"]
                                .to(dict)["carbohydrate_g"]
                                .to(str)
                                .to(
                                    lambda v: f"{float(v) * 100 / 275:.0f}%"
                                ),  # Assuming 275g DV
                                justify="end",
                            ),
                        ),
                        rx.table.row(
                            rx.table.cell(rx.text("Fiber", weight="bold")),
                            rx.table.cell(
                                recipe.to(dict)["nutrition_per_100g"]
                                .to(dict)["fiber_g"]
                                .to(str)
                                .to(lambda v: f"{float(v):.1f}g"),
                                justify="end",
                            ),
                            rx.table.cell(
                                recipe.to(dict)["nutrition_per_100g"]
                                .to(dict)["fiber_g"]
                                .to(str)
                                .to(
                                    lambda v: f"{float(v) * 100 / 28:.0f}%"
                                ),  # Assuming 28g DV
                                justify="end",
                            ),
                        ),
                        rx.table.row(
                            rx.table.cell(rx.text("Water", weight="bold")),
                            rx.table.cell(
                                recipe.to(dict)["nutrition_per_100g"]
                                .to(dict)["water_g"]
                                .to(str)
                                .to(lambda v: f"{float(v):.1f}g"),
                                justify="end",
                            ),
                            rx.table.cell(
                                rx.text("—", color="gray"),
                                justify="end",
                            ),
                        ),
                        rx.table.row(
                            rx.table.cell(rx.text("Energy", weight="bold", size="3")),
                            rx.table.cell(
                                recipe.to(dict)["nutrition_per_100g"]
                                .to(dict)["energy_kcal"]
                                .to(str)
                                .to(lambda v: f"{float(v):.0f} kcal"),
                                justify="end",
                                weight="bold",
                            ),
                            rx.table.cell(
                                recipe.to(dict)["nutrition_per_100g"]
                                .to(dict)["energy_kcal"]
                                .to(str)
                                .to(
                                    lambda v: f"{float(v) * 100 / 2000:.0f}%"
                                ),  # Assuming 2000 kcal DV
                                justify="end",
                            ),
                        ),
                    ),
                    variant="surface",
                    width="100%",
                ),
                rx.text(
                    "* Percent Daily Values are based on a 2,000 calorie diet.",
                    size="1",
                    color="gray",
                    margin_top="0.5em",
                    font_style="italic",
                ),
                # Desirability Scores
                rx.heading("Desirability Scores", size="4", margin_top="1.5em", margin_bottom="0.5em"),
                rx.text(
                    "How well each nutrient meets the optimization targets (0.0 = poor, 1.0 = perfect)",
                    size="2",
                    color="gray",
                    margin_bottom="0.5em",
                ),
                rx.table.root(
                    rx.table.header(
                        rx.table.row(
                            rx.table.column_header_cell("Nutrient"),
                            rx.table.column_header_cell("Score", justify="end"),
                            rx.table.column_header_cell("Rating", justify="end"),
                        ),
                    ),
                    rx.table.body(
                        rx.foreach(
                            recipe.to(dict)["nutrition_details"].to(dict).items(),
                            render_nutrition_detail_row,
                        ),
                    ),
                    variant="surface",
                    width="100%",
                ),
            ),
            rx.box(),  # Empty when collapsed
        ),
        margin_bottom="1em",
        width="100%",
    )


def results_section() -> rx.Component:
    """Create the results display section."""
    return rx.cond(
        RecipeOptimizerState.optimization_complete,
        rx.box(
            rx.card(
                rx.heading("📊 Optimization Results", size="7", margin_bottom="1em"),
                rx.grid(
                    rx.box(
                        rx.vstack(
                            rx.text("Best Fitness", size="2", color="gray"),
                            rx.heading(
                                RecipeOptimizerState.best_fitness.to(str),
                                size="6",
                                color="green",
                            ),
                            rx.text("Overall score", size="1", color="gray"),
                            align="center",
                            spacing="1",
                        ),
                        padding="1em",
                        border_radius="8px",
                        background="var(--gray-2)",
                    ),
                    rx.box(
                        rx.vstack(
                            rx.text("Generations", size="2", color="gray"),
                            rx.heading(
                                RecipeOptimizerState.generations_run.to(str),
                                size="6",
                                color="blue",
                            ),
                            rx.text("Completed", size="1", color="gray"),
                            align="center",
                            spacing="1",
                        ),
                        padding="1em",
                        border_radius="8px",
                        background="var(--gray-2)",
                    ),
                    rx.box(
                        rx.vstack(
                            rx.text("Recipes Found", size="2", color="gray"),
                            rx.heading(
                                RecipeOptimizerState.num_recipes.to(str),
                                size="6",
                                color="orange",
                            ),
                            rx.text("Top results", size="1", color="gray"),
                            align="center",
                            spacing="1",
                        ),
                        padding="1em",
                        border_radius="8px",
                        background="var(--gray-2)",
                    ),
                    columns="3",
                    spacing="4",
                ),
                margin_bottom="1em",
            ),
            rx.foreach(
                RecipeOptimizerState.optimized_recipes,
                render_recipe_card,
            ),
        ),
        rx.cond(
            RecipeOptimizerState.error_message != "",
            rx.callout(
                RecipeOptimizerState.error_message,
                icon="triangle_alert",
                color_scheme="red",
            ),
            rx.box(),
        ),
    )


def index() -> rx.Component:
    """Main application page."""
    return rx.container(
        header(),
        rx.grid(
            rx.box(
                nutritional_targets_section(),
                constraints_section(),
            ),
            rx.box(
                optimization_config_section(),
                weights_section(),
            ),
            columns="2",
            spacing="4",
        ),
        optimize_button(),
        results_section(),
        max_width="1400px",
        padding="2em",
    )


# Create the app
app = rx.App()
app.add_page(index, title="Recipe Optimizer")
