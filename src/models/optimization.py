"""Optimization configuration and result models using Pydantic"""

from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator


class NutritionalTargets(BaseModel):
    """Target nutritional values for recipe optimization (per 100g)"""

    model_config = ConfigDict(frozen=False)

    # Macronutrient targets
    min_protein_g: Optional[float] = Field(
        None, ge=0, description="Minimum protein (g/100g)"
    )
    max_protein_g: Optional[float] = Field(
        None, ge=0, description="Maximum protein (g/100g)"
    )

    min_fat_g: Optional[float] = Field(None, ge=0, description="Minimum fat (g/100g)")
    max_fat_g: Optional[float] = Field(None, ge=0, description="Maximum fat (g/100g)")

    min_carbohydrate_g: Optional[float] = Field(
        None, ge=0, description="Minimum carbohydrate (g/100g)"
    )
    max_carbohydrate_g: Optional[float] = Field(
        None, ge=0, description="Maximum carbohydrate (g/100g)"
    )

    min_fiber_g: Optional[float] = Field(
        None, ge=0, description="Minimum fiber (g/100g)"
    )
    max_fiber_g: Optional[float] = Field(
        None, ge=0, description="Maximum fiber (g/100g)"
    )

    # Water content (calculated as 100g - sum of macros)
    # Useful for designing powdered food with controlled moisture
    min_water_g: Optional[float] = Field(
        None, ge=0, le=100, description="Minimum water content (g/100g)"
    )
    max_water_g: Optional[float] = Field(
        None, ge=0, le=100, description="Maximum water content (g/100g)"
    )

    min_energy_kcal: Optional[float] = Field(
        None, ge=0, description="Minimum energy (kcal/100g)"
    )
    max_energy_kcal: Optional[float] = Field(
        None, ge=0, description="Maximum energy (kcal/100g)"
    )

    # Micronutrient targets
    min_calcium_mg: Optional[float] = Field(
        None, ge=0, description="Minimum calcium (mg/100g)"
    )
    min_iron_mg: Optional[float] = Field(
        None, ge=0, description="Minimum iron (mg/100g)"
    )
    min_vitamin_a_iu: Optional[float] = Field(
        None, ge=0, description="Minimum vitamin A (IU/100g)"
    )
    min_vitamin_c_mg: Optional[float] = Field(
        None, ge=0, description="Minimum vitamin C (mg/100g)"
    )

    @field_validator(
        "max_protein_g",
        "max_fat_g",
        "max_carbohydrate_g",
        "max_fiber_g",
        "max_water_g",
        "max_energy_kcal",
    )
    @classmethod
    def validate_max_greater_than_min(cls, v, info):
        """Ensure max values are greater than corresponding min values"""
        if v is not None:
            field_name = info.field_name
            min_field_name = field_name.replace("max_", "min_")
            min_value = info.data.get(min_field_name)
            if min_value is not None and v < min_value:
                raise ValueError(
                    f"{field_name} must be greater than or equal to {min_field_name}"
                )
        return v


class FlavorTargets(BaseModel):
    """Target flavor profile for recipe optimization"""

    model_config = ConfigDict(frozen=False)

    # Flavor intensity targets (0-10 scale)
    target_sweetness: Optional[float] = Field(
        None, ge=0, le=10, description="Target sweetness (0-10)"
    )
    target_bitterness: Optional[float] = Field(
        None, ge=0, le=10, description="Target bitterness (0-10)"
    )
    target_umami: Optional[float] = Field(
        None, ge=0, le=10, description="Target umami (0-10)"
    )
    target_sourness: Optional[float] = Field(
        None, ge=0, le=10, description="Target sourness (0-10)"
    )
    target_saltiness: Optional[float] = Field(
        None, ge=0, le=10, description="Target saltiness (0-10)"
    )
    target_aroma_intensity: Optional[float] = Field(
        None, ge=0, le=10, description="Target aroma (0-10)"
    )

    # Weights for flavor components (how important each is)
    sweetness_weight: float = Field(
        1.0, ge=0, description="Importance of sweetness match"
    )
    bitterness_weight: float = Field(
        1.0, ge=0, description="Importance of bitterness match"
    )
    umami_weight: float = Field(1.0, ge=0, description="Importance of umami match")
    sourness_weight: float = Field(
        1.0, ge=0, description="Importance of sourness match"
    )
    saltiness_weight: float = Field(
        1.0, ge=0, description="Importance of saltiness match"
    )
    aroma_weight: float = Field(1.0, ge=0, description="Importance of aroma match")


class CostConstraints(BaseModel):
    """Cost constraints for recipe optimization"""

    model_config = ConfigDict(frozen=False)

    max_cost_per_kg: Optional[float] = Field(
        None, gt=0, description="Maximum cost per kg in USD"
    )
    max_cost_per_100g: Optional[float] = Field(
        None, gt=0, description="Maximum cost per 100g in USD"
    )
    target_cost_per_kg: Optional[float] = Field(
        None, gt=0, description="Target cost per kg in USD"
    )

    # Weight for cost optimization (higher = more important)
    cost_weight: float = Field(1.0, ge=0, description="Importance of cost optimization")


class MandatoryIngredient(BaseModel):
    """Specification for a mandatory ingredient with optional quantity constraints"""

    model_config = ConfigDict(frozen=False)

    ingredient_id: str = Field(description="ID of the ingredient that must be included")
    min_quantity_g: Optional[float] = Field(
        None, description="Minimum quantity for this ingredient (g)"
    )
    max_quantity_g: Optional[float] = Field(
        None, gt=0, description="Maximum quantity for this ingredient (g)"
    )

    @field_validator("max_quantity_g")
    @classmethod
    def validate_max_greater_than_min(cls, v, info):
        """Ensure max_quantity_g >= min_quantity_g if both are set"""
        if v is not None:
            min_qty = info.data.get("min_quantity_g")
            if min_qty is not None and v < min_qty:
                raise ValueError("max_quantity_g must be >= min_quantity_g")
        return v


class IngredientConstraints(BaseModel):
    """Constraints on which ingredients can be used"""

    model_config = ConfigDict(frozen=False)

    mandatory_ingredient_ids: List[Union[str, MandatoryIngredient]] = Field(
        default_factory=list,
        description="Ingredient IDs (str) or MandatoryIngredient objects with quantity constraints",
    )
    forbidden_ingredient_ids: List[str] = Field(
        default_factory=list, description="Ingredient IDs that cannot be used"
    )
    allowed_categories: Optional[List[str]] = Field(
        None, description="If specified, only ingredients from these categories allowed"
    )
    min_ingredients: int = Field(2, ge=1, description="Minimum number of ingredients")
    max_ingredients: int = Field(10, ge=1, description="Maximum number of ingredients")

    min_quantity_g: float = Field(
        10.0, description="Minimum quantity per ingredient (g)"
    )
    max_quantity_g: float = Field(
        500.0, gt=0, description="Maximum quantity per ingredient (g)"
    )

    @field_validator("max_ingredients")
    @classmethod
    def validate_max_ingredients(cls, v, info):
        """Ensure max_ingredients >= min_ingredients"""
        min_ing = info.data.get("min_ingredients", 1)
        if v < min_ing:
            raise ValueError("max_ingredients must be >= min_ingredients")
        return v


class OptimizationObjectives(BaseModel):
    """Weights for multi-objective optimization"""

    model_config = ConfigDict(frozen=False)

    nutrition_weight: float = Field(
        5.0, ge=0, description="Weight for nutritional objectives"
    )
    cost_weight: float = Field(1.0, ge=0, description="Weight for cost objectives")
    flavor_weight: float = Field(
        0.0, ge=0, description="Weight for flavor objectives (future)"
    )

    @field_validator("nutrition_weight", "cost_weight", "flavor_weight")
    @classmethod
    def validate_at_least_one_objective(cls, v, info):
        """Ensure at least one objective has non-zero weight"""
        if info.data:
            weights = [
                info.data.get("nutrition_weight", 0),
                info.data.get("cost_weight", 0),
                info.data.get("flavor_weight", 0),
            ]
            if all(w == 0 for w in weights):
                raise ValueError("At least one objective weight must be > 0")
        return v


class OptimizationCriteria(BaseModel):
    """Complete optimization criteria configuration"""

    model_config = ConfigDict(frozen=False)

    nutritional_targets: Optional[NutritionalTargets] = None
    flavor_targets: Optional[FlavorTargets] = None
    cost_constraints: Optional[CostConstraints] = None
    ingredient_constraints: IngredientConstraints = Field(
        default_factory=IngredientConstraints
    )
    objectives: OptimizationObjectives = Field(default_factory=OptimizationObjectives)

    # Target recipe weight
    target_recipe_weight_g: float = Field(
        400.0, gt=0, description="Target total recipe weight in grams"
    )


class RecipeScore(BaseModel):
    """Detailed scoring breakdown for a recipe"""

    model_config = ConfigDict(frozen=True)

    # Overall fitness score (0-1, higher is better)
    overall_fitness: float = Field(ge=0, le=1, description="Combined fitness score")

    # Component scores (0-1 each)
    nutrition_score: float = Field(ge=0, le=1, description="Nutritional fitness")
    cost_score: float = Field(ge=0, le=1, description="Cost fitness")
    flavor_score: float = Field(ge=0, le=1, description="Flavor fitness")
    constraint_penalty: float = Field(
        ge=0, le=1, description="Constraint violation penalty"
    )

    # Detailed breakdowns
    nutrition_details: Dict[str, float] = Field(
        default_factory=dict, description="Individual nutrient scores"
    )
    cost_details: Dict[str, Any] = Field(
        default_factory=dict, description="Cost information"
    )

    # Constraint violations
    constraints_met: bool = Field(description="Whether all hard constraints are met")
    violations: List[str] = Field(
        default_factory=list, description="List of constraint violations"
    )


class OptimizationResult(BaseModel):
    """Result from recipe optimization containing optimized recipes and metadata"""

    model_config = ConfigDict(frozen=False)

    # Best recipes found
    optimized_recipes: List[Dict[str, Any]] = Field(
        description="Top N optimized recipes with their scores"
    )

    # Optimization metadata
    generations_run: int = Field(ge=0, description="Number of generations executed")
    total_evaluations: int = Field(ge=0, description="Total fitness evaluations")
    best_fitness: float = Field(ge=0, le=1, description="Best fitness achieved")
    average_fitness: float = Field(
        ge=0, le=1, description="Average fitness of final population"
    )

    # Convergence information
    fitness_history: List[float] = Field(
        default_factory=list, description="Best fitness per generation"
    )
    diversity_history: List[float] = Field(
        default_factory=list, description="Population diversity per generation"
    )

    # Configuration used
    criteria_used: OptimizationCriteria = Field(
        description="Optimization criteria that was used"
    )

    # Execution time
    execution_time_seconds: float = Field(ge=0, description="Total optimization time")


class GeneticAlgorithmConfig(BaseModel):
    """Configuration for genetic algorithm parameters"""

    model_config = ConfigDict(frozen=False)

    population_size: Optional[int] = Field(
        50,
        ge=10,
        description="Number of individuals in population. If None, uses all available ingredients as starting combinations",
    )
    num_generations: int = Field(
        100, ge=1, description="Number of generations to evolve"
    )

    # Genetic operators
    crossover_rate: float = Field(
        0.8, ge=0, le=1, description="Probability of crossover"
    )
    mutation_rate: float = Field(0.2, ge=0, le=1, description="Probability of mutation")

    # Selection parameters
    tournament_size: int = Field(3, ge=2, description="Size of tournament selection")
    elitism_count: int = Field(
        2, ge=0, description="Number of best individuals to preserve"
    )

    # Diversity maintenance
    diversity_weight: float = Field(
        0.1, ge=0, le=1, description="Weight for maintaining diversity"
    )

    # Convergence criteria
    max_stagnant_generations: int = Field(
        20, ge=1, description="Stop if no improvement for this many generations"
    )
    target_fitness: float = Field(
        0.95, ge=0, le=1, description="Stop if this fitness is achieved"
    )

    # Output
    num_results: int = Field(5, ge=1, description="Number of top recipes to return")

    # Random seed for reproducibility
    random_seed: Optional[int] = Field(
        None, description="Random seed for reproducibility"
    )
