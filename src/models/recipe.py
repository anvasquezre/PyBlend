"""Recipe and ingredient combination models using Pydantic"""

from typing import List

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .ingredient import Ingredient


class RecipeIngredient(BaseModel):
    """Represents an ingredient with a specific quantity in a recipe"""

    model_config = ConfigDict(frozen=True)

    ingredient: Ingredient = Field(description="The ingredient")
    quantity_g: float = Field(gt=0, description="Quantity in grams")

    def get_cost(self) -> float:
        """Calculate the cost of this ingredient quantity"""
        return (self.quantity_g / 1000.0) * self.ingredient.cost_per_kg_usd

    def get_scaled_protein(self) -> float:
        """Get protein content scaled to quantity"""
        return (
            self.quantity_g / 100.0
        ) * self.ingredient.nutritional_profile.macronutrients.protein_g

    def get_scaled_fat(self) -> float:
        """Get fat content scaled to quantity"""
        return (
            self.quantity_g / 100.0
        ) * self.ingredient.nutritional_profile.macronutrients.fat_g

    def get_scaled_carbohydrate(self) -> float:
        """Get carbohydrate content scaled to quantity"""
        return (
            self.quantity_g / 100.0
        ) * self.ingredient.nutritional_profile.macronutrients.carbohydrate_g

    def get_scaled_fiber(self) -> float:
        """Get fiber content scaled to quantity"""
        return (
            self.quantity_g / 100.0
        ) * self.ingredient.nutritional_profile.macronutrients.fiber_g

    def get_scaled_energy(self) -> float:
        """Get energy content scaled to quantity"""
        return (
            self.quantity_g / 100.0
        ) * self.ingredient.nutritional_profile.macronutrients.energy_kcal

    def get_scaled_water(self) -> float:
        """Get water content scaled to quantity"""
        return (
            self.quantity_g / 100.0
        ) * self.ingredient.nutritional_profile.macronutrients.water_g


class Recipe(BaseModel):
    """Represents a recipe as a combination of ingredients with quantities"""

    model_config = ConfigDict(frozen=False)  # Allow modifications for optimization

    name: str = Field(min_length=1, description="Recipe name")
    ingredients: List[RecipeIngredient] = Field(
        min_length=1, description="List of ingredients with quantities"
    )
    description: str = Field(default="", description="Optional recipe description")

    @field_validator("ingredients")
    @classmethod
    def validate_ingredients_not_empty(
        cls, v: List[RecipeIngredient]
    ) -> List[RecipeIngredient]:
        """Ensure recipe has at least one ingredient"""
        if not v:
            raise ValueError("Recipe must contain at least one ingredient")
        return v

    def get_total_weight_g(self) -> float:
        """Calculate total recipe weight in grams"""
        return sum(ri.quantity_g for ri in self.ingredients)

    def get_total_cost(self) -> float:
        """Calculate total cost of all ingredients"""
        return sum(ri.get_cost() for ri in self.ingredients)

    def get_cost_per_100g(self) -> float:
        """Calculate cost per 100g of recipe"""
        total_weight = self.get_total_weight_g()
        if total_weight == 0:
            return 0.0
        return (self.get_total_cost() / total_weight) * 100.0

    def get_ingredient_by_name(self, name: str) -> RecipeIngredient | None:
        """Find an ingredient in the recipe by name"""
        for ri in self.ingredients:
            if ri.ingredient.name.lower() == name.lower():
                return ri
        return None

    def has_ingredient(self, ingredient_id: str) -> bool:
        """Check if recipe contains a specific ingredient"""
        return any(ri.ingredient.id == ingredient_id for ri in self.ingredients)

    def get_ingredient_percentage(self, ingredient_id: str) -> float:
        """Get percentage by weight of a specific ingredient"""
        total_weight = self.get_total_weight_g()
        if total_weight == 0:
            return 0.0

        for ri in self.ingredients:
            if ri.ingredient.id == ingredient_id:
                return (ri.quantity_g / total_weight) * 100.0
        return 0.0
