"""Ingredient and nutritional data models using Pydantic"""

from typing import List, Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


def _generate_ingredient_id(name: str) -> str:
    """Generate a consistent UUID5 based on the ingredient name."""
    # For simplicity, using uuid4 here; in production, consider uuid5 with a namespace for consistency
    return str(uuid4())[:6]  # Shorten for readability

class MacroNutrients(BaseModel):
    """Macronutrient composition per 100g"""

    model_config = ConfigDict(frozen=True)

    protein_g: float = Field(ge=0, description="Protein content in grams per 100g")
    fat_g: float = Field(ge=0, description="Fat content in grams per 100g")
    carbohydrate_g: float = Field(
        ge=0, description="Carbohydrate content in grams per 100g"
    )
    fiber_g: float = Field(ge=0, description="Fiber content in grams per 100g")
    energy_kcal: float = Field(ge=0, description="Energy content in kcal per 100g")
    water_g: float = Field(ge=0, le=100, description="Water content in grams per 100g")


class MicroNutrients(BaseModel):
    """Micronutrient composition per 100g"""

    model_config = ConfigDict(frozen=True)

    calcium_mg: float = Field(ge=0, description="Calcium content in mg per 100g")
    iron_mg: float = Field(ge=0, description="Iron content in mg per 100g")
    vitamin_a_iu: float = Field(ge=0, description="Vitamin A content in IU per 100g")
    vitamin_c_mg: float = Field(ge=0, description="Vitamin C content in mg per 100g")


class FlavorProfile(BaseModel):
    """Flavor characteristics of an ingredient"""

    model_config = ConfigDict(frozen=True)

    sweetness_score: float = Field(
        ge=0, le=10, description="Sweetness intensity (0-10)"
    )
    bitterness_score: float = Field(
        ge=0, le=10, description="Bitterness intensity (0-10)"
    )
    umami_score: float = Field(ge=0, le=10, description="Umami intensity (0-10)")
    sourness_score: float = Field(ge=0, le=10, description="Sourness intensity (0-10)")
    saltiness_score: float = Field(
        ge=0, le=10, description="Saltiness intensity (0-10)"
    )
    aroma_intensity: float = Field(
        ge=0, le=10, description="Overall aroma intensity (0-10)"
    )
    texture_profile: Optional[str] = Field(default=None,description="Textural characteristics")


class NutritionalProfile(BaseModel):
    """Complete nutritional profile of an ingredient"""

    model_config = ConfigDict(frozen=True)

    macronutrients: MacroNutrients
    micronutrients: MicroNutrients
    
class ProcessConstraints(BaseModel):
    """Processing constraints for an ingredient"""

    min_qty_per_100_g: Optional[float] = Field(default=0.0, description="Minimum quantity in grams for processing")
    max_qty_per_100_g: Optional[float] = Field(default=100.0, description="Maximum quantity in grams for processing")


class Ingredient(BaseModel):
    """
    Represents a food ingredient with its properties.
    This is the main domain model abstracted from any storage implementation.
    """

    model_config = ConfigDict(frozen=True)

    id: str = Field(default_factory=_generate_ingredient_id, description="Unique identifier for the ingredient")
    name: str = Field(min_length=1, description="Ingredient name")
    category: str = Field(
        description="Category classification (e.g., Protein, Vegetable, Grain)"
    )
    nutritional_profile: NutritionalProfile
    flavor_profile: FlavorProfile
    cost_per_kg_usd: float = Field(default=0.0, description="Cost per kilogram in USD")
    process_constraints: Optional[ProcessConstraints] = Field(default=None, description="Processing constraints for the ingredient")
    sources: List[str] = Field(default_factory=list, description="List of sources or references for the ingredient data")
    def get_cost_per_100g(self) -> float:
        """Calculate cost per 100g"""
        return self.cost_per_kg_usd / 10.0

    def get_protein_ratio(self) -> float:
        """Get protein to total macronutrient ratio"""
        total = (
            self.nutritional_profile.macronutrients.protein_g
            + self.nutritional_profile.macronutrients.fat_g
            + self.nutritional_profile.macronutrients.carbohydrate_g
        )
        if total == 0:
            return 0.0
        return self.nutritional_profile.macronutrients.protein_g / total

    def is_high_protein(self, threshold: float = 20.0) -> bool:
        """Check if ingredient is high in protein (>20g per 100g by default)"""
        return self.nutritional_profile.macronutrients.protein_g >= threshold

    def is_low_calorie(self, threshold: float = 100.0) -> bool:
        """Check if ingredient is low calorie (<100 kcal per 100g by default)"""
        return self.nutritional_profile.macronutrients.energy_kcal < threshold
