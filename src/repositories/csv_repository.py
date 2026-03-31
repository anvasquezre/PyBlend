"""CSV-based implementation of the ingredient repository"""

from pathlib import Path
from typing import List, Optional

import pandas as pd

from src.models import (
    FlavorProfile,
    Ingredient,
    MacroNutrients,
    MicroNutrients,
    NutritionalProfile,
    ProcessConstraints,
)

from .base import IngredientRepository


class CSVIngredientRepository(IngredientRepository):
    """
    Concrete implementation of IngredientRepository using CSV files.
    Handles the mapping between CSV columns and domain models using pandas DataFrames.
    """

    def __init__(self, csv_file_path: str):
        """
        Initialize the CSV repository.

        Args:
            csv_file_path: Path to the CSV file containing ingredient data
        """
        self.csv_file_path = Path(csv_file_path)
        if not self.csv_file_path.exists():
            raise FileNotFoundError(f"CSV file not found: {csv_file_path}")

        # Cache dataframe in memory for better performance
        self._df: Optional[pd.DataFrame] = None

    def _load_dataframe(self) -> pd.DataFrame:
        """
        Load CSV file as a pandas DataFrame.
        
        Returns:
            pd.DataFrame: Loaded and cached dataframe
        """
        if self._df is not None:
            return self._df

        self._df = pd.read_csv(self.csv_file_path)
        
        # Fill NaN values with 0.0 for numeric columns to handle missing data
        numeric_columns = [
            "protein_g_per_100g", "fat_g_per_100g", "carbohydrate_g_per_100g",
            "fiber_g_per_100g", "energy_kcal_per_100g", "calcium_mg_per_100g",
            "iron_mg_per_100g", "vitamin_a_iu_per_100g", "vitamin_c_mg_per_100g",
            "cost_per_kg_usd", "sweetness_score", "bitterness_score",
            "umami_score", "sourness_score", "saltiness_score", "aroma_intensity"
        ]
        for col in numeric_columns:
            if col in self._df.columns:
                self._df[col] = pd.to_numeric(self._df[col], errors='coerce').fillna(0.0)
                self._df.loc[self._df[col] < 0, col] = 0.0

        for col in self._df.columns:
            if col not in numeric_columns:
                self._df[col] = self._df[col].astype(str)
        return self._df

    def _map_row_to_ingredient(self, row: pd.Series) -> Ingredient:
        """
        Map a DataFrame row to an Ingredient domain model.
        This is the only place where CSV schema is known.

        Args:
            row: pandas Series representing a CSV row

        Returns:
            Ingredient: Mapped ingredient object
        """
        # parse pd.nan as None where appropriate
        row = row.to_dict()
        for key, value in row.items():
            if pd.isna(value):
                row[key] = None
        
        # Get macronutrient values
        protein_g = float(row["protein_g_per_100g"])
        fat_g = float(row["fat_g_per_100g"])
        carbohydrate_g = float(row["carbohydrate_g_per_100g"])
        fiber_g = float(row["fiber_g_per_100g"])
        energy_kcal = float(row["energy_kcal_per_100g"])

        # Calculate water content if not provided in CSV
        # Water = 100g - (protein + fat + carbohydrate + fiber)
        # Note: fiber is part of carbohydrate, so we don't double-count it
        if "water_g_per_100g" in row and row["water_g_per_100g"]:
            water_g = float(row["water_g_per_100g"])
        else:
            # Calculate water as remainder (ash and other components are typically small)
            total_macros = protein_g + fat_g + carbohydrate_g
            water_g = max(0.0, min(100.0, 100.0 - total_macros))

        # Create macro nutrients
        macronutrients = MacroNutrients(
            protein_g=protein_g,
            fat_g=fat_g,
            carbohydrate_g=carbohydrate_g,
            fiber_g=fiber_g,
            energy_kcal=energy_kcal,
            water_g=water_g,
        )

        # Create micro nutrients
        micronutrients = MicroNutrients(
            calcium_mg=float(row["calcium_mg_per_100g"]),
            iron_mg=float(row["iron_mg_per_100g"]),
            vitamin_a_iu=float(row["vitamin_a_iu_per_100g"]),
            vitamin_c_mg=float(row["vitamin_c_mg_per_100g"]),
        )

        # Create nutritional profile
        nutritional_profile = NutritionalProfile(
            macronutrients=macronutrients,
            micronutrients=micronutrients,
        )

        # Create flavor profile
        flavor_profile = FlavorProfile(
            sweetness_score=float(row.get("sweetness_score", 0.0)),
            bitterness_score=float(row.get("bitterness_score", 0.0)),
            umami_score=float(row.get("umami_score", 0.0)),
            sourness_score=float(row.get("sourness_score", 0.0)),
            saltiness_score=float(row.get("saltiness_score", 0.0)),
            aroma_intensity=float(row.get("aroma_intensity", 0.0)),
            texture_profile=row.get("texture_profile", ""),
        )
        
        min_qty = float(row.get("min_qty_per_100_g", 0.0)) if row.get("min_qty_per_100_g") is not None else 0.0
        max_qty = float(row.get("max_qty_per_100_g", 100.0)) if row.get("max_qty_per_100_g") is not None else 100.0
        process_constraints = ProcessConstraints(
            min_qty_per_100_g=min_qty,
            max_qty_per_100_g=max_qty
        )
        sources = row.get("sources", "")
        sources_list = [s.strip() for s in sources.split(";")] if sources else []

        # Create and return ingredient
        return Ingredient(
            id=str(row["id"]),
            name=row["name"],
            category=row["category"],
            nutritional_profile=nutritional_profile,
            flavor_profile=flavor_profile,
            cost_per_kg_usd=float(row["cost_per_kg_usd"]),
            process_constraints=process_constraints,
            sources=sources_list,

        )

    def get_all(self) -> List[Ingredient]:
        """
        Retrieve all ingredients from the CSV file.

        Returns:
            List[Ingredient]: List of all available ingredients
        """
        df = self._load_dataframe()
        return [self._map_row_to_ingredient(row) for _, row in df.iterrows()]

    def get_by_id(self, ingredient_id: str) -> Optional[Ingredient]:
        """
        Retrieve a specific ingredient by its ID.

        Args:
            ingredient_id: Unique identifier of the ingredient

        Returns:
            Optional[Ingredient]: The ingredient if found, None otherwise
        """
        df = self._load_dataframe()
        result = df[df["id"] == ingredient_id]
        
        if result.empty:
            return None
        
        return self._map_row_to_ingredient(result.iloc[0])

    def get_by_category(self, category: str) -> List[Ingredient]:
        """
        Retrieve all ingredients in a specific category.

        Args:
            category: Category name to filter by

        Returns:
            List[Ingredient]: List of ingredients in the specified category
        """
        df = self._load_dataframe()
        # Case-insensitive filter
        filtered_df = df[df["category"].str.lower() == category.lower()]
        return [self._map_row_to_ingredient(row) for _, row in filtered_df.iterrows()]

    
    def add_ingredient(self, ingredient: Ingredient) -> None:
        """
        Add a new ingredient to the CSV file.

        Args:
            ingredient: Ingredient object to add
        """
        df = self._load_dataframe()
        
        # Check for duplicate ID
        if ingredient.id in df["id"].values:
            raise ValueError(f"Ingredient with ID {ingredient.id} already exists.")
        
        # Map ingredient to a dictionary matching CSV columns
        new_row = self._map_ingredient_to_row(ingredient)
        
        # Append new row to DataFrame and save back to CSV
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        df.to_csv(self.csv_file_path, index=False)
        
        # Update cached DataFrame
        self._df = df
        
        
    def _map_ingredient_to_row(self, ingredient: Ingredient) -> dict:
        """
        Map an Ingredient object to a dictionary matching CSV columns.

        Args:
            ingredient: Ingredient object to map

        Returns:
            dict: Dictionary with keys corresponding to CSV columns
        """
        return {
            "id": ingredient.id,
            "name": ingredient.name,
            "category": ingredient.category,
            "protein_g_per_100g": ingredient.nutritional_profile.macronutrients.protein_g,
            "fat_g_per_100g": ingredient.nutritional_profile.macronutrients.fat_g,
            "carbohydrate_g_per_100g": ingredient.nutritional_profile.macronutrients.carbohydrate_g,
            "fiber_g_per_100g": ingredient.nutritional_profile.macronutrients.fiber_g,
            "energy_kcal_per_100g": ingredient.nutritional_profile.macronutrients.energy_kcal,
            "calcium_mg_per_100g": ingredient.nutritional_profile.micronutrients.calcium_mg,
            "iron_mg_per_100g": ingredient.nutritional_profile.micronutrients.iron_mg,
            "vitamin_a_iu_per_100g": ingredient.nutritional_profile.micronutrients.vitamin_a_iu,
            "vitamin_c_mg_per_100g": ingredient.nutritional_profile.micronutrients.vitamin_c_mg,
            "cost_per_kg_usd": ingredient.cost_per_kg_usd,
            "sweetness_score": ingredient.flavor_profile.sweetness_score,
            "bitterness_score": ingredient.flavor_profile.bitterness_score,
            "umami_score": ingredient.flavor_profile.umami_score,
            "sourness_score": ingredient.flavor_profile.sourness_score,
            "saltiness_score": ingredient.flavor_profile.saltiness_score,
            "aroma_intensity": ingredient.flavor_profile.aroma_intensity,
            "texture_profile": ingredient.flavor_profile.texture_profile,
            "min_qty_per_100_g": ingredient.process_constraints.min_qty_per_100_g if ingredient.process_constraints else 0.0,
            "max_qty_per_100_g": ingredient.process_constraints.max_qty_per_100_g if ingredient.process_constraints else 100.0,
            "sources": ";".join(ingredient.sources) if ingredient.sources else "",
        }
    
    def find_by_name(self, name: str) -> Optional[Ingredient]:
        """
        Find an ingredient by its name (case-insensitive).

        Args:
            name: Name of the ingredient

        Returns:
            Optional[Ingredient]: The ingredient if found, None otherwise
        """
        df = self._load_dataframe()
        # Case-insensitive filter
        result = df[df["name"].str.lower() == name.lower()]
        
        if result.empty:
            return None
        
        return self._map_row_to_ingredient(result.iloc[0])

    def filter_by_criteria(
        self,
        max_cost_per_kg: Optional[float] = None,
        min_protein: Optional[float] = None,
        categories: Optional[List[str]] = None,
    ) -> List[Ingredient]:
        """
        Filter ingredients by multiple criteria using DataFrame operations.

        Args:
            max_cost_per_kg: Maximum cost per kilogram in USD
            min_protein: Minimum protein content in grams per 100g
            categories: List of acceptable categories

        Returns:
            List[Ingredient]: List of ingredients matching all criteria
        """
        df = self._load_dataframe()
        
        # Apply cost filter
        if max_cost_per_kg is not None:
            df = df[df["cost_per_kg_usd"] <= max_cost_per_kg]
        
        # Apply protein filter
        if min_protein is not None:
            df = df[df["protein_g_per_100g"] >= min_protein]
        
        # Apply category filter (case-insensitive)
        if categories is not None:
            normalized_categories = [cat.lower() for cat in categories]
            df = df[df["category"].str.lower().isin(normalized_categories)]
        
        return [self._map_row_to_ingredient(row) for _, row in df.iterrows()]

    def reload(self) -> None:
        """
        Force reload of DataFrame from CSV file.
        Useful if the CSV file has been modified externally.
        """
        self._df = None
        self._load_dataframe()
