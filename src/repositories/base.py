"""Abstract base class for ingredient data access"""

from abc import ABC, abstractmethod
from typing import List, Optional

from src.models import Ingredient


class IngredientRepository(ABC):
    """
    Abstract repository interface for ingredient data access.
    This abstraction ensures the domain logic doesn't depend on the storage format (CSV, database, etc.)
    """

    @abstractmethod
    def get_all(self) -> List[Ingredient]:
        """
        Retrieve all ingredients from the data source.

        Returns:
            List[Ingredient]: List of all available ingredients
        """
        pass

    @abstractmethod
    def get_by_id(self, ingredient_id: str) -> Optional[Ingredient]:
        """
        Retrieve a specific ingredient by its ID.

        Args:
            ingredient_id: Unique identifier of the ingredient

        Returns:
            Optional[Ingredient]: The ingredient if found, None otherwise
        """
        pass

    @abstractmethod
    def get_by_category(self, category: str) -> List[Ingredient]:
        """
        Retrieve all ingredients in a specific category.

        Args:
            category: Category name to filter by

        Returns:
            List[Ingredient]: List of ingredients in the specified category
        """
        pass

    @abstractmethod
    def find_by_name(self, name: str) -> Optional[Ingredient]:
        """
        Find an ingredient by its name.

        Args:
            name: Name of the ingredient

        Returns:
            Optional[Ingredient]: The ingredient if found, None otherwise
        """
        pass

    @abstractmethod
    def filter_by_criteria(
        self,
        max_cost_per_kg: Optional[float] = None,
        min_protein: Optional[float] = None,
        categories: Optional[List[str]] = None,
    ) -> List[Ingredient]:
        """
        Filter ingredients by multiple criteria.

        Args:
            max_cost_per_kg: Maximum cost per kilogram in USD
            min_protein: Minimum protein content in grams per 100g
            categories: List of acceptable categories

        Returns:
            List[Ingredient]: List of ingredients matching all criteria
        """
        pass
