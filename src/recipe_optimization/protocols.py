"""
Protocols for recipe optimizer implementations.

Both the desirability-function optimizer (RecipeOptimizerDehydratedFixed)
and the least-squares optimizer (LeastSquaresRecipeOptimizerDehydratedFixed)
satisfy this interface, enabling dependency injection.
"""

from __future__ import annotations

from typing import List, Optional, Protocol, runtime_checkable

from src.models import OptimizationResult, Recipe


@runtime_checkable
class RecipeOptimizerProtocol(Protocol):
    """
    Common interface for fixed-ingredient recipe optimizers.

    Any class that implements ``optimize(*, base_recipe, ingredient_ids)``
    returning an ``OptimizationResult`` satisfies this protocol.
    """

    def optimize(
        self,
        *,
        base_recipe: Optional[Recipe] = None,
        ingredient_ids: Optional[List[str]] = None,
    ) -> OptimizationResult:
        """
        Optimize ingredient quantities.

        Args:
            base_recipe: Starting recipe (provides ingredients + initial quantities).
            ingredient_ids: Explicit ingredient ID list (used when base_recipe is None).

        Returns:
            OptimizationResult with the best recipe found.
        """
        ...
