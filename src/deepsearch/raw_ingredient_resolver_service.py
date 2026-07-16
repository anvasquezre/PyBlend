"""Parallel service for resolving processed ingredients to raw natural counterparts.

Accepts a ``RawIngredientResolverAgent`` and fans out resolution across a thread
pool, returning a mapping of powder_ingredient_id → raw Ingredient.
"""

from __future__ import annotations

import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

from src.deepsearch.raw_ingredient_resolver_agent import RawIngredientResolverAgent
from src.logger.logger import get_logger
from src.models.ingredient import Ingredient

LOGGER = get_logger(__name__)


class RawIngredientResolverService:
    """Resolves processed/powder ingredients to their raw natural counterparts.

    Delegates single-item resolution to the injected ``RawIngredientResolverAgent``
    and parallelises calls across a ``ThreadPoolExecutor``.

    Parameters
    ----------
    agent:
        ``RawIngredientResolverAgent`` instance.
    max_workers:
        Maximum number of concurrent resolution threads.  Defaults to 5.
    """

    def __init__(self, agent: RawIngredientResolverAgent, *, max_workers: int = 5) -> None:
        self._agent = agent
        self._max_workers = max_workers

    def resolve(
        self,
        powder_ingredients: List[Tuple[str, str]],
    ) -> Dict[str, Optional[Ingredient]]:
        """Resolve each powder ingredient to its raw natural counterpart.

        Runs resolutions in parallel.  Ingredients that cannot be resolved map
        to ``None`` in the returned dict.

        Parameters
        ----------
        powder_ingredients:
            List of ``(powder_ingredient_id, powder_ingredient_name)`` tuples.

        Returns
        -------
        Dict mapping ``powder_ingredient_id`` → raw ``Ingredient`` (or ``None``).
        """
        if not powder_ingredients:
            return {}

        id_to_name: Dict[str, str] = {pid: name for pid, name in powder_ingredients}
        results: Dict[str, Optional[Ingredient]] = {pid: None for pid in id_to_name}

        with ThreadPoolExecutor(max_workers=self._max_workers) as executor:
            futures = {
                executor.submit(self._agent.resolve_single, name): pid
                for pid, name in powder_ingredients
            }
            for future in as_completed(futures):
                pid = futures[future]
                try:
                    results[pid] = future.result()
                except Exception as exc:
                    LOGGER.error(
                        "Unexpected error resolving raw counterpart for %r: %s\n%s",
                        id_to_name[pid],
                        exc,
                        traceback.format_exc(),
                    )

        resolved_count = sum(1 for v in results.values() if v is not None)
        LOGGER.info(
            "RawIngredientResolverService: resolved %d / %d raw ingredients",
            resolved_count,
            len(powder_ingredients),
        )
        return results


__all__ = ["RawIngredientResolverService"]
