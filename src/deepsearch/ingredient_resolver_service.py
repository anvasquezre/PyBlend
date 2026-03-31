"""Parallel ingredient resolution service.

Accepts any ``ResolverAgent`` implementation and fans out resolution across a
thread pool, preserving input order and isolating per-ingredient failures.
"""

from __future__ import annotations

import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Optional

from src.deepsearch.resolver_agent import ResolverAgent
from src.logger.logger import get_logger
from src.models.ingredient import Ingredient

LOGGER = get_logger(__name__)


class IngredientResolverService:
    """Resolves a list of ingredient names to ``Ingredient`` domain objects.

    Delegates single-item resolution to the injected ``ResolverAgent`` and
    parallelises calls across a ``ThreadPoolExecutor``.

    Parameters
    ----------
    agent:
        Implementation of ``ResolverAgent`` (e.g. ``LangChainResolverAgent``).
    max_workers:
        Maximum number of concurrent resolution threads. Defaults to 5.
    """

    def __init__(self, agent: ResolverAgent, *, max_workers: int = 5) -> None:
        self._agent = agent
        self._max_workers = max_workers

    def resolve(self, candidate_names: List[str]) -> List[Ingredient]:
        """Resolve each candidate name to an ``Ingredient``, persisting new ones.

        Runs resolutions in parallel. Results are returned in the same order as
        the input; names that could not be resolved are silently omitted.

        Parameters
        ----------
        candidate_names:
            Names to resolve, typically from ``InsightMergerService``.
        """
        if not candidate_names:
            return []

        ordered: List[Optional[Ingredient]] = [None] * len(candidate_names)

        with ThreadPoolExecutor(max_workers=self._max_workers) as executor:
            futures = {
                executor.submit(self._agent.resolve_single, name): idx
                for idx, name in enumerate(candidate_names)
            }
            for future in as_completed(futures):
                idx = futures[future]
                name = candidate_names[idx]
                try:
                    ordered[idx] = future.result()
                except Exception as exc:
                    LOGGER.error(
                        "Unexpected error resolving %r: %s\n%s",
                        name, exc, traceback.format_exc(),
                    )

        results = []
        for name, ingredient in zip(candidate_names, ordered):
            if ingredient is not None:
                results.append(ingredient)
            else:
                LOGGER.warning("Could not resolve ingredient %r; skipping", name)

        LOGGER.info(
            "IngredientResolverService: resolved %d / %d ingredients",
            len(results),
            len(candidate_names),
        )
        return results


__all__ = ["IngredientResolverService"]
