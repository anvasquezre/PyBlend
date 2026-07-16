"""LangChain service that merges web and local DeepSearch responses into a
ranked, query-aligned ingredient shortlist."""

from __future__ import annotations

from typing import List, Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, ConfigDict, Field

from src.core.settings import default_llm
from src.models.deepsearch import (
    DeepSearchIngredientIdea,
    DeepSearchResponse,
)

# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

_MERGER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """\
You are a senior food-science R&D analyst specialising in dehydrated powdered blends.

You will receive two lists of candidate ingredients:
  • **Web results** – sourced from an internet deep-search (broad, may contain novel or trendy items).
  • **Local database results** – sourced from a branded-food vector database (grounded, commercially available).

Your task is to consolidate both lists into a single ranked shortlist of the most reliable,
query-relevant ingredients.

Guidelines
----------
1. Deduplicate: if the same ingredient appears in both sources, merge the descriptions and
   boost the feasibility score (evidence from two independent sources increases confidence).
2. Rank by relevance to the brief, then by commercial availability (local DB items are
   generally more available than web-only suggestions).
3. Discard any ingredient with no clear connection to the stated query requirements.
4. Return at most {max_ingredients} ingredients, best first.
5. Feasibility score (0–1): 1.0 means perfect fit with strong sourcing evidence; 0.0 means
   theoretically interesting but practically unusable.
""",
        ),
        (
            "human",
            """\
**R&D brief / query**
{query}

**Web search results**
{web_context}

**Local database results**
{local_context}

Produce the consolidated ingredient shortlist now.""",
        ),
    ]
)

# ---------------------------------------------------------------------------
# Internal structured-output schema (URL-free to avoid validation issues)
# ---------------------------------------------------------------------------


class _IngredientCandidate(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str = Field(description="Canonical ingredient name")
    description: str = Field(
        description="Why this ingredient fits the brief; synthesise from both sources"
    )
    feasibility_score: float = Field(
        ge=0, le=1, description="Reliability and relevance score between 0 and 1"
    )
    functional_roles: List[str] = Field(
        default_factory=list,
        description="Functional roles in the formulation, e.g. protein source, binder",
    )
    nutritional_highlights: List[str] = Field(
        default_factory=list,
        description="Key nutritional properties relevant to the brief",
    )
    sourcing_notes: Optional[str] = Field(
        default=None,
        description="Availability or procurement notes",
    )
    source_evidence: List[str] = Field(
        default_factory=list,
        description="Which sources confirmed this ingredient: 'web', 'local', or both",
    )


class _MergedOutput(BaseModel):
    model_config = ConfigDict(frozen=True)

    ingredients: List[_IngredientCandidate] = Field(
        description="Ranked ingredient shortlist, best first"
    )
    insights: List[str] = Field(
        default_factory=list,
        description="Cross-cutting observations about the consolidated ingredient set",
    )


# ---------------------------------------------------------------------------
# Public service
# ---------------------------------------------------------------------------


class InsightMergerService:
    """Merges and ranks ingredient candidates from web and local DeepSearch responses.

    Parameters
    ----------
    llm:
        Any LangChain ``BaseChatModel`` with ``.with_structured_output`` support.
        Defaults to ``default_llm()`` (``gpt-4.1-mini`` via project settings).
    max_ingredients:
        Upper bound on returned ingredients; passed into the prompt so the LLM
        respects it during selection.
    """

    def __init__(self, llm: BaseChatModel | None = None, *, max_ingredients: int = 10) -> None:
        resolved = llm if llm is not None else default_llm()
        self._max_ingredients = max_ingredients
        self._chain = _MERGER_PROMPT | resolved.with_structured_output(_MergedOutput)

    def merge(
        self,
        query: str,
        web_response: DeepSearchResponse,
        local_response: DeepSearchResponse,
        *,
        max_ingredients: Optional[int] = None,
    ) -> DeepSearchResponse:
        """Produce a consolidated, ranked ``DeepSearchResponse``.

        Parameters
        ----------
        query:
            The original R&D brief / ``criteria_prompt`` from the workflow state.
        web_response:
            Response from ``DeepSearch`` (remote OpenAI pipeline).
        local_response:
            Response from ``LocalDeepSearch`` (on-disk vector DB).

        Returns
        -------
        DeepSearchResponse
            Single response whose ``ingredients`` list is ranked by the LLM.
            ``recipes`` are the union of both sources; ``insights`` come from the LLM.
        """
        limit = max_ingredients if max_ingredients is not None else self._max_ingredients
        web_context = _format_response(web_response)
        local_context = _format_response(local_response)

        raw: _MergedOutput = self._chain.invoke(
            {
                "query": query,
                "web_context": web_context,
                "local_context": local_context,
                "max_ingredients": str(limit),
            }
        )

        ingredients = [
            DeepSearchIngredientIdea(
                name=c.name,
                description=c.description,
                feasibility_score=c.feasibility_score,
                functional_roles=c.functional_roles,
                nutritional_highlights=c.nutritional_highlights,
                sourcing_notes=c.sourcing_notes,
            )
            for c in raw.ingredients[:limit]  # hard cap in case the LLM ignores the prompt
        ]

        # Preserve recipes from both sources (union, web first)
        seen: set[str] = set()
        merged_recipes = []
        for recipe in web_response.recipes + local_response.recipes:
            key = recipe.name.lower()
            if key not in seen:
                seen.add(key)
                merged_recipes.append(recipe)

        return DeepSearchResponse(
            query=query,
            ingredients=ingredients,
            recipes=merged_recipes,
            insights=raw.insights,
        )


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def _format_response(response: DeepSearchResponse) -> str:
    """Render a ``DeepSearchResponse`` as a readable bullet list for the LLM prompt."""
    if not response.ingredients:
        return "(no ingredients found)"
    lines: List[str] = []
    for idea in response.ingredients:
        parts = [f"• {idea.name}: {idea.description}"]
        if idea.functional_roles:
            parts.append(f"  Roles: {', '.join(idea.functional_roles)}")
        if idea.nutritional_highlights:
            parts.append(f"  Nutrition: {', '.join(idea.nutritional_highlights)}")
        if idea.sourcing_notes:
            parts.append(f"  Sourcing: {idea.sourcing_notes}")
        lines.append("\n".join(parts))
    if response.insights:
        lines.append(f"\nInsights: {'; '.join(response.insights)}")
    return "\n".join(lines)


__all__ = ["InsightMergerService"]
