"""Deep search domain models"""

from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class DeepSearchRequest(BaseModel):
    """User-intent container for running deep search queries."""

    model_config = ConfigDict(frozen=True)

    query: str = Field(min_length=3, description="User requirement or question")
    locale: str = Field(
        default="en-US",
        pattern=r"^[a-z]{2}-[A-Z]{2}$",
        description="Locale hint such as en-US or es-CO",
    )
    dietary_tags: List[str] = Field(
        default_factory=list,
        description="Optional constraints e.g. vegan, gluten-free",
    )
    max_ingredients: int = Field(
        default=6,
        ge=1,
        le=20,
        description="Maximum ingredient ideas to return",
    )
    max_recipes: int = Field(
        default=4,
        ge=1,
        le=20,
        description="Maximum similar recipes to return",
    )


class DeepSearchSource(BaseModel):
    """Source metadata for traceability."""

    model_config = ConfigDict(frozen=True)

    title: str = Field(description="Human readable source name")
    url: Optional[str] = Field(default=None, description="Resolvable URL to the source")
    publisher: Optional[str] = Field(
        default=None, description="Publisher or site owner of the reference"
    )

    @field_validator("url", mode="before")
    @classmethod
    def coerce_invalid_url(cls, v: object) -> object:
        """Return None for placeholder or malformed URL strings."""
        if not isinstance(v, str):
            return v
        stripped = v.strip()
        if not stripped or stripped in {"-", "n/a", "none", "null", "undefined"}:
            return None
        return stripped


class DeepSearchIngredientIdea(BaseModel):
    """Candidate ingredient that matches the query context."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(description="Ingredient label")
    description: str = Field(description="Summary of why it fits the query")
    feasibility_score: float = Field(
        ge=0,
        le=1,
        description="Model-rated fit score between 0 and 1",
    )
    functional_roles: List[str] = Field(
        default_factory=list,
        description="Functional roles e.g. protein boost, binder",
    )
    nutritional_highlights: List[str] = Field(
        default_factory=list,
        description="Key nutritional takeaways",
    )
    sourcing_notes: Optional[str] = Field(
        default=None, description="Practical notes such as availability"
    )
    primary_source: Optional[DeepSearchSource] = Field(
        default=None, description="Best supporting reference"
    )


class DeepSearchRecipeIdea(BaseModel):
    """Comparable recipe surfaced from the deep search."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(description="Recipe title")
    summary: str = Field(description="Short reasoning for inclusion")
    similarity_reason: str = Field(
        description="Explanation tying the recipe to the user query"
    )
    hero_ingredients: List[str] = Field(
        default_factory=list,
        description="Key ingredients worth highlighting",
    )
    source: Optional[DeepSearchSource] = Field(
        default=None, description="Where the recipe was found"
    )


class DeepSearchResponse(BaseModel):
    """Structured payload returned by the DeepSearch service."""

    model_config = ConfigDict(frozen=True)

    query: str = Field(description="Original query that was answered")
    ingredients: List[DeepSearchIngredientIdea] = Field(
        default_factory=list, description="Feasible ingredient ideas"
    )
    recipes: List[DeepSearchRecipeIdea] = Field(
        default_factory=list, description="Similar or inspirational recipes"
    )
    insights: List[str] = Field(
        default_factory=list,
        description="General research takeaways or guidance",
    )

