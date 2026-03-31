"""Local DeepSearch implementation backed by on-disk vector databases."""

from __future__ import annotations

import json
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Set

from openai import OpenAI

from src.logger.logger import get_logger
from src.models.deepsearch import (DeepSearchIngredientIdea,
                                   DeepSearchRecipeIdea, DeepSearchRequest,
                                   DeepSearchResponse, DeepSearchSource)
from src.repositories.embeddings import NutritionVectorRequest
from src.repositories.query_service import (BrandedFoodQueryService,
                                            RankedDocument)

LOGGER = get_logger(__name__)


class LocalDeepSearch:
    """Rule-based DeepSearch alternative that uses local vector databases."""

    def __init__(
        self,
        query_service: BrandedFoodQueryService,
        *,
        semantic_k: int = 100,
        nutrition_k: int = 80,
        openai_client: Optional[OpenAI] = None,
        nutrition_inference_model: str = "gpt-4.1-mini",
        semantic_augmentation_model: str = "gpt-4.1-mini",
    ) -> None:
        self._queries = query_service
        self._semantic_k = semantic_k
        self._nutrition_k = nutrition_k
        self._openai = openai_client
        self._nutrition_inference_model = nutrition_inference_model
        self._semantic_augmentation_model = semantic_augmentation_model

    def search(self, request: DeepSearchRequest) -> DeepSearchResponse:
        """Return DeepSearchResponse by consulting the local vector stores."""

        semantic_query = self._augment_semantic_query(request) or request.query
        LOGGER.info(
            "LocalDeepSearch: running semantic lookup (original='%s', augmented='%s')",
            request.query,
            semantic_query,
        )
        semantic_hits = self._queries.hybrid_semantic_search(
            semantic_query,
            semantic_k=self._semantic_k,
            final_k=max(request.max_ingredients, request.max_recipes, 1),
        )

        nutrition_hits: List[RankedDocument] = []
        nutrition_request = self._infer_nutrition_request(request)
        if nutrition_request is not None:
            LOGGER.info("LocalDeepSearch: running nutrition lookup (%s)", nutrition_request)
            try:
                nutrition_hits = self._queries.hybrid_nutrition_search(
                    nutrition_query=nutrition_request,
                    text_query=request.query,
                    nutrition_k=self._nutrition_k,
                    final_k=request.max_recipes,
                )
            except ValueError:
                LOGGER.warning("Nutrition vector store unavailable; skipping nutrition search")
        hits = semantic_hits + nutrition_hits
        hits = [hit.document for hit in hits if hit.document and hit.document.metadata]
        reranked_hits = self._queries.rerank_hits(hits, request.query)

        ingredient_ideas = self._build_ingredient_ideas(
            request,
            reranked_hits[: request.max_ingredients],
        )
        recipe_ideas = self._build_recipe_ideas(
            request,
            reranked_hits[: request.max_recipes],
        )

        insights = self._generate_insights(request, reranked_hits, recipe_ideas)

        return DeepSearchResponse(
            query=request.query,
            ingredients=ingredient_ideas,
            recipes=recipe_ideas,
            insights=insights,
        )

    # ------------------------------------------------------------------
    # Builders

    def _build_ingredient_ideas(
        self,
        request: DeepSearchRequest,
        hits: Sequence[RankedDocument],
    ) -> List[DeepSearchIngredientIdea]:
        ideas: List[DeepSearchIngredientIdea] = []
        for hit in hits:
            metadata = hit.document.metadata or {}
            name = metadata.get("name") or "Unknown Ingredient"
            category = metadata.get("category") or "ingredient"
            ingredient_list = self._parse_ingredients(metadata.get("ingredients"))
            description = self._build_description(name, category, request.query)
            feasibility = self._normalize_score(hit.rerank_score)
            functional_roles = self._build_functional_roles(category, request.dietary_tags)
            nutritional_highlights = self._build_nutritional_highlights(ingredient_list)
            sourcing_notes = self._build_sourcing_notes(metadata)
            source = self._build_source(metadata)
            ingredient_ideas_list = ingredient_list if len(ingredient_list) > request.max_ingredients else ingredient_list[: request.max_ingredients]
            for ingredient in ingredient_ideas_list:
                ideas.append(
                    DeepSearchIngredientIdea(
                        name=ingredient,
                        description=description,
                        feasibility_score=feasibility,
                        functional_roles=functional_roles,
                        nutritional_highlights=nutritional_highlights,
                        sourcing_notes=sourcing_notes,
                        primary_source=source,
                    )
            )
        return ideas

    def _build_recipe_ideas(
        self,
        request: DeepSearchRequest,
        hits: Sequence[RankedDocument],
    ) -> List[DeepSearchRecipeIdea]:
        recipes: List[DeepSearchRecipeIdea] = []
        for hit in hits:
            metadata = hit.document.metadata or {}
            name = metadata.get("name") or "Concept"
            category = metadata.get("category") or "recipe"
            ingredients = self._parse_ingredients(metadata.get("ingredients"))
            summary = self._build_recipe_summary(category, ingredients)
            similarity_reason = (
                f"Aligned with '{request.query}' via local semantic + lexical signals."
            )
            hero_ingredients = ingredients
            source = self._build_source(metadata)
            recipes.append(
                DeepSearchRecipeIdea(
                    name=name,
                    summary=summary,
                    similarity_reason=similarity_reason,
                    hero_ingredients=hero_ingredients,
                    source=source,
                )
            )
        return recipes

    def _merge_recipe_ideas(
        self,
        *,
        semantic_recipes: Sequence[DeepSearchRecipeIdea],
        nutrition_recipes: Sequence[DeepSearchRecipeIdea],
        limit: int,
    ) -> List[DeepSearchRecipeIdea]:
        merged: List[DeepSearchRecipeIdea] = []
        seen: Set[str] = set()

        def _identity(recipe: DeepSearchRecipeIdea) -> str:
            if recipe.source and recipe.source.url:
                return f"url:{recipe.source.url}"
            return f"name:{recipe.name.lower()}"

        for candidate in list(nutrition_recipes) + list(semantic_recipes):
            key = _identity(candidate)
            if key in seen:
                continue
            merged.append(candidate)
            seen.add(key)
            if len(merged) >= limit:
                break
        return merged

    def _generate_insights(
        self,
        request: DeepSearchRequest,
        semantic_hits: Sequence[RankedDocument],
        recipes: Sequence[DeepSearchRecipeIdea],
    ) -> List[str]:
        insights: List[str] = []
        categories = Counter(
            (hit.document.metadata or {}).get("category")
            for hit in semantic_hits
            if (hit.document.metadata or {}).get("category")
        )
        if categories:
            top_categories = ", ".join(name for name, _ in categories.most_common(3))
            insights.append(f"Frequently matched categories: {top_categories}.")

        if request.dietary_tags:
            tags = ", ".join(request.dietary_tags)
            insights.append(f"Dietary focus: {tags}.")

        hero_counter = Counter(
            ingredient
            for recipe in recipes
            for ingredient in recipe.hero_ingredients
            if ingredient
        )
        if hero_counter:
            heroes = ", ".join(name for name, _ in hero_counter.most_common(4))
            insights.append(f"Hero ingredients to explore: {heroes}.")

        if not insights:
            insights.append(
                "Leverage local branded foods to prototype formulations before calling the remote agent."
            )
        return insights

    # ------------------------------------------------------------------
    # Nutrition helper

    def _infer_nutrition_request(
        self,
        request: DeepSearchRequest,
    ) -> Optional[NutritionVectorRequest]:
        llm_request = self._infer_nutrition_with_openai(request)
        if llm_request is not None:
            return llm_request
        return self._infer_nutrition_rule_based(request)

    def _augment_semantic_query(
        self,
        request: DeepSearchRequest,
    ) -> Optional[str]:
        if not self._openai:
            return None
        schema = self._semantic_query_schema()
        tags = ", ".join(request.dietary_tags) if request.dietary_tags else "none"
        instructions = (
            "You rewrite culinary R&D briefs into lexical search strings. "
            "Vector documents contain `name`, `category`, and `ingredients` concatenated, "
            "lower-cased, and stripped of punctuation. Return 5-15 space-separated keywords "
            "(no punctuation) that best describe desired products, categories, and hero ingredients."
        )
        try:
            response = self._openai.responses.create(
                model=self._semantic_augmentation_model,
                input=(
                    f"Original query: {request.query}\n"
                    f"Locale: {request.locale}\n"
                    f"Dietary tags: {tags}\n"
                    "Respond with JSON following the schema."
                ),
                instructions=instructions,
                response_format=schema,
            )
            payload = self._collect_openai_text(response)
            if not payload:
                return None
            data = json.loads(payload)
            query_text = str(data.get("query", "")).strip()
            return query_text or None
        except Exception as exc:  # pragma: no cover - best-effort fallback
            LOGGER.warning("LLM semantic augmentation failed: %s", exc)
            return None

    def _infer_nutrition_with_openai(
        self,
        request: DeepSearchRequest,
    ) -> Optional[NutritionVectorRequest]:
        if not self._openai:
            return None
        schema = self._nutrition_schema()
        prompt = (
            "You convert culinary briefs into quantitative nutrition targets. "
            "Return only JSON describing grams or kcal per 100g for each supported nutrient. "
            "If the user leaves a nutrient unspecified, output 0 for that field."
        )
        tags = ", ".join(request.dietary_tags) if request.dietary_tags else "none"
        try:
            response = self._openai.responses.create(
                model=self._nutrition_inference_model,
                input=(
                    f"Query: {request.query}\n"
                    f"Locale: {request.locale}\n"
                    f"Dietary tags: {tags}\n"
                    "Return only valid JSON that matches the schema."
                ),
                instructions=prompt,
                response_format=schema,
            )
            payload = self._collect_openai_text(response)
            if not payload:
                return None
            data = json.loads(payload)
            return NutritionVectorRequest(**data)
        except Exception as exc:  # pragma: no cover - best-effort fallback
            LOGGER.warning("LLM nutrition inference failed: %s", exc)
            return None

    def _infer_nutrition_rule_based(
        self,
        request: DeepSearchRequest,
    ) -> Optional[NutritionVectorRequest]:
        keyword_map = {
            "high-protein": {"protein_g_per_100g": 50.0},
            "protein": {"protein_g_per_100g": 45.0},
            "low-carb": {"carbohydrate_g_per_100g": 20.0},
            "low-sugar": {"carbohydrate_g_per_100g": 25.0},
            "high-fiber": {"fiber_g_per_100g": 12.0},
            "low-fat": {"fat_g_per_100g": 8.0},
            "low-calorie": {"energy_kcal_per_100g": 150.0},
        }
        tokens = {tag.lower() for tag in request.dietary_tags}
        query_text = request.query.lower()
        hints: dict[str, float] = {}

        def apply(values: dict[str, float]) -> None:
            for key, value in values.items():
                hints[key] = max(hints.get(key, 0.0), value)

        for token in tokens:
            if token in keyword_map:
                apply(keyword_map[token])
        for keyword, values in keyword_map.items():
            if keyword in query_text:
                apply(values)

        if not hints:
            return None
        return NutritionVectorRequest(**hints)

    def _nutrition_schema(self) -> Dict[str, Any]:
        return {
            "type": "json_schema",
            "json_schema": {
                "name": "nutrition_targets",
                "schema": {
                    "type": "object",
                    "properties": {
                        "protein_g_per_100g": {"type": "number", "minimum": 0},
                        "fat_g_per_100g": {"type": "number", "minimum": 0},
                        "carbohydrate_g_per_100g": {"type": "number", "minimum": 0},
                        "fiber_g_per_100g": {"type": "number", "minimum": 0},
                        "energy_kcal_per_100g": {"type": "number", "minimum": 0},
                        "calcium_mg_per_100g": {"type": "number", "minimum": 0},
                        "iron_mg_per_100g": {"type": "number", "minimum": 0},
                        "vitamin_a_iu_per_100g": {"type": "number", "minimum": 0},
                        "vitamin_c_mg_per_100g": {"type": "number", "minimum": 0},
                    },
                },
            },
        }

    def _semantic_query_schema(self) -> Dict[str, Any]:
        return {
            "type": "json_schema",
            "json_schema": {
                "name": "semantic_query",
                "schema": {
                    "type": "object",
                    "required": ["query"],
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Space-separated keywords with no punctuation",
                        }
                    },
                },
            },
        }

    @staticmethod
    def _collect_openai_text(response: Any) -> str:
        def _as_dict(obj: Any) -> Dict[str, Any]:
            if isinstance(obj, dict):
                return obj
            if hasattr(obj, "model_dump"):
                return obj.model_dump()
            return getattr(obj, "__dict__", {})

        chunks: List[str] = []
        if hasattr(response, "output"):
            for item in response.output:
                data = _as_dict(item)
                item_type = data.get("type")
                if item_type == "output_text":
                    chunks.append(data.get("text", ""))
                elif item_type == "message":
                    for content in data.get("content", []):
                        content_dict = _as_dict(content)
                        if content_dict.get("type") == "output_text":
                            chunks.append(content_dict.get("text", ""))
            if chunks:
                return "".join(chunks)
        if hasattr(response, "output_text") and response.output_text:
            return response.output_text
        LOGGER.warning("OpenAI nutrition response contained no text: %s", response)
        return ""

    # ------------------------------------------------------------------
    # Formatting helpers

    @staticmethod
    def _parse_ingredients(raw: Optional[str]) -> List[str]:
        if not raw:
            return []
        return [chunk.strip() for chunk in raw.split(",") if chunk.strip()]

    @staticmethod
    def _build_description(name: str, category: str, query: str) -> str:
        return f"{name} ({category}) surfaces as a good match for '{query}'."

    @staticmethod
    def _normalize_score(score: Optional[float]) -> float:
        try:
            return max(0.0, min(1.0, float(score or 0.0)))
        except (TypeError, ValueError):
            return 0.0

    @staticmethod
    def _build_functional_roles(
        category: str,
        dietary_tags: Sequence[str],
    ) -> List[str]:
        roles: List[str] = []
        if category:
            roles.append(category.title())
        for tag in dietary_tags:
            roles.append(f"Supports {tag}")
        return roles

    @staticmethod
    def _build_nutritional_highlights(ingredients: Sequence[str]) -> List[str]:
        if not ingredients:
            return []
        top = ", ".join(ingredients[:3])
        return [f"Notable ingredients: {top}"]

    @staticmethod
    def _build_sourcing_notes(metadata: dict) -> Optional[str]:
        fdc_id = metadata.get("fdc_id")
        category = metadata.get("category")
        if not (fdc_id or category):
            return None
        parts: List[str] = []
        if category:
            parts.append(f"Category: {category}")
        if fdc_id:
            parts.append(f"FDC ID: {fdc_id}")
        return " | ".join(parts)

    @staticmethod
    def _build_source(metadata: dict) -> Optional[DeepSearchSource]:
        fdc_id = metadata.get("fdc_id")
        if not fdc_id:
            return None
        title = metadata.get("name") or "USDA Branded Food"
        url = f"https://fdc.nal.usda.gov/fdc-app.html#/food-details/{fdc_id}"  # type: ignore[arg-type]
        try:
            return DeepSearchSource(title=title, url=url)
        except Exception:
            return None

    @staticmethod
    def _build_recipe_summary(category: str, ingredients: Sequence[str]) -> str:
        if ingredients:
            highlight = ", ".join(ingredients[:3])
            return f"{category.title()} concept featuring {highlight}."
        return f"{category.title()} concept derived from branded food metadata."


__all__ = ["LocalDeepSearch"]
