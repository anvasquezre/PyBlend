"""High-level interface for enriched deep research using OpenAI + LiteLLM."""

from __future__ import annotations

import json
import time
from typing import (
    Any,
    Dict,
    List,
    Literal,
    Optional,
    Protocol,
    Sequence,
    runtime_checkable,
)

from openai import OpenAI

from src.logger.logger import get_logger
from src.models.deepsearch import DeepSearchRequest, DeepSearchResponse

LOGGER = get_logger(__name__)

PLANNER_INSTRUCTIONS = """\
You will be given a research task by a user. Your job is to produce a set of
instructions for a researcher that will complete the task. Do NOT complete the
task yourself, just provide instructions on how to complete it.

GUIDELINES:
1. **Maximize Specificity and Detail**
- Include all known user preferences and explicitly list key attributes or
  dimensions to consider.
- It is of utmost importance that all details from the user are included in
  the instructions.

2. **Fill in Unstated But Necessary Dimensions as Open-Ended**
- If certain attributes are essential for a meaningful output but the user
  has not provided them, explicitly state that they are open-ended or default
  to no specific constraint.

3. **Avoid Unwarranted Assumptions**
- If the user has not provided a particular detail, do not invent one.
- Instead, state the lack of specification and guide the researcher to treat
  it as flexible or accept all possible options.

4. **Use the First Person**
- Phrase the request from the perspective of the user.

5. **Tables**
- If you determine that including a table will help illustrate, organize, or
  enhance the information in the research output, you must explicitly request
  that the researcher provide them.

6. **Headers and Formatting**
- You should include the expected output format in the prompt.

7. **Language**
- If the user input is in a language other than English, tell the researcher
  to respond in this language, unless the user query explicitly asks for the
  response in a different language.

8. **Sources**
- If specific sources should be prioritized, specify them in the prompt.
- Prioritize official or primary sources whenever possible.
"""


@runtime_checkable
class LiteLLMClient(Protocol):
    """Subset of LiteLLM surface leveraged by the DeepSearch service."""

    def completion(
        self,
        *,
        model: str,
        messages: Sequence[Dict[str, Any]],
        **kwargs: Any,
    ) -> Any:  # pragma: no cover - protocol definition
        """Match litellm.completion signature."""


class DeepSearchError(RuntimeError):
    """Raised when deep search requests fail."""


class DeepSearch:
    """Three-stage research pipeline using OpenAI responses API + LiteLLM."""

    def __init__(
        self,
        llm_client: LiteLLMClient,
        openai_client: Optional[OpenAI] = None,
        planning_model: str = "gpt-4.1",
        deep_research_model: str = "o4-mini-deep-research",
        formatter_model: str = "gpt-4.1-mini",
        use_background: bool = True,
        poll_interval_s: float = 5.0,
        background_timeout_s: float = 60*30,  # 30 minutes
        vector_store_ids: Optional[List[str]] = None,
        enable_code_interpreter: bool = False,
        max_tool_calls: int = 5,
        reasoning_effort: Literal["low", "medium", "high"] = "low",
    ) -> None:
        if not hasattr(llm_client, "completion"):
            raise ValueError("llm_client must expose a completion() method")
        self._litellm = llm_client
        self._planner_model = planning_model
        self._deep_model = deep_research_model
        self._formatter_model = formatter_model
        self._openai = openai_client or OpenAI()
        self._use_background = use_background
        self._poll_interval = poll_interval_s
        self._background_timeout = background_timeout_s
        self._vector_store_ids = vector_store_ids or []
        self._enable_code_interpreter = enable_code_interpreter
        self._max_tool_calls = max(1, max_tool_calls)
        self._reasoning_effort = reasoning_effort

    # ------------------------------------------------------------------
    # Public API

    def search(self, request: DeepSearchRequest) -> DeepSearchResponse:
        """Full pipeline: plan -> deep research -> formatter schema."""

        LOGGER.info(
            "DeepSearch pipeline started (query='%s', locale=%s, tags=%s)",
            request.query,
            request.locale,
            ",".join(request.dietary_tags) if request.dietary_tags else "none",
        )
        plan_text = self._build_research_plan(request)
        research_text = self._run_deep_research(plan_text, request)
        payload = self._format_structured_response(plan_text, research_text, request)
        response = DeepSearchResponse.model_validate(payload)
        LOGGER.info(
            "DeepSearch pipeline finished successfully (ingredients=%d, recipes=%d)",
            len(response.ingredients),
            len(response.recipes),
        )
        return response

    # ------------------------------------------------------------------
    # Stage 1: Planning with GPT-4.1

    def _build_research_plan(self, request: DeepSearchRequest) -> str:
        tags = ", ".join(request.dietary_tags) if request.dietary_tags else "none"
        planner_input = (
            "Create researcher instructions for the following culinary R&D brief.\n"
            f"User query: {request.query}\n"
            f"Locale: {request.locale}\n"
            f"Dietary tags: {tags}\n"
            "Deliverable: ingredient discovery + similar recipes + insights with citations."
        )

        LOGGER.debug("Submitting planning prompt to %s", self._planner_model)
        response = self._openai.responses.create(
            model=self._planner_model,
            input=planner_input,
            instructions=PLANNER_INSTRUCTIONS,
            # reasoning={"effort": self._reasoning_effort},
        )
        plan = self._collect_openai_text(response)
        if not plan:
            raise DeepSearchError("Planner model returned empty content")
        LOGGER.debug("Received planning instructions (%d chars)", len(plan))
        return plan

    # ------------------------------------------------------------------
    # Stage 2: Deep research via OpenAI Responses API

    def _run_deep_research(self, plan_text: str, request: DeepSearchRequest) -> str:
        research_prompt = (
            "Follow these instructions to execute culinary deep research.\n"
            f"Instructions:\n{plan_text}\n\n"
            f"Original query: {request.query}\n"
            f"Locale: {request.locale}\n"
            f"Dietary tags: {', '.join(request.dietary_tags) if request.dietary_tags else 'none'}\n"
            "Return a fully cited narrative covering feasible ingredients, comparable recipes,"
            " supply considerations, and strategic insights."
        )

        LOGGER.info(
            "Starting deep research with %s (background=%s, tools=%s)",
            self._deep_model,
            self._use_background,
            [tool["type"] for tool in self._build_deep_research_tools()],
        )
        tools = self._build_deep_research_tools()
        response = self._openai.responses.create(
            model=self._deep_model,
            input=research_prompt,
            background=self._use_background,
                tools=tools,
                max_tool_calls=self._max_tool_calls,
            #reasoning={"effort": self._reasoning_effort},
        )
        LOGGER.info(f"Deep research response {response}")
        if response.status != "completed":
            LOGGER.info(
                "Deep research status=%s; waiting for completion (background=%s)",
                response.status,
                self._use_background,
            )
            response = self._wait_for_completion(response.id)
        LOGGER.info("Deep research completed with status=%s", response.status)
        narrative = self._collect_openai_text(response)
        if not narrative:
            raise DeepSearchError("Deep research model returned empty content")
        LOGGER.info("Deep research completed; narrative length=%d chars", len(narrative))
        return narrative

    def _build_deep_research_tools(self) -> List[Dict[str, Any]]:
        tools: List[Dict[str, Any]] = [{"type": "web_search_preview"}]
        if self._vector_store_ids:
            tools.append({"type": "file_search", "vector_store_ids": self._vector_store_ids})
        if self._enable_code_interpreter:
            tools.append({"type": "code_interpreter", "container": {"type": "auto"}})
        return tools

    def _wait_for_completion(self, response_id: str) -> Any:
        deadline = time.time() + self._background_timeout
        while True:
            current = self._openai.responses.retrieve(response_id)
            LOGGER.info("Polled deep research response %s: status=%s", response_id, current.status)
            if current.status == "completed":
                return current
            if current.status in {"failed", "cancelled"}:
                raise DeepSearchError(f"Deep research job {response_id} {current.status}")
            if time.time() >= deadline:
                raise DeepSearchError("Deep research polling timed out")
            time.sleep(self._poll_interval)

    # ------------------------------------------------------------------
    # Stage 3: Structure response via LiteLLM

    def _format_structured_response(
        self,
        plan_text: str,
        research_text: str,
        request: DeepSearchRequest,
    ) -> Dict[str, Any]:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a culinary R&D analyst who converts narrative research"
                    " into a structured JSON summary containing feasible ingredients,"
                    " similar recipes, and key insights with citations."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Original query: {query}\nLocale: {locale}\nDietary tags: {tags}\n"
                    "Research instructions:\n{plan}\n\n"
                    "Research narrative:\n{narrative}\n\n"
                    "Return only JSON that matches the provided schema."
                ).format(
                    query=request.query,
                    locale=request.locale,
                    tags=", ".join(request.dietary_tags) if request.dietary_tags else "none",
                    plan=plan_text,
                    narrative=research_text,
                ),
            },
        ]

        extra_body = {"response_format": self._build_response_schema(request)}

        LOGGER.debug(
            "Formatting structured response with model %s (plan=%d chars, narrative=%d chars)",
            self._formatter_model,
            len(plan_text),
            len(research_text),
        )
        response = self._litellm.completion(
            model=self._formatter_model,
            messages=messages,
            extra_body=extra_body,
        )
        formatted = self._extract_content(response)
        try:
            parsed = json.loads(formatted)
            self._normalize_feasibility_scores(parsed)
            LOGGER.info(
                "Structured formatter produced payload (ingredients=%d, recipes=%d, insights=%d)",
                len(parsed.get("ingredients", [])),
                len(parsed.get("recipes", [])),
                len(parsed.get("insights", [])),
            )
            return parsed
        except json.JSONDecodeError as exc:
            raise DeepSearchError("Formatter model returned invalid JSON") from exc

    # ------------------------------------------------------------------
    # Shared helpers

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
        LOGGER.warning("OpenAI response contained no textual output: %s", response)
        return ""

    def _extract_content(self, response: Any) -> str:
        try:
            choices = response["choices"]
            message = choices[0]["message"]
            content = message["content"]
            if isinstance(content, list):
                return "".join(segment.get("text", "") for segment in content)
            return content
        except (KeyError, IndexError, TypeError) as exc:
            raise DeepSearchError("Unexpected LiteLLM response format") from exc

    def _build_response_schema(self, request: DeepSearchRequest) -> Dict[str, Any]:
        return {
            "type": "json_schema",
            "json_schema": {
                "name": "deepsearch_payload",
                "schema": {
                    "type": "object",
                    "required": ["query", "ingredients", "recipes", "insights"],
                    "properties": {
                        "query": {"type": "string"},
                        "ingredients": {
                            "type": "array",
                            "maxItems": request.max_ingredients,
                            "items": self._ingredient_schema(),
                        },
                        "recipes": {
                            "type": "array",
                            "maxItems": request.max_recipes,
                            "items": self._recipe_schema(),
                        },
                        "insights": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                    },
                },
            },
        }

    @staticmethod
    def _ingredient_schema() -> Dict[str, Any]:
        source_schema = {
            "type": "object",
            "required": ["title", "url"],
            "properties": {
                "title": {"type": "string"},
                "url": {"type": "string"},
                "publisher": {"type": "string"},
            },
        }
        return {
            "type": "object",
            "required": ["name", "description", "feasibility_score"],
            "properties": {
                "name": {"type": "string"},
                "description": {"type": "string"},
                "feasibility_score": {
                    "type": "number",
                    "minimum": 0,
                    "maximum": 1,
                },
                "functional_roles": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "nutritional_highlights": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "sourcing_notes": {"type": "string"},
                "primary_source": source_schema,
            },
        }

    @staticmethod
    def _recipe_schema() -> Dict[str, Any]:
        source_schema = {
            "type": "object",
            "required": ["title", "url"],
            "properties": {
                "title": {"type": "string"},
                "url": {"type": "string"},
                "publisher": {"type": "string"},
            },
        }
        return {
            "type": "object",
            "required": ["name", "summary", "similarity_reason"],
            "properties": {
                "name": {"type": "string"},
                "summary": {"type": "string"},
                "similarity_reason": {"type": "string"},
                "hero_ingredients": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "source": source_schema,
            },
        }

    @staticmethod
    def _normalize_feasibility_scores(payload: Dict[str, Any]) -> None:
        ingredients = payload.get("ingredients")
        if not isinstance(ingredients, list):
            return
        for entry in ingredients:
            if not isinstance(entry, dict):
                continue
            score = entry.get("feasibility_score")
            if isinstance(score, (int, float)) and score > 1:
                entry["feasibility_score"] = min(1.0, max(0.0, float(score) / 10.0))








