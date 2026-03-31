"""Application settings singleton backed by the project .env file."""

from __future__ import annotations

import os
from functools import lru_cache

from langchain_openai import ChatOpenAI
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.core.constants import PROJECT_ROOT

_DEFAULT_MODEL = "gpt-4.1-mini"

# Maps Settings field name → OS environment variable name.
_ENV_VAR_MAP: dict[str, str] = {
    "openai_api_key": "OPENAI_API_KEY",
}


class Settings(BaseSettings):
    """Reads environment variables (and the project .env file) at startup."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: str = ""


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached Settings instance and publish values to ``os.environ``.

    Values are written with ``os.environ.setdefault`` so that variables already
    present in the process environment (e.g. set by CI) are never overwritten.
    """
    settings = Settings()
    for field, env_var in _ENV_VAR_MAP.items():
        if value := getattr(settings, field, ""):
            os.environ.setdefault(env_var, value)
    return settings


def default_llm(*, model: str = _DEFAULT_MODEL, temperature: float = 0) -> ChatOpenAI:
    """Create a ``ChatOpenAI`` instance using the project settings API key."""
    return ChatOpenAI(
        model=model,
        temperature=temperature,
        api_key=get_settings().openai_api_key,
    )
