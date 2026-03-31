"""Embedding helpers for branded food vector stores."""

from __future__ import annotations

import json
from typing import List, Optional

import nltk
from langchain_core.embeddings import Embeddings
from nltk.stem import WordNetLemmatizer
from pydantic import BaseModel, Field, ValidationError
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

_WORDNET_READY = False


def _ensure_wordnet() -> None:
    global _WORDNET_READY
    if _WORDNET_READY:
        return
    try:
        nltk.data.find("corpora/wordnet")
    except LookupError:
        nltk.download("wordnet")
    _WORDNET_READY = True


class NutritionVectorRequest(BaseModel):
    """Validated payload describing a nutrition query vector."""

    protein_g_per_100g: float = Field(default=0.0, ge=0)
    fat_g_per_100g: float = Field(default=0.0, ge=0)
    carbohydrate_g_per_100g: float = Field(default=0.0, ge=0)
    fiber_g_per_100g: float = Field(default=0.0, ge=0)
    energy_kcal_per_100g: float = Field(default=0.0, ge=0)
    calcium_mg_per_100g: float = Field(default=0.0, ge=0)
    iron_mg_per_100g: float = Field(default=0.0, ge=0)
    vitamin_a_iu_per_100g: float = Field(default=0.0, ge=0)
    vitamin_c_mg_per_100g: float = Field(default=0.0, ge=0)

    def to_vector(self, scaler: Optional[StandardScaler] = None) -> List[float]:
        vector = [
            self.protein_g_per_100g,
            self.fat_g_per_100g,
            self.carbohydrate_g_per_100g,
            self.fiber_g_per_100g,
            self.energy_kcal_per_100g,
            self.calcium_mg_per_100g,
            self.iron_mg_per_100g,
            self.vitamin_a_iu_per_100g,
            self.vitamin_c_mg_per_100g,
        ]
        if scaler is None:
            return vector
        return scaler.transform([vector])[0].tolist()


class NutritionEmbeddings(Embeddings):
    """Embedding class that expects JSON payloads describing nutrition vectors."""

    def __init__(self, scaler: Optional[StandardScaler] = None) -> None:
        self.scaler = scaler

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._payload_to_vector(text) for text in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._payload_to_vector(text)

    def _payload_to_vector(self, payload: str) -> List[float]:
        try:
            data = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise ValueError("Nutrition payloads must be valid JSON strings") from exc
        try:
            request = NutritionVectorRequest(**data)
        except ValidationError as exc:
            raise ValueError(f"Invalid nutrition payload: {exc}") from exc
        return request.to_vector(self.scaler)


class TfidfEmbeddings(Embeddings):
    """Wrapper around a fitted TfidfVectorizer with lightweight normalization."""

    def __init__(self, vectorizer: TfidfVectorizer) -> None:
        _ensure_wordnet()
        self.vectorizer = vectorizer
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(vectorizer.get_stop_words() or [])

    def _normalize_text(self, text: str) -> str:
        if not isinstance(text, str):
            text = str(text)
        tokens = text.split()
        filtered = [token for token in tokens if token.lower() not in self.stop_words]
        lemmatized = [self.lemmatizer.lemmatize(token) for token in filtered]
        return " ".join(lemmatized)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        normalized_texts = [self._normalize_text(text) for text in texts]
        matrix = self.vectorizer.transform(normalized_texts)
        return matrix.toarray().tolist()

    def embed_query(self, text: str) -> List[float]:
        normalized = self._normalize_text(text)
        return self.vectorizer.transform([normalized]).toarray()[0].tolist()


__all__ = [
    "NutritionVectorRequest",
    "NutritionEmbeddings",
    "TfidfEmbeddings",
]
