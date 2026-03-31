"""Hybrid query helpers for branded food vector databases."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Union

from langchain_chroma import Chroma
from langchain_core.documents import Document
from pydantic import BaseModel, ConfigDict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

from src.logger.logger import get_logger
from src.repositories.embeddings import NutritionVectorRequest
from src.repositories.vector_databases import ARTIFACTS, VectorStoreArtifacts

LOGGER = get_logger(__name__)


class RankedDocument(BaseModel):
    """Container for ranked results returned by the query service."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    document: Document
    rerank_score: float
    semantic_score: Optional[float] = None


class BrandedFoodQueryService:
    """High-level query orchestrator supporting hybrid semantic + nutrition search."""

    def __init__(
        self,
        *,
        semantic_store: Optional[Chroma] = None,
        tfidf_vectorizer: Optional[TfidfVectorizer] = None,
        nutrition_store: Optional[Chroma] = None,
        nutrition_scaler: Optional[StandardScaler] = None,
    ) -> None:
        self._semantic_store = semantic_store
        self._tfidf_vectorizer = tfidf_vectorizer
        self._nutrition_store = nutrition_store
        self._nutrition_scaler = nutrition_scaler

        if (semantic_store or nutrition_store) and tfidf_vectorizer is None:
            raise ValueError("tfidf_vectorizer is required for hybrid reranking")
        if nutrition_store and nutrition_scaler is None:
            raise ValueError("nutrition_scaler is required when nutrition_store is provided")

    # ------------------------------------------------------------------
    # Public API

    def hybrid_semantic_search(
        self,
        query: str,
        *,
        semantic_k: int = 100,
        final_k: int = 20,
    ) -> List[RankedDocument]:
        """Run semantic search then re-rank with TF-IDF similarity."""

        self._require_semantic_support()
        docs_with_scores = self._semantic_store.similarity_search_with_relevance_scores(
            query,
            k=semantic_k,
        )
        if not docs_with_scores:
            return []

        documents, semantic_scores = zip(*docs_with_scores)
        rerank_scores, ranked_indices = self._rerank_with_tfidf(
            texts=[doc.page_content or "" for doc in documents],
            query_text=query,
        )
        return self._build_ranked_documents(
            documents=list(documents),
            rerank_scores=rerank_scores,
            ranked_indices=ranked_indices,
            final_k=final_k,
            semantic_scores=list(semantic_scores),
        )

    def hybrid_nutrition_search(
        self,
        nutrition_query: Union[NutritionVectorRequest, Dict[str, float]],
        *,
        text_query: str,
        nutrition_k: int = 100,
        final_k: int = 20,
    ) -> List[RankedDocument]:
        """Run nutrition vector search then re-rank results with TF-IDF text similarity."""

        self._require_nutrition_support()
        request = self._normalize_nutrition_request(nutrition_query)
        query_vector = request.to_vector(self._nutrition_scaler)
        nutrition_docs = self._nutrition_store.similarity_search_by_vector(
            query_vector,
            k=nutrition_k,
        )
        if not nutrition_docs:
            return []

        rerank_texts = [doc.page_content or "" for doc in nutrition_docs]
        rerank_scores, ranked_indices = self._rerank_with_tfidf(
            texts=rerank_texts,
            query_text=text_query,
        )
        return self._build_ranked_documents(
            documents=nutrition_docs,
            rerank_scores=rerank_scores,
            ranked_indices=ranked_indices,
            final_k=final_k,
        )

    # ------------------------------------------------------------------
    # Internal helpers

    def _require_semantic_support(self) -> None:
        if not self._semantic_store:
            raise ValueError("semantic_store must be provided for semantic queries")
        if not self._tfidf_vectorizer:
            raise ValueError("tfidf_vectorizer must be provided for reranking")

    def _require_nutrition_support(self) -> None:
        if not self._nutrition_store:
            raise ValueError("nutrition_store must be provided for nutrition queries")
        if not self._nutrition_scaler:
            raise ValueError("nutrition_scaler must be provided for nutrition queries")
        if not self._tfidf_vectorizer:
            raise ValueError("tfidf_vectorizer must be provided for reranking")

    @staticmethod
    def _normalize_nutrition_request(
        query: Union[NutritionVectorRequest, Dict[str, float]]
    ) -> NutritionVectorRequest:
        if isinstance(query, NutritionVectorRequest):
            return query
        if not isinstance(query, dict):
            raise TypeError("nutrition_query must be a NutritionVectorRequest or dict")
        return NutritionVectorRequest(**query)

    def _rerank_with_tfidf(
        self,
        *,
        texts: Sequence[str],
        query_text: str,
    ) -> tuple[List[float], List[int]]:
        if not texts:
            return [], []
        if not self._tfidf_vectorizer:
            raise ValueError("tfidf_vectorizer must be provided for reranking")

        doc_matrix = self._tfidf_vectorizer.transform(texts)
        query_vector = self._tfidf_vectorizer.transform([query_text])
        scores = cosine_similarity(doc_matrix, query_vector).ravel().tolist()
        ranked_indices = sorted(
            range(len(scores)),
            key=scores.__getitem__,
            reverse=True,
        )
        return scores, ranked_indices

    def _build_ranked_documents(
        self,
        *,
        documents: Sequence[Document],
        rerank_scores: Sequence[float],
        ranked_indices: Sequence[int],
        final_k: int,
        semantic_scores: Optional[Sequence[float]] = None,
    ) -> List[RankedDocument]:
        results: List[RankedDocument] = []
        for idx in ranked_indices[:final_k]:
            if idx >= len(documents):
                continue
            semantic_score = None
            if semantic_scores and idx < len(semantic_scores):
                semantic_score = semantic_scores[idx]
            results.append(
                RankedDocument(
                    document=documents[idx],
                    rerank_score=rerank_scores[idx],
                    semantic_score=semantic_score,
                )
            )
        return results
    
    def rerank_hits(self,hits: List[Document], query: str) -> List[RankedDocument]:
        """Standalone TF-IDF reranking for a list of documents."""
        if not hits:
            return []
        if not self._tfidf_vectorizer:
            raise ValueError("tfidf_vectorizer must be provided for reranking")

        texts = [hit.page_content or "" for hit in hits]
        rerank_scores, ranked_indices = self._rerank_with_tfidf(
            texts=texts,
            query_text=query,
        )
        return self._build_ranked_documents(
            documents=hits,
            rerank_scores=rerank_scores,
            ranked_indices=ranked_indices,
            final_k=len(hits),
        )
    
    @classmethod
    def from_artifacts(cls, artifacts: VectorStoreArtifacts = ARTIFACTS) -> BrandedFoodQueryService:
        """Factory method to create a query service instance from pre-built artifacts."""
        return cls(
            semantic_store=artifacts.granite_index,
            tfidf_vectorizer=artifacts.tfidf_vectorizer,
            nutrition_store=artifacts.nutrition_index,
            nutrition_scaler=artifacts.nutrition_scaler,
        )

__all__ = ["RankedDocument", "BrandedFoodQueryService"]
