"""Vector database builders for USDA branded foods."""

from __future__ import annotations

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional, Sequence

import joblib
import pandas as pd
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from pydantic import BaseModel, ConfigDict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from src.core.constants import PROJECT_ROOT
from src.logger.logger import get_logger
from src.repositories.embeddings import (
    NutritionEmbeddings,
    NutritionVectorRequest,
    TfidfEmbeddings,
)

LOGGER = get_logger(__name__)

DEFAULT_SEARCH_COLUMNS: Sequence[str] = ("name", "category", "ingredients")
DEFAULT_NUTRITION_COLUMNS: Sequence[str] = (
    "protein_g_per_100g",
    "fat_g_per_100g",
    "carbohydrate_g_per_100g",
    "fiber_g_per_100g",
    "energy_kcal_per_100g",
    "calcium_mg_per_100g",
    "iron_mg_per_100g",
    "vitamin_a_iu_per_100g",
    "vitamin_c_mg_per_100g",
)
DEFAULT_BATCH_SIZE = 5_000
DEFAULT_GRANITE_MODEL = "ibm-granite/granite-embedding-small-english-r2"
DEFAULT_GRANITE_COLLECTION = "branded_foods_granite"
DEFAULT_TFIDF_COLLECTION = "branded_foods_tfidf"
DEFAULT_NUTRITION_COLLECTION = "branded_foods_nutrition"
DEFAULT_PERSIST_ROOT = PROJECT_ROOT / "data" / "chroma_artifacts"


def _ensure_column_list(columns: Sequence[str]) -> List[str]:
    """Return a defensive list copy to satisfy pandas column selection."""

    return columns if isinstance(columns, list) else list(columns)


class VectorStoreArtifacts(BaseModel):
    """Container for the vector store instances and fitted helpers."""
    model_config = ConfigDict(arbitrary_types_allowed=True)
    documents: List[Document]
    granite_index: Optional[Chroma] = None
    tfidf_index: Optional[Chroma] = None
    nutrition_index: Optional[Chroma] = None
    tfidf_vectorizer: Optional[TfidfVectorizer] = None
    nutrition_scaler: Optional[StandardScaler] = None


def pre_process_text(text: Optional[str]) -> str:
    """Basic text cleanup for lexical search."""

    if not text:
        return ""
    cleaned = "".join(char for char in text if char.isalnum() or char.isspace())
    return cleaned.lower().strip()


def create_search_index(
    df: pd.DataFrame,
    columns: Sequence[str] = DEFAULT_SEARCH_COLUMNS,
) -> pd.DataFrame:
    """Attach a "search_index" column by concatenating the desired columns."""

    column_list = _ensure_column_list(columns)
    missing = [col for col in column_list if col not in df.columns]
    if missing:
        raise ValueError(f"DataFrame is missing required columns: {missing}")
    df_index = df.copy()
    df_index["search_index"] = (
        df_index[column_list]
        .fillna("")
        .astype(str)
        .agg(" ".join, axis=1)
        .apply(pre_process_text)
    )
    return df_index


def dataframe_to_documents(df: pd.DataFrame) -> List[Document]:
    """Convert a standardized dataframe into LangChain documents."""

    documents: List[Document] = []
    for row in df.itertuples(index=False):
        ingredients = getattr(row, "ingredients", None)
        if pd.isna(ingredients):
            ingredients = None
        metadata = {
            "fdc_id": getattr(row, "id", None),
            "name": getattr(row, "name", None),
            "category": getattr(row, "category", None),
            "ingredients": ingredients,
        }
        documents.append(
            Document(
                page_content=str(getattr(row, "search_index", "")),
                metadata=metadata,
            )
        )
    LOGGER.info("Prepared %d documents for indexing", len(documents))
    return documents


def _prepare_directory(path: str | Path, recreate: bool) -> Path:
    directory = Path(path)
    if recreate and directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _has_existing_chroma(path: Path) -> bool:
    return path.exists() and (path / "chroma.sqlite3").exists()


def _assert_existing_store(path: Path, label: str) -> None:
    """Raise if the expected persisted Chroma store is missing."""

    if not _has_existing_chroma(path):
        raise FileNotFoundError(
            f"No existing {label} vector store found in {path}. Build the indexes first."
        )


def add_documents_in_batches(
    store: Chroma,
    docs: Sequence[Document],
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_workers: int = 1,
    ids: Optional[Sequence[str]] = None,
) -> None:
    """Persist documents in bounded batches to keep memory predictable."""

    if not docs:
        return

    def worker(batch_docs: Sequence[Document], batch_ids: Optional[Sequence[str]]) -> None:
        if batch_ids:
            store.add_documents(batch_docs, ids=list(batch_ids))
        else:
            store.add_documents(batch_docs)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = []
        for start in range(0, len(docs), batch_size):
            batch_docs = docs[start : start + batch_size]
            batch_ids = ids[start : start + batch_size] if ids else None
            futures.append(executor.submit(worker, batch_docs, batch_ids))
        for future in futures:
            future.result()


def build_granite_vector_store(
    documents: Sequence[Document],
    *,
    persist_directory: str | Path,
    collection_name: str = DEFAULT_GRANITE_COLLECTION,
    model_name: str = DEFAULT_GRANITE_MODEL,
    model_kwargs: Optional[dict] = None,
    encode_kwargs: Optional[dict] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_workers: int = 1,
    recreate: bool = False,
) -> Chroma:
    """Create a Chroma collection backed by Granite embeddings."""
    persist_dir_path = Path(persist_directory)
    store_exists = not recreate and _has_existing_chroma(persist_dir_path)
    persist_dir = _prepare_directory(persist_dir_path, recreate)
    embeddings = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs=model_kwargs or {"device": "cpu"},
        encode_kwargs=encode_kwargs or {"normalize_embeddings": True},
    )
    store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
    )
    if store_exists and store._collection.count() > 0:
        LOGGER.info(
            "Reusing existing Granite vector store '%s' in %s (count=%d)",
            collection_name,
            persist_dir,
            store._collection.count(),
        )
        return store
    add_documents_in_batches(store, list(documents), batch_size=batch_size, max_workers=max_workers)
    LOGGER.info(
        "Granite vector store '%s' persisted in %s (count=%d)",
        collection_name,
        persist_dir,
        store._collection.count(),
    )
    return store


def build_tfidf_vector_store(
    documents: Sequence[Document],
    *,
    persist_directory: str | Path,
    collection_name: str = DEFAULT_TFIDF_COLLECTION,
    vectorizer: Optional[TfidfVectorizer] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_workers: int = 1,
    recreate: bool = False,
    max_features: int = 4_096,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 2,
) -> tuple[Chroma, TfidfVectorizer, TfidfEmbeddings]:
    """Create a TF-IDF backed Chroma store using textual metadata."""
    persist_dir_path = Path(persist_directory)
    store_exists = not recreate and _has_existing_chroma(persist_dir_path)
    persist_dir = _prepare_directory(persist_dir_path, recreate)
    vectorizer_path = persist_dir / "tfidf_vectorizer.joblib"
    docs_list = list(documents)

    if vectorizer is None:
        if store_exists and vectorizer_path.exists():
            vectorizer = joblib.load(vectorizer_path)
        elif store_exists and not vectorizer_path.exists():
            raise ValueError(
                "Existing TF-IDF vector store detected but no persisted vectorizer was found. "
                "Rebuild with recreate=True or supply vectorizer manually."
            )
        else:
            vectorizer = TfidfVectorizer(
                max_features=max_features,
                ngram_range=ngram_range,
                min_df=min_df,
                stop_words="english",
                analyzer="word",
            )
            vectorizer.fit([doc.page_content for doc in docs_list])
            joblib.dump(vectorizer, vectorizer_path)

    tfidf_embeddings = TfidfEmbeddings(vectorizer)
    store = Chroma(
        collection_name=collection_name,
        embedding_function=tfidf_embeddings,
        persist_directory=str(persist_dir),
    )

    if store_exists and store._collection.count() > 0:
        LOGGER.info(
            "Reusing existing TF-IDF vector store '%s' in %s (count=%d)",
            collection_name,
            persist_dir,
            store._collection.count(),
        )
        return store, vectorizer, tfidf_embeddings

    joblib.dump(vectorizer, vectorizer_path)

    doc_ids = _extract_document_ids(docs_list)
    add_documents_in_batches(
        store,
        docs_list,
        batch_size=batch_size,
        max_workers=max_workers,
        ids=doc_ids,
    )
    LOGGER.info(
        "TF-IDF vector store '%s' persisted in %s (count=%d)",
        collection_name,
        persist_dir,
        store._collection.count(),
    )
    return store, vectorizer, tfidf_embeddings


def _extract_document_ids(documents: Sequence[Document]) -> List[str]:
    ids: List[str] = []
    for idx, doc in enumerate(documents):
        fdc_id = doc.metadata.get("fdc_id") if doc.metadata else None
        ids.append(str(fdc_id) if fdc_id is not None else f"doc_{idx}")
    return ids


def build_nutrition_vector_store(
    df: pd.DataFrame,
    *,
    persist_directory: str | Path,
    collection_name: str = DEFAULT_NUTRITION_COLLECTION,
    nutrition_columns: Sequence[str] = DEFAULT_NUTRITION_COLUMNS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_workers: int = 1,
    recreate: bool = False,
    scaler: Optional[StandardScaler] = None,
) -> tuple[Chroma, StandardScaler, NutritionEmbeddings]:
    """Create a numerical nutrition vector store for precise macro queries."""
    persist_dir_path = Path(persist_directory)
    store_exists = not recreate and _has_existing_chroma(persist_dir_path)
    persist_dir = _prepare_directory(persist_dir_path, recreate)
    scaler_path = persist_dir / "nutrition_scaler.joblib"
    nutrition_cols = _ensure_column_list(nutrition_columns)
    docs, ids = _build_nutrition_documents(df, nutrition_cols)

    if scaler is None:
        if store_exists and scaler_path.exists():
            scaler = joblib.load(scaler_path)
        elif store_exists and not scaler_path.exists():
            raise ValueError(
                "Existing nutrition vector store detected but no persisted scaler was found. "
                "Rebuild with recreate=True or supply a scaler manually."
            )
        else:
            scaler = StandardScaler()
            features = df[nutrition_cols].fillna(0.0).to_numpy()
            scaler.fit(features)
            joblib.dump(scaler, scaler_path)

    embeddings = NutritionEmbeddings(scaler=scaler)
    store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
    )

    if store_exists and store._collection.count() > 0:
        LOGGER.info(
            "Reusing existing nutrition vector store '%s' in %s (count=%d)",
            collection_name,
            persist_dir,
            store._collection.count(),
        )
        return store, scaler, embeddings

    joblib.dump(scaler, scaler_path)

    add_documents_in_batches(
        store,
        docs,
        batch_size=batch_size,
        max_workers=max_workers,
        ids=ids,
    )
    LOGGER.info(
        "Nutrition vector store '%s' persisted in %s (count=%d)",
        collection_name,
        persist_dir,
        store._collection.count(),
    )
    return store, scaler, embeddings


def _load_granite_vector_store(
    *,
    persist_directory: str | Path,
    collection_name: str = DEFAULT_GRANITE_COLLECTION,
    model_name: str = DEFAULT_GRANITE_MODEL,
    model_kwargs: Optional[dict] = None,
    encode_kwargs: Optional[dict] = None,
) -> Chroma:
    persist_dir_path = Path(persist_directory)
    _assert_existing_store(persist_dir_path, "Granite")
    embeddings = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs=model_kwargs or {"device": "cpu"},
        encode_kwargs=encode_kwargs or {"normalize_embeddings": True},
    )
    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(persist_dir_path),
    )


def _load_tfidf_vector_store(
    *,
    persist_directory: str | Path,
    collection_name: str = DEFAULT_TFIDF_COLLECTION,
) -> tuple[Chroma, TfidfVectorizer, TfidfEmbeddings]:
    persist_dir_path = Path(persist_directory)
    _assert_existing_store(persist_dir_path, "TF-IDF")
    vectorizer_path = persist_dir_path / "tfidf_vectorizer.joblib"
    if not vectorizer_path.exists():
        raise FileNotFoundError(
            f"Persisted TF-IDF vectorizer not found in {vectorizer_path}. Build the index first."
        )
    vectorizer: TfidfVectorizer = joblib.load(vectorizer_path)
    tfidf_embeddings = TfidfEmbeddings(vectorizer)
    store = Chroma(
        collection_name=collection_name,
        embedding_function=tfidf_embeddings,
        persist_directory=str(persist_dir_path),
    )
    return store, vectorizer, tfidf_embeddings


def _load_nutrition_vector_store(
    *,
    persist_directory: str | Path,
    collection_name: str = DEFAULT_NUTRITION_COLLECTION,
) -> tuple[Chroma, StandardScaler, NutritionEmbeddings]:
    persist_dir_path = Path(persist_directory)
    _assert_existing_store(persist_dir_path, "nutrition")
    scaler_path = persist_dir_path / "nutrition_scaler.joblib"
    if not scaler_path.exists():
        raise FileNotFoundError(
            f"Persisted nutrition scaler not found in {scaler_path}. Build the index first."
        )
    scaler: StandardScaler = joblib.load(scaler_path)
    embeddings = NutritionEmbeddings(scaler=scaler)
    store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(persist_dir_path),
    )
    return store, scaler, embeddings


def _build_nutrition_documents(
    df: pd.DataFrame,
    nutrition_columns: Sequence[str],
) -> tuple[List[Document], List[str]]:
    missing = [col for col in nutrition_columns if col not in df.columns]
    if missing:
        raise ValueError(f"DataFrame is missing nutrition columns: {missing}")
    documents: List[Document] = []
    ids: List[str] = []
    for idx, row in enumerate(df.itertuples(index=False)):
        payload = _row_to_payload(row, nutrition_columns)
        payload_json = json.dumps(payload)
        summary = _summarize_payload(row, nutrition_columns)
        metadata = {
            "fdc_id": getattr(row, "id", None),
            "name": getattr(row, "name", None),
            "category": getattr(row, "category", None),
            "nutrition_profile": summary,
        }
        documents.append(Document(page_content=payload_json, metadata=metadata))
        doc_id = getattr(row, "id", None)
        ids.append(f"fdc:{doc_id}" if doc_id is not None else f"row:{idx}")
    return documents, ids


def _row_to_payload(row, columns: Sequence[str]) -> dict[str, float]:
    payload: dict[str, float] = {}
    for column in columns:
        value = getattr(row, column, 0.0)
        if value is None or pd.isna(value):
            value = 0.0
        payload[column] = float(value)
    return payload


def _summarize_payload(row, columns: Sequence[str]) -> str:
    parts = []
    for column in columns:
        value = getattr(row, column, None)
        if value is None or pd.isna(value):
            value = 0.0
        parts.append(f"{column}={value}")
    return " | ".join(parts)


def build_branded_food_vector_databases(
    df: pd.DataFrame,
    *,
    persist_root: str | Path = DEFAULT_PERSIST_ROOT,
    search_columns: Sequence[str] = DEFAULT_SEARCH_COLUMNS,
    nutrition_columns: Sequence[str] = DEFAULT_NUTRITION_COLUMNS,
    granite_subdir: str = "chroma_branded_granite",
    tfidf_subdir: str = "chroma_branded_tfidf",
    nutrition_subdir: str = "chroma_branded_nutrition",
    build_granite: bool = True,
    build_tfidf: bool = True,
    build_nutrition: bool = True,
    recreate: bool = False,
) -> VectorStoreArtifacts:
    """High-level helper to materialize every vector store implementation."""

    persist_root = Path(persist_root)
    persist_root.mkdir(parents=True, exist_ok=True)

    indexed_df = create_search_index(df, columns=search_columns)
    documents = dataframe_to_documents(indexed_df)

    artifacts = VectorStoreArtifacts(documents=documents)

    if build_granite:
        artifacts.granite_index = build_granite_vector_store(
            documents,
            persist_directory=persist_root / granite_subdir,
            recreate=recreate,
        )

    if build_tfidf:
        tfidf_store, vectorizer, _ = build_tfidf_vector_store(
            documents,
            persist_directory=persist_root / tfidf_subdir,
            recreate=recreate,
        )
        artifacts.tfidf_index = tfidf_store
        artifacts.tfidf_vectorizer = vectorizer

    if build_nutrition:
        nutrition_store, scaler, _ = build_nutrition_vector_store(
            df,
            persist_directory=persist_root / nutrition_subdir,
            nutrition_columns=nutrition_columns,
            recreate=recreate,
        )
        artifacts.nutrition_index = nutrition_store
        artifacts.nutrition_scaler = scaler

    return artifacts


def load_branded_food_vector_artifacts(
    *,
    persist_root: str | Path = DEFAULT_PERSIST_ROOT,
    granite_subdir: str = "chroma_branded_granite",
    tfidf_subdir: str = "chroma_branded_tfidf",
    nutrition_subdir: str = "chroma_branded_nutrition",
    load_granite: bool = True,
    load_tfidf: bool = True,
    load_nutrition: bool = True,
    granite_model_name: str = DEFAULT_GRANITE_MODEL,
    granite_model_kwargs: Optional[dict] = None,
    granite_encode_kwargs: Optional[dict] = None,
) -> VectorStoreArtifacts:
    """Load persisted vector store artifacts without re-indexing or documents."""

    persist_root = Path(persist_root)
    artifacts = VectorStoreArtifacts(documents=[])

    if load_granite:
        artifacts.granite_index = _load_granite_vector_store(
            persist_directory=persist_root / granite_subdir,
            collection_name=DEFAULT_GRANITE_COLLECTION,
            model_name=granite_model_name,
            model_kwargs=granite_model_kwargs,
            encode_kwargs=granite_encode_kwargs,
        )

    if load_tfidf:
        tfidf_store, vectorizer, _ = _load_tfidf_vector_store(
            persist_directory=persist_root / tfidf_subdir,
            collection_name=DEFAULT_TFIDF_COLLECTION,
        )
        artifacts.tfidf_index = tfidf_store
        artifacts.tfidf_vectorizer = vectorizer

    if load_nutrition:
        nutrition_store, scaler, _ = _load_nutrition_vector_store(
            persist_directory=persist_root / nutrition_subdir,
            collection_name=DEFAULT_NUTRITION_COLLECTION,
        )
        artifacts.nutrition_index = nutrition_store
        artifacts.nutrition_scaler = scaler

    return artifacts


ARTIFACTS = load_branded_food_vector_artifacts()

__all__ = [
    "VectorStoreArtifacts",
    "NutritionVectorRequest",
    "NutritionEmbeddings",
    "TfidfEmbeddings",
    "create_search_index",
    "dataframe_to_documents",
    "build_granite_vector_store",
    "build_tfidf_vector_store",
    "build_nutrition_vector_store",
    "build_branded_food_vector_databases",
    "load_branded_food_vector_artifacts",
    "ARTIFACTS",
]
