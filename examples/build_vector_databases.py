"""Utility script to build or reuse the branded food vector databases."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.repositories.vector_databases import (
    build_branded_food_vector_databases,  # noqa: E402
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Materialize (or reuse) the Granite, TF-IDF, and nutrition vector stores "
            "used by LocalDeepSearch demos."
        )
    )
    parser.add_argument(
        "--csv",
        default=PROJECT_ROOT / "data" / "standardized_branded_foods.csv",
        type=Path,
        help="Path to the standardized branded foods CSV file.",
    )
    parser.add_argument(
        "--persist-root",
        default=PROJECT_ROOT / "data" / "chroma_artifacts",
        type=Path,
        help="Directory where the Chroma collections and scalers will be stored.",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Force a full rebuild even if persisted collections already exist.",
    )
    parser.add_argument(
        "--skip-granite",
        action="store_true",
        help="Do not build the Granite semantic collection.",
    )
    parser.add_argument(
        "--skip-tfidf",
        action="store_true",
        help="Do not build the TF-IDF lexical collection.",
    )
    parser.add_argument(
        "--skip-nutrition",
        action="store_true",
        help="Do not build the nutrition vector collection.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.csv.exists():
        raise SystemExit(f"CSV file not found: {args.csv}")

    args.persist_root.mkdir(parents=True, exist_ok=True)

    print(f"Reading dataset from {args.csv} ...")
    df = pd.read_csv(args.csv)
    print(f"Loaded {len(df):,} rows. Building vector stores in {args.persist_root} ...")
    print("df Columns:", ", ".join(df.columns))
    artifacts = build_branded_food_vector_databases(
        df,
        persist_root=args.persist_root,
        build_granite=not args.skip_granite,
        build_tfidf=not args.skip_tfidf,
        build_nutrition=not args.skip_nutrition,
        recreate=args.recreate,
    )

    print("\nVector store build summary:")
    describe_store("Granite", artifacts.granite_index)
    describe_store("TF-IDF", artifacts.tfidf_index)
    describe_store("Nutrition", artifacts.nutrition_index)

    if artifacts.tfidf_vectorizer:
        print(
            "- TF-IDF vectorizer fitted with"
            f" {len(artifacts.tfidf_vectorizer.vocabulary_):,} features"
        )
    if artifacts.nutrition_scaler:
        print("- Nutrition scaler ready (mean vector length"
              f" = {len(artifacts.nutrition_scaler.mean_)} values)")

    print("\nDone. Rerun with --recreate to force a fresh build or use the"
          " --skip-* flags to limit which stores are produced.")


def describe_store(name: str, store) -> None:
    if store is None:
        print(f"- {name}: skipped")
        return
    try:
        count = store._collection.count()
    except Exception:  # pragma: no cover - chroma internals
        count = "unknown"
    print(f"- {name}: available ({count} vectors)")


if __name__ == "__main__":
    main()
