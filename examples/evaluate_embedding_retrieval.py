"""Evaluate embedding retrieval quality and write a Markdown report.

This script reuses the LocalDeepSearch embedding stack (via
BrandedFoodQueryService) to measure precision@k, recall@k, NDCG@k, and MRR
against the briefs in data/evaluation_briefs.json.

Usage:
  python -m examples.evaluate_embedding_retrieval
  python -m examples.evaluate_embedding_retrieval --k 5,10,20 --output outputs/retrieval_embeddings_eval.md
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.repositories.query_service import BrandedFoodQueryService  # noqa: E402

DEFAULT_BRIEFS_PATH = PROJECT_ROOT / "data" / "evaluation_briefs.json"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "outputs" / "retrieval_embeddings_eval.md"


@dataclass
class BriefResult:
    brief_id: str
    title: str
    relevant_count: int
    relevance_flags: List[int]
    mrr: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate embedding retrieval and emit a Markdown report."
    )
    parser.add_argument(
        "--briefs",
        type=Path,
        default=DEFAULT_BRIEFS_PATH,
        help="Path to evaluation_briefs.json.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Output Markdown file path.",
    )
    parser.add_argument(
        "--k",
        type=str,
        default="5,10,20",
        help="Comma-separated list of k values (e.g., 5,10,20).",
    )
    parser.add_argument(
        "--semantic-k",
        type=int,
        default=100,
        help="Number of candidates to pull from the embedding store before rerank.",
    )
    parser.add_argument(
        "--max-briefs",
        type=int,
        default=0,
        help="Optional limit on number of briefs to evaluate (0 = all).",
    )
    return parser.parse_args()


def normalize_text(text: str) -> str:
    cleaned = "".join(ch.lower() if ch.isalnum() or ch.isspace() else " " for ch in text)
    return " ".join(cleaned.split())


def build_relevance_set(brief: dict) -> List[str]:
    names = [item.get("name", "") for item in brief.get("feasible_ingredients", [])]
    normalized = [normalize_text(name) for name in names if name]
    return [name for name in normalized if name]


def hit_text(metadata: dict) -> str:
    parts = [
        str(metadata.get("name") or ""),
        str(metadata.get("ingredients") or ""),
        str(metadata.get("category") or ""),
    ]
    return normalize_text(" ".join(parts))


def relevance_flags(
    hit_texts: Iterable[str],
    relevant_names: List[str],
) -> List[int]:
    flags: List[int] = []
    for text in hit_texts:
        is_relevant = any(name in text for name in relevant_names)
        flags.append(1 if is_relevant else 0)
    return flags


def precision_recall_ndcg(
    flags: List[int],
    k: int,
    total_relevant: int,
) -> tuple[float, float, float]:
    if k <= 0:
        return 0.0, 0.0, 0.0
    flags_k = flags[:k]
    hits = sum(flags_k)
    precision = hits / k
    recall = hits / total_relevant if total_relevant else 0.0

    dcg = 0.0
    for idx, rel in enumerate(flags_k):
        if rel:
            dcg += 1.0 / math.log2(idx + 2)

    ideal_hits = min(total_relevant, k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits)) if ideal_hits else 0.0
    ndcg = dcg / idcg if idcg else 0.0
    return precision, recall, ndcg


def mean(values: Iterable[float]) -> float:
    items = list(values)
    if not items:
        return 0.0
    return sum(items) / len(items)


def evaluate_brief(
    query_service: BrandedFoodQueryService,
    brief: dict,
    *,
    max_k: int,
    semantic_k: int,
) -> BriefResult:
    query = brief.get("brief") or brief.get("title") or ""
    relevant_names = build_relevance_set(brief)
    hits = query_service.hybrid_semantic_search(
        query,
        semantic_k=semantic_k,
        final_k=max_k,
    )
    texts = [hit_text(hit.document.metadata or {}) for hit in hits]
    flags = relevance_flags(texts, relevant_names)

    mrr = 0.0
    for idx, flag in enumerate(flags, start=1):
        if flag:
            mrr = 1.0 / idx
            break

    return BriefResult(
        brief_id=str(brief.get("id") or ""),
        title=str(brief.get("title") or ""),
        relevant_count=len(relevant_names),
        relevance_flags=flags,
        mrr=mrr,
    )


def main() -> None:
    args = parse_args()
    k_values = [int(k.strip()) for k in args.k.split(",") if k.strip()]
    if not k_values:
        raise SystemExit("No k values supplied. Use --k 5,10,20")

    try:
        query_service = BrandedFoodQueryService.from_artifacts()
    except FileNotFoundError as exc:
        raise SystemExit(
            f"Vector stores not found: {exc}. Build them with examples/build_vector_databases.py"
        ) from exc

    if not args.briefs.exists():
        raise SystemExit(f"Briefs file not found: {args.briefs}")

    briefs = json.loads(args.briefs.read_text())
    if args.max_briefs and args.max_briefs > 0:
        briefs = briefs[: args.max_briefs]

    max_k = max(k_values)
    results: List[BriefResult] = []
    for brief in briefs:
        results.append(
            evaluate_brief(
                query_service,
                brief,
                max_k=max_k,
                semantic_k=args.semantic_k,
            )
        )

    summary_rows = []
    for k in k_values:
        precisions = []
        recalls = []
        ndcgs = []
        mrrs = []
        for result in results:
            precision, recall, ndcg = precision_recall_ndcg(
                result.relevance_flags,
                k,
                result.relevant_count,
            )
            precisions.append(precision)
            recalls.append(recall)
            ndcgs.append(ndcg)
            mrrs.append(result.mrr)
        summary_rows.append(
            {
                "k": k,
                "precision": mean(precisions),
                "recall": mean(recalls),
                "ndcg": mean(ndcgs),
                "mrr": mean(mrrs),
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().isoformat(timespec="seconds")
    report_lines = []
    report_lines.append("# Embedding Retrieval Evaluation")
    report_lines.append("")
    report_lines.append(f"- Generated: {timestamp}")
    report_lines.append(f"- Briefs: {len(results)}")
    report_lines.append(f"- k values: {', '.join(str(k) for k in k_values)}")
    report_lines.append(f"- Semantic candidates: {args.semantic_k}")
    report_lines.append("")

    report_lines.append("## Summary Metrics")
    report_lines.append("")
    report_lines.append("| k | Precision@k | Recall@k | NDCG@k | MRR |")
    report_lines.append("| --- | --- | --- | --- | --- |")
    for row in summary_rows:
        report_lines.append(
            "| {k} | {precision:.3f} | {recall:.3f} | {ndcg:.3f} | {mrr:.3f} |".format(
                **row
            )
        )
    report_lines.append("")

    report_lines.append(f"## Per-brief Metrics (k={max_k})")
    report_lines.append("")
    report_lines.append("| Brief | Title | Relevant | Precision@k | Recall@k | NDCG@k | MRR |")
    report_lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for result in results:
        precision, recall, ndcg = precision_recall_ndcg(
            result.relevance_flags,
            max_k,
            result.relevant_count,
        )
        report_lines.append(
            "| {brief_id} | {title} | {relevant} | {precision:.3f} | {recall:.3f} | {ndcg:.3f} | {mrr:.3f} |".format(
                brief_id=result.brief_id,
                title=result.title,
                relevant=result.relevant_count,
                precision=precision,
                recall=recall,
                ndcg=ndcg,
                mrr=result.mrr,
            )
        )

    args.output.write_text("\n".join(report_lines))
    print(f"Wrote report to {args.output}")


if __name__ == "__main__":
    main()
