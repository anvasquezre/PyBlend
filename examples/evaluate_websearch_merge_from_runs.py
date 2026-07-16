"""Evaluate web search and merge retrieval from saved run outputs.

This script reads scheduled run metadata, loads the corresponding
powder_blend_result_*.json files, and computes precision@k, recall@k,
NDCG@k, and MRR for web search (deep_search_response) and merge
(merged_response) outputs.

Usage:
  python -m examples.evaluate_websearch_merge_from_runs
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Iterable, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_BRIEFS_PATH = PROJECT_ROOT / "data" / "evaluation_briefs.json"
DEFAULT_RUNS_PATH = PROJECT_ROOT / "experimentation" / "scheduled_runs.json"
FALLBACK_RUNS_PATH = PROJECT_ROOT / "outputs" / "scheduled_runs.json"
DEFAULT_WEB_OUTPUT = PROJECT_ROOT / "outputs" / "retrieval_websearch_eval.md"
DEFAULT_MERGE_OUTPUT = PROJECT_ROOT / "outputs" / "retrieval_merge_eval.md"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate web search and merge retrieval from run outputs."
    )
    parser.add_argument(
        "--briefs",
        type=Path,
        default=DEFAULT_BRIEFS_PATH,
        help="Path to evaluation_briefs.json.",
    )
    parser.add_argument(
        "--runs",
        type=Path,
        default=DEFAULT_RUNS_PATH,
        help="Path to scheduled_runs.json.",
    )
    parser.add_argument(
        "--web-output",
        type=Path,
        default=DEFAULT_WEB_OUTPUT,
        help="Output Markdown file for web search evaluation.",
    )
    parser.add_argument(
        "--merge-output",
        type=Path,
        default=DEFAULT_MERGE_OUTPUT,
        help="Output Markdown file for merge evaluation.",
    )
    parser.add_argument(
        "--k",
        type=str,
        default="5,10,20",
        help="Comma-separated list of k values (e.g., 5,10,20).",
    )
    return parser.parse_args()


def normalize_text(text: str) -> str:
    cleaned = "".join(ch.lower() if ch.isalnum() or ch.isspace() else " " for ch in text)
    return " ".join(cleaned.split())


def build_relevance_set(brief: dict) -> List[str]:
    names = [item.get("name", "") for item in brief.get("feasible_ingredients", [])]
    normalized = [normalize_text(name) for name in names if name]
    return [name for name in normalized if name]


def extract_names(items: Iterable[dict]) -> List[str]:
    names: List[str] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        name = item.get("name") or ""
        if name:
            names.append(str(name))
    return names


def relevance_flags(
    hit_names: List[str],
    relevant_names: List[str],
) -> tuple[List[int], int]:
    flags: List[int] = []
    matched = set()
    for name in hit_names:
        text = normalize_text(name)
        is_relevant = any(rel in text for rel in relevant_names)
        flags.append(1 if is_relevant else 0)
        if is_relevant:
            for rel in relevant_names:
                if rel in text:
                    matched.add(rel)
    return flags, len(matched)


def precision_recall_ndcg(
    flags: List[int],
    k: int,
    total_relevant: int,
    matched_unique: int,
) -> tuple[float, float, float]:
    if k <= 0:
        return 0.0, 0.0, 0.0
    flags_k = flags[:k]
    hits = sum(flags_k)
    precision = hits / k
    recall = matched_unique / total_relevant if total_relevant else 0.0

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


def load_json(path: Path) -> object:
    return json.loads(path.read_text())


def resolve_runs_path(path: Path) -> Path:
    if path.exists():
        return path
    if path == DEFAULT_RUNS_PATH and FALLBACK_RUNS_PATH.exists():
        return FALLBACK_RUNS_PATH
    return path


def evaluate_source(
    *,
    label: str,
    runs: list[dict],
    briefs: dict[str, dict],
    k_values: list[int],
    source_key: str,
    output_path: Path,
) -> None:
    max_k = max(k_values)
    results = []
    missing = []

    for run in runs:
        brief_id = run.get("brief_id") or ""
        thread_id = run.get("thread_id") or ""
        if not thread_id or not brief_id:
            continue
        brief = briefs.get(brief_id)
        if not brief:
            continue
        result_path = OUTPUTS_DIR / f"powder_blend_result_{thread_id}.json"
        if not result_path.exists():
            missing.append(result_path.name)
            continue

        payload = load_json(result_path)
        source = payload.get(source_key) or {}
        items = source.get("ingredients") or []
        hit_names = extract_names(items)[:max_k]

        relevant = build_relevance_set(brief)
        flags, matched_unique = relevance_flags(hit_names, relevant)

        mrr = 0.0
        for idx, flag in enumerate(flags, start=1):
            if flag:
                mrr = 1.0 / idx
                break

        results.append(
            {
                "brief_id": brief_id,
                "title": brief.get("title", ""),
                "relevant_total": len(relevant),
                "flags": flags,
                "matched_unique": matched_unique,
                "mrr": mrr,
            }
        )

    summary_rows = []
    for k in k_values:
        precisions = []
        recalls = []
        ndcgs = []
        mrrs = []
        for result in results:
            precision, recall, ndcg = precision_recall_ndcg(
                result["flags"],
                k,
                result["relevant_total"],
                result["matched_unique"],
            )
            precisions.append(precision)
            recalls.append(recall)
            ndcgs.append(ndcg)
            mrrs.append(result["mrr"])
        summary_rows.append(
            {
                "k": k,
                "precision": mean(precisions),
                "recall": mean(recalls),
                "ndcg": mean(ndcgs),
                "mrr": mean(mrrs),
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().isoformat(timespec="seconds")
    report_lines = []
    report_lines.append(f"# {label} Retrieval Evaluation")
    report_lines.append("")
    report_lines.append(f"- Generated: {timestamp}")
    report_lines.append(f"- Briefs evaluated: {len(results)}")
    report_lines.append(f"- k values: {', '.join(str(k) for k in k_values)}")
    if missing:
        report_lines.append(f"- Missing results: {len(missing)}")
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
            result["flags"],
            max_k,
            result["relevant_total"],
            result["matched_unique"],
        )
        report_lines.append(
            "| {brief_id} | {title} | {relevant} | {precision:.3f} | {recall:.3f} | {ndcg:.3f} | {mrr:.3f} |".format(
                brief_id=result["brief_id"],
                title=result["title"],
                relevant=result["relevant_total"],
                precision=precision,
                recall=recall,
                ndcg=ndcg,
                mrr=result["mrr"],
            )
        )

    if missing:
        report_lines.append("")
        report_lines.append("## Missing Result Files")
        report_lines.append("")
        report_lines.extend(f"- {name}" for name in sorted(missing))

    output_path.write_text("\n".join(report_lines))
    print(f"Wrote {label} report to {output_path}")


def main() -> None:
    args = parse_args()
    runs_path = resolve_runs_path(args.runs)
    if not runs_path.exists():
        raise SystemExit(f"Runs file not found: {runs_path}")
    if not args.briefs.exists():
        raise SystemExit(f"Briefs file not found: {args.briefs}")

    runs = load_json(runs_path)
    briefs_raw = load_json(args.briefs)
    if not isinstance(runs, list) or not isinstance(briefs_raw, list):
        raise SystemExit("Runs and briefs JSON files must be lists.")

    briefs = {brief.get("id"): brief for brief in briefs_raw if brief.get("id")}

    k_values = [int(k.strip()) for k in args.k.split(",") if k.strip()]
    if not k_values:
        raise SystemExit("No k values supplied. Use --k 5,10,20")

    evaluate_source(
        label="Web Search",
        runs=runs,
        briefs=briefs,
        k_values=k_values,
        source_key="deep_search_response",
        output_path=args.web_output,
    )
    evaluate_source(
        label="Merge",
        runs=runs,
        briefs=briefs,
        k_values=k_values,
        source_key="merged_response",
        output_path=args.merge_output,
    )


if __name__ == "__main__":
    main()
