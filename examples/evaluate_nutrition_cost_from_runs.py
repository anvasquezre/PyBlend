"""Evaluate nutritional compliance and cost per brief from run outputs.

This script loads scheduled runs, reads the corresponding
powder_blend_result_*.json files, computes per-100g macro nutrients for the
best optimized recipe, and compares them to the brief constraints. It writes a
Markdown report with compliance per brief.

Usage:
  python -m examples.evaluate_nutrition_cost_from_runs
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_BRIEFS_PATH = PROJECT_ROOT / "data" / "evaluation_briefs.json"
DEFAULT_RUNS_PATH = PROJECT_ROOT / "experimentation" / "scheduled_runs.json"
FALLBACK_RUNS_PATH = PROJECT_ROOT / "outputs" / "scheduled_runs.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "nutrition_cost_eval.md"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate nutrition and cost compliance from run outputs."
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
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output Markdown report path.",
    )
    return parser.parse_args()


def load_json(path: Path) -> object:
    return json.loads(path.read_text())


def resolve_runs_path(path: Path) -> Path:
    if path.exists():
        return path
    if path == DEFAULT_RUNS_PATH and FALLBACK_RUNS_PATH.exists():
        return FALLBACK_RUNS_PATH
    return path


def _get_macros(recipe: dict[str, Any]) -> dict[str, float]:
    ingredients = recipe.get("ingredients") or []
    total_weight = 0.0
    totals = {
        "protein_g": 0.0,
        "fat_g": 0.0,
        "carbohydrate_g": 0.0,
        "fiber_g": 0.0,
        "energy_kcal": 0.0,
        "water_g": 0.0,
    }

    for item in ingredients:
        qty = float(item.get("quantity_g") or 0.0)
        total_weight += qty
        ingredient = item.get("ingredient") or {}
        macros = (ingredient.get("nutritional_profile") or {}).get("macronutrients") or {}
        for key in totals:
            value = float(macros.get(key) or 0.0)
            totals[key] += qty * value / 100.0

    if total_weight <= 0:
        return {key: 0.0 for key in totals}

    return {key: 100.0 * value / total_weight for key, value in totals.items()}


def _range_status(value: float, min_value: float | None, max_value: float | None) -> str:
    if min_value is not None and value < min_value:
        return "low"
    if max_value is not None and value > max_value:
        return "high"
    return "ok"


def _format_value(value: float) -> str:
    return f"{value:.1f}"


def _status_with_deviation(
    value: float,
    min_value: float | None,
    max_value: float | None,
) -> tuple[str, float]:
    error = _range_error(value, min_value, max_value)
    status = _range_status(value, min_value, max_value)
    return status, error


def _range_error(value: float, min_value: float | None, max_value: float | None) -> float:
    if min_value is not None and value < min_value:
        return min_value - value
    if max_value is not None and value > max_value:
        return value - max_value
    return 0.0


def _range_span(min_value: float | None, max_value: float | None) -> float | None:
    if min_value is None or max_value is None:
        return None
    span = max_value - min_value
    return span if span > 0 else None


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

    rows = []
    missing = []
    error_totals = {
        "protein_g": 0.0,
        "fat_g": 0.0,
        "carbohydrate_g": 0.0,
        "fiber_g": 0.0,
        "energy_kcal": 0.0,
        "water_g": 0.0,
    }
    error_counts = {key: 0 for key in error_totals}
    for run in runs:
        brief_id = run.get("brief_id") or ""
        thread_id = run.get("thread_id") or ""
        brief = briefs.get(brief_id)
        if not brief or not thread_id:
            continue

        result_path = OUTPUTS_DIR / f"powder_blend_result_{thread_id}.json"
        if not result_path.exists():
            missing.append(result_path.name)
            continue

        payload = load_json(result_path)
        optimization_result = payload.get("optimization_result") or {}
        optimized = (optimization_result.get("optimized_recipes") or [])
        if not optimized:
            missing.append(result_path.name)
            continue

        best = optimized[0]
        recipe = best.get("recipe") or {}
        macros = _get_macros(recipe)

        constraints = (brief.get("constraints") or {})
        macro_constraints = (constraints.get("macros_per_100g") or {})
        target_moisture = constraints.get("target_moisture_percent")
        cost_constraints = constraints.get("cost") or {}

        water_max = float(target_moisture) if target_moisture is not None else None
        water_min = 0.0 if water_max is not None else None

        cost_per_100g = best.get("cost_per_100g_usd")
        if cost_per_100g is None:
            total_cost = best.get("total_cost_usd")
            total_weight = best.get("total_weight_g")
            if total_cost is not None and total_weight:
                cost_per_100g = float(total_cost) / float(total_weight) * 100.0
        cost_per_kg = float(cost_per_100g) * 10.0 if cost_per_100g is not None else None

        checks = []
        violations = []
        deviation_parts = []
        macro_cells = {}
        for key, label in (
            ("protein_g", "protein"),
            ("fat_g", "fat"),
            ("carbohydrate_g", "carbohydrate"),
            ("fiber_g", "fiber"),
            ("energy_kcal", "energy"),
        ):
            limits = macro_constraints.get(key)
            if not limits:
                continue
            min_value = limits.get("min")
            max_value = limits.get("max")
            status, error = _status_with_deviation(macros[key], min_value, max_value)
            error_totals[key] += error
            error_counts[key] += 1
            checks.append(status == "ok")
            if status != "ok":
                violations.append(f"{label} {status}")
            span = _range_span(min_value, max_value)
            if span:
                deviation_parts.append(error / span)
            macro_cells[key] = f"{status} ({_format_value(error)})"

        if water_max is not None:
            status, error = _status_with_deviation(macros["water_g"], water_min, water_max)
            error_totals["water_g"] += error
            error_counts["water_g"] += 1
            checks.append(status == "ok")
            if status != "ok":
                violations.append("water " + status)
            span = _range_span(water_min, water_max)
            if span:
                deviation_parts.append(error / span)
            macro_cells["water_g"] = f"{status} ({_format_value(error)})"

        max_cost_per_kg = cost_constraints.get("max_cost_per_kg")
        if max_cost_per_kg is not None and cost_per_kg is not None:
            status = "ok" if cost_per_kg <= max_cost_per_kg else "high"
            checks.append(status == "ok")
            if status != "ok":
                violations.append("cost high")

        total_checks = len(checks)
        met_checks = sum(1 for c in checks if c)
        compliance = f"{met_checks}/{total_checks}" if total_checks else "n/a"
        deviation_percent = None
        if deviation_parts:
            deviation_percent = sum(deviation_parts) / len(deviation_parts) * 100.0

        rows.append(
            {
                "brief_id": brief_id,
                "title": brief.get("title", ""),
                "protein": macros["protein_g"],
                "fat": macros["fat_g"],
                "carbs": macros["carbohydrate_g"],
                "fiber": macros["fiber_g"],
                "energy": macros["energy_kcal"],
                "water": macros["water_g"],
                "cost_per_kg": cost_per_kg,
                "compliance": compliance,
                "deviation_percent": deviation_percent,
                "violations": ", ".join(violations) if violations else "ok",
                "macro_cells": macro_cells,
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().isoformat(timespec="seconds")
    report_lines = []
    report_lines.append("# Nutrition and Cost Compliance")
    report_lines.append("")
    report_lines.append(f"- Generated: {timestamp}")
    report_lines.append(f"- Briefs evaluated: {len(rows)}")
    report_lines.append("")

    report_lines.append("## Summary")
    report_lines.append("")
    report_lines.append("Mean absolute error per macro (g/100g or kcal/100g):")
    report_lines.append("")
    report_lines.append("| Protein | Fat | Carbs | Fiber | Energy | Water |")
    report_lines.append("| --- | --- | --- | --- | --- | --- |")
    report_lines.append(
        "| {protein} | {fat} | {carbs} | {fiber} | {energy} | {water} |".format(
            protein=_format_value(
                error_totals["protein_g"] / error_counts["protein_g"]
            )
            if error_counts["protein_g"]
            else "n/a",
            fat=_format_value(error_totals["fat_g"] / error_counts["fat_g"])
            if error_counts["fat_g"]
            else "n/a",
            carbs=_format_value(
                error_totals["carbohydrate_g"] / error_counts["carbohydrate_g"]
            )
            if error_counts["carbohydrate_g"]
            else "n/a",
            fiber=_format_value(
                error_totals["fiber_g"] / error_counts["fiber_g"]
            )
            if error_counts["fiber_g"]
            else "n/a",
            energy=_format_value(
                error_totals["energy_kcal"] / error_counts["energy_kcal"]
            )
            if error_counts["energy_kcal"]
            else "n/a",
            water=_format_value(
                error_totals["water_g"] / error_counts["water_g"]
            )
            if error_counts["water_g"]
            else "n/a",
        )
    )
    report_lines.append("")
    report_lines.append("## Macro Compliance by Brief")
    report_lines.append("")
    report_lines.append(
        "| Brief | Protein | Fat | Carbs | Fiber | Energy | Water |"
    )
    report_lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for row in rows:
        macro_cells = row.get("macro_cells", {})
        report_lines.append(
            "| {brief_id} | {protein} | {fat} | {carbs} | {fiber} | {energy} | {water} |".format(
                brief_id=row["brief_id"],
                protein=macro_cells.get("protein_g", "n/a"),
                fat=macro_cells.get("fat_g", "n/a"),
                carbs=macro_cells.get("carbohydrate_g", "n/a"),
                fiber=macro_cells.get("fiber_g", "n/a"),
                energy=macro_cells.get("energy_kcal", "n/a"),
                water=macro_cells.get("water_g", "n/a"),
            )
        )

    report_lines.append("")
    report_lines.append(
        "| Brief | Protein | Fat | Carbs | Fiber | Energy | Water | Cost/kg | Compliance | Deviation (%) | Notes |"
    )
    report_lines.append(
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    )
    for row in rows:
        cost_text = "n/a"
        if row["cost_per_kg"] is not None:
            cost_text = f"{row['cost_per_kg']:.2f}"
        deviation_text = "n/a"
        if row["deviation_percent"] is not None:
            deviation_text = f"{row['deviation_percent']:.1f}"
        report_lines.append(
            "| {brief_id} | {protein} | {fat} | {carbs} | {fiber} | {energy} | {water} | {cost} | {compliance} | {deviation} | {notes} |".format(
                brief_id=row["brief_id"],
                protein=_format_value(row["protein"]),
                fat=_format_value(row["fat"]),
                carbs=_format_value(row["carbs"]),
                fiber=_format_value(row["fiber"]),
                energy=_format_value(row["energy"]),
                water=_format_value(row["water"]),
                cost=cost_text,
                compliance=row["compliance"],
                deviation=deviation_text,
                notes=row["violations"],
            )
        )

    if missing:
        report_lines.append("")
        report_lines.append("## Missing Result Files")
        report_lines.append("")
        report_lines.extend(f"- {name}" for name in sorted(missing))

    args.output.write_text("\n".join(report_lines))
    print(f"Wrote report to {args.output}")


if __name__ == "__main__":
    main()
