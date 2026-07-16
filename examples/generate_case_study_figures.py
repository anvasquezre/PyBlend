import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

# ── Language flag ──────────────────────────────────────────────────────────────
# Default: "es" (Spanish) for thesis submission.
# Pass --lang en to generate English-labelled figures for journal submission.
# ──────────────────────────────────────────────────────────────────────────────

MACRO_KEYS = ["protein_g", "fat_g", "carbohydrate_g", "fiber_g", "water_g"]

LABELS = {
    "es": {
        "macros": [
            "Proteína (g)",
            "Grasa (g)",
            "Carbohidratos (g)",
            "Fibra (g)",
            "Agua (g)",
        ],
        "g_per_100g": "g por 100 g",
        "quantity": "Cantidad (g)",
        "legend_min": "Mín.",
        "legend_max": "Máx.",
        "legend_achieved": "Logrado",
    },
    "en": {
        "macros": [
            "Protein (g)",
            "Fat (g)",
            "Carbs (g)",
            "Fiber (g)",
            "Water (g)",
        ],
        "g_per_100g": "g per 100g",
        "quantity": "Quantity (g)",
        "legend_min": "Min",
        "legend_max": "Max",
        "legend_achieved": "Achieved",
    },
}

# Legacy constant kept for compatibility with other scripts that import it.
MACRO_LABELS = list(zip(LABELS["es"]["macros"], MACRO_KEYS))


def _get_macros_for_ingredient(ingredient):
    macros = (
        ingredient.get("nutritional_profile", {})
        .get("macronutrients", {})
    )
    return {
        "protein_g": macros.get("protein_g", 0.0) or 0.0,
        "fat_g": macros.get("fat_g", 0.0) or 0.0,
        "carbohydrate_g": macros.get("carbohydrate_g", 0.0) or 0.0,
        "fiber_g": macros.get("fiber_g", 0.0) or 0.0,
        "water_g": macros.get("water_g", 0.0) or 0.0,
    }


def compute_per100(ingredients):
    totals = {key: 0.0 for key in MACRO_KEYS}
    total_weight = 0.0
    for item in ingredients:
        qty = item.get("quantity_g", 0.0) or 0.0
        total_weight += qty
        macros = _get_macros_for_ingredient(item.get("ingredient", {}))
        for key in MACRO_KEYS:
            totals[key] += (macros.get(key, 0.0) or 0.0) * qty / 100.0
    if total_weight <= 0:
        return {key: 0.0 for key in MACRO_KEYS}
    return {key: round((totals[key] / total_weight) * 100.0, 2) for key in MACRO_KEYS}


def plot_macro_profile(per100, out_path, lang="es"):
    t = LABELS[lang]
    labels = t["macros"]
    values = [per100[key] for key in MACRO_KEYS]
    colors = ["#10b981", "#f59e0b", "#3b82f6", "#8b5cf6", "#64748b"]

    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    ax.bar(labels, values, color=colors)
    ax.set_ylabel(t["g_per_100g"])
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="#e2e8f0", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", labelrotation=15)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_constraints(per100, targets, out_path, lang="es"):
    t = LABELS[lang]
    labels = t["macros"]
    mins = [targets.get(f"min_{key}") for key in MACRO_KEYS]
    maxs = [targets.get(f"max_{key}") for key in MACRO_KEYS]
    mins = [0.0 if v is None else float(v) for v in mins]
    maxs = [100.0 if v is None else float(v) for v in maxs]

    base = mins
    spans = [max(0.0, maxs[i] - base[i]) for i in range(len(labels))]
    achieved = [per100[key] for key in MACRO_KEYS]

    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    y_pos = list(range(len(labels)))
    ax.barh(y_pos, spans, left=base, color="#10b981", alpha=0.25, edgecolor="none")
    ax.scatter(mins, y_pos, color="#f59e0b", label=t["legend_min"], zorder=3)
    ax.scatter(maxs, y_pos, color="#ef4444", label=t["legend_max"], zorder=3)
    ax.scatter(achieved, y_pos, color="#0f766e", label=t["legend_achieved"], zorder=4)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel(t["g_per_100g"])
    ax.set_xlim(left=0)
    ax.grid(axis="x", color="#e2e8f0", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_ingredients(ingredients, out_path, lang="es"):
    t = LABELS[lang]
    rows = [
        (item.get("ingredient", {}).get("name", "Unknown"), item.get("quantity_g", 0.0) or 0.0)
        for item in ingredients
    ]
    rows = sorted(rows, key=lambda x: x[1], reverse=True)
    labels = [r[0] for r in rows]
    values = [r[1] for r in rows]

    fig_height = max(3.0, 0.35 * len(labels) + 1.5)
    fig, ax = plt.subplots(figsize=(7.0, fig_height))
    y_pos = list(range(len(labels)))
    ax.barh(y_pos, values, color="#10b981")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel(t["quantity"])
    ax.grid(axis="x", color="#e2e8f0", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Generate case study figures from a run JSON.")
    parser.add_argument("--input", required=True, help="Path to the run JSON file")
    parser.add_argument("--out-dir", default="diagrams", help="Directory to write PNGs")
    parser.add_argument("--prefix", default="case_study", help="Filename prefix for outputs")
    parser.add_argument(
        "--lang",
        choices=["es", "en"],
        default="es",
        help="Output language: 'es' for Spanish (thesis, default), 'en' for English (journal submission)",
    )
    args = parser.parse_args()

    data = json.loads(Path(args.input).read_text())
    optimized = data.get("optimization_result", {}).get("optimized_recipes", [])
    if not optimized:
        raise SystemExit("No optimized recipes found in run JSON")
    best = optimized[0]
    ingredients = best.get("recipe", {}).get("ingredients", [])
    if not ingredients:
        raise SystemExit("No ingredients found in optimized recipe")

    per100 = compute_per100(ingredients)
    targets = (data.get("criteria", {}) or {}).get("nutritional_targets", {}) or {}

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_macro_profile(per100, out_dir / f"{args.prefix}_macro_profile.png", lang=args.lang)
    plot_constraints(per100, targets, out_dir / f"{args.prefix}_constraints.png", lang=args.lang)
    plot_ingredients(ingredients, out_dir / f"{args.prefix}_ingredient_contrib.png", lang=args.lang)

    print(f"Figures written to {out_dir}/ (lang={args.lang})")


if __name__ == "__main__":
    main()
