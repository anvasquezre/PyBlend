"""Generate methodology figures from optimized dehydrated blend."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt

from examples.garden_protein_blend_demo import (TARGET_MOISTURE_PERCENT,
                                                build_criteria,
                                                build_seed_recipe)
from src.nutritional_analysis import NutritionalProfileCalculator
from src.recipe_optimization.optimizer import RecipeOptimizerDehydratedFixed
from src.repositories import CSVIngredientRepository


def _safe_min(value):
    return value if value is not None else 0.0


def _safe_max(value):
    return value if value is not None else 0.0


def main() -> None:
    repo_path = ROOT / "data" / "ingredients.csv"
    repo = CSVIngredientRepository(str(repo_path))

    criteria = build_criteria()
    seed_recipe = build_seed_recipe(repo)

    optimizer = RecipeOptimizerDehydratedFixed(
        ingredient_repository=repo,
        criteria=criteria,
        target_moisture_percent=TARGET_MOISTURE_PERCENT,
    )

    result = optimizer.optimize(base_recipe=seed_recipe)
    best = result.optimized_recipes[0]
    dehydrated_recipe = best["recipe"]

    analyzer = NutritionalProfileCalculator()
    summary = analyzer.get_nutrition_summary(dehydrated_recipe)
    per_100g = summary["per_100g"]["macronutrients"]

    targets = criteria.nutritional_targets
    metrics = [
        ("Protein", per_100g["protein_g"], targets.min_protein_g, targets.max_protein_g),
        ("Fat", per_100g["fat_g"], targets.min_fat_g, targets.max_fat_g),
        (
            "Carb",
            per_100g["carbohydrate_g"],
            targets.min_carbohydrate_g,
            targets.max_carbohydrate_g,
        ),
        ("Fiber", per_100g["fiber_g"], targets.min_fiber_g, targets.max_fiber_g),
        ("Water", per_100g["water_g"], targets.min_water_g, targets.max_water_g),
        (
            "Energy",
            per_100g["energy_kcal"],
            targets.min_energy_kcal,
            targets.max_energy_kcal,
        ),
    ]

    fig, ax = plt.subplots(figsize=(8, 4.8))
    y_pos = range(len(metrics))

    mins = [_safe_min(m[2]) for m in metrics]
    maxs = [_safe_max(m[3]) for m in metrics]
    values = [m[1] for m in metrics]
    labels = [m[0] for m in metrics]

    for idx, (mn, mx, val) in enumerate(zip(mins, maxs, values)):
        ax.plot([mn, mx], [idx, idx], color="#94a3b8", linewidth=6, solid_capstyle="round")
        ax.plot(val, idx, marker="o", color="#0f172a")

    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Value per 100 g")
    ax.set_title("Macronutrient Targets vs. Optimized Dehydrated Blend")
    ax.grid(axis="x", linestyle="--", alpha=0.3)

    macro_path = ROOT / "diagrams" / "placeholder_macro_targets.png"
    fig.tight_layout()
    fig.savefig(macro_path, dpi=200)
    plt.close(fig)

    total_weight = dehydrated_recipe.get_total_weight_g()
    names = [ri.ingredient.name for ri in dehydrated_recipe.ingredients]
    pct = [ri.quantity_g / total_weight * 100.0 for ri in dehydrated_recipe.ingredients]

    fig2, ax2 = plt.subplots(figsize=(8, 4.8))
    ax2.bar(names, pct, color="#1d4ed8")
    ax2.set_ylabel("Percent of blend by weight")
    ax2.set_title("Ingredient Contribution in Optimized Dehydrated Blend")
    ax2.set_ylim(0, max(pct) * 1.2)
    ax2.tick_params(axis="x", rotation=35, labelsize=8)
    ax2.grid(axis="y", linestyle="--", alpha=0.3)

    contrib_path = ROOT / "diagrams" / "placeholder_ingredient_contrib.png"
    fig2.tight_layout()
    fig2.savefig(contrib_path, dpi=200)
    plt.close(fig2)

    print("Generated figures:")
    print(f"- {macro_path}")
    print(f"- {contrib_path}")
    print("\nPer-100g macronutrients:")
    for label, val, mn, mx in metrics:
        print(f"  {label}: {val:.2f} (target {mn} - {mx})")
    print("\nIngredient contributions (%):")
    for name, p in zip(names, pct):
        print(f"  {name}: {p:.1f}%")


if __name__ == "__main__":
    main()
