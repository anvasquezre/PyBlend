# `data/`

Only the small reference tables the code depends on are tracked in git. The
bulky, derivable artifacts (vector databases, full USDA dumps, the large
branded-foods CSV) are gitignored and must be obtained or regenerated locally.

## Tracked (committed) files

| File | Purpose |
|------|---------|
| `ingredients.csv` | Curated ingredient table (nutrition + sensory + cost) used as the local ingredient repository. |
| `raw_ingredients.csv` | Raw-ingredient table consumed by the raw-ingredient resolver (powder → raw mass balance). |
| `usda_foundation_foods_standardized.csv` | USDA Foundation Foods reduced to the project's standardized nutrient schema. |
| `usda_foundation_foods_with_nutrients.csv` | USDA Foundation Foods with the full nutrient column set. |
| `evaluation_briefs.json` | Nutritional briefs used by the evaluation scripts in `examples/`. |

## Ignored (not committed) — regenerate or download

These are large and reproducible, so they stay out of the repo:

- `standardized_branded_foods.csv` (~456 MB) — standardized USDA **Branded** Foods.
  Derived from the FoodData Central branded-foods dump (see notebooks
  `notebooks/model_branded.py` / `notebooks/usda_branded.ipynb`).
- `FoodData_Central_branded_food_json_*.json` (~3 GB) and
  `FoodData_Central_foundation_food_json_*.json` — raw USDA FoodData Central
  downloads. Get them from <https://fdc.nal.usda.gov/download-datasets.html>.
- `chroma_artifacts/`, `chroma_branded_*` — Chroma vector stores (multi-GB).
  Rebuild with `python examples/build_vector_databases.py`.
- `tcac_web.pdf` and other source PDFs.

> If you add new small reference files that should be committed, add a matching
> `!data/<file>` negation in the repo root `.gitignore`.
