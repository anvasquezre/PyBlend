# PyBlend — Automated Powder-Blend Formulation

> **Automated Formulation of Powder Blends via Hybrid Semantic–Lexical–Nutritional Retrieval and Language Agents: System Design and In-Silico Evaluation**

PyBlend is the research artifact behind a doctoral thesis (Universidad Nacional de Colombia,
Agrosciences) on automating the *ideation* phase of dehydrated powdered-food development. Given a
nutritional brief written in natural language, it produces an optimized powder-blend formulation,
the raw ingredient loads needed for the dehydration process, and a fully auditable trace of every
selection and optimization decision.

The accompanying doctoral manuscript (Spanish, with an English preprint variant) is not included
in this repository.

---

## Overview

Powder-blend design must balance nutritional targets, raw-material cost, process constraints, and
traceability over a large, heterogeneous ingredient space. In industrial practice this exploration
is largely manual and empirical, which slows development and makes decisions hard to reproduce.

PyBlend asks: *can an orchestrated flow that couples LLM-assisted remote research, hybrid
semantic–lexical–nutritional retrieval, and constrained multi-objective optimization automatically
generate powder-blend formulations that meet the nutritional and cost requirements expressed in a
text brief, with full traceability of the decision process?*

The system is a **typed-state directed acyclic graph (LangGraph)** coupling three modules:

1. **Remote research** — LLM agents with web search and document synthesis (OpenAI Responses API
   via a planning → deep-research → formatter model chain) that propose candidate ingredients and
   findings with citations.
2. **Hybrid retrieval** over the USDA **FoodData Central** corpus — dense semantic embeddings,
   TF-IDF lexical search, and numeric nutrition vectors (ChromaDB), followed by an agentic step
   that fuses and selects candidates from the remote and local branches.
3. **Optimization** — a constrained multi-objective **nonlinear least-squares** solver over raw
   ingredient masses, coupled to a first-order **dehydration** mass-balance model.

The operational output is the dehydrated formulation, the raw ingredient loads for the dehydration
process, and an auditable decision trace.

## Key results (in-silico evaluation)

Evaluated on a benchmark of **N = 10** nutritional briefs across three retrieval configurations
(web search, dense embeddings, agentic fusion):

- **Dense embeddings** reach precision@10 = 0.40 and outperform agentic fusion on precision@20
  (*p* = 0.012, Wilcoxon), but with high variability across briefs (σ = 0.22).
- **Agentic fusion** produces more uniform precision (σ = 0.04) and is resilient to local-retrieval
  failures.
- The **optimizer** achieves full nutritional compliance in 30% of briefs and reduces the residual
  norm by 35–97% relative to the seed recipe.
- Two full-traceability case studies, including an infant-nutrition brief with regulatory
  constraints (CODEX STAN 074-1981, INVIMA).

Identified barriers to stricter regulatory briefs: micronutrient coverage of the corpus and the
first-order dehydration model. See the paper for full details.

## Architecture

The pipeline is a LangGraph typed-state DAG. The compiled graph executes these nodes in order:

```
extract_criteria → collect_constraints → vector_search → deep_search → insight_merger
  → resolver → constraint_annotator → seed_recipe → optimizer → raw_ingredient_resolver
```

![System overview](diagrams/langgraph_powder_blend_flow.png)

Each stage maps to a module and to a per-step diagram in [`diagrams/`](diagrams/):

| Step | Node | Purpose | Module |
|------|------|---------|--------|
| 1 | `extract_criteria` | Structure the natural-language brief into typed targets (per 100 g) | [`src/deepsearch/criteria_extraction.py`](src/deepsearch/criteria_extraction.py) |
| 2 | (runtime) | LangGraph typed-state orchestration | [`workflows/powder_blend_langgraph.py`](workflows/powder_blend_langgraph.py) |
| 3 | `deep_search` | Remote LLM research (plan → deep research → format, web + file search) | [`src/deepsearch/service.py`](src/deepsearch/service.py) |
| 4 | `vector_search` | Local hybrid retrieval (dense + TF-IDF + nutrition) | [`src/deepsearch/local_service.py`](src/deepsearch/local_service.py), [`src/repositories/`](src/repositories/) |
| 5 | `insight_merger` | Fuse and rank remote + local candidates | [`src/deepsearch/insight_merger_service.py`](src/deepsearch/insight_merger_service.py) |
| 6 | `resolver` | Map candidate names to repository ingredient IDs (fuzzy + web fallback) | [`src/deepsearch/resolver_agent.py`](src/deepsearch/resolver_agent.py) |
| 7 | `constraint_annotator` | Assign per-ingredient bounds, exclusions, mandatory inclusions | [`workflows/powder_blend_langgraph.py`](workflows/powder_blend_langgraph.py) |
| 8 | `optimizer` | Constrained nonlinear least-squares over raw masses + dehydration model | [`src/recipe_optimization/least_squares_optimizer.py`](src/recipe_optimization/least_squares_optimizer.py), [`src/unit_operations/dehydration.py`](src/unit_operations/dehydration.py) |
| 9 | `raw_ingredient_resolver` | Emit final artifacts: dehydrated blend + raw loads + trace | [`src/deepsearch/raw_ingredient_resolver_service.py`](src/deepsearch/raw_ingredient_resolver_service.py) |

> **Design vs. implementation note.** The diagrams describe the *intended* design: the remote and
> local research branches are drawn as parallel (fork/join), and the optimizer step is labeled
> "LP/MIP." The *compiled* graph runs the two research branches sequentially
> (`vector_search → deep_search`), and the optimizer wired into the pipeline is a **scipy nonlinear
> least-squares** solver (Trust-Region Reflective, box-constrained). A **genetic-algorithm**
> optimizer is also available as a standalone alternative in the library
> ([`src/recipe_optimization/optimizer.py`](src/recipe_optimization/optimizer.py)).

## Repository layout

| Path | Contents |
|------|----------|
| [`workflows/`](workflows/) | LangGraph graph builders (`powder_blend_langgraph.py`, `..._ls.py`) and the CLI runner (`run_powder_blend.py`) |
| [`src/deepsearch/`](src/deepsearch/) | LLM research, retrieval, insight merging, and resolver services |
| [`src/recipe_optimization/`](src/recipe_optimization/) | Optimizers (least-squares, genetic, memetic), fitness, Derringer desirability functions |
| [`src/repositories/`](src/repositories/) | Vector-store construction and querying over USDA FoodData Central; CSV ingredient repository |
| [`src/nutritional_analysis/`](src/nutritional_analysis/) | Nutritional profile computation |
| [`src/unit_operations/`](src/unit_operations/) | `dehydration.py` mass-balance model |
| [`src/models/`](src/models/), [`src/core/`](src/core/) | Pydantic domain models; settings (`get_settings`, `default_llm`) |
| [`app/`](app/) | FastAPI "Powder Blend R&D Dashboard" (browse / launch / resume runs, render reports) |
| [`data/`](data/) | Small reference tables (`ingredients.csv`, USDA foundation, evaluation briefs); bulk data is ignored — see [`data/README.md`](data/README.md) |
| [`diagrams/`](diagrams/) | PlantUML sources and rendered architecture/case-study figures |
| [`examples/`](examples/) | ~25 demo and evaluation scripts |
| [`outputs/`](outputs/) | Timestamped run results, resumable checkpoints, evaluation reports |
| [`notebooks/`](notebooks/) | USDA / ICBF data exploration |

## Installation

Requires **Python ≥ 3.12**. The project is managed with [`uv`](https://docs.astral.sh/uv/)
([`pyproject.toml`](pyproject.toml), [`uv.lock`](uv.lock)):

```bash
uv sync
```

The core pipeline uses an OpenAI-backed stack (LangChain, LangGraph, LiteLLM,
`sentence-transformers`, scikit-learn, ChromaDB). Create a `.env` file with an OpenAI key
(loaded by [`src/core/settings.py`](src/core/settings.py)):

```bash
OPENAI_API_KEY=sk-...
```

> The legacy [`requirements.txt`](requirements.txt) powers only the older Reflex UI (see
> [Legacy web UI](#legacy-web-ui)), not the LangGraph pipeline.

## Data setup

The USDA FoodData Central JSON exports and the ingredient database live in [`data/`](data/), along
with three prebuilt Chroma vector stores:

- `data/chroma_branded_nutrition_2` — numeric nutrition vectors
- `data/chroma_branded_tfidf_3` — TF-IDF lexical index
- `data/chroma_artifacts` — dense semantic embeddings

To rebuild the vector stores from the source corpus:

```bash
python examples/build_vector_databases.py
```

(The underlying toolkit is [`src/repositories/vector_databases.py`](src/repositories/vector_databases.py).)

## Usage

### CLI pipeline (recommended)

```bash
# Run with a custom brief
python -m workflows.run_powder_blend "Vegan high-protein blend, max $10/100g, 5-7 ingredients"

# Run with the default brief
python -m workflows.run_powder_blend

# Resume from the last checkpoint after an interruption
python -m workflows.run_powder_blend --resume
```

On success the final state is saved to `outputs/powder_blend_result_run-<timestamp>.json`. On
failure or interruption, partial state is dumped to
`outputs/powder_blend_checkpoint_run-<timestamp>.json` for later resume.

### FastAPI dashboard

An interactive dashboard to browse runs, launch/resume the pipeline, edit criteria and
ingredients, and render per-run reports:

```bash
.venv/bin/uvicorn app.server:app --reload --port 8000
```

Then open <http://localhost:8000>.

The **Run Dashboard** lists every workflow output and lets you launch a new run from a
natural-language brief:

![Run Dashboard](screenshots/dashboard.png)

Each run opens a full **report** — the brief, the pipeline trace, retrieval and merge results,
resolved ingredients, and the optimization output:

![Report — brief, pipeline, and ingredient discovery](screenshots/report-overview.png)

![Report — resolved ingredients, optimization results, and raw spray-drying inputs](screenshots/report-results.png)

### Python API (standalone optimizer)

The optimization library can be used directly:

```python
from src.recipe_optimization.optimizer import RecipeOptimizer
from src.repositories import CSVIngredientRepository

repo = CSVIngredientRepository("data/ingredients.csv")
optimizer = RecipeOptimizer(repo, criteria, config)
result = optimizer.optimize()
for recipe in result.optimized_recipes:
    print(recipe)
```

See [`main.py`](main.py) and the scripts in [`examples/`](examples/) for complete, runnable
configurations.

## Outputs

Each run in [`outputs/`](outputs/) produces:

- `powder_blend_result_run-<timestamp>.json` — the completed formulation: dehydrated blend, raw
  ingredient loads, and the decision trace.
- `powder_blend_checkpoint_run-<timestamp>.json` — resumable partial state (records
  `current_node` / `next`) written on progress or failure.

Aggregate evaluation reports are written as Markdown (e.g. `nutrition_cost_eval.md`,
retrieval-evaluation reports, and a Colombian price report).

## Reproducing the paper

- **Benchmark briefs:** [`data/evaluation_briefs.json`](data/evaluation_briefs.json) (N = 10).
- **Batch runs:** [`examples/schedule_brief_runs.py`](examples/schedule_brief_runs.py).
- **Retrieval evaluation:** [`examples/evaluate_embedding_retrieval.py`](examples/evaluate_embedding_retrieval.py),
  [`examples/evaluate_websearch_merge_from_runs.py`](examples/evaluate_websearch_merge_from_runs.py).
- **Optimization / nutrition-cost evaluation:**
  [`examples/evaluate_nutrition_cost_from_runs.py`](examples/evaluate_nutrition_cost_from_runs.py).
- **Figures:** [`examples/generate_case_study_figures.py`](examples/generate_case_study_figures.py),
  [`examples/generate_methodology_figures.py`](examples/generate_methodology_figures.py).
- **Diagrams:** regenerate from the `.puml` sources in [`diagrams/`](diagrams/) with the bundled
  `plantuml.jar` (`java -jar plantuml.jar diagrams/*.puml`).

## Legacy web UI

An earlier interactive [Reflex](https://reflex.dev/) app (nutritional targets, GA parameters) is
kept for reference. Launch it via `python main.py` (menu option 1) or `reflex run` (port 3000). See
[`WEB_APP_README.md`](WEB_APP_README.md) and [`REFLEX_APP_GUIDE.md`](REFLEX_APP_GUIDE.md). It drives
the standalone optimizer library, not the LangGraph pipeline.

## Citation

If you use PyBlend in your research, please cite the accompanying paper:

```bibtex
@misc{pyblend,
  title  = {Automated Formulation of Powder Blends via Hybrid Semantic--Lexical--Nutritional
            Retrieval and Language Agents: System Design and In-Silico Evaluation},
  author = {Vargas Carmona, Maria Isabel and Vasquez Restrepo, Andres and
            Cortes Rodriguez, Misael and Gil Gonzales, Jesus Humberto},
  year   = {2026},
  note   = {Functional Foods Research Group (GAF), Universidad Nacional de Colombia,
            Sede Medell\'in}
}
```

Corresponding author: Maria Isabel Vargas Carmona (`mivargasc@unal.edu.co`).

## Status & acknowledgements

Research prototype from the Functional Foods Research Group (GAF), Universidad Nacional de Colombia
(Sede Medellín), advancing AI applied to food science. No `LICENSE` file is currently included;
contact the authors regarding reuse.
