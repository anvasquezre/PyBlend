# Methodology: Powdered Blend Ideation to Optimization

This methodology formalizes the end-to-end pipeline used to ideate, validate, and optimize dehydrated powdered food blends. The approach integrates an LLM-driven research module, local vector similarity search, repository-backed ingredient resolution, and a constrained optimization step for nutrition and feasibility.

## Overview of the Workflow

The workflow follows the LangGraph design shown in [diagrams/langgraph_powder_blend_flow.puml](../diagrams/langgraph_powder_blend_flow.puml). It is executed as a sequence of nodes that transform an initial nutritional brief into a finalized powdered blend and a corresponding dehydration-ready raw mix.

## Step 1: Define the Nutritional Brief

The process starts with a concise requirement statement that includes:

- Target macronutrients (protein, fat, carbohydrates, fiber)
- Moisture goals for the final powder
- Cost constraints or target price per 100g
- Dietary tags (optional), such as vegan or gluten-free

These inputs are packaged into a structured request (see `DeepSearchRequest` in the deep search models) and become the constraints for both research and optimization.

## Step 2: Spawn the LangGraph Runtime

A LangGraph runtime orchestrates the pipeline. It runs research nodes in parallel, merges their outputs, then executes resolution, constraint annotation, and optimization in a linear sequence.

## Step 3: OpenAI Deep Search Node (Remote Research)

The remote deep research node is responsible for trend discovery and dehydration-related insights.

Implementation details:

- A planning phase generates high-specificity researcher instructions (planner model).
- A deep research phase executes web search and optionally file search using the OpenAI Responses API.
- A formatting phase converts the research narrative into a structured JSON payload containing:
  - Ingredient ideas with feasibility scores
  - Comparable recipes with similarity rationale
  - High-level insights and citations

This step emphasizes traceable sources and feasibility signals that can be used downstream.

## Step 4: Vector DB Similar Recipe Node (Local Retrieval)

In parallel, a local vector search module surfaces analogous products and frequently co-occurring ingredients from on-disk vector databases.

Key behaviors:

- Semantic query augmentation (optional) to improve recall
- Hybrid semantic and nutrition retrieval using local embeddings
- Reranking of results to improve relevance
- Construction of candidate ingredient ideas and recipe inspirations

This node provides grounded, dataset-specific signals that complement the remote research.

## Step 5: Insight Merger Node

The two research streams are reconciled into a unified candidate set. The merge process:

- Deduplicates ingredients and recipes
- Preserves the most credible sources
- Produces a proposed raw mix suitable for dehydration

The output is a single, consistent candidate list that the resolver can map to internal data.

## Step 6: Resolver Node (Repository Mapping)

Candidates are mapped into the internal ingredient repository. This ensures each item has a stable ID and a complete nutritional and cost profile.

Resolver responsibilities:

- Match external names to repository entries
- Detect missing items and propose replacements
- Normalize naming and categories to repository standards

This step guarantees that optimization operates on validated, structured data.

## Step 7: Constraint Annotator Node

Each resolved ingredient receives explicit bounds and feasibility constraints. Examples include:

- Minimum and maximum grams per ingredient
- Hard exclusions for incompatible items
- Bounds derived from moisture or processing limits

Feasibility checks are applied before optimization to avoid impossible or unstable formulations.

## Step 8: Optimization Node (RecipeOptimizerDehydratedFixed)

The optimizer computes the final mix, enforcing nutritional targets and dehydration constraints.

Core objectives:

- Meet target macronutrient ranges per 100g
- Respect total weight and moisture limits
- Minimize cost or maximize nutrient density
- Balance raw and dehydrated quantities

The optimizer returns both the powdered blend and the corresponding raw ingredient loads for dehydration.

## Step 9: Emission of Final Artifacts

The pipeline emits:

- An optimized powdered blend formulation
- A dehydration-ready raw ingredient load
- Supporting rationale and research citations

These outputs are suitable for prototype formulation, lab validation, or integration into downstream product design workflows.

## Reproducibility and Traceability

- Research steps include citations and can be re-run with the same query parameters.
- Local retrieval relies on versioned vector stores stored in the data folder.
- Ingredient data are managed via a repository pattern to ensure consistent access and testability.

## Notes on Scope

This methodology focuses on ideation and nutritional optimization. Sensory trials, processing validation, shelf-life testing, and regulatory review should be conducted as separate validation phases.
