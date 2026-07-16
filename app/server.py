"""FastAPI server for visualising powder-blend workflow results.

Usage
-----
    .venv/bin/uvicorn app.server:app --reload --port 8000
"""

from __future__ import annotations

import asyncio
import json
import re
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
TEMPLATES_DIR = Path(__file__).parent / "templates"
STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="Powder Blend R&D Dashboard")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
templates = Jinja2Templates(directory=TEMPLATES_DIR)

# ---------------------------------------------------------------------------
# Job tracking
# ---------------------------------------------------------------------------

_jobs: dict[str, dict[str, Any]] = {}
_jobs_lock = threading.Lock()

RESUME_NODES = [
    {"id": "extract_criteria",         "label": "Extract Criteria"},
    {"id": "collect_constraints",      "label": "Collect Constraints"},
    {"id": "vector_search",            "label": "Vector Search"},
    {"id": "deep_search",              "label": "Web Deep Search"},
    {"id": "insight_merger",           "label": "Insight Merger"},
    {"id": "resolver",                 "label": "Ingredient Resolver"},
    {"id": "constraint_annotator",     "label": "Constraint Annotator"},
    {"id": "seed_recipe",              "label": "Seed Recipe"},
    {"id": "optimizer",                "label": "Optimizer"},
    {"id": "raw_ingredient_resolver",  "label": "Raw Ingredient Resolver"},
]


def _register_job(thread_id: str) -> str:
    job_id = str(uuid.uuid4())
    with _jobs_lock:
        _jobs[job_id] = {
            "status": "running",
            "thread_id": thread_id,
            "started": datetime.now().isoformat(),
            "result_file": None,
            "error": None,
        }
    return job_id


def _complete_job(job_id: str, result_file: str) -> None:
    with _jobs_lock:
        _jobs[job_id].update({"status": "completed", "result_file": result_file,
                               "finished": datetime.now().isoformat()})


def _fail_job(job_id: str, error: str) -> None:
    with _jobs_lock:
        _jobs[job_id].update({"status": "failed", "error": error,
                               "finished": datetime.now().isoformat()})


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_json(filename: str) -> dict[str, Any]:
    path = OUTPUTS_DIR / filename
    if not path.exists() or path.suffix != ".json":
        raise HTTPException(status_code=404, detail=f"File not found: {filename}")
    raw = path.read_text()
    # Python's json doesn't parse NaN; replace bare NaN with null first
    clean = re.sub(r"\bNaN\b", "null", raw)
    return json.loads(clean)


def _resolve_state(raw: dict[str, Any]) -> dict[str, Any]:
    if "state" in raw and isinstance(raw["state"], dict):
        return raw["state"]
    return raw


def _list_outputs() -> list[dict[str, Any]]:
    files = sorted(OUTPUTS_DIR.glob("*.json"), reverse=True)
    results = []
    for f in files:
        kind = "result" if "result" in f.name else "checkpoint"
        m = re.search(r"run-(\d{8}-\d{6})", f.name)
        ts = None
        if m:
            try:
                ts = datetime.strptime(m[1], "%Y%m%d-%H%M%S").strftime(
                    "%Y-%m-%d %H:%M:%S"
                )
            except ValueError:
                pass
        stat = f.stat()
        # For checkpoint files small enough to parse cheaply, surface the
        # "running" status so freshly submitted jobs appear on the dashboard.
        current_node_label = None
        if kind == "checkpoint" and stat.st_size < 512 * 1024:
            try:
                raw = json.loads(f.read_text())
                if raw.get("status") == "running":
                    kind = "running"
                    current_node_label = raw.get("current_node_label")
            except Exception:
                pass
        results.append(
            {
                "filename": f.name,
                "kind": kind,
                "timestamp": ts or datetime.fromtimestamp(stat.st_mtime).strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                "size_kb": round(stat.st_size / 1024, 1),
                "current_node_label": current_node_label,
            }
        )
    return results


def _pipeline_status(data: dict) -> list[dict]:
    """Return ordered node status for the pipeline visualisation."""
    nodes = [
        ("extract_criteria",        "Extract Criteria",        "criteria" in data),
        ("collect_constraints",     "Collect Constraints",     "target_moisture_percent" in data),
        ("vector_search",           "Vector Search",           "local_search_response" in data and data["local_search_response"]),
        ("deep_search",             "Web Deep Search",         "deep_search_response" in data and data["deep_search_response"]),
        ("insight_merger",          "Insight Merger",          "merged_response" in data and data["merged_response"]),
        ("resolver",                "Ingredient Resolver",     "resolved_ingredients" in data and data["resolved_ingredients"]),
        ("constraint_annotator",    "Constraint Annotator",    "resolved_ingredients" in data),
        ("seed_recipe",             "Seed Recipe",             "base_recipe" in data and data["base_recipe"]),
        ("optimizer",               "Optimizer",               "optimization_result" in data and data["optimization_result"]),
        ("raw_ingredient_resolver", "Raw Ingredient Resolver", "raw_recipe" in data and data["raw_recipe"]),
    ]
    return [{"id": n, "label": l, "done": d} for n, l, d in nodes]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    files = _list_outputs()
    return templates.TemplateResponse(request, "index.html", {"files": files})


@app.get("/report/{filename}", response_class=HTMLResponse)
async def report(request: Request, filename: str):
    raw = _load_json(filename)
    if "state" in raw and isinstance(raw["state"], dict):
        data = raw["state"]
        meta = {
            "brief": raw.get("brief"),
            "error": raw.get("error"),
            "traceback": raw.get("traceback"),
            "next": raw.get("next") or [],
            "thread_id": raw.get("thread_id"),
            "status": raw.get("status"),
            "current_node_label": raw.get("current_node_label"),
            "edit_source": "checkpoint",
        }
    else:
        data = raw
        meta = {"edit_source": "result"}
    pipeline = _pipeline_status(data)
    if meta.get("next"):
        failing = set(meta["next"])
        for node in pipeline:
            if node["id"] in failing and not node["done"]:
                node["failing"] = True
    return templates.TemplateResponse(
        request, "report.html",
        {"data": data, "filename": filename, "pipeline": pipeline, "meta": meta,
         "resume_nodes": RESUME_NODES},
    )


@app.get("/api/outputs/{filename}")
async def raw_json(filename: str):
    data = _load_json(filename)
    return JSONResponse(content=data)


# ---------------------------------------------------------------------------
# Workflow API
# ---------------------------------------------------------------------------


def _write_stub_checkpoint(
    thread_id: str, brief: str | None, optimizer_strategy: str = "desirability"
) -> None:
    """Write an empty checkpoint file immediately so the run appears on the dashboard."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUTS_DIR / f"powder_blend_checkpoint_{thread_id}.json"
    payload = {
        "thread_id": thread_id,
        "timestamp": datetime.now().isoformat(),
        "brief": brief,
        "optimizer_strategy": optimizer_strategy,
        "status": "running",
        "next": [],
        "error": None,
        "traceback": "",
        "state": {},
    }
    path.write_text(json.dumps(payload, indent=2))


@app.post("/api/run")
async def api_run(request: Request):
    body = await request.json()
    brief: str | None = body.get("brief") or None
    optimizer_strategy: str = body.get("optimizer_strategy") or "desirability"

    thread_id = f"run-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    job_id = _register_job(thread_id)
    _write_stub_checkpoint(thread_id, brief, optimizer_strategy)

    async def _task() -> None:
        try:
            # Lazy import keeps server startup fast
            from workflows.run_powder_blend import _dump_result, run  # noqa: PLC0415
            state, tid = await asyncio.to_thread(
                run, brief, thread_id, optimizer_strategy
            )
            _dump_result(state, tid)
            # Remove the stub checkpoint — the result file is the canonical output
            stub = OUTPUTS_DIR / f"powder_blend_checkpoint_{tid}.json"
            if stub.exists():
                stub.unlink(missing_ok=True)
            _complete_job(job_id, f"powder_blend_result_{tid}.json")
        except Exception as exc:
            _fail_job(job_id, str(exc))

    asyncio.create_task(_task())
    return JSONResponse({"job_id": job_id, "thread_id": thread_id})


@app.post("/api/resume")
async def api_resume(request: Request):
    body = await request.json()
    checkpoint: str | None = body.get("checkpoint")
    from_node: str | None = body.get("from_node") or None
    # optimizer_strategy defaults to whatever is stored in the checkpoint
    optimizer_strategy: str | None = body.get("optimizer_strategy") or None

    if not checkpoint:
        raise HTTPException(status_code=400, detail="checkpoint filename required")

    # Resolve thread_id from the checkpoint file
    cp_path = OUTPUTS_DIR / checkpoint
    if not cp_path.exists():
        raise HTTPException(status_code=404, detail=f"Checkpoint not found: {checkpoint}")
    cp_data = json.loads(cp_path.read_text())
    thread_id = cp_data.get("thread_id", f"run-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}")
    # Use checkpoint's stored strategy unless caller explicitly overrides
    resolved_strategy = optimizer_strategy or cp_data.get("optimizer_strategy", "desirability")

    job_id = _register_job(thread_id)

    async def _task() -> None:
        try:
            from workflows.run_powder_blend import _dump_result, resume  # noqa: PLC0415
            state, tid = await asyncio.to_thread(
                resume, cp_path, from_node, resolved_strategy
            )
            _dump_result(state, tid)
            _complete_job(job_id, f"powder_blend_result_{tid}.json")
        except Exception as exc:
            _fail_job(job_id, str(exc))

    asyncio.create_task(_task())
    return JSONResponse({"job_id": job_id, "thread_id": thread_id})


# ── Ingredient repository (lazy singleton) ─────────────────────────────────
_INGREDIENT_CSV = PROJECT_ROOT / "data" / "ingredients.csv"
_repo: dict = {"instance": None}
_repo_lock = threading.Lock()

def _get_repo():
    if _repo["instance"] is None:
        with _repo_lock:
            if _repo["instance"] is None:
                from src.repositories.csv_repository import (
                    CSVIngredientRepository,  # noqa: PLC0415
                )
                _repo["instance"] = CSVIngredientRepository(str(_INGREDIENT_CSV))
    return _repo["instance"]


# ── Checkpoint edit endpoints ───────────────────────────────────────────────

@app.get("/api/ingredients/search")
async def search_ingredients(q: str = "", limit: int = 20):
    """Search the ingredient CSV database by name or category."""
    repo = _get_repo()
    all_ings = repo.get_all()
    q_lower = q.lower().strip()
    matches = (
        [i for i in all_ings if q_lower in i.name.lower() or q_lower in i.category.lower()]
        if q_lower else all_ings
    )
    return JSONResponse([
        {
            "id": i.id,
            "name": i.name,
            "category": i.category,
            "protein_g": round(i.nutritional_profile.macronutrients.protein_g, 1),
            "carbohydrate_g": round(i.nutritional_profile.macronutrients.carbohydrate_g, 1),
            "fat_g": round(i.nutritional_profile.macronutrients.fat_g, 1),
            "energy_kcal": round(i.nutritional_profile.macronutrients.energy_kcal, 1),
            "cost_per_kg_usd": round(i.cost_per_kg_usd, 2),
        }
        for i in matches[:limit]
    ])


def _resolved_slim_with_bounds(
    resolved_raw: list, mandatory_ids_list: list
) -> list[dict]:
    """
    Build a slim ingredient list that includes editable quantity bounds.

    Priority for bounds:
    1. mandatory_ingredient_ids (written by constraint_annotator — most authoritative)
    2. process_constraints on the ingredient object (DB defaults)
    """
    bounds: dict[str, tuple] = {}
    for item in mandatory_ids_list or []:
        if isinstance(item, dict):
            iid = item.get("ingredient_id", "")
            if iid:
                bounds[iid] = (item.get("min_quantity_g"), item.get("max_quantity_g"))

    result = []
    for r in resolved_raw:
        if not isinstance(r, dict):
            continue
        rid = r.get("id", "")
        if rid in bounds:
            min_qty, max_qty = bounds[rid]
        else:
            pc = r.get("process_constraints") or {}
            min_qty = pc.get("min_qty_per_100_g")
            max_qty = pc.get("max_qty_per_100_g")
        result.append({
            "id": rid,
            "name": r.get("name", ""),
            "category": r.get("category", ""),
            "min_qty": min_qty,
            "max_qty": max_qty,
        })
    return result


def _resolve_ingredient_list(body: dict, repo) -> list[dict] | None:
    """
    Resolve the resolved_ingredients list from a POST body, patching
    process_constraints with any user-supplied min_qty / max_qty bounds.

    Accepts:
      resolved_ingredients: [{id, min_qty?, max_qty?}, ...]   (new format)
      resolved_ingredient_ids: [id, ...]                       (legacy format)

    Returns None when neither key is present (caller should not overwrite).
    """
    items = body.get("resolved_ingredients")
    if items is None:
        legacy = body.get("resolved_ingredient_ids")
        if not legacy:
            return None
        items = [{"id": iid} for iid in legacy]

    resolved = []
    for item in items:
        ing_id = item.get("id") if isinstance(item, dict) else str(item)
        ing = repo.get_by_id(str(ing_id))
        if ing is None:
            raise HTTPException(status_code=400, detail=f"Ingredient not found: {ing_id}")
        ing_dict = ing.model_dump()
        if isinstance(item, dict):
            min_qty = item.get("min_qty")
            max_qty = item.get("max_qty")
            if min_qty is not None or max_qty is not None:
                pc = ing_dict.setdefault("process_constraints", {}) or {}
                ing_dict["process_constraints"] = pc
                if min_qty is not None:
                    pc["min_qty_per_100_g"] = float(min_qty)
                if max_qty is not None:
                    pc["max_qty_per_100_g"] = float(max_qty)
        resolved.append(ing_dict)
    return resolved


@app.get("/api/checkpoint/{filename}/edit")
async def get_checkpoint_edit(filename: str):
    """Return the editable fields of a checkpoint: criteria + resolved ingredients."""
    cp_path = OUTPUTS_DIR / filename
    if not cp_path.exists() or cp_path.suffix != ".json":
        raise HTTPException(status_code=404, detail=f"Checkpoint not found: {filename}")
    try:
        data = json.loads(cp_path.read_text())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to read checkpoint: {exc}")

    state = data.get("state") or {}
    resolved_raw = state.get("resolved_ingredients") or []
    criteria = state.get("criteria") or {}
    mandatory_ids = (criteria.get("ingredient_constraints") or {}).get("mandatory_ingredient_ids", [])
    return JSONResponse({
        "criteria": criteria,
        "target_moisture_percent": state.get("target_moisture_percent"),
        "resolved_ingredients": _resolved_slim_with_bounds(resolved_raw, mandatory_ids),
    })


@app.get("/api/result/{filename}/edit")
async def get_result_edit(filename: str):
    """Return editable fields for a completed result."""
    raw = _load_json(filename)
    state = _resolve_state(raw)
    resolved_raw = state.get("resolved_ingredients") or []
    criteria = state.get("criteria") or {}
    mandatory_ids = (criteria.get("ingredient_constraints") or {}).get("mandatory_ingredient_ids", [])
    return JSONResponse({
        "criteria": criteria,
        "target_moisture_percent": state.get("target_moisture_percent"),
        "resolved_ingredients": _resolved_slim_with_bounds(resolved_raw, mandatory_ids),
    })


@app.post("/api/checkpoint/{filename}/edit")
async def save_checkpoint_edit(filename: str, request: Request):
    """Overwrite criteria and resolved_ingredients in a checkpoint file."""
    cp_path = OUTPUTS_DIR / filename
    if not cp_path.exists() or cp_path.suffix != ".json":
        raise HTTPException(status_code=404, detail=f"Checkpoint not found: {filename}")

    body = await request.json()
    new_criteria = body.get("criteria")
    target_moisture = body.get("target_moisture_percent")

    repo = _get_repo()
    resolved_ingredients = _resolve_ingredient_list(body, repo)

    try:
        data = json.loads(cp_path.read_text())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to read checkpoint: {exc}")

    state = data.setdefault("state", {})

    if new_criteria is not None:
        # Preserve mandatory_ingredient_ids — the workflow nodes manage them
        existing_criteria = state.get("criteria") or {}
        existing_ic = existing_criteria.get("ingredient_constraints") or {}
        if "ingredient_constraints" in new_criteria:
            new_criteria["ingredient_constraints"].setdefault(
                "mandatory_ingredient_ids",
                existing_ic.get("mandatory_ingredient_ids", []),
            )
        state["criteria"] = new_criteria

    if resolved_ingredients is not None:
        state["resolved_ingredients"] = resolved_ingredients

    if target_moisture is not None:
        state["target_moisture_percent"] = float(target_moisture)

    cp_path.write_text(json.dumps(data, indent=2, default=str))
    return JSONResponse({"ok": True})


@app.post("/api/result/{filename}/rerun")
async def rerun_from_result(filename: str, request: Request):
    """Create a new checkpoint from a result and launch a fresh run."""
    body = await request.json()
    new_criteria = body.get("criteria")
    target_moisture = body.get("target_moisture_percent")
    from_node: str | None = body.get("from_node") or None
    optimizer_strategy: str = body.get("optimizer_strategy") or "desirability"

    raw = _load_json(filename)
    state = _resolve_state(raw)

    repo = _get_repo()
    resolved_ingredients = _resolve_ingredient_list(body, repo)

    if new_criteria is not None:
        existing_criteria = state.get("criteria") or {}
        existing_ic = existing_criteria.get("ingredient_constraints") or {}
        if "ingredient_constraints" in new_criteria:
            new_criteria["ingredient_constraints"].setdefault(
                "mandatory_ingredient_ids",
                existing_ic.get("mandatory_ingredient_ids", []),
            )
        state["criteria"] = new_criteria

    if resolved_ingredients is not None:
        state["resolved_ingredients"] = resolved_ingredients

    if target_moisture is not None:
        state["target_moisture_percent"] = float(target_moisture)

    thread_id = f"run-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    job_id = _register_job(thread_id)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_path = OUTPUTS_DIR / f"powder_blend_checkpoint_{thread_id}.json"
    payload = {
        "thread_id": thread_id,
        "timestamp": datetime.now().isoformat(),
        "brief": state.get("criteria_prompt") or raw.get("brief"),
        "optimizer_strategy": optimizer_strategy,
        "status": "running",
        "next": [from_node] if from_node else ["optimizer"],
        "error": None,
        "traceback": "",
        "state": state,
    }
    checkpoint_path.write_text(json.dumps(payload, indent=2, default=str))

    async def _task() -> None:
        try:
            from workflows.run_powder_blend import _dump_result, resume  # noqa: PLC0415
            result_state, tid = await asyncio.to_thread(
                resume, checkpoint_path, from_node, optimizer_strategy
            )
            _dump_result(result_state, tid)
            _complete_job(job_id, f"powder_blend_result_{tid}.json")
        except Exception as exc:
            _fail_job(job_id, str(exc))

    asyncio.create_task(_task())
    return JSONResponse({"job_id": job_id, "thread_id": thread_id})


@app.get("/api/job/{job_id}")
async def api_job_status(job_id: str):
    with _jobs_lock:
        job = _jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    return JSONResponse(job)
