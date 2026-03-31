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
    {"id": "extract_criteria",    "label": "Extract Criteria"},
    {"id": "collect_constraints", "label": "Collect Constraints"},
    {"id": "vector_search",       "label": "Vector Search"},
    {"id": "deep_search",         "label": "Web Deep Search"},
    {"id": "insight_merger",      "label": "Insight Merger"},
    {"id": "resolver",            "label": "Ingredient Resolver"},
    {"id": "constraint_annotator","label": "Constraint Annotator"},
    {"id": "seed_recipe",         "label": "Seed Recipe"},
    {"id": "optimizer",           "label": "Optimizer"},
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
        ("extract_criteria",     "Extract Criteria",     "criteria" in data),
        ("collect_constraints",  "Collect Constraints",  "target_moisture_percent" in data),
        ("vector_search",        "Vector Search",        "local_search_response" in data and data["local_search_response"]),
        ("deep_search",          "Web Deep Search",      "deep_search_response" in data and data["deep_search_response"]),
        ("insight_merger",       "Insight Merger",       "merged_response" in data and data["merged_response"]),
        ("resolver",             "Ingredient Resolver",  "resolved_ingredients" in data and data["resolved_ingredients"]),
        ("constraint_annotator", "Constraint Annotator", "resolved_ingredients" in data),
        ("seed_recipe",          "Seed Recipe",          "base_recipe" in data and data["base_recipe"]),
        ("optimizer",            "Optimizer",            "optimization_result" in data and data["optimization_result"]),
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
        }
    else:
        data = raw
        meta = {}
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


def _write_stub_checkpoint(thread_id: str, brief: str | None) -> None:
    """Write an empty checkpoint file immediately so the run appears on the dashboard."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUTS_DIR / f"powder_blend_checkpoint_{thread_id}.json"
    payload = {
        "thread_id": thread_id,
        "timestamp": datetime.now().isoformat(),
        "brief": brief,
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

    thread_id = f"run-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    job_id = _register_job(thread_id)
    _write_stub_checkpoint(thread_id, brief)

    async def _task() -> None:
        try:
            # Lazy import keeps server startup fast
            from workflows.run_powder_blend import run, _dump_result  # noqa: PLC0415
            state, tid = await asyncio.to_thread(run, brief, thread_id)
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

    if not checkpoint:
        raise HTTPException(status_code=400, detail="checkpoint filename required")

    # Resolve thread_id from the checkpoint file
    cp_path = OUTPUTS_DIR / checkpoint
    if not cp_path.exists():
        raise HTTPException(status_code=404, detail=f"Checkpoint not found: {checkpoint}")
    cp_data = json.loads(cp_path.read_text())
    thread_id = cp_data.get("thread_id", f"run-{datetime.now().strftime('%Y%m%d-%H%M%S')}")

    job_id = _register_job(thread_id)

    async def _task() -> None:
        try:
            from workflows.run_powder_blend import resume, _dump_result  # noqa: PLC0415
            state, tid = await asyncio.to_thread(resume, cp_path, from_node)
            _dump_result(state, tid)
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
