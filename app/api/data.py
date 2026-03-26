import logging
import threading

import pandas as pd
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from app.config import ALLOWED_TABLES
from app.pipeline.runner import run_pipeline
from app.state import state

log = logging.getLogger(__name__)
router = APIRouter()


@router.post("/data/batch")
async def data_batch(request: Request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "invalid json"}, status_code=400)

    version = body.get("version")
    table = body.get("table")
    batch_id = body.get("batch_id")
    total_batches = body.get("total_batches")
    records = body.get("records")

    if any(v is None for v in (version, table, batch_id, total_batches, records)):
        return JSONResponse({"error": "missing required field"}, status_code=400)
    if table not in ALLOWED_TABLES:
        return JSONResponse({"error": f"unknown table: {table}"}, status_code=400)
    if not isinstance(records, list):
        return JSONResponse({"error": "records must be an array"}, status_code=400)

    with state.lock:
        if version in state.committed_versions:
            return JSONResponse({"status": "accepted", "table": table, "batch_id": batch_id})

        state.batch_buffer[(version, table, batch_id)] = pd.DataFrame(records) if records else pd.DataFrame()
        state.batch_meta.setdefault(version, {}).setdefault(table, set()).add(batch_id)

    return JSONResponse({"status": "accepted", "table": table, "batch_id": batch_id})


@router.post("/data/commit")
async def data_commit(request: Request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "invalid json"}, status_code=400)

    version = body.get("version")
    if version is None:
        return JSONResponse({"error": "missing version"}, status_code=400)

    with state.lock:
        if version in state.committed_versions:
            tables_received = sorted(state.batch_meta.get(version, {}).keys())
            return JSONResponse({"status": "accepted", "tables_received": tables_received})

        state.committed_versions.add(version)
        tables_received = sorted(state.batch_meta.get(version, {}).keys())

    log.info("commit %s, tables: %s", version, tables_received)
    t = threading.Thread(target=run_pipeline, args=(version,), daemon=True)
    with state.lock:
        state.pipeline_thread = t
    t.start()

    return JSONResponse({"status": "accepted", "tables_received": tables_received})
