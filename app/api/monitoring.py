from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.state import state

router = APIRouter()


@router.get("/monitoring/drift")
async def drift_status():
    with state.lock:
        return JSONResponse(dict(state.drift_info))


@router.get("/monitoring/data-quality")
async def data_quality():
    with state.lock:
        return JSONResponse(dict(state.quality_info))
