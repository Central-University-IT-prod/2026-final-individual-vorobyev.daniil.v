from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.state import state

router = APIRouter()


@router.get("/ready")
async def ready():
    return JSONResponse({"status": "ok"})


@router.get("/status")
async def status():
    with state.lock:
        return JSONResponse({
            "ready": state.model is not None or state.ready,
            "model_version": state.model_version or "0",
            "data_version": state.data_version or "",
            "pipeline_status": state.pipeline_status,
        })


@router.get("/model/info")
async def model_info():
    with state.lock:
        return JSONResponse({
            "model_name": state.model_name,
            "model_version": state.model_version or "0",
            "trained_on": state.trained_on or "",
            "features_count": state.features_count,
            "train_metrics": state.train_metrics,
        })


@router.get("/experiments")
async def experiments():
    with state.lock:
        return JSONResponse({"experiments": list(state.experiments)})
