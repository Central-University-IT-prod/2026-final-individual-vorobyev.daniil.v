import logging

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from app.model.predictor import predict_lookalike
from app.state import state

log = logging.getLogger(__name__)
router = APIRouter()


def _validate_request(body):
    mid = body.get("merchant_id")
    oid = body.get("offer_id")
    top_n = body.get("top_n")
    if mid is None or oid is None or top_n is None:
        return None, None, None, "missing required fields"
    if not isinstance(top_n, int) or not 1 <= top_n <= 1000:
        return None, None, None, "top_n must be integer 1..1000"
    return mid, oid, top_n, None


def _build_response(merchant_id, offer_id, audience, reasons, model_version):
    return {
        "merchant_id": merchant_id,
        "offer_id": offer_id,
        "audience": audience or [],
        "audience_size": len(audience) if audience else 0,
        "model_version": model_version or state.model_version or "0",
        "reasons": reasons or [{"feature": "unknown", "impact": 0.0}],
    }


@router.post("/lookalike")
async def lookalike(request: Request):
    if state.model is None:
        return JSONResponse({"error": "model not ready"}, status_code=503)
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "invalid json"}, status_code=400)

    mid, oid, top_n, err = _validate_request(body)
    if err:
        return JSONResponse({"error": err}, status_code=400)

    audience, reasons, mv = predict_lookalike(mid, oid, top_n)
    if mv == "model_not_ready":
        return JSONResponse({"error": "model not ready"}, status_code=503)
    if audience is None:
        return JSONResponse({"error": "merchant or offer not found"}, status_code=404)

    return JSONResponse(_build_response(mid, oid, audience, reasons, mv))


@router.post("/lookalike/batch")
async def lookalike_batch(request: Request):
    if state.model is None:
        return JSONResponse({"error": "model not ready"}, status_code=503)
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "invalid json"}, status_code=400)

    reqs = body.get("requests")
    if not reqs or not isinstance(reqs, list):
        return JSONResponse({"error": "requests must be a non-empty array"}, status_code=400)

    results = []
    for r in reqs:
        mid, oid, top_n, err = _validate_request(r)
        if err:
            return JSONResponse({"error": err}, status_code=400)
        audience, reasons, mv = predict_lookalike(mid, oid, top_n)
        results.append(_build_response(mid, oid, audience, reasons, mv))

    return JSONResponse({"results": results})
