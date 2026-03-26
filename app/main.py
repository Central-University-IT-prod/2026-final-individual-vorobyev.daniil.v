import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.data import router as data_router
from app.api.inference import router as inference_router
from app.api.monitoring import router as monitoring_router
from app.api.status import router as status_router

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app):
    for d in ("/app/data/raw", "/app/data/models", "/app/reports"):
        os.makedirs(d, exist_ok=True)
    try:
        from app.storage.minio_client import ensure_bucket
        ensure_bucket()
    except Exception as exc:
        log.warning("minio init (will retry): %s", exc)
    log.info("service up")
    yield


app = FastAPI(title="Look-a-Like Service", version="3.0", lifespan=lifespan)
app.include_router(status_router)
app.include_router(data_router)
app.include_router(inference_router)
app.include_router(monitoring_router)
