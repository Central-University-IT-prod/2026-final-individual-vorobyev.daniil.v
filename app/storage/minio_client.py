import io
import logging

from minio import Minio
from minio.error import S3Error

from app.config import MINIO_ACCESS_KEY, MINIO_BUCKET, MINIO_ENDPOINT, MINIO_SECRET_KEY

log = logging.getLogger(__name__)
_client = None


def get_client():
    global _client
    if _client is None:
        _client = Minio(MINIO_ENDPOINT, access_key=MINIO_ACCESS_KEY,
                        secret_key=MINIO_SECRET_KEY, secure=False)
        try:
            if not _client.bucket_exists(MINIO_BUCKET):
                _client.make_bucket(MINIO_BUCKET)
        except S3Error as exc:
            log.warning("bucket init: %s", exc)
    return _client


def upload_bytes(key, data):
    get_client().put_object(MINIO_BUCKET, key, io.BytesIO(data), len(data))


def upload_dataframe(key, df):
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    buf.seek(0)
    get_client().put_object(MINIO_BUCKET, key, buf, buf.getbuffer().nbytes)


def download_bytes(key):
    resp = get_client().get_object(MINIO_BUCKET, key)
    try:
        return resp.read()
    finally:
        resp.close()
        resp.release_conn()


def ensure_bucket():
    c = get_client()
    try:
        for b in (MINIO_BUCKET, "mlflow-artifacts"):
            if not c.bucket_exists(b):
                c.make_bucket(b)
    except S3Error as exc:
        log.warning("bucket setup: %s", exc)
