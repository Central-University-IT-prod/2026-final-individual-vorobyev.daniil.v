import logging
import os
import time
from datetime import datetime, timezone

import lightgbm as lgb
import numpy as np

from app.config import LGBM_PARAMS, MLFLOW_TRACKING_URI

log = logging.getLogger(__name__)


def train_model(X, y, groups, feature_names, data_version, model_version):
    if X.shape[0] == 0 or not groups:
        log.warning("empty data, skip")
        return None, {}

    n_groups = len(groups)
    split = max(1, int(n_groups * 0.8))
    train_end = sum(groups[:split])

    X_tr, y_tr = X[:train_end], y[:train_end]
    X_va, y_va = X[train_end:], y[train_end:]
    g_tr = groups[:split]
    g_va = groups[split:]

    train_ds = lgb.Dataset(X_tr, label=y_tr, group=g_tr, feature_name=feature_names, free_raw_data=False)
    params = dict(LGBM_PARAMS)
    n_rounds = params.pop("n_estimators", 800)
    cbs = [lgb.early_stopping(80, verbose=False), lgb.log_evaluation(period=0)]

    if X_va.shape[0] > 0 and g_va:
        val_ds = lgb.Dataset(X_va, label=y_va, group=g_va, reference=train_ds, free_raw_data=False)
        booster = lgb.train(params, train_ds, num_boost_round=n_rounds,
                            valid_sets=[val_ds], valid_names=["val"], callbacks=cbs)
    else:
        booster = lgb.train(params, train_ds, num_boost_round=n_rounds)

    metrics = _eval(booster, X_va, y_va, g_va)
    metrics["num_trees"] = booster.num_trees()
    _mlflow_log(booster, params, metrics, feature_names, data_version, model_version)

    return booster, metrics


def _eval(booster, X_va, y_va, g_va):
    if X_va.shape[0] == 0 or not g_va:
        return {"map_at_100": 0.0, "precision_at_100": 0.0}

    preds = booster.predict(X_va)
    map_sum, prec_sum, nq = 0.0, 0.0, 0
    off = 0
    for g in g_va:
        gp = preds[off:off + g]
        gl = y_va[off:off + g]
        off += g

        ranked = np.argsort(-gp)
        top = gl[ranked[:100]]

        n_pos = int(gl.sum())
        if n_pos == 0:
            continue
        hits, ap = 0, 0.0
        for k, lab in enumerate(top, 1):
            if lab > 0:
                hits += 1
                ap += hits / k
        ap /= min(n_pos, 100)
        map_sum += ap
        prec_sum += hits / min(100, g)
        nq += 1

    nq = max(nq, 1)
    return {"map_at_100": round(map_sum / nq, 6), "precision_at_100": round(prec_sum / nq, 6)}


def _mlflow_log(booster, params, metrics, feature_names, data_version, model_version):
    try:
        import mlflow
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        os.environ["AWS_ACCESS_KEY_ID"] = os.getenv("MINIO_ACCESS_KEY", "minioadmin")
        os.environ["AWS_SECRET_ACCESS_KEY"] = os.getenv("MINIO_SECRET_KEY", "minioadmin")
        os.environ["MLFLOW_S3_ENDPOINT_URL"] = os.getenv(
            "MLFLOW_S3_ENDPOINT_URL", f"http://{os.getenv('MINIO_ENDPOINT', 'minio:9000')}")

        mlflow.set_experiment("lookalike")
        with mlflow.start_run() as run:
            mlflow.log_params({k: str(v) for k, v in params.items()})
            mlflow.log_param("data_version", data_version)
            mlflow.log_param("model_version", model_version)
            mlflow.log_param("n_features", len(feature_names))
            mlflow.log_metrics(metrics)
            log.info("mlflow run: %s", run.info.run_id)
            return run.info.run_id
    except Exception as exc:
        log.warning("mlflow failed: %s", exc)
        return None


def get_mlflow_experiment_record(data_version, model_version, metrics, params):
    run_id = None
    try:
        import mlflow
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        exp = mlflow.get_experiment_by_name("lookalike")
        if exp:
            runs = mlflow.search_runs(experiment_ids=[exp.experiment_id], order_by=["start_time DESC"], max_results=1)
            if not runs.empty:
                run_id = runs.iloc[0]["run_id"]
    except Exception:
        pass

    return {
        "run_id": run_id or f"run_{data_version}_{int(time.time())}",
        "data_version": data_version,
        "model_version": model_version,
        "metrics": metrics,
        "params": {k: str(v) for k, v in params.items()},
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
