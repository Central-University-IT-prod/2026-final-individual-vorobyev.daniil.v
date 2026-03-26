import json
import logging
import os
import subprocess
import traceback

import numpy as np
import pandas as pd
import yaml

from app.config import DATA_DIR, LGBM_PARAMS, NEG_SAMPLE_RATIO, REPORTS_DIR
from app.pipeline.drift import check_drift
from app.pipeline.features import build_all_features, build_training_data
from app.pipeline.training import get_mlflow_experiment_record, train_model
from app.pipeline.validation import validate_tables
from app.state import state
from app.storage import minio_client

log = logging.getLogger(__name__)


def run_pipeline(version):
    try:
        with state.lock:
            state.pipeline_status = "running"
        log.info("pipeline start: %s", version)

        tables = _assemble_tables(version)
        log.info("assembled %d tables for %s", len(tables), version)

        quality = validate_tables(tables, version)
        with state.lock:
            state.quality_info = quality
        _save_report("validation_report.json", quality)

        if not quality["valid"]:
            log.warning("validation failed for %s", version)
            with state.lock:
                state.drift_info = {"drift_detected": False, "drift_score": 0.0, "action_taken": "skipped"}
                state.pipeline_status = "idle"
            return

        _persist_tables(tables, version)
        with state.lock:
            state.data_tables = tables
            state.data_version = version

        _update_params_yaml(version)

        user_feat_df, user_ids, offer_feat_df, offer_cf = build_all_features(tables)

        if user_feat_df.empty:
            log.warning("no user features, skip")
            with state.lock:
                state.pipeline_status = "idle"
            return

        feature_names = list(user_feat_df.columns)
        current_feat = user_feat_df.copy()
        first_run = state.model is None

        if first_run:
            drift_result = {"drift_detected": True, "drift_score": 1.0, "details": {}}
            action = "retrained"
        else:
            drift_result = check_drift(state.reference_features, current_feat, feature_names)
            action = "retrained" if drift_result["drift_detected"] else "none"

        with state.lock:
            state.drift_info = {
                "drift_detected": drift_result["drift_detected"],
                "drift_score": drift_result["drift_score"],
                "action_taken": action,
            }
        _save_report("drift_report.json", state.drift_info)

        with state.lock:
            state.feature_matrix = user_feat_df.values.astype(np.float32)
            state.user_ids = user_ids
            state.offer_cf_embeddings = offer_cf

        if action == "retrained":
            X, y, groups, all_names = build_training_data(
                tables, user_feat_df, user_ids, offer_feat_df, neg_ratio=NEG_SAMPLE_RATIO,
            )
            if X.shape[0] > 0 and len(groups) > 0:
                new_ver = state.next_model_version()
                booster, metrics = train_model(X, y, groups, all_names, version, new_ver)
                if booster is not None:
                    exp = get_mlflow_experiment_record(version, new_ver, metrics, dict(LGBM_PARAMS))
                    with state.lock:
                        state.model = booster
                        state.model_version = new_ver
                        state.trained_on = version
                        state.features_count = len(all_names)
                        state.feature_names = all_names
                        state.train_metrics = metrics
                        state.reference_features = current_feat
                        state.experiments.append(exp)
                    _save_model(booster, new_ver)
                    _save_features(user_feat_df, user_ids, offer_feat_df)
                    log.info("trained v%s: %s", new_ver, metrics)
                else:
                    log.warning("training returned None")
            else:
                log.warning("empty training data")

        _try_dvc_repro()

        with state.lock:
            state.pipeline_status = "idle"
        log.info("pipeline done: %s action=%s", version, action)

    except Exception:
        log.error("pipeline failed:\n%s", traceback.format_exc())
        with state.lock:
            state.pipeline_status = "idle"


def _assemble_tables(version):
    table_dfs = {}
    with state.lock:
        remove = []
        for (v, tbl, bid), df in state.batch_buffer.items():
            if v != version:
                continue
            if df is not None and not df.empty:
                table_dfs.setdefault(tbl, []).append(df)
            remove.append((v, tbl, bid))
        for k in remove:
            del state.batch_buffer[k]

    tables = {}
    for tbl, dfs in table_dfs.items():
        if dfs:
            combined = pd.concat(dfs, ignore_index=True)
            _downcast(combined)
            tables[tbl] = combined
    return tables


def _downcast(df):
    for col in df.select_dtypes(include=["int64"]).columns:
        df[col] = pd.to_numeric(df[col], downcast="integer")
    for col in df.select_dtypes(include=["float64"]).columns:
        df[col] = pd.to_numeric(df[col], downcast="float")


def _persist_tables(tables, version):
    raw_dir = os.path.join(DATA_DIR, "raw", version)
    os.makedirs(raw_dir, exist_ok=True)
    for tbl, df in tables.items():
        df.to_parquet(os.path.join(raw_dir, f"{tbl}.parquet"), index=False)
    try:
        for tbl, df in tables.items():
            minio_client.upload_dataframe(f"data/{version}/{tbl}.parquet", df)
    except Exception as exc:
        log.warning("minio upload failed: %s", exc)


def _save_model(booster, ver):
    d = os.path.join(DATA_DIR, "models")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"model_{ver}.txt")
    booster.save_model(path)
    md = os.path.join("/app", "models", "latest")
    os.makedirs(md, exist_ok=True)
    booster.save_model(os.path.join(md, "model.txt"))
    try:
        with open(path, "rb") as f:
            minio_client.upload_bytes(f"models/model_{ver}.txt", f.read())
    except Exception as exc:
        log.warning("model upload failed: %s", exc)


def _save_features(user_feat_df, user_ids, offer_feat_df):
    import numpy as _np
    d = os.path.join("/app", "data", "features")
    os.makedirs(d, exist_ok=True)
    user_feat_df.to_parquet(os.path.join(d, "user_features.parquet"), index=False)
    _np.save(os.path.join(d, "user_ids.npy"), user_ids)
    if offer_feat_df is not None and not offer_feat_df.empty:
        offer_feat_df.to_parquet(os.path.join(d, "offer_features.parquet"), index=False)
    user_feat_df.to_parquet(os.path.join(d, "reference_features.parquet"), index=False)


def _save_report(name, data):
    os.makedirs(REPORTS_DIR, exist_ok=True)
    with open(os.path.join(REPORTS_DIR, name), "w") as f:
        json.dump(data, f, indent=2, default=str)


def _update_params_yaml(version):
    path = "/app/params.yaml"
    try:
        if os.path.exists(path):
            with open(path) as f:
                params = yaml.safe_load(f) or {}
        else:
            params = {}
        params["data_version"] = version
        with open(path, "w") as f:
            yaml.dump(params, f, default_flow_style=False)
    except Exception as exc:
        log.warning("params.yaml update failed: %s", exc)


def _try_dvc_repro():
    try:
        r = subprocess.run(
            ["dvc", "repro", "--force"],
            cwd="/app", capture_output=True, text=True, timeout=120,
        )
        if r.returncode == 0:
            log.info("dvc repro ok")
        else:
            log.warning("dvc repro failed: %s", r.stderr[:500])
    except Exception as exc:
        log.warning("dvc repro skipped: %s", exc)
