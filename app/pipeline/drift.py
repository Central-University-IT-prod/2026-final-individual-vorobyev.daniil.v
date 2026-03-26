import logging

import numpy as np
import pandas as pd

from app.config import DRIFT_THRESHOLD

log = logging.getLogger(__name__)

try:
    from evidently.report import Report
    from evidently.metric_preset import DataDriftPreset
    HAS_EVIDENTLY = True
except Exception:
    HAS_EVIDENTLY = False


def check_drift(reference, current, feature_names):
    if reference is None or current is None or reference.empty or current.empty:
        return {"drift_detected": False, "drift_score": 0.0, "details": {}}

    cols = [c for c in feature_names if c in reference.columns and c in current.columns]
    if not cols:
        return {"drift_detected": False, "drift_score": 0.0, "details": {}}

    ref = reference[cols].copy()
    cur = current[cols].copy()

    if HAS_EVIDENTLY:
        try:
            return _evidently_drift(ref, cur, cols)
        except Exception as exc:
            log.warning("evidently failed, fallback: %s", exc)

    return _stat_drift(ref, cur, cols)


def _evidently_drift(ref, cur, cols):
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=ref, current_data=cur)
    result = report.as_dict()

    drift_share = 0.0
    per_col = {}
    for m in result.get("metrics", []):
        mr = m.get("result", {})
        if "share_of_drifted_columns" in mr:
            drift_share = mr["share_of_drifted_columns"]
        if "drift_by_columns" in mr:
            for cn, ci in mr["drift_by_columns"].items():
                per_col[cn] = {"drifted": ci.get("column_drifted", False), "score": ci.get("drift_score", 0.0)}

    detected = drift_share >= DRIFT_THRESHOLD
    log.info("evidently drift: share=%.3f thr=%.3f detected=%s", drift_share, DRIFT_THRESHOLD, detected)
    return {"drift_detected": detected, "drift_score": float(drift_share), "details": per_col}


def _psi(ref_col, cur_col, n_bins=10):
    combined = np.concatenate([ref_col, cur_col])
    lo, hi = combined.min(), combined.max()
    if hi - lo < 1e-9:
        return 0.0
    bins = np.linspace(lo, hi, n_bins + 1)
    r_hist, _ = np.histogram(ref_col, bins=bins)
    c_hist, _ = np.histogram(cur_col, bins=bins)
    r_pct = (r_hist + 1) / (r_hist.sum() + n_bins)
    c_pct = (c_hist + 1) / (c_hist.sum() + n_bins)
    return float(np.sum((c_pct - r_pct) * np.log(c_pct / r_pct)))


def _stat_drift(ref, cur, cols):
    from scipy.stats import ks_2samp

    drifted = 0
    per_col = {}
    psi_vals = []

    for col in cols:
        r = ref[col].dropna().values.astype(float)
        c = cur[col].dropna().values.astype(float)
        if len(r) < 10 or len(c) < 10:
            continue
        stat, pval = ks_2samp(r, c)
        psi = _psi(r, c)
        psi_vals.append(psi)
        d = pval < 0.05 and psi > 0.1
        if d:
            drifted += 1
        per_col[col] = {"drifted": d, "score": float(stat), "psi": round(psi, 4)}

    n = max(len(per_col), 1)
    share = drifted / n
    avg_psi = float(np.mean(psi_vals)) if psi_vals else 0.0
    # drift if enough columns show both KS and PSI significance
    detected = share >= DRIFT_THRESHOLD or avg_psi > 0.2
    log.info("stat drift: share=%.3f avg_psi=%.3f thr=%.3f detected=%s",
             share, avg_psi, DRIFT_THRESHOLD, detected)
    return {"drift_detected": detected, "drift_score": float(max(share, avg_psi)), "details": per_col}
