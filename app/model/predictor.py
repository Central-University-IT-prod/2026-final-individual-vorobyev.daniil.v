import logging

import numpy as np
import pandas as pd

from app.pipeline.features import (
    CF_OFFER_COLS, N_CF_DIMS, OFFER_FEAT_COLS,
    TEXT_HASH_COLS, TEXT_STAT_COLS, _text_features,
)
from app.state import state

log = logging.getLogger(__name__)


def predict_lookalike(merchant_id, offer_id, top_n):
    with state.lock:
        model = state.model
        mv = state.model_version
        feat_mat = state.feature_matrix
        uids = state.user_ids
        feat_names = state.feature_names
        tables = state.data_tables
        offer_cf = state.offer_cf_embeddings

    if model is None or feat_mat is None:
        return None, None, "model_not_ready"

    offer_df = tables.get("offer")
    merchant_df = tables.get("merchant")
    if offer_df is None or merchant_df is None:
        return None, None, "not_found"

    orow = offer_df[offer_df["offer_id"] == offer_id]
    if orow.empty:
        return None, None, "not_found"
    orec = orow.iloc[0]
    offer_mid = int(orec["merchant_id_offer"])

    if merchant_df[merchant_df["merchant_id_offer"] == merchant_id].empty:
        return None, None, "not_found"

    brands = set(
        merchant_df.loc[merchant_df["merchant_id_offer"] == offer_mid, "brand_dk"]
        .dropna().astype(int).unique()
    )

    tx = tables.get("transaction")
    sd = pd.to_datetime(orec.get("start_date"), errors="coerce")
    exclude = set()
    if tx is not None and not tx.empty and brands and pd.notna(sd):
        txc = tx.copy()
        txc["event_date"] = pd.to_datetime(txc["event_date"], errors="coerce")
        exclude = set(txc.loc[txc["brand_dk"].isin(brands) & (txc["event_date"] < sd), "user_id"].unique())

    uid_map = {uid: i for i, uid in enumerate(uids)}
    mask = np.ones(len(uids), dtype=bool)
    for uid in exclude:
        i = uid_map.get(uid)
        if i is not None:
            mask[i] = False

    cand_idx = np.where(mask)[0]
    if len(cand_idx) == 0:
        return [], [], mv

    ed = pd.to_datetime(orec.get("end_date"), errors="coerce")
    dur = float((ed - sd).days) if pd.notna(sd) and pd.notna(ed) else 30.0
    tlen = float(len(str(orec.get("offer_text", ""))))
    mrow = merchant_df[merchant_df["merchant_id_offer"] == offer_mid]
    mact = 1.0 if mrow.empty or mrow.iloc[0].get("merchant_status") == "ACT" else 0.0
    offer_month = float(sd.month) if pd.notna(sd) else 6.0
    n_brands = float(len(brands)) if brands else 1.0

    ofeat_map = {
        "duration_days": dur, "text_len": tlen, "merch_active": mact,
        "offer_month": offer_month, "n_brands": n_brands,
    }

    offer_text = orec.get("offer_text", "")
    tvals = _text_features(offer_text)
    text_cols = TEXT_STAT_COLS + TEXT_HASH_COLS
    for j, c in enumerate(text_cols):
        ofeat_map[c] = tvals[j]

    cf_emb = offer_cf.get(int(offer_id), np.zeros(N_CF_DIMS, dtype=np.float32))
    for i, c in enumerate(CF_OFFER_COLS):
        ofeat_map[c] = float(cf_emb[i])

    ofeat = np.array([ofeat_map.get(c, 0) for c in OFFER_FEAT_COLS], dtype=np.float32)
    X = np.hstack([feat_mat[cand_idx], np.tile(ofeat, (len(cand_idx), 1))]).astype(np.float32)
    raw = model.predict(X)

    lo, hi = raw.min(), raw.max()
    scores = (raw - lo) / (hi - lo) if hi - lo > 1e-9 else np.full_like(raw, 0.5)

    n = min(top_n, len(scores))
    top_loc = np.argsort(-scores)[:n]
    top_glob = cand_idx[top_loc]

    audience = [
        {"user_id": int(uids[top_glob[i]]), "score": round(float(scores[top_loc[i]]), 6)}
        for i in range(n)
    ]
    reasons = _reasons(model, X[top_loc], feat_names)
    return audience, reasons, mv


def _reasons(model, X_top, feat_names):
    try:
        contribs = model.predict(X_top, pred_contrib=True)
        avg = contribs[:, :-1].mean(axis=0)
        k = min(10, len(feat_names))
        top_i = np.argsort(-np.abs(avg))[:k]
        return [{"feature": feat_names[i], "impact": round(float(avg[i]), 6)} for i in top_i]
    except Exception as exc:
        log.warning("shap failed: %s", exc)
        return [{"feature": "unknown", "impact": 0.0}]
