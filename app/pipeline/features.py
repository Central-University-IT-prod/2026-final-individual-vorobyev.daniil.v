import logging

import numpy as np
import pandas as pd

from app.config import (
    ACCOUNT_STATUS_MAP, AMOUNT_BUCKET_MAP, GENDER_MAP,
    ITEMS_COST_MAP, REGION_SIZE_MAP, VIP_MAP,
)

log = logging.getLogger(__name__)

N_TEXT_HASH = 16
N_CF_DIMS = 8

TEXT_HASH_COLS = [f"th_{i}" for i in range(N_TEXT_HASH)]
TEXT_STAT_COLS = ["n_words", "has_cashback", "has_percent", "avg_word_len"]
CF_OFFER_COLS = [f"ocf_{i}" for i in range(N_CF_DIMS)]
CF_USER_COLS = [f"ucf_{i}" for i in range(N_CF_DIMS)]

OFFER_FEAT_COLS = (
    ["duration_days", "text_len", "merch_active", "offer_month", "n_brands"]
    + TEXT_STAT_COLS + TEXT_HASH_COLS + CF_OFFER_COLS
)


def _djb2(s):
    h = 5381
    for c in s:
        h = ((h * 33) ^ ord(c)) & 0xFFFFFFFF
    return h


def _text_features(text):
    s = str(text) if text and not pd.isna(text) else ""
    words = s.lower().split()
    n_w = float(len(words))
    has_cb = float(any(w in ("кэшбэк", "кешбэк", "cashback", "кешбек") for w in words))
    has_pct = float("%" in s)
    avg_wl = float(np.mean([len(w) for w in words])) if words else 0.0

    buckets = np.zeros(N_TEXT_HASH, dtype=np.float32)
    for w in words:
        buckets[_djb2(w) % N_TEXT_HASH] += 1
    total = max(buckets.sum(), 1)
    buckets /= total

    return [n_w, has_cb, has_pct, avg_wl] + buckets.tolist()


def _parse_segment(s):
    if pd.isna(s):
        return "unknown"
    return str(s).split("(")[0].strip()


def _safe_float(series, default=0):
    return pd.to_numeric(series, errors="coerce").fillna(default).astype(np.float32)


def build_all_features(tables):
    user_feat_df, user_ids = build_user_features(tables)
    offer_feat_df = _build_offer_features_base(tables)

    if user_feat_df.empty:
        return user_feat_df, user_ids, offer_feat_df, {}

    uid2idx = {int(uid): i for i, uid in enumerate(user_ids)}
    user_cf, offer_cf = _build_cf_embeddings(tables, uid2idx, len(user_ids))

    for i in range(user_cf.shape[1]):
        user_feat_df[CF_USER_COLS[i]] = user_cf[:, i]

    offer_df = tables.get("offer")
    if not offer_feat_df.empty and offer_df is not None:
        text_map = dict(zip(offer_df["offer_id"], offer_df.get("offer_text", pd.Series(dtype=str))))
        texts = offer_feat_df["offer_id"].map(text_map)
        text_rows = [_text_features(t) for t in texts]
        text_cols = TEXT_STAT_COLS + TEXT_HASH_COLS
        for j, col in enumerate(text_cols):
            offer_feat_df[col] = [r[j] for r in text_rows]
            offer_feat_df[col] = offer_feat_df[col].astype(np.float32)

        for i in range(N_CF_DIMS):
            col = CF_OFFER_COLS[i]
            offer_feat_df[col] = offer_feat_df["offer_id"].map(
                {oid: emb[i] for oid, emb in offer_cf.items()}
            ).fillna(0).astype(np.float32)

    log.info("all features: %d user cols, %d offer cols, %d cf offers",
             len(user_feat_df.columns), len(offer_feat_df.columns) if not offer_feat_df.empty else 0, len(offer_cf))
    return user_feat_df, user_ids, offer_feat_df, offer_cf


def _build_cf_embeddings(tables, uid2idx, n_users, k=N_CF_DIMS):
    uid_series = pd.Series(uid2idx)
    all_rows, all_cols, all_vals = [], [], []
    all_oids = set()

    for tname, weight in [("offer_seens", 0.3), ("offer_activation", 0.7), ("offer_reward", 1.0)]:
        df = tables.get(tname)
        if df is None or df.empty:
            continue
        if "user_id" not in df.columns or "offer_id" not in df.columns:
            continue
        sub = df[["user_id", "offer_id"]].dropna()
        mapped = sub["user_id"].map(uid_series)
        valid = mapped.notna()
        if valid.sum() == 0:
            continue
        r = mapped[valid].values.astype(int)
        c = sub.loc[valid, "offer_id"].astype(int).values
        all_rows.append(r)
        all_cols.append(c)
        all_vals.append(np.full(len(r), weight, dtype=np.float32))
        all_oids.update(c.tolist())

    zeros_user = np.zeros((n_users, k), dtype=np.float32)
    if not all_rows or not all_oids:
        return zeros_user, {}

    rows = np.concatenate(all_rows)
    cols_raw = np.concatenate(all_cols)
    vals = np.concatenate(all_vals)

    oid_list = sorted(all_oids)
    oid2idx = {oid: i for i, oid in enumerate(oid_list)}
    cols = np.array([oid2idx[c] for c in cols_raw])

    from scipy.sparse import coo_matrix
    mat = coo_matrix((vals, (rows, cols)), shape=(n_users, len(oid_list))).tocsr()

    k_actual = min(k, min(mat.shape) - 1)
    if k_actual < 1:
        return zeros_user, {}

    from sklearn.decomposition import TruncatedSVD
    svd = TruncatedSVD(n_components=k_actual, random_state=42)
    user_emb = svd.fit_transform(mat).astype(np.float32)
    offer_emb = svd.components_.T.astype(np.float32)

    offer_cf = {}
    for oid in oid_list:
        e = offer_emb[oid2idx[oid]]
        if k_actual < k:
            e = np.concatenate([e, np.zeros(k - k_actual, dtype=np.float32)])
        offer_cf[int(oid)] = e

    if k_actual < k:
        user_emb = np.hstack([user_emb, np.zeros((n_users, k - k_actual), dtype=np.float32)])

    return user_emb, offer_cf


def build_user_features(tables):
    people = tables.get("people")
    if people is None or people.empty:
        return pd.DataFrame(), np.array([], dtype=np.int64)

    uids = people["user_id"].unique()
    uid_set = set(uids)
    feat = pd.DataFrame({"user_id": uids})

    demo = people.drop_duplicates("user_id").set_index("user_id")
    merge_cols = [c for c in ["age_bucket", "gender_cd", "region", "last_activity_day"] if c in demo.columns]
    if merge_cols:
        feat = feat.merge(demo[merge_cols], left_on="user_id", right_index=True, how="left")

    feat["age_bucket"] = _safe_float(feat.get("age_bucket"), 35)
    if "gender_cd" in feat.columns:
        feat["gender"] = feat["gender_cd"].map(GENDER_MAP).fillna(0.5).astype(np.float32)
        feat.drop(columns=["gender_cd"], inplace=True)
    else:
        feat["gender"] = np.float32(0.5)

    if "region" in feat.columns:
        feat["region_enc"] = feat["region"].astype("category").cat.codes.astype(np.float32)
        feat.drop(columns=["region"], inplace=True)
    else:
        feat["region_enc"] = np.float32(0)

    if "last_activity_day" in feat.columns:
        la = pd.to_numeric(feat["last_activity_day"], errors="coerce")
        if la.isna().all():
            la_dt = pd.to_datetime(feat["last_activity_day"], errors="coerce")
            if la_dt.notna().any():
                la = (la_dt.max() - la_dt).dt.days.fillna(365)
            else:
                la = pd.Series(np.float32(180), index=feat.index)
        feat["last_activity_recency"] = la.fillna(180).astype(np.float32)
        feat.drop(columns=["last_activity_day"], inplace=True)
    else:
        feat["last_activity_recency"] = np.float32(180)

    seg = tables.get("segments")
    if seg is not None and not seg.empty:
        seg = seg.drop_duplicates("user_id").copy()
        seg["seg_code"] = seg["segment"].apply(_parse_segment)
        seg["region_size_enc"] = seg["region_size"].map(REGION_SIZE_MAP).fillna(1).astype(np.float32)
        seg["vip_enc"] = seg["vip_status"].map(VIP_MAP).fillna(0).astype(np.float32)
        for col in ("auto", "traveler", "entrepreneur"):
            if col in seg.columns:
                seg[col] = _safe_float(seg[col])
        seg["seg_num"] = seg["seg_code"].astype("category").cat.codes.astype(np.float32)
        prefix = seg["seg_code"].str.extract(r"^([a-z])_", expand=False).fillna("x")
        seg["seg_region_type"] = prefix.astype("category").cat.codes.astype(np.float32)
        seg_cols = [c for c in ["region_size_enc", "vip_enc", "auto", "traveler",
                                "entrepreneur", "seg_num", "seg_region_type"] if c in seg.columns]
        feat = feat.merge(seg.set_index("user_id")[seg_cols], left_on="user_id", right_index=True, how="left")

    for c in ["region_size_enc", "vip_enc", "auto", "traveler", "entrepreneur", "seg_num", "seg_region_type"]:
        if c not in feat.columns:
            feat[c] = np.float32(0)
        feat[c] = feat[c].fillna(0).astype(np.float32)

    fa = tables.get("financial_account")
    if fa is not None and not fa.empty:
        fa = fa[fa["user_id"].isin(uid_set)].copy()
        fa["is_active"] = (fa["account_status_cd"] == "ACT").astype(int)
        fa["is_closed"] = (fa["account_status_cd"] == "CLO").astype(int)
        fa["open_m"] = _safe_float(fa.get("open_month"), 0)
        fa["close_m"] = _safe_float(fa.get("close_month"), 0)
        fa["acct_span"] = (fa["close_m"] - fa["open_m"]).clip(lower=0)
        fa_agg = fa.groupby("user_id").agg(
            num_accounts=("product_cd", "count"),
            num_active=("is_active", "sum"),
            num_closed=("is_closed", "sum"),
            product_diversity=("product_cd", "nunique"),
            avg_acct_span=("acct_span", "mean"),
        ).astype(np.float32)
        feat = feat.merge(fa_agg, left_on="user_id", right_index=True, how="left")

    for c in ["num_accounts", "num_active", "num_closed", "product_diversity", "avg_acct_span"]:
        if c not in feat.columns:
            feat[c] = np.float32(0)
        feat[c] = feat[c].fillna(0).astype(np.float32)

    tx = tables.get("transaction")
    if tx is not None and not tx.empty:
        tx = tx[tx["user_id"].isin(uid_set)].copy()
        tx["event_date"] = pd.to_datetime(tx["event_date"], errors="coerce")
        max_date = tx["event_date"].max()
        tx["days_ago"] = (max_date - tx["event_date"]).dt.days.fillna(9999).astype(np.float32)
        tx["is_online"] = (tx["online_transaction_flg"] == "Y").astype(np.float32)
        tx["amt_est"] = tx["amount_bucket"].map(AMOUNT_BUCKET_MAP).fillna(75).astype(np.float32)

        tx_agg = tx.groupby("user_id").agg(
            tx_count=("transaction_id", "count"),
            unique_merchants=("merchant_id_tx", "nunique"),
            unique_brands=("brand_dk", "nunique"),
            online_sum=("is_online", "sum"),
            recency_days=("days_ago", "min"),
            tx_span_days=("days_ago", lambda x: x.max() - x.min() + 1),
            amt_mean=("amt_est", "mean"),
            amt_std=("amt_est", "std"),
        )
        tx_agg["online_share"] = (tx_agg["online_sum"] / tx_agg["tx_count"].clip(lower=1)).astype(np.float32)
        tx_agg["tx_frequency"] = (tx_agg["tx_count"] / tx_agg["tx_span_days"].clip(lower=1) * 7).astype(np.float32)
        tx_agg["brand_per_merchant"] = (tx_agg["unique_brands"] / tx_agg["unique_merchants"].clip(lower=1)).astype(np.float32)
        tx_agg = tx_agg.drop(columns=["online_sum", "tx_span_days"]).astype(np.float32)

        tx_7 = tx[tx["days_ago"] <= 7].groupby("user_id").size().rename("tx_count_7d").astype(np.float32)
        tx_30 = tx[tx["days_ago"] <= 30].groupby("user_id").size().rename("tx_count_30d").astype(np.float32)
        tx_90 = tx[tx["days_ago"] <= 90].groupby("user_id").size().rename("tx_count_90d").astype(np.float32)
        tx_agg = tx_agg.join(tx_7, how="left").join(tx_30, how="left").join(tx_90, how="left")
        feat = feat.merge(tx_agg, left_on="user_id", right_index=True, how="left")

    tx_cols = ["tx_count", "unique_merchants", "unique_brands", "online_share",
               "recency_days", "tx_frequency", "tx_count_7d", "tx_count_30d", "tx_count_90d",
               "amt_mean", "amt_std", "brand_per_merchant"]
    for c in tx_cols:
        if c not in feat.columns:
            feat[c] = np.float32(0)
        feat[c] = feat[c].fillna(0).astype(np.float32)

    rcpt = tables.get("receipts")
    if rcpt is not None and not rcpt.empty:
        rcpt = rcpt[rcpt["user_id"].isin(uid_set)].copy()
        rcpt["cost_num"] = rcpt["items_cost"].map(ITEMS_COST_MAP).fillna(300).astype(np.float32)
        rcpt["items_count"] = _safe_float(rcpt["items_count"], 1)
        rcpt_agg = rcpt.groupby("user_id").agg(
            receipt_count=("date_operated", "count"),
            avg_items=("items_count", "mean"),
            avg_cost=("cost_num", "mean"),
            max_cost=("cost_num", "max"),
            cost_std=("cost_num", "std"),
            category_diversity=("category_name", "nunique"),
        ).astype(np.float32)
        feat = feat.merge(rcpt_agg, left_on="user_id", right_index=True, how="left")

        top_cats = rcpt["category_name"].value_counts().head(10).index.tolist()
        for cat in top_cats:
            col = f"cat_{cat[:20].replace(' ', '_')}"
            cat_ct = rcpt[rcpt["category_name"] == cat].groupby("user_id").size().rename(col).astype(np.float32)
            feat = feat.merge(cat_ct.to_frame(), left_on="user_id", right_index=True, how="left")
            feat[col] = feat[col].fillna(0).astype(np.float32)

    for c in ["receipt_count", "avg_items", "avg_cost", "max_cost", "cost_std", "category_diversity"]:
        if c not in feat.columns:
            feat[c] = np.float32(0)
        feat[c] = feat[c].fillna(0).astype(np.float32)

    os_df = tables.get("offer_seens")
    oa_df = tables.get("offer_activation")
    or_df = tables.get("offer_reward")
    for name, df in [("seen_count", os_df), ("activation_count", oa_df), ("reward_count", or_df)]:
        agg = _count_by_user(df, uid_set, name)
        feat = feat.merge(agg, left_on="user_id", right_index=True, how="left")
    for c in ["seen_count", "activation_count", "reward_count"]:
        feat[c] = feat[c].fillna(0).astype(np.float32)
    feat["activation_rate"] = (feat["activation_count"] / feat["seen_count"].clip(lower=1)).astype(np.float32)
    feat["reward_rate"] = (feat["reward_count"] / feat["activation_count"].clip(lower=1)).astype(np.float32)

    if or_df is not None and not or_df.empty and "reward_amt" in or_df.columns:
        ragg = or_df[or_df["user_id"].isin(uid_set)].groupby("user_id").agg(
            total_reward=("reward_amt", "sum"), avg_reward=("reward_amt", "mean"),
        ).astype(np.float32)
        feat = feat.merge(ragg, left_on="user_id", right_index=True, how="left")
    for c in ["total_reward", "avg_reward"]:
        if c not in feat.columns:
            feat[c] = np.float32(0)
        feat[c] = feat[c].fillna(0).astype(np.float32)

    user_ids = feat["user_id"].values.astype(np.int64)
    fcols = [c for c in feat.columns if c != "user_id"]
    out = feat[fcols].fillna(0)
    for c in out.columns:
        out[c] = out[c].astype(np.float32)

    log.info("user features: %d users x %d cols", len(out), len(fcols))
    return out, user_ids


def _count_by_user(df, uid_set, name):
    if df is None or df.empty or "user_id" not in df.columns:
        return pd.DataFrame(columns=[name])
    counts = df.groupby("user_id").size().rename(name).astype(np.float32).to_frame()
    return counts[counts.index.isin(uid_set)]


def _build_offer_features_base(tables):
    offer = tables.get("offer")
    merchant = tables.get("merchant")
    if offer is None or offer.empty:
        return pd.DataFrame()

    of = offer.drop_duplicates(subset=["offer_id"]).copy()
    of["start_date"] = pd.to_datetime(of["start_date"], errors="coerce")
    of["end_date"] = pd.to_datetime(of["end_date"], errors="coerce")
    of["duration_days"] = (of["end_date"] - of["start_date"]).dt.days.clip(lower=0).fillna(30).astype(np.float32)
    of["text_len"] = of["offer_text"].fillna("").str.len().astype(np.float32)
    of["offer_month"] = of["start_date"].dt.month.fillna(6).astype(np.float32)

    if merchant is not None and not merchant.empty:
        m = merchant.drop_duplicates("merchant_id_offer")
        m["merch_active"] = (m["merchant_status"] == "ACT").astype(np.float32)
        brand_cnt = merchant.groupby("merchant_id_offer")["brand_dk"].nunique().rename("n_brands").astype(np.float32)
        m = m.merge(brand_cnt, left_on="merchant_id_offer", right_index=True, how="left")
        of = of.merge(m[["merchant_id_offer", "merch_active", "n_brands"]], on="merchant_id_offer", how="left")

    for c, dv in [("merch_active", 1), ("n_brands", 1)]:
        if c not in of.columns:
            of[c] = np.float32(dv)
        of[c] = of[c].fillna(dv).astype(np.float32)

    return of[["offer_id", "merchant_id_offer", "duration_days", "text_len", "merch_active", "offer_month", "n_brands"]].copy()


def build_offer_features(tables):
    return _build_offer_features_base(tables)


def get_merchant_brands(tables):
    merchant = tables.get("merchant")
    if merchant is None or merchant.empty:
        return {}
    mb = {}
    for _, row in merchant.dropna(subset=["brand_dk"]).iterrows():
        mb.setdefault(int(row["merchant_id_offer"]), set()).add(int(row["brand_dk"]))
    return mb


def _build_brand_user_index(tx):
    idx = {}
    for brand, grp in tx.groupby("brand_dk"):
        user_dates = grp.groupby("user_id")["event_date"].agg(["min", "max"])
        idx[int(brand)] = {int(uid): (r["min"], r["max"]) for uid, r in user_dates.iterrows()}
    return idx


def build_training_data(tables, user_feat_df, user_ids, offer_feat_df, neg_ratio=5):
    tx = tables.get("transaction")
    if tx is None or tx.empty:
        return np.empty((0, 0)), np.empty(0), [], []

    tx = tx.copy()
    tx["event_date"] = pd.to_datetime(tx["event_date"], errors="coerce")

    mb = get_merchant_brands(tables)
    uid2idx = {int(uid): i for i, uid in enumerate(user_ids)}
    all_uids = set(int(u) for u in user_ids)
    user_arr = user_feat_df.values.astype(np.float32)
    user_cols = list(user_feat_df.columns)
    offer_cols = OFFER_FEAT_COLS

    brand_idx = _build_brand_user_index(tx)

    offer_df = tables["offer"].copy()
    offer_df["start_date"] = pd.to_datetime(offer_df["start_date"], errors="coerce")
    offer_df["end_date"] = pd.to_datetime(offer_df["end_date"], errors="coerce")
    offer_map = {int(r["offer_id"]): r for _, r in offer_df.iterrows()}

    hard_neg_uids = set()
    oa = tables.get("offer_activation")
    os_df = tables.get("offer_seens")
    if os_df is not None and oa is not None:
        seen_u = set(os_df["user_id"].unique()) if not os_df.empty else set()
        act_u = set(oa["user_id"].unique()) if not oa.empty else set()
        hard_neg_uids = seen_u - act_u

    rows_X, rows_y, groups = [], [], []
    rng = np.random.RandomState(42)

    for orow in (offer_feat_df.to_dict("records") if not offer_feat_df.empty else []):
        oid = int(orow["offer_id"])
        mid = int(orow["merchant_id_offer"])
        brands = mb.get(mid, set())
        if not brands:
            continue

        rec = offer_map.get(oid)
        if rec is None:
            continue
        sd, ed = rec["start_date"], rec["end_date"]
        if pd.isna(sd) or pd.isna(ed):
            continue

        existing, period_users = set(), set()
        for bdk in brands:
            for uid, (mn, mx) in brand_idx.get(bdk, {}).items():
                if mn < sd:
                    existing.add(uid)
                elif sd <= mn <= ed:
                    period_users.add(uid)

        positive = period_users - existing
        if not positive:
            continue

        cap = 8000
        pos_list = list(positive)
        if len(pos_list) > cap // 2:
            idx_p = rng.choice(len(pos_list), size=cap // 2, replace=False)
            pos_list = [pos_list[i] for i in idx_p]
        pos_set = set(pos_list)
        n_pos = len(pos_set)

        candidates = all_uids - existing - positive
        hard_avail = candidates & hard_neg_uids
        soft_avail = candidates - hard_neg_uids
        n_neg = min(len(candidates), n_pos * neg_ratio, cap - n_pos)
        n_neg = max(n_neg, 0)
        n_hard = min(len(hard_avail), n_neg // 3)
        n_soft = n_neg - n_hard
        negatives = set()
        if n_hard > 0:
            hl = list(hard_avail)
            negatives.update(hl[i] for i in rng.choice(len(hl), size=n_hard, replace=False))
        if n_soft > 0 and soft_avail:
            sl = list(soft_avail)
            negatives.update(sl[i] for i in rng.choice(len(sl), size=min(n_soft, len(sl)), replace=False))

        ofeat = np.array([orow.get(c, 0) for c in offer_cols], dtype=np.float32)
        gsz = 0
        for uid in pos_set:
            i = uid2idx.get(uid)
            if i is None:
                continue
            rows_X.append(np.concatenate([user_arr[i], ofeat]))
            rows_y.append(1)
            gsz += 1
        for uid in negatives:
            i = uid2idx.get(uid)
            if i is None:
                continue
            rows_X.append(np.concatenate([user_arr[i], ofeat]))
            rows_y.append(0)
            gsz += 1
        if gsz > 0:
            groups.append(gsz)

    if not rows_X:
        return np.empty((0, 0)), np.empty(0), [], user_cols + offer_cols

    X = np.vstack(rows_X).astype(np.float32)
    y = np.array(rows_y, dtype=np.float32)
    names = user_cols + offer_cols
    log.info("training data: %d rows, %d feats, %d groups, pos=%.4f", len(y), X.shape[1], len(groups), y.mean())
    return X, y, groups, names
