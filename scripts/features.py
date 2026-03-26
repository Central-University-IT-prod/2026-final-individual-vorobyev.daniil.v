#!/usr/bin/env python3
import json
import os
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.pipeline.features import build_all_features

TABLE_FILES = {
    "people": "prod_clients.csv", "segments": "prizm_segments.csv",
    "transaction": "prod_financial_transaction.csv", "offer": "t_offer.csv",
    "merchant": "t_merchant.csv", "financial_account": "financial_account.csv",
    "offer_seens": "offer_seens.csv", "offer_activation": "offer_activation.csv",
    "offer_reward": "offer_reward.csv", "receipts": "receipts.csv",
}


def load_tables(data_dir):
    tables = {}
    for tname, fname in TABLE_FILES.items():
        for p in (f"{tname}.parquet", fname, f"{tname}.csv"):
            full = os.path.join(data_dir, p)
            if os.path.exists(full):
                tables[tname] = pd.read_parquet(full) if p.endswith(".parquet") else pd.read_csv(full)
                break
    return tables


def main():
    out = "data/features"
    os.makedirs(out, exist_ok=True)

    with open("params.yaml") as f:
        params = yaml.safe_load(f)
    version = params.get("data_version", "v1")

    if os.path.exists(os.path.join(out, "user_features.parquet")):
        print("features exist, reuse")
        return

    with open("reports/validation_report.json") as f:
        val = json.load(f)
    if not val.get("valid", False):
        print("data invalid, skip")
        pd.DataFrame().to_parquet(os.path.join(out, "user_features.parquet"), index=False)
        np.save(os.path.join(out, "user_ids.npy"), np.array([], dtype=np.int64))
        return

    tables = load_tables(os.path.join("data", "raw", version))
    user_feat, user_ids, offer_feat, _ = build_all_features(tables)

    user_feat.to_parquet(os.path.join(out, "user_features.parquet"), index=False)
    np.save(os.path.join(out, "user_ids.npy"), user_ids)
    if not offer_feat.empty:
        offer_feat.to_parquet(os.path.join(out, "offer_features.parquet"), index=False)
    user_feat.to_parquet(os.path.join(out, "reference_features.parquet"), index=False)
    print(f"{len(user_feat)} users x {user_feat.shape[1]} features")


if __name__ == "__main__":
    main()
