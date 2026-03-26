#!/usr/bin/env python3
import json
import os
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.pipeline.features import build_training_data
from app.pipeline.training import train_model
from scripts.features import load_tables


def main():
    os.makedirs("models/latest", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    if os.path.exists("models/latest/model.txt"):
        print("model exists, reuse")
        if not os.path.exists("reports/metrics.json"):
            with open("reports/metrics.json", "w") as f:
                json.dump({}, f)
        return

    with open("params.yaml") as f:
        params = yaml.safe_load(f)
    version = params.get("data_version", "v1")

    with open("reports/drift_report.json") as f:
        drift = json.load(f)

    if not drift.get("drift_detected", False):
        print("no drift, skip")
        with open("reports/metrics.json", "w") as f:
            json.dump({}, f)
        return

    feat_dir = "data/features"
    uf_path = os.path.join(feat_dir, "user_features.parquet")
    if not os.path.exists(uf_path):
        print("no features, skip")
        with open("reports/metrics.json", "w") as f:
            json.dump({}, f)
        return

    user_feat = pd.read_parquet(uf_path)
    if user_feat.empty:
        print("empty features, skip")
        with open("reports/metrics.json", "w") as f:
            json.dump({}, f)
        return

    user_ids = np.load(os.path.join(feat_dir, "user_ids.npy"))
    offer_path = os.path.join(feat_dir, "offer_features.parquet")
    offer_feat = pd.read_parquet(offer_path) if os.path.exists(offer_path) else pd.DataFrame()

    tables = load_tables(os.path.join("data", "raw", version))
    neg_ratio = params.get("features", {}).get("neg_sample_ratio", 10)
    X, y, groups, names = build_training_data(tables, user_feat, user_ids, offer_feat, neg_ratio=neg_ratio)

    if X.shape[0] == 0:
        print("no data, skip")
        with open("reports/metrics.json", "w") as f:
            json.dump({}, f)
        return

    booster, metrics = train_model(X, y, groups, names, version, "1.0")

    if booster is not None:
        booster.save_model(os.path.join("models/latest", "model.txt"))
        user_feat.to_parquet(os.path.join(feat_dir, "reference_features.parquet"), index=False)

    with open("reports/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"done: {metrics}")


if __name__ == "__main__":
    main()
