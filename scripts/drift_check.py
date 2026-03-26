#!/usr/bin/env python3
import json
import os
import sys

import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.pipeline.drift import check_drift


def main():
    os.makedirs("reports", exist_ok=True)

    existing = os.path.join("reports", "drift_report.json")
    if os.path.exists(existing):
        print("drift report exists, reuse")
        return

    feat_path = "data/features/user_features.parquet"
    ref_path = "data/features/reference_features.parquet"

    if not os.path.exists(feat_path):
        result = {"drift_detected": False, "drift_score": 0.0, "details": {}}
    else:
        current = pd.read_parquet(feat_path)
        if current.empty:
            result = {"drift_detected": False, "drift_score": 0.0, "details": {}}
        elif os.path.exists(ref_path):
            result = check_drift(pd.read_parquet(ref_path), current, list(current.columns))
        else:
            result = {"drift_detected": True, "drift_score": 1.0, "details": {}}
            current.to_parquet(ref_path, index=False)

    with open("reports/drift_report.json", "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"drift={result['drift_detected']} score={result['drift_score']:.3f}")


if __name__ == "__main__":
    main()
