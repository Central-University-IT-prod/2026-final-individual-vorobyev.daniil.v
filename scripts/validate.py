#!/usr/bin/env python3
import json
import os
import sys

import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.pipeline.validation import validate_tables

TABLE_FILES = {
    "people": "prod_clients.csv", "segments": "prizm_segments.csv",
    "transaction": "prod_financial_transaction.csv", "offer": "t_offer.csv",
    "merchant": "t_merchant.csv", "financial_account": "financial_account.csv",
    "offer_seens": "offer_seens.csv", "offer_activation": "offer_activation.csv",
    "offer_reward": "offer_reward.csv", "receipts": "receipts.csv",
}


def main():
    with open("params.yaml") as f:
        params = yaml.safe_load(f)
    version = params.get("data_version", "v1")
    data_dir = os.path.join("data", "raw", version)

    existing = os.path.join("reports", "validation_report.json")
    if os.path.exists(existing):
        with open(existing) as f:
            prev = json.load(f)
        if prev.get("version") == version:
            print(f"reuse existing: valid={prev['valid']}")
            return

    tables = {}
    for tname, fname in TABLE_FILES.items():
        for p in (f"{tname}.parquet", fname, f"{tname}.csv"):
            full = os.path.join(data_dir, p)
            if os.path.exists(full):
                tables[tname] = pd.read_parquet(full) if p.endswith(".parquet") else pd.read_csv(full)
                break

    if not tables:
        result = {"version": version, "valid": False, "checks_total": 1,
                  "checks_passed": 0, "checks_failed": 1,
                  "failed_checks": [{"table": "schema", "check": "data_exists", "details": "no data found"}]}
    else:
        result = validate_tables(tables, version)

    os.makedirs("reports", exist_ok=True)
    with open("reports/validation_report.json", "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"valid={result['valid']}, {result.get('checks_passed', 0)}/{result.get('checks_total', 0)}")


if __name__ == "__main__":
    main()
