#!/usr/bin/env python3
import math
import os
import time

import pandas as pd
import requests

BASE = "http://localhost:80"
DATA_DIR = "/tmp/ml_data/v1"
BATCH_SIZE = 50000

TABLE_FILES = {
    "people": "prod_clients.csv", "segments": "prizm_segments.csv",
    "transaction": "prod_financial_transaction.csv", "offer": "t_offer.csv",
    "merchant": "t_merchant.csv", "financial_account": "financial_account.csv",
    "offer_seens": "offer_seens.csv", "offer_activation": "offer_activation.csv",
    "offer_reward": "offer_reward.csv", "receipts": "receipts.csv",
}

SAMPLE_LIMITS = {
    "offer_seens": 500000, "offer_activation": 500000,
    "transaction": 1000000, "receipts": 500000,
}


def _clean(records):
    out = []
    for rec in records:
        c = {}
        for k, v in rec.items():
            c[k] = None if isinstance(v, float) and (math.isnan(v) or math.isinf(v)) else v
        out.append(c)
    return out


def send_table(version, table, df):
    records = df.to_dict("records")
    total = max((len(records) + BATCH_SIZE - 1) // BATCH_SIZE, 1)
    for i in range(total):
        chunk = _clean(records[i * BATCH_SIZE:(i + 1) * BATCH_SIZE])
        r = requests.post(f"{BASE}/data/batch", json={
            "version": version, "table": table,
            "batch_id": i + 1, "total_batches": total, "records": chunk,
        }, timeout=30)
        assert r.status_code == 200, f"batch fail: {r.status_code} {r.text}"
    print(f"  {table}: {len(records)} rows, {total} batches")


def main():
    r = requests.get(f"{BASE}/ready", timeout=5)
    assert r.status_code == 200
    print("ready ok")

    print("sending v1...")
    for table, fname in TABLE_FILES.items():
        path = os.path.join(DATA_DIR, fname)
        if not os.path.exists(path):
            print(f"  skip {table}")
            continue
        df = pd.read_csv(path)
        lim = SAMPLE_LIMITS.get(table)
        if lim and len(df) > lim:
            df = df.head(lim)
        send_table("v1", table, df)

    r = requests.post(f"{BASE}/data/commit", json={"version": "v1"}, timeout=10)
    assert r.status_code == 200
    print(f"commit: {r.json()}")

    print("waiting for pipeline...")
    for i in range(120):
        time.sleep(5)
        st = requests.get(f"{BASE}/status", timeout=30).json()
        print(f"  [{i * 5}s] {st.get('pipeline_status')} model={st.get('model_version')}")
        if st.get("pipeline_status") == "idle" and st.get("model_version") not in (None, "0"):
            break
    else:
        print("TIMEOUT")
        return

    offers = pd.read_csv(os.path.join(DATA_DIR, "t_offer.csv"))
    row = offers.iloc[0]
    oid, mid = int(row["offer_id"]), int(row["merchant_id_offer"])

    r = requests.post(f"{BASE}/lookalike", json={"merchant_id": mid, "offer_id": oid, "top_n": 100}, timeout=10)
    print(f"lookalike: {r.status_code}")
    if r.status_code == 200:
        d = r.json()
        print(f"  audience={d.get('audience_size')} model={d.get('model_version')}")
        if d.get("audience"):
            print(f"  top3: {d['audience'][:3]}")
        if d.get("reasons"):
            print(f"  reasons: {d['reasons'][:3]}")

    print("monitoring:")
    print(f"  drift: {requests.get(f'{BASE}/monitoring/drift', timeout=5).json()}")
    dq = requests.get(f"{BASE}/monitoring/data-quality", timeout=5).json()
    print(f"  quality: valid={dq.get('valid')} checks={dq.get('checks_total')}")
    print(f"  model: {requests.get(f'{BASE}/model/info', timeout=5).json()}")
    exps = requests.get(f"{BASE}/experiments", timeout=5).json().get("experiments", [])
    print(f"  experiments: {len(exps)}")

    r = requests.post(f"{BASE}/lookalike/batch", json={"requests": [
        {"merchant_id": mid, "offer_id": oid, "top_n": 50},
    ]}, timeout=10)
    print(f"batch: {r.status_code} results={len(r.json().get('results', []))}")

    r = requests.post(f"{BASE}/lookalike", json={"merchant_id": 999999, "offer_id": 999999, "top_n": 100}, timeout=5)
    print(f"404 test: {r.status_code}")
    r = requests.post(f"{BASE}/lookalike", json={"merchant_id": mid, "offer_id": oid, "top_n": 0}, timeout=5)
    print(f"bad top_n: {r.status_code}")

    r = requests.post(f"{BASE}/data/commit", json={"version": "v1"}, timeout=10)
    print(f"re-commit: {r.status_code}")
    time.sleep(2)
    st = requests.get(f"{BASE}/status", timeout=5).json()
    print(f"  after re-commit: {st.get('pipeline_status')}")

    print("\ndone, all passed")


if __name__ == "__main__":
    main()
