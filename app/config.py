import os

MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "minio:9000")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "minioadmin")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "minioadmin")
MINIO_BUCKET = os.getenv("MINIO_BUCKET", "lookalike")

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")

DATA_DIR = os.getenv("DATA_DIR", "/app/data")
MODELS_DIR = os.getenv("MODELS_DIR", "/app/models")
REPORTS_DIR = os.getenv("REPORTS_DIR", "/app/reports")

DRIFT_THRESHOLD = float(os.getenv("DRIFT_THRESHOLD", "0.25"))
NEG_SAMPLE_RATIO = int(os.getenv("NEG_SAMPLE_RATIO", "10"))

ALLOWED_TABLES = frozenset([
    "people", "segments", "transaction", "offer", "merchant",
    "financial_account", "offer_seens", "offer_activation",
    "offer_reward", "receipts",
])

ITEMS_COST_MAP = {
    "0-100": 50.0, "100-500": 300.0, "500-2500": 1500.0,
    "2500-10000": 6250.0, "10000+": 15000.0,
}
AMOUNT_BUCKET_MAP = {
    "(0, 50]": 25.0, "(50, 100]": 75.0, "(100, 500]": 300.0,
    "(500, 1000]": 750.0, "(1000, 5000]": 3000.0, "(5000, 10000]": 7500.0,
    "(10000, 50000]": 30000.0, "10k+": 15000.0,
}
VIP_MAP = {"not_vip": 0, "UPPERMASS": 1, "PREMIUM": 2, "PRIVATE": 3}
REGION_SIZE_MAP = {"rural": 0, "town": 1, "urban": 2, "msk": 3}
GENDER_MAP = {"F": 0, "M": 1}
ACCOUNT_STATUS_MAP = {"CLO": 0, "CNL": 1, "SUS": 2, "ACT": 3}

LGBM_PARAMS = {
    "objective": "lambdarank",
    "metric": "map",
    "eval_at": [100],
    "learning_rate": 0.03,
    "num_leaves": 31,
    "max_depth": 7,
    "min_child_samples": 20,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "lambda_l1": 0.1,
    "lambda_l2": 1.0,
    "verbose": -1,
    "num_threads": 4,
    "seed": 42,
    "n_estimators": 800,
}
