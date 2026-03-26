import threading

import numpy as np
import pandas as pd


class ServiceState:
    def __init__(self):
        self.lock = threading.RLock()

        self.batch_buffer = {}
        self.batch_meta = {}
        self.committed_versions = set()

        self.pipeline_status = "idle"
        self.pipeline_thread = None

        self.model = None
        self.model_version = None
        self.model_name = "lookalike-lgbm"
        self.trained_on = None
        self.features_count = 0
        self.train_metrics = {}
        self.feature_names = []

        self.data_tables = {}
        self.feature_matrix = None
        self.user_ids = None
        self.reference_features = None
        self.offer_cf_embeddings = {}

        self.drift_info = {
            "drift_detected": False, "drift_score": 0.0, "action_taken": "none",
        }
        self.quality_info = {
            "version": "", "valid": True, "checks_total": 0,
            "checks_passed": 0, "checks_failed": 0, "failed_checks": [],
        }

        self.experiments = []
        self._version_counter = 0
        self.data_version = None
        self.ready = True

    def next_model_version(self):
        with self.lock:
            self._version_counter += 1
            return f"{self._version_counter}.0"


state = ServiceState()
