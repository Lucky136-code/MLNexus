"""Integration tests for FastAPI endpoints (upload -> profile -> clean -> train -> predict)."""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app


def _make_csv_bytes() -> bytes:
    rng = np.random.default_rng(99)
    n = 90
    x1 = rng.normal(0, 1, size=n)
    x2 = rng.normal(10, 3, size=n)
    city = rng.choice(["Alpha", "Beta"], size=n)
    target = np.where(x1 + 0.2 * x2 > 2.0, "approved", "rejected")
    df = pd.DataFrame({
        "row_id": [f"R{i}" for i in range(n)],
        "feature_a": x1,
        "feature_b": x2,
        "city": city,
        "status": target,
    })
    return df.to_csv(index=False).encode("utf-8")


def test_end_to_end_api_workflow():
    with TestClient(app) as client:
        # 1. Health check
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        # 2. Upload dataset
        upload_res = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("loan_test.csv", _make_csv_bytes(), "text/csv")},
        )
        assert upload_res.status_code == 201
        ds_data = upload_res.json()
        dataset_id = ds_data["id"]
        assert ds_data["n_rows"] == 90
        assert "row_id" in ds_data["profile"]["quality_report"]["id_columns"]

        # 3. Clean dataset
        clean_res = client.post(
            f"/api/v1/datasets/{dataset_id}/clean",
            json=ds_data["suggested_cleaning"],
        )
        assert clean_res.status_code == 200
        assert clean_res.json()["cols_after"] == 4

        # 4. Launch experiment
        exp_res = client.post(
            "/api/v1/experiments/run",
            json={
                "dataset_id": dataset_id,
                "use_cleaned": True,
                "target_col": "status",
                "task_type": "auto",
                "selection_mode": "hybrid",
                "enable_tuning": True,
                "tuning_trials": 4,
                "top_k_to_tune": 1,
                "cv_folds": 2,
            },
        )
        assert exp_res.status_code == 202
        exp_id = exp_res.json()["experiment_id"]

        # 5. Poll status (TestClient runs BackgroundTasks synchronously before returning)
        status_res = client.get(f"/api/v1/experiments/{exp_id}/status")
        assert status_res.status_code == 200
        for _ in range(20):
            if status_res.json()["status"] in ("completed", "failed"):
                break
            time.sleep(0.2)
            status_res = client.get(f"/api/v1/experiments/{exp_id}/status")

        assert status_res.json()["status"] == "completed", status_res.json()

        # 6. Fetch leaderboard & explainability
        results_res = client.get(f"/api/v1/experiments/{exp_id}/results")
        assert results_res.status_code == 200
        results = results_res.json()
        assert results["winner"] is not None
        assert len(results["leaderboard"]) >= 3
        winner_id = results["winner"]["id"]

        # 7. Explain endpoint
        exp_res = client.get(f"/api/v1/models/{winner_id}/explain")
        assert exp_res.status_code == 200

        # 8. Single-record prediction
        pred_res = client.post(
            f"/api/v1/models/{winner_id}/predict",
            json={"features": {"feature_a": 1.5, "feature_b": 14.0, "city": "Alpha"}},
        )
        assert pred_res.status_code == 200
        assert pred_res.json()["prediction"] in ("approved", "rejected")

        # 9. Batch prediction
        batch_csv = b"feature_a,feature_b,city\n1.5,14.0,Alpha\n-2.0,4.0,Beta\n"
        batch_res = client.post(
            f"/api/v1/models/{winner_id}/predict-batch",
            files={"file": ("batch.csv", batch_csv, "text/csv")},
        )
        assert batch_res.status_code == 200
        assert batch_res.json()["n_rows"] == 2

        # 10. Download artifact
        dl_res = client.get(f"/api/v1/models/{winner_id}/download")
        assert dl_res.status_code == 200
        assert len(dl_res.content) > 100
