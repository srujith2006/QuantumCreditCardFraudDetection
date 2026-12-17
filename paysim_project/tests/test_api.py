from fastapi.testclient import TestClient

import src.api as api
from src.api import app


def test_health_endpoint():
    response = TestClient(app).get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_upload_rejects_non_csv():
    response = TestClient(app).post(
        "/api/upload/transactions", files={"file": ("transactions.txt", b"step,type", "text/plain")}
    )
    assert response.status_code == 415


def test_predict_requires_transaction_upload():
    api.uploaded_transactions = None
    response = TestClient(app).post("/api/predict")
    assert response.status_code == 400


def test_upload_accepts_valid_payments_csv(transactions):
    api.uploaded_historical = None
    response = TestClient(app).post(
        "/api/upload/historical",
        files={
            "file": (
                "historical.csv",
                transactions.drop(columns=["isFraud", "isFlaggedFraud"]).to_csv(index=False),
                "text/csv",
            )
        },
    )
    assert response.status_code == 200
    assert response.json()["rows"] == len(transactions)
    api.uploaded_historical = None
