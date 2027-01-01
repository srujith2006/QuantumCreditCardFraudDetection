from __future__ import annotations

import io
import json
import os
import base64
import binascii
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from pqcrypto.kem import ml_kem_768  # type: ignore[attr-defined]

from src.data_processing.paysim import validate_paysim_frame
from src.inference.engine import FraudPredictionEngine

PROJECT_DIR = Path(__file__).resolve().parents[1]
EXPERIMENT_VERSION = os.environ.get("PAYSIM_EXPERIMENT", "experimental_18000_v1")
EXPERIMENT_DIR = PROJECT_DIR / "experiments" / EXPERIMENT_VERSION
MODELS_DIR = EXPERIMENT_DIR / "models"
REPORTS_DIR = EXPERIMENT_DIR / "reports"
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
app = FastAPI(title="PaySim Fraud Detection API", version="1.0.0")
engine = FraudPredictionEngine(MODELS_DIR)
uploaded_historical: pd.DataFrame | None = None
uploaded_transactions: pd.DataFrame | None = None
prediction_ledger: list[dict] = []
pqc_public_key, pqc_secret_key = ml_kem_768.keygen()
PQC_INFO = b"PaySim upload encryption v1"


class EncryptedUpload(BaseModel):
    algorithm: str
    kem_ciphertext: str
    nonce: str
    ciphertext: str


class HealthResponse(BaseModel):
    status: str
    models_available: bool


class UploadResponse(BaseModel):
    rows: int
    status: str


class PredictionsResponse(BaseModel):
    count: int
    predictions: list[dict[str, Any]]


async def _read_csv(upload: UploadFile) -> pd.DataFrame:
    if not upload.filename or Path(upload.filename).name != upload.filename:
        raise HTTPException(status_code=400, detail="Upload must have a simple filename")
    if not upload.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=415, detail="Only CSV uploads are supported")
    content = await upload.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"CSV exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit")
    try:
        frame = pd.read_csv(io.BytesIO(content))
        validate_paysim_frame(frame, require_target=False)
        return frame
    except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


def _read_json(path: Path):
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"Artifact is not available: {path.name}")
    # PowerShell and some Windows editors save UTF-8 JSON with a BOM. Accept
    # both forms so a registry/report edit cannot take down dashboard loading.
    return json.loads(path.read_text(encoding="utf-8-sig"))


@app.get("/api/health", response_model=HealthResponse)
def health():
    registry = MODELS_DIR / "model_registry.json"
    return {"status": "ok", "models_available": registry.is_file()}


@app.get("/api/pqc/public-key")
def pqc_key():
    return {"algorithm": "ML-KEM-768", "public_key": base64.b64encode(pqc_public_key).decode("ascii")}


async def _decrypt_pqc_upload(envelope: EncryptedUpload) -> bytes:
    if envelope.algorithm != "ML-KEM-768+A256GCM-v1":
        raise HTTPException(status_code=400, detail="Unsupported encrypted upload algorithm")
    try:
        kem_ciphertext = base64.b64decode(envelope.kem_ciphertext, validate=True)
        nonce = base64.b64decode(envelope.nonce, validate=True)
        ciphertext = base64.b64decode(envelope.ciphertext, validate=True)
        shared_secret = ml_kem_768.decaps(pqc_secret_key, kem_ciphertext)
        key = HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=PQC_INFO).derive(shared_secret)
        content = AESGCM(key).decrypt(nonce, ciphertext, PQC_INFO)
    except (ValueError, binascii.Error) as error:
        raise HTTPException(status_code=400, detail="Encrypted upload could not be authenticated") from error
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Decrypted CSV exceeds the 25 MB limit")
    return content


async def _accept_encrypted_csv(envelope: EncryptedUpload) -> pd.DataFrame:
    content = await _decrypt_pqc_upload(envelope)
    try:
        frame = pd.read_csv(io.BytesIO(content))
        validate_paysim_frame(frame, require_target=False)
        return frame
    except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/api/pqc/upload/{kind}", response_model=UploadResponse)
async def pqc_upload(kind: str, envelope: EncryptedUpload):
    global uploaded_historical, uploaded_transactions
    if kind not in {"historical", "transactions"}:
        raise HTTPException(status_code=404, detail="Unknown upload kind")
    frame = await _accept_encrypted_csv(envelope)
    if kind == "historical":
        uploaded_historical = frame
    else:
        uploaded_transactions = frame
    return {"rows": len(frame), "status": f"{kind} CSV validated (ML-KEM-768 + AES-256-GCM)"}


@app.get("/api/models", response_model=dict[str, Any])
def models():
    return _read_json(MODELS_DIR / "model_registry.json")


@app.get("/api/metrics", response_model=list[dict[str, Any]])
def metrics():
    return _read_json(REPORTS_DIR / "model_comparison.json")


@app.get("/api/dataset-summary", response_model=dict[str, Any])
def dataset_summary():
    return _read_json(REPORTS_DIR / "dataset_summary.json")


@app.post("/api/upload/historical", response_model=UploadResponse)
async def upload_historical(file: UploadFile = File(...)):
    global uploaded_historical
    uploaded_historical = await _read_csv(file)
    return {"rows": len(uploaded_historical), "status": "historical CSV validated"}


@app.post("/api/upload/transactions", response_model=UploadResponse)
async def upload_transactions(file: UploadFile = File(...)):
    global uploaded_transactions
    uploaded_transactions = await _read_csv(file)
    return {"rows": len(uploaded_transactions), "status": "transaction CSV validated"}


@app.post("/api/predict", response_model=PredictionsResponse)
def predict(model_name: str = Form("random_forest")):
    if uploaded_transactions is None:
        raise HTTPException(status_code=400, detail="Upload transactions before requesting predictions")
    try:
        if "record_role" in uploaded_transactions:
            if uploaded_historical is not None:
                raise ValueError("Use either a role column or the separate historical upload, not both")
            result = engine.predict_combined(uploaded_transactions, model_name)
        else:
            result = engine.predict(uploaded_transactions, uploaded_historical, model_name)
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    rows = result.to_dict(orient="records")
    prediction_ledger.extend(rows)
    return {"count": len(rows), "predictions": rows}


@app.get("/api/predictions", response_model=PredictionsResponse)
def predictions():
    return {"count": len(prediction_ledger), "predictions": prediction_ledger}


@app.get("/api/comparison", response_model=list[dict[str, Any]])
def comparison():
    path = REPORTS_DIR / "model_comparison.csv"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Model comparison report is not available")
    return pd.read_csv(path).to_dict(orient="records")


@app.get("/api/insights", response_model=dict[str, Any])
def insights():
    path = REPORTS_DIR / "random_forest_feature_importance.csv"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Feature importance report is not available")
    return {"top_features": pd.read_csv(path).head(20).to_dict(orient="records")}


@app.get("/api/curves")
def curves():
    registry = _read_json(MODELS_DIR / "model_registry.json")
    names = registry.get("classical_models", []) + registry.get("quantum_models", [])
    result = {}
    for name in names:
        path = REPORTS_DIR / f"{name}_curves.json"
        if path.is_file():
            result[name] = json.loads(path.read_text(encoding="utf-8"))
    return result


@app.get("/api/export")
def export_predictions():
    if not prediction_ledger:
        raise HTTPException(status_code=404, detail="No predictions are available to export")
    content = pd.DataFrame(prediction_ledger).to_csv(index=False)
    return StreamingResponse(
        iter([content]),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="paysim_predictions.csv"'},
    )
