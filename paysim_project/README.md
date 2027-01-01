# PaySim Fraud Detection: Classical and Quantum ML

A local fraud detection project built around the PaySim synthetic financial transactions dataset. It includes reproducible data preparation, classical and quantum model training, evaluation reports, a FastAPI backend, and a React dashboard.

## Run the project

The project folder is `D:\PaySim\paysim_project`. Open two PowerShell terminals and keep both running.

**Terminal 1 — backend API**

```powershell
cd D:\PaySim\paysim_project
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

The API documentation is at `http://127.0.0.1:8000/docs`.

**Terminal 2 — frontend dashboard**

```powershell
cd D:\PaySim\paysim_project\frontend
npm.cmd install
npm.cmd run dev
```

Open the local address printed by Vite, usually `http://localhost:5173`. The frontend proxies API requests to `http://127.0.0.1:8000`.

If the virtual environment does not exist, create it and install the Python dependencies first:

```powershell
cd D:\PaySim\paysim_project
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Train or reproduce the experiment

The dashboard loads the saved `experimental_18000_v1` model artifacts by default. To recreate that experiment, download the PaySim CSV from [Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1), then run:

```powershell
cd D:\PaySim\paysim_project
.\.venv\Scripts\python.exe train_experimental.py --data "D:\PaySim\PS_20174392719_1491204439457_log.csv" --seed 42
```

This samples 8,000 fraud and 10,000 legitimate transactions, without replacement, from the source dataset. It creates a reproducible random split with:

| Split | Fraud | Legitimate | Total |
|---|---:|---:|---:|
| Training | 5,600 | 7,600 | 13,200 |
| Validation | 1,200 | 1,200 | 2,400 |
| Test | 1,200 | 1,200 | 2,400 |

Validation is used for model selection and risk-threshold selection; test results are held back for final evaluation. The balanced random holdout measures performance on sampled rows. It does not estimate PaySim's natural fraud prevalence or future-time performance.

The experiment trains five classical models and three PennyLane simulator models. Quantum models use a 32-row balanced training subset (16 fraud, 16 legitimate), four qubits, and two variational epochs. Quantum simulation is computationally expensive and is not evidence of quantum advantage.

For the general full-dataset training pipeline, use `train.py` instead. It uses a chronological split and writes its artifacts to the top-level `models/` and `reports/` folders. Use `--skip-quantum` to train only the classical models. Use `--quantum-only` after classical artifacts exist to run the quantum stage separately.

## Project milestones

1. **Data preprocessing:** Validate PaySim columns and labels, select the experiment sample, and engineer transaction and past-account-history features.
2. **Model training:** Fit Logistic Regression, Random Forest, XGBoost, LightGBM, SVM, QSVM, VQC, and QNN models.
3. **Validation:** Compare model candidates and choose operating risk thresholds using the validation split.
4. **Evaluation:** Report accuracy, precision, fraud recall, F1, ROC-AUC, PR-AUC, confusion matrices, and prediction outputs on the separate test split.
5. **Insights and comparison:** Display classical and quantum results, ROC/precision-recall curves, and available classical feature importance in the dashboard.
6. **Fraud analysis workflow:** Upload transaction data, select a saved model, review predictions and risk levels, and export the prediction ledger.

## Main modules

| Path | Purpose |
|---|---|
| `src/data_processing/paysim.py` | PaySim schema validation, loading, and dataset summary |
| `src/feature_engineering/historical.py` | Past-only transaction and account-history features |
| `src/classical_models/` | Classical model definitions, preprocessing, fitting, and artifact saving |
| `src/quantum_models/models.py` | PennyLane QSVM, VQC, QNN training and inference |
| `src/evaluation/metrics.py` | Metrics, thresholds, curves, confusion matrices, and comparison reports |
| `src/inference/engine.py` | Loads saved artifacts and scores uploaded transactions |
| `src/api.py` and `main.py` | FastAPI endpoints and application entry point |
| `frontend/src/App.tsx` | React dashboard pages and user interactions |
| `train_experimental.py` | Reproducible 18,000-row experiment and balanced split |
| `train.py` | Full-dataset classical and optional quantum training pipeline |

## Outputs

- `experiments/experimental_18000_v1/data/` — selected CSV and processed features/split indices.
- `experiments/experimental_18000_v1/models/` — trained estimators, quantum parameters, preprocessors, and model registry.
- `experiments/experimental_18000_v1/reports/` — model metrics, predictions, comparisons, curves, plots, and feature importance.
- `frontend/` — dashboard source and build setup.

The API serves `experiments/experimental_18000_v1/` by default. Set `PAYSIM_EXPERIMENT` to the name of another directory under `experiments/` to serve another experiment.

## Technologies

- **Backend:** Python 3.11, FastAPI, Uvicorn
- **Data and classical ML:** pandas, NumPy, scikit-learn, XGBoost, LightGBM, joblib, PyArrow
- **Quantum ML simulation:** PennyLane `default.qubit`
- **Evaluation and charts:** scikit-learn metrics, Matplotlib, Seaborn
- **Frontend:** React, TypeScript, Vite, Axios, Recharts, Lucide

Python dependencies are listed in `requirements.txt`. Frontend dependencies and scripts are listed in `frontend/package.json`.

## Tests and build

Run backend tests:

```powershell
cd D:\PaySim\paysim_project
.\.venv\Scripts\python.exe -m pytest
```

Build-check the frontend:

```powershell
cd D:\PaySim\paysim_project\frontend
npm.cmd run build
```

## Data and API notes

The source PaySim CSV is not included; acquire it from Kaggle and provide its path with `--data`. The local development API accepts CSV uploads up to 25 MiB, holds upload data and prediction results in memory, and is not configured for untrusted network exposure. Predictions do not return ground-truth labels.

## Post-quantum encrypted uploads

The dashboard encrypts CSV uploads in the browser using ML-KEM-768 (FIPS 203) to establish a shared secret and AES-256-GCM to encrypt and authenticate the file. The API exposes its current ML-KEM-768 public key at `/api/pqc/public-key`, then decrypts and validates uploads sent to `/api/pqc/upload/historical` or `/api/pqc/upload/transactions`. The legacy multipart upload endpoints remain available for local clients.

The API currently generates its ML-KEM key pair in memory at process startup. Encrypted uploads must target the same running API process that served the public key; restarting the API invalidates previously created envelopes. This application-layer encryption protects upload contents while they travel from the browser to the API, but the API decrypts the CSV before prediction and keeps it in memory. Use HTTPS for network deployments; this feature does not configure TLS, encrypt API responses, or provide post-quantum digital signatures.
