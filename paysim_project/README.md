# PaySim Classical and Quantum Fraud Detection

A standalone, modular PaySim project. It does not import, modify, or train on the
Sparkov CSVs, legacy models, or preprocessing code in the parent directory.
The only target is `isFraud`; `isFlaggedFraud` and both account IDs are excluded
from predictive inputs.

## Dataset setup

Download **Synthetic Financial Datasets For Fraud Detection (PaySim)** from
[Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1), accept Kaggle's terms,
and extract its `PS_*.csv` file. No substitute dataset is generated.

The provided PaySim file can be used directly:

```powershell
cd D:\qml_creditCardFraudDetection\paysim_project
.\.venv\Scripts\python.exe train.py --data "D:\PaySim\PS_20174392719_1491204439457_log.csv"
```

Or put the CSV in `data\raw\` and pass its location with `--data`. Keep the
original file outside the repository if desired. The loader validates the
PaySim schema before training and reports missing, duplicate, class-distribution,
transaction-type, numeric-summary, and correlation statistics.

## Install and train

Use Python 3.11 (PennyLane and the ML dependencies are supported there):

```powershell
cd D:\qml_creditCardFraudDetection\paysim_project
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py --data "D:\PaySim\PS_20174392719_1491204439457_log.csv"
```

The default chronological split partitions distinct `step` values into 70%
training, 15% validation, and 15% test periods. Historical features are generated
in stable chronological order and use only earlier rows; labels never enter
profile calculations. Preprocessing is fitted on training data only. Class
imbalance is addressed with class weights or the XGBoost positive-class weight.
The nonlinear SVM is capped at 8,000 reproducibly sampled training examples;
change it with `--svm-max-rows`. Historical features use all prior history by
default; pass `--history-window N` for a rolling window of N PaySim steps.

Train classical models only with `--skip-quantum`. The five classical estimators
are logistic regression, random forest, XGBoost, LightGBM, and RBF SVM.
Validation precision-recall curves select the medium and high risk cutoffs;
they are operating thresholds for this validation set, not universal risk rules.
The mult-million-row chronological run uses bounded estimator configurations
instead of expensive exhaustive cross-validation; fitted estimator parameters
are saved with the models, and validation is used for risk-threshold selection.

After a successful classical run, quantum experiments can be trained separately
with `train.py --data "<PaySim CSV path>" --quantum-only`; this reuses the saved
preprocessing and chronological feature artifacts without retraining classical
estimators.

Quantum models use a PennyLane `default.qubit` state-vector simulator. The
QSVM, VQC, and QNN use four qubits and reproducibly sampled training and common
held-out quantum evaluation rows. Both quantum subsets are balanced by class;
their sample metrics, including PR-AUC, are not full-population PaySim metrics.
The VQC uses angle embedding followed by
strongly entangling layers; the QNN uses re-uploaded angles, trainable RY/RZ
layers, and a ring of CNOT gates. These models are simulation benchmarks, not
evidence of quantum advantage. Circuit simulation scales poorly and is not
appropriate for scoring the full PaySim corpus directly.

The provided CSV is large (about 494 MB). Training the complete classical suite
requires substantial RAM and can take a long time. Model artifacts and reports
are written only after the corresponding work succeeds; a missing dataset
causes an actionable error instead of dummy results.

## Outputs

- `data\processed\`: validated and feature-engineered data plus chronological split indices.
- `models\`: fitted preprocessing, classical estimators, quantum parameters, and registry.
- `reports\`: actual test predictions, JSON/CSV metrics, reports, plots, and feature importance.
- `artifacts\`: reserved for generated inference artifacts.

The API and CLI consume the saved models. Never copy or load the Sparkov
artifacts from the parent project.

## API

Run the local API after training:

```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` for the generated OpenAPI documentation.
The API serves the versioned `experimental_18000_v1` models and reports by
default. Set `PAYSIM_EXPERIMENT` before starting Uvicorn to select another
directory under `experiments/`. The 25 MiB upload limit and in-memory
upload/ledger behavior are intended for local development. Upload historical
and transaction CSVs separately, or use a combined CSV with a `record_role`
column (`historical` or `predict`). Predictions omit ground-truth labels. CSV
export is available at `/api/export`. Do not expose this unauthenticated
development API to an untrusted network.

## Frontend

The React and TypeScript dashboard is in `frontend/`. From that directory:

```powershell
npm install
npm run dev
```

The Vite development server proxies `/api` requests to `http://127.0.0.1:8000`.
Start the FastAPI service in another terminal using the API command above. Set
`VITE_API_URL` to the API origin when using a different host or port.

The Model Comparison page uses backend-provided metrics and ROC/precision-recall
curve data. Dataset and model artifacts for the experiment are isolated under
`experiments/experimental_18000_v1/`; the original `models/` and `reports/`
remain available as the pre-experiment baseline.

## 18,000-row experiment

Recreate the reproducible experiment without replacing the baseline artifacts:

```powershell
.\.venv\Scripts\python.exe train_experimental.py --data "D:\PaySim\PS_20174392719_1491204439457_log.csv" --seed 42
```

This samples 8,000 genuine fraud rows and 10,000 legitimate rows without
replacement, sorts them by PaySim step and source row, and uses exact 12,600 /
2,700 / 2,700 chronological partitions. The original CSV is read only. The
selected dataset, source-row audit column, selection details, split indices,
models, and reports are saved under `experiments/experimental_18000_v1/`.

The three quantum models use the same held-out 2,700-row test period. Their
training uses a reproducible 32-row stratified subset, four qubits, and two
variational epochs to keep simulator training manageable. Quantum metrics
therefore describe models trained on that subset. The validation and test fraud
shares differ substantially because this is a chronological split (test fraud
share: 85.19%); use the saved dataset and split details when interpreting the
metrics. The experiment records validation-selected thresholds and does not
use test labels to select them.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

Small hand-authored rows in tests exercise ordering and leakage behavior only;
they are not used to fit deliverable models or reported as PaySim results.
