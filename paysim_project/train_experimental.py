from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.classical_models.trainer import train_classical_models
from src.data_processing.paysim import load_paysim

PROJECT_DIR = Path(__file__).resolve().parent
VERSION = "experimental_18000_v1"
EXPERIMENT_DIR = PROJECT_DIR / "experiments" / VERSION


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and train the versioned 18,000-row PaySim experiment")
    parser.add_argument("--data", type=Path, default=Path(r"D:\PaySim\PS_20174392719_1491204439457_log.csv"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--svm-max-rows", type=int, default=8000)
    parser.add_argument("--quantum-only", action="store_true", help="Reuse the versioned classical artifacts and rerun quantum models")
    args = parser.parse_args()
    if not args.data.is_file():
        raise SystemExit(f"Dataset not found: {args.data}")

    started = time.perf_counter()
    source = load_paysim(args.data)
    if int((source.isFraud == 1).sum()) < 8000 or int((source.isFraud == 0).sum()) < 10000:
        raise SystemExit("Source dataset does not contain the required genuine class counts")

    rng = np.random.default_rng(args.seed)
    fraud_rows = np.flatnonzero(source.isFraud.to_numpy() == 1)
    legitimate_rows = np.flatnonzero(source.isFraud.to_numpy() == 0)
    selected = np.concatenate([
        rng.choice(fraud_rows, size=8000, replace=False),
        rng.choice(legitimate_rows, size=10000, replace=False),
    ])
    experimental = source.iloc[selected].copy()
    experimental.insert(0, "source_row", selected)
    experimental = experimental.sort_values(["step", "source_row"], kind="stable").reset_index(drop=True)
    labels = experimental.isFraud.astype(int)
    # Reserve equally sized, class-balanced validation and test sets while
    # retaining every fraud row. The remaining legitimate rows stay in train.
    split_rng = np.random.default_rng(args.seed + 1)
    validation_parts, test_parts, train_parts = [], [], []
    for label in (0, 1):
        class_rows = np.flatnonzero(labels.to_numpy() == label)
        split_rng.shuffle(class_rows)
        validation_parts.append(class_rows[:1200])
        test_parts.append(class_rows[1200:2400])
        train_parts.append(class_rows[2400:])
    train_idx = np.sort(np.concatenate(train_parts)).astype(int)
    validation_idx = np.sort(np.concatenate(validation_parts)).astype(int)
    test_idx = np.sort(np.concatenate(test_parts)).astype(int)
    if any(labels.iloc[idx].nunique() < 2 for idx in (train_idx, validation_idx, test_idx)):
        raise SystemExit("Chronological exact-size split does not contain both classes in every partition")

    # Keep the selection, models, reports and processed artifacts isolated from the original run.
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
    data_dir = EXPERIMENT_DIR / "data"
    data_dir.mkdir(exist_ok=True)
    dataset_path = data_dir / "paysim_experimental_18000.csv"
    experimental.to_csv(dataset_path, index=False)
    split_counts = {
        name: {"rows": int(len(idx)), "fraud": int(labels.iloc[idx].sum()), "legitimate": int((labels.iloc[idx] == 0).sum())}
        for name, idx in (("train", train_idx), ("validation", validation_idx), ("test", test_idx))
    }
    details = {
        "version": VERSION,
        "source_file": str(args.data.resolve()),
        "source_rows": int(len(source)),
        "source_class_counts": {"fraud": int((source.isFraud == 1).sum()), "legitimate": int((source.isFraud == 0).sum())},
        "seed": args.seed,
        "selection": {"fraud": 8000, "legitimate": 10000, "sampling": "without replacement within class"},
        "rows": int(len(experimental)),
        "class_counts": {"fraud": int(labels.sum()), "legitimate": int((labels == 0).sum())},
        "fraud_percentage": float(labels.mean() * 100),
        "legitimate_percentage": float((1 - labels.mean()) * 100),
        "columns": list(experimental.columns),
        "split_method": "reproducible class-stratified random split; 1,200 fraud and 1,200 legitimate in each validation and test set; remaining rows used for training",
        "splits": split_counts,
    }
    (EXPERIMENT_DIR / "dataset_selection.json").write_text(json.dumps(details, indent=2), encoding="utf-8")

    # Model trainer expects the PaySim schema only; the source-row audit key is kept in the CSV only.
    training_data = experimental.drop(columns=["source_row"])
    processed_dir = EXPERIMENT_DIR / "data" / "processed"
    if not args.quantum_only:
        classical = train_classical_models(
            training_data,
            EXPERIMENT_DIR,
            seed=args.seed,
            svm_max_rows=args.svm_max_rows,
            split_indices={"train": train_idx, "validation": validation_idx, "test": test_idx},
        )
        np.savez_compressed(processed_dir / "split_indices.npz", train=train_idx, validation=validation_idx, test=test_idx)
    else:
        required = [processed_dir / "paysim_historical_features.parquet", processed_dir / "split_indices.npz", EXPERIMENT_DIR / "models" / "preprocessor.joblib"]
        if any(not path.is_file() for path in required):
            raise SystemExit("Versioned classical artifacts are incomplete; run without --quantum-only first")
        split_saved = np.load(processed_dir / "split_indices.npz")
        if any(not np.array_equal(split_saved[name], current) for name, current in (("train", train_idx), ("validation", validation_idx), ("test", test_idx))):
            raise SystemExit("Versioned split indices differ from this dataset selection")
        classical = {"metrics": []}

    import joblib
    from src.classical_models.pipeline import positive_probability
    from src.feature_engineering.evaluation.metrics import compute_metrics, save_comparison
    from src.quantum_models.models import train_quantum_models

    features = pd.read_parquet(processed_dir / "paysim_historical_features.parquet")
    split = np.load(processed_dir / "split_indices.npz")
    preprocessor = joblib.load(EXPERIMENT_DIR / "models" / "preprocessor.joblib")
    x_train = preprocessor.transform(features.iloc[split["train"]])
    x_validation = preprocessor.transform(features.iloc[split["validation"]])
    x_test = preprocessor.transform(features.iloc[split["test"]])
    y = training_data.isFraud.astype(int).reset_index(drop=True)
    y_train, y_validation, y_test = (y.iloc[split[k]].to_numpy() for k in ("train", "validation", "test"))
    quantum_results = train_quantum_models(
        x_train, y_train, x_test, y_test,
        EXPERIMENT_DIR / "models", EXPERIMENT_DIR / "reports",
        validation_values=x_validation, validation_labels=y_validation,
        seed=args.seed,
        max_train_rows=32,
        max_test_rows=len(y_test),
        epochs=2,
    )
    # Compare all classical models on the exact same quantum test subset as well as their full test metrics.
    indices_path = EXPERIMENT_DIR / "reports" / "quantum_test_indices.json"
    common_indices = json.loads(indices_path.read_text(encoding="utf-8"))
    common_x = x_test[common_indices]
    common_y = y_test[common_indices]
    common = []
    for name in ("logistic_regression", "random_forest", "xgboost", "lightgbm", "support_vector_machine"):
        artifact = joblib.load(EXPERIMENT_DIR / "models" / f"{name}.joblib")
        scores = positive_probability(artifact["model"], common_x)
        item = compute_metrics(common_y, scores, artifact["high_risk_threshold"])
        item.update({"model": name, "evaluation_subset": "quantum test subset", "evaluation_rows": len(common_y)})
        common.append(item)
    for item in quantum_results:
        item["evaluation_subset"] = "quantum test subset"
    save_comparison(common + quantum_results, EXPERIMENT_DIR / "reports", basename="common_subset_comparison")

    registry_path = EXPERIMENT_DIR / "models" / "model_registry.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    classical_metrics = classical["metrics"] or [
        json.loads((EXPERIMENT_DIR / "reports" / f"{name}_metrics.json").read_text(encoding="utf-8"))
        for name in ("logistic_regression", "random_forest", "xgboost", "lightgbm", "support_vector_machine")
    ]
    for item in classical_metrics:
        item["evaluation_subset"] = "balanced stratified random test set"
        item["evaluation_rows"] = int(len(y_test))
    quantum_model_names = [
        "quantum_support_vector_machine",
        "variational_quantum_classifier",
        "quantum_neural_network",
    ]
    registry.update({"version": VERSION, "dataset_rows": 18000, "dataset_path": str(dataset_path.relative_to(EXPERIMENT_DIR)), "split_method": details["split_method"], "split_rows": {k: len(split[k]) for k in split.files}, "split_class_counts": split_counts, "quantum_training_sample_cap": 32, "quantum_evaluation_rows": len(y_test), "quantum_variational_epochs": 2, "quantum_models": quantum_model_names})
    registry_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    save_comparison(classical_metrics + quantum_results, EXPERIMENT_DIR / "reports")
    (EXPERIMENT_DIR / "training_summary.json").write_text(
        json.dumps({"version": VERSION, "dataset": details, "classical_model_count": len(classical_metrics), "quantum_model_count": len(quantum_results), "elapsed_seconds": time.perf_counter() - started}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"version": VERSION, "dataset": details, "classical_metrics": classical_metrics, "quantum_metrics": quantum_results, "elapsed_seconds": time.perf_counter() - started}, indent=2))


if __name__ == "__main__":
    main()
