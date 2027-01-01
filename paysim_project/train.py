from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from src.classical_models.trainer import train_classical_models
from src.data_processing.paysim import load_paysim

PROJECT_DIR = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(description="Train PaySim classical and quantum fraud classifiers")
    parser.add_argument("--data", type=Path, default=PROJECT_DIR / "data" / "raw" / "PS_20174392719_1491204439457_log.csv")
    parser.add_argument("--history-window", type=int, default=0, help="Past PaySim steps to retain; default 0 uses all available history")
    parser.add_argument("--skip-quantum", action="store_true", help="Train only the five classical models")
    parser.add_argument("--quantum-only", action="store_true", help="Train quantum models from previously generated classical artifacts")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--svm-max-rows", type=int, default=8000)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.quantum_only and args.skip_quantum:
        raise SystemExit("--quantum-only cannot be combined with --skip-quantum")
    if not args.data.is_file():
        raise SystemExit(
            f"PaySim dataset not found: {args.data}\n"
            "Download 'Synthetic Financial Datasets For Fraud Detection' from "
            "https://www.kaggle.com/datasets/ealaxi/paysim1, extract its PS_*.csv file, "
            "then place it at data/raw/PS_20174392719_1491204439457_log.csv or pass --data <path>."
        )
    transactions = load_paysim(args.data)
    if args.quantum_only:
        required_artifacts = [
            PROJECT_DIR / "data" / "processed" / "paysim_historical_features.parquet",
            PROJECT_DIR / "data" / "processed" / "split_indices.npz",
            PROJECT_DIR / "models" / "preprocessor.joblib",
        ]
        missing = [str(path) for path in required_artifacts if not path.is_file()]
        if missing:
            raise SystemExit(f"Run classical training first; missing artifacts: {', '.join(missing)}")
        result = {"dataset": "PaySim", "classical_training_reused": True}
    else:
        history_window = None if args.history_window == 0 else args.history_window
        result = train_classical_models(
            transactions,
            PROJECT_DIR,
            history_window=history_window,
            seed=args.seed,
            svm_max_rows=args.svm_max_rows,
        )
    if args.quantum_only or not args.skip_quantum:
        import joblib
        import numpy as np
        import pandas as pd
        from src.quantum_models.models import train_quantum_models
        from src.classical_models.pipeline import positive_probability
        from src.feature_engineering.evaluation.metrics import compute_metrics, save_comparison

        features_path = PROJECT_DIR / "data" / "processed" / "paysim_historical_features.parquet"
        features = pd.read_parquet(features_path)
        split = np.load(PROJECT_DIR / "data" / "processed" / "split_indices.npz")
        preprocessor = joblib.load(PROJECT_DIR / "models" / "preprocessor.joblib")
        registry = json.loads(
            (PROJECT_DIR / "models" / "model_registry.json").read_text(encoding="utf-8")
        )
        x_validation = preprocessor.transform(features.iloc[split["validation"]])
        y = transactions["isFraud"].astype(int)
        y_test = y.iloc[split["test"]].to_numpy()
        x_train = preprocessor.transform(features.iloc[split["train"]])
        x_test = preprocessor.transform(features.iloc[split["test"]])
        quantum_results = train_quantum_models(
            x_train,
            y.iloc[split["train"]].to_numpy(),
            x_test,
            y.iloc[split["test"]].to_numpy(),
            PROJECT_DIR / "models",
            PROJECT_DIR / "reports",
            validation_values=x_validation,
            validation_labels=y.iloc[split["validation"]].to_numpy(),
            history_window=registry.get("history_window_steps"),
            seed=args.seed,
        )
        result["quantum_metrics"] = quantum_results
        if "metrics" in result:
            classical_full_metrics = [dict(metrics) for metrics in result["metrics"]]
        else:
            classical_full_metrics = [
                json.loads((PROJECT_DIR / "reports" / f"{name}_metrics.json").read_text(encoding="utf-8"))
                for name in registry["classical_models"]
            ]
        quantum_indices = json.loads(
            (PROJECT_DIR / "reports" / "quantum_test_indices.json").read_text(encoding="utf-8")
        )
        common_x, common_y = x_test[quantum_indices], y_test[quantum_indices]
        common_results = []
        for model_name in registry["classical_models"]:
            artifact = joblib.load(PROJECT_DIR / "models" / f"{model_name}.joblib")
            started = time.perf_counter()
            scores = positive_probability(artifact["model"], common_x)
            elapsed = time.perf_counter() - started
            metrics = compute_metrics(common_y, scores, artifact["high_risk_threshold"])
            metrics.update(
                {
                    "model": model_name,
                    "training_seconds": next(
                        item["training_seconds"] for item in classical_full_metrics if item["model"] == model_name
                    ),
                    "inference_seconds": elapsed,
                    "evaluation_subset": "common quantum holdout",
                }
            )
            common_results.append(metrics)
        for metrics in quantum_results:
            metrics["evaluation_subset"] = "common quantum holdout"
            common_results.append(metrics)
        save_comparison(
            common_results,
            PROJECT_DIR / "reports",
            basename="common_quantum_sample_comparison",
        )

        for metrics in classical_full_metrics:
            metrics["evaluation_subset"] = "full chronological test period"
        full_metrics = classical_full_metrics + quantum_results
        save_comparison(full_metrics, PROJECT_DIR / "reports")
        registry_path = PROJECT_DIR / "models" / "model_registry.json"
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
        registry["quantum_models"] = [
            "quantum_support_vector_machine",
            "variational_quantum_classifier",
            "quantum_neural_network",
        ]
        registry_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
