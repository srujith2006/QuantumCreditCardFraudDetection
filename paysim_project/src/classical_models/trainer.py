from __future__ import annotations

import json
import gc
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src.classical_models.pipeline import make_preprocessor, positive_probability
from src.data_processing.paysim import analyze_dataset, chronological_split
from src.feature_engineering.evaluation.metrics import choose_validation_thresholds, save_comparison, save_evaluation
from src.feature_engineering.historical import HistoryConfig, training_features


def _stratified_indices(y, limit: int, seed: int):
    if len(y) <= limit:
        return np.arange(len(y))
    rng = np.random.default_rng(seed)
    selected = []
    labels = np.asarray(y)
    for label in np.unique(labels):
        indexes = np.flatnonzero(labels == label)
        amount = max(1, round(limit * len(indexes) / len(labels)))
        selected.extend(rng.choice(indexes, size=min(amount, len(indexes)), replace=False))
    selected = np.sort(np.asarray(selected, dtype=int)[:limit])
    return selected


def train_classical_models(
    transactions,
    project_dir: str | Path,
    *,
    history_window: int | None = None,
    seed: int = 42,
    svm_max_rows: int = 8_000,
    split_indices: dict[str, np.ndarray] | None = None,
) -> dict:
    project_dir = Path(project_dir)
    models_dir, reports_dir, processed_dir = (
        project_dir / "models",
        project_dir / "reports",
        project_dir / "data" / "processed",
    )
    for directory in (models_dir, reports_dir, processed_dir):
        directory.mkdir(parents=True, exist_ok=True)

    transactions = transactions.reset_index(drop=True)
    dataset_summary = analyze_dataset(transactions)
    (reports_dir / "dataset_summary.json").write_text(json.dumps(dataset_summary, indent=2), encoding="utf-8")
    transactions.to_parquet(processed_dir / "paysim_validated.parquet", index=False)
    features = training_features(transactions, HistoryConfig(history_window))
    features.to_parquet(processed_dir / "paysim_historical_features.parquet", index=False)
    feature_columns = list(features.columns)
    y = transactions["isFraud"].astype("int8").reset_index(drop=True)
    train_idx, validation_idx, test_idx = (
        (split_indices["train"], split_indices["validation"], split_indices["test"])
        if split_indices is not None
        else chronological_split(transactions)
    )
    train_idx = np.asarray(train_idx, dtype=int)
    validation_idx = np.asarray(validation_idx, dtype=int)
    test_idx = np.asarray(test_idx, dtype=int)
    if y.loc[train_idx].nunique() < 2:
        raise ValueError("Training split must contain both fraud and legitimate examples")
    if y.loc[validation_idx].nunique() < 2 or y.loc[test_idx].nunique() < 2:
        raise ValueError("Validation and test periods must each contain both classes for meaningful evaluation")

    preprocessor = make_preprocessor()
    preprocessing_started = time.perf_counter()
    preprocessor.fit(features.iloc[train_idx])
    preprocessing_fit_seconds = time.perf_counter() - preprocessing_started
    y_train, y_validation, y_test = y.iloc[train_idx], y.iloc[validation_idx], y.iloc[test_idx]
    del transactions, y
    gc.collect()
    joblib.dump(preprocessor, models_dir / "preprocessor.joblib")
    np.savez_compressed(
        processed_dir / "split_indices.npz",
        train=np.asarray(train_idx),
        validation=np.asarray(validation_idx),
        test=np.asarray(test_idx),
    )
    ratio = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    specs = {
        "logistic_regression": LogisticRegression(
            class_weight="balanced", max_iter=100, tol=1e-3, solver="liblinear", random_state=seed
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=120,
            max_depth=16,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=2,
            random_state=seed,
        ),
        "xgboost": XGBClassifier(
            n_estimators=220,
            max_depth=7,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=ratio,
            tree_method="hist",
            max_bin=128,
            eval_metric="logloss",
            n_jobs=4,
            random_state=seed,
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=220,
            learning_rate=0.08,
            class_weight="balanced",
            n_jobs=4,
            random_state=seed,
            verbosity=-1,
        ),
        "support_vector_machine": SVC(
            C=1.0, kernel="rbf", probability=True, class_weight="balanced", random_state=seed
        ),
    }

    tuning_candidates = {
        "logistic_regression": [{"C": c, "class_weight": w} for c in (0.5, 1.0, 2.0) for w in (None, "balanced")],
        "random_forest": [{"max_depth": d, "class_weight": w} for d in (12, 16) for w in (None, "balanced_subsample")],
        "xgboost": [{"max_depth": d, "n_estimators": n, "scale_pos_weight": w} for d in (5, 7) for n in (160, 220) for w in (1.0, ratio)],
        "lightgbm": [{"num_leaves": k, "class_weight": w} for k in (15, 31) for w in (None, "balanced")],
        "support_vector_machine": [{"C": c, "class_weight": w} for c in (0.5, 1.0, 2.0) for w in (None, "balanced")],
    }
    results = []
    for name, base_model in specs.items():
        sampled_training_rows = None
        if name == "support_vector_machine":
            fit_indices = _stratified_indices(y_train, svm_max_rows, seed)
            fit_x = preprocessor.transform(features.iloc[train_idx[fit_indices]])
            fit_y = y_train.iloc[fit_indices]
            sampled_training_rows = int(len(fit_indices))
        else:
            fit_x = preprocessor.transform(features.iloc[train_idx])
            fit_y = y_train
        x_validation = preprocessor.transform(features.iloc[validation_idx])
        print(f"Tuning {name} over {len(tuning_candidates[name])} validation configurations", flush=True)
        candidates, model, best_parameters = [], None, None
        best_validation_pr_auc, training_seconds = -1.0, 0.0
        for parameters in tuning_candidates[name]:
            candidate = clone(base_model).set_params(**parameters)
            started = time.perf_counter()
            candidate.fit(fit_x, fit_y)
            fit_seconds = time.perf_counter() - started
            training_seconds += fit_seconds
            scores = positive_probability(candidate, x_validation)
            validation_pr_auc = float(average_precision_score(y_validation, scores))
            candidates.append({"parameters": parameters, "validation_pr_auc": validation_pr_auc, "fit_seconds": fit_seconds})
            if validation_pr_auc > best_validation_pr_auc:
                model, best_parameters, best_validation_pr_auc = candidate, parameters, validation_pr_auc
            del scores
            gc.collect()
        print(f"Selected {name} validation PR-AUC {best_validation_pr_auc:.5f}: {best_parameters}", flush=True)
        del fit_x
        gc.collect()

        started = time.perf_counter()
        if model is None:
            raise RuntimeError(f"No model configuration was selected for {name}")
        validation_scores = positive_probability(model, x_validation)
        validation_seconds = time.perf_counter() - started
        del x_validation
        medium_threshold, high_threshold = choose_validation_thresholds(y_validation, validation_scores)
        started = time.perf_counter()
        x_test = preprocessor.transform(features.iloc[test_idx])
        test_scores = positive_probability(model, x_test)
        inference_seconds = time.perf_counter() - started
        del x_test
        gc.collect()
        metrics = save_evaluation(name, y_test, test_scores, high_threshold, reports_dir)
        test_predictions = (test_scores >= high_threshold).astype(int)
        pd.DataFrame(
            {
                "source_index": np.asarray(test_idx),
                "isFraud": y_test.to_numpy(),
                "predicted_fraud": test_predictions,
                "fraud_probability": test_scores,
            }
        ).to_csv(reports_dir / f"{name}_test_predictions.csv", index=False)
        metrics.update(
            {
                "training_seconds": training_seconds,
                "inference_seconds": inference_seconds,
                "validation_inference_seconds": validation_seconds,
                "preprocessing_fit_seconds": preprocessing_fit_seconds,
                "training_rows": int(len(fit_y)),
                "sampled_training_rows": sampled_training_rows,
                "selected_parameters": best_parameters,
                "validation_pr_auc": best_validation_pr_auc,
                "tuning_candidates": candidates,
                "class_weight_comparison": {
                    "weighted_best_validation_pr_auc": max(
                        (
                            item["validation_pr_auc"] for item in candidates
                            if item["parameters"].get("class_weight") is not None
                            or float(item["parameters"].get("scale_pos_weight", 1.0)) > 1.0
                        ),
                        default=None,
                    ),
                    "unweighted_best_validation_pr_auc": max(
                        (
                            item["validation_pr_auc"] for item in candidates
                            if item["parameters"].get("class_weight") is None
                            and float(item["parameters"].get("scale_pos_weight", 1.0)) == 1.0
                        ),
                        default=None,
                    ),
                },
            }
        )
        n_iter = getattr(model, "n_iter_", None)
        if n_iter is not None:
            metrics["iterations"] = int(np.max(n_iter))
        (reports_dir / f"{name}_metrics.json").write_text(
            json.dumps(metrics, indent=2), encoding="utf-8"
        )
        results.append(metrics)
        del validation_scores
        joblib.dump(
            {
                "model": model,
                "preprocessor": preprocessor,
                "feature_columns": feature_columns,
                "history_window": history_window,
                "medium_risk_threshold": medium_threshold,
                "high_risk_threshold": high_threshold,
            },
            models_dir / f"{name}.joblib",
        )
        importances = getattr(model, "feature_importances_", None)
        if importances is not None:
            names = preprocessor.get_feature_names_out()
            importance_frame = sorted(zip(names, importances), key=lambda item: item[1], reverse=True)
            with (reports_dir / f"{name}_feature_importance.csv").open("w", encoding="utf-8", newline="") as stream:
                stream.write("feature,importance\n")
                for feature, importance in importance_frame:
                    stream.write(f"{feature},{float(importance)}\n")

    save_comparison(results, reports_dir)
    (models_dir / "model_registry.json").write_text(
        json.dumps(
            {
                "dataset": "PaySim",
                "target": "isFraud",
                "feature_columns": feature_columns,
                "history_window_steps": history_window,
                "chronological_split": {
                    "train_fraction": 0.70,
                    "validation_fraction": 0.15,
                    "test_fraction": 0.15,
                },
                "risk_threshold_source": "validation precision-recall curves",
                "classical_models": list(specs),
                "quantum_models": [],
                "training_seed": seed,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"dataset_summary": dataset_summary, "metrics": results}
