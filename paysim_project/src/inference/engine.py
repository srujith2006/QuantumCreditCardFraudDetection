from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data_processing.paysim import validate_paysim_frame
from src.feature_engineering.historical import HistoryConfig, build_historical_features

CLASSICAL_MODELS = {
    "logistic_regression",
    "random_forest",
    "xgboost",
    "lightgbm",
    "support_vector_machine",
}
QUANTUM_MODELS = {
    "quantum_support_vector_machine",
    "variational_quantum_classifier",
    "quantum_neural_network",
}


class FraudPredictionEngine:
    def __init__(self, models_dir: str | Path):
        self.models_dir = Path(models_dir)

    def load_model(self, model_name: str) -> dict:
        if model_name not in CLASSICAL_MODELS | QUANTUM_MODELS:
            raise ValueError(f"Unknown model: {model_name}")
        if model_name in QUANTUM_MODELS:
            registry_path = self.models_dir / "model_registry.json"
            history_window = (
                json.loads(registry_path.read_text(encoding="utf-8")).get("history_window_steps")
                if registry_path.is_file()
                else None
            )
        if model_name == "quantum_support_vector_machine":
            path = self.models_dir / "quantum_svm.joblib"
            if not path.is_file():
                raise FileNotFoundError(f"Trained model artifact not found: {path}")
            artifact = joblib.load(path)
            artifact["history_window"] = history_window
            return artifact
        if model_name in {"variational_quantum_classifier", "quantum_neural_network"}:
            path = self.models_dir / f"{model_name}_parameters.npz"
            if not path.is_file():
                raise FileNotFoundError(f"Trained model artifact not found: {path}")
            return {"quantum_model": True, "history_window": history_window}
        path = self.models_dir / f"{model_name}.joblib"
        if not path.is_file():
            raise FileNotFoundError(f"Trained model artifact not found: {path}")
        return joblib.load(path)

    def predict(
        self,
        new_transactions: pd.DataFrame,
        historical_transactions: pd.DataFrame | None = None,
        model_name: str = "random_forest",
    ) -> pd.DataFrame:
        new = validate_paysim_frame(new_transactions, require_target=False).drop(
            columns=["isFraud", "isFlaggedFraud"], errors="ignore"
        )
        history = (
            validate_paysim_frame(historical_transactions, require_target=False)
            .drop(columns=["isFraud", "isFlaggedFraud"], errors="ignore")
            if historical_transactions is not None and not historical_transactions.empty
            else pd.DataFrame(columns=new.columns)
        )
        combined = pd.concat([history, new], ignore_index=True)
        roles = pd.Series(["historical"] * len(history) + ["predict"] * len(new))
        return self._score(combined, roles, model_name)

    def _score(self, combined: pd.DataFrame, roles: pd.Series, model_name: str) -> pd.DataFrame:
        artifact = self.load_model(model_name)
        features = build_historical_features(
            combined, HistoryConfig(artifact.get("history_window", 720)), require_target=False
        )
        prediction_rows = np.flatnonzero(roles.to_numpy() == "predict")
        if model_name in {
            "quantum_support_vector_machine",
            "variational_quantum_classifier",
            "quantum_neural_network",
        }:
            preprocessor = joblib.load(self.models_dir / "preprocessor.joblib")
            x_predict = preprocessor.transform(features.iloc[prediction_rows])
            from src.quantum_models.models import predict_saved_quantum_model

            probabilities, medium, high = predict_saved_quantum_model(
                model_name, x_predict, self.models_dir
            )
        else:
            x_predict = artifact["preprocessor"].transform(features.iloc[prediction_rows])
            model = artifact["model"]
            classes = list(model.classes_)
            if 1 not in classes:
                raise ValueError(f"Model {model_name} was not fitted with a fraud class")
            probabilities = model.predict_proba(x_predict)[:, classes.index(1)]
            medium = float(artifact["medium_risk_threshold"])
            high = float(artifact["high_risk_threshold"])
        selected_features = features.iloc[prediction_rows].reset_index(drop=True)
        result = combined.iloc[prediction_rows].drop(
            columns=["isFraud", "isFlaggedFraud"], errors="ignore"
        ).reset_index(drop=True)
        result.insert(0, "source_row", prediction_rows)
        result["predicted_fraud"] = (probabilities >= high).astype(int)
        result["fraud_probability"] = probabilities.astype(float)
        result["risk_category"] = np.where(
            probabilities >= high, "HIGH RISK", np.where(probabilities >= medium, "MEDIUM RISK", "LOW RISK")
        )
        result["historical_transaction_count"] = selected_features["sender_previous_count"].to_numpy()
        result["sender_amount_deviation"] = selected_features["sender_amount_deviation"].to_numpy()
        result["previous_sender_receiver_interactions"] = selected_features["pair_previous_count"].to_numpy()
        result["time_since_previous_sender_transaction"] = selected_features[
            "sender_time_since_previous"
        ].to_numpy()
        result["model"] = model_name
        return result

    def predict_combined(
        self, combined_transactions: pd.DataFrame, model_name: str = "random_forest"
    ) -> pd.DataFrame:
        if "record_role" not in combined_transactions:
            raise ValueError("Combined CSV must provide record_role with 'historical' or 'predict' values")
        roles = combined_transactions["record_role"].astype(str).str.strip().str.lower()
        if not roles.isin(["historical", "predict"]).all():
            raise ValueError("record_role values must be 'historical' or 'predict'")
        content = combined_transactions.drop(columns=["record_role"]).reset_index(drop=True)
        roles = roles.reset_index(drop=True)
        if not (roles == "predict").any():
            raise ValueError("Combined CSV has no rows marked record_role='predict'")
        return self._score(content, roles, model_name)
