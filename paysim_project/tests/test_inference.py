import pandas as pd
import joblib
import pytest
from sklearn.ensemble import RandomForestClassifier

from src.classical_models.pipeline import make_preprocessor
from src.feature_engineering.historical import training_features
from src.inference.engine import FraudPredictionEngine


def test_model_name_cannot_escape_model_directory(tmp_path):
    with pytest.raises(ValueError, match="Unknown model"):
        FraudPredictionEngine(tmp_path).load_model("..\\..\\fraudTrain")


def test_model_loading_and_batch_inference_update_sender_history(transactions, tmp_path):
    features = training_features(transactions)
    preprocessor = make_preprocessor()
    transformed = preprocessor.fit_transform(features)
    model = RandomForestClassifier(n_estimators=5, random_state=4).fit(
        transformed, transactions["isFraud"]
    )
    joblib.dump(
        {
            "model": model,
            "preprocessor": preprocessor,
            "history_window": 720,
            "medium_risk_threshold": 0.2,
            "high_risk_threshold": 0.5,
        },
        tmp_path / "random_forest.joblib",
    )
    new = transactions.iloc[[1, 2]].drop(columns=["isFraud", "isFlaggedFraud"]).copy()
    new["step"] = [5, 6]
    new["nameOrig"] = "A"
    engine = FraudPredictionEngine(tmp_path)

    predictions = engine.predict(new, transactions.iloc[[1]])

    assert predictions["historical_transaction_count"].tolist() == [1, 2]
    assert predictions["predicted_fraud"].isin([0, 1]).all()
    assert predictions["fraud_probability"].between(0, 1).all()
    assert "isFraud" not in predictions.columns

    combined = pd.concat(
        [
            new.iloc[[0]].assign(step=7, record_role="predict"),
            transactions.iloc[[1]]
            .drop(columns=["isFraud", "isFlaggedFraud"])
            .assign(step=7, record_role="historical"),
        ],
        ignore_index=True,
    )
    combined_predictions = engine.predict_combined(combined)
    assert combined_predictions["historical_transaction_count"].tolist() == [0]

