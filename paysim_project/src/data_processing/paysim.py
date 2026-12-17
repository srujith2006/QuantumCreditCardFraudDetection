from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = {
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
    "isFlaggedFraud",
}
IDENTIFIER_COLUMNS = {"nameOrig", "nameDest"}
TARGET_COLUMNS = {"isFraud", "isFlaggedFraud"}


def validate_paysim_frame(frame: pd.DataFrame, require_target: bool = True) -> pd.DataFrame:
    required = REQUIRED_COLUMNS if require_target else REQUIRED_COLUMNS - TARGET_COLUMNS
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"CSV is missing required PaySim columns: {', '.join(sorted(missing))}")
    if frame.empty:
        raise ValueError("CSV contains no transaction rows")
    result = frame.copy()
    numeric = [
        "step",
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
    ]
    for column in numeric:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    if result[["step", "amount"]].isna().any().any():
        raise ValueError("PaySim step and amount fields must be present and numeric")
    if result[["type", "nameOrig", "nameDest"]].isna().any().any():
        raise ValueError("PaySim transaction type and account identifiers must be present")
    if (result["step"] < 0).any():
        raise ValueError("PaySim step must be non-negative")
    if (result["amount"] < 0).any():
        raise ValueError("Transaction amount must be non-negative")
    if require_target:
        result["isFraud"] = pd.to_numeric(result["isFraud"], errors="coerce")
        if result["isFraud"].isna().any() or not result["isFraud"].isin([0, 1]).all():
            raise ValueError("isFraud must contain only 0 or 1")
    return result


def load_paysim(path: str | Path, require_target: bool = True) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"PaySim CSV not found at {path}. Download the Kaggle dataset "
            "(https://www.kaggle.com/datasets/ealaxi/paysim1), extract PS_*.csv, "
            "and place the CSV in data/raw/ or pass its path to train.py."
        )
    dtypes = {
        "step": "int32",
        "type": "category",
        "amount": "float32",
        "nameOrig": "string[pyarrow]",
        "oldbalanceOrg": "float32",
        "newbalanceOrig": "float32",
        "nameDest": "string[pyarrow]",
        "oldbalanceDest": "float32",
        "newbalanceDest": "float32",
        "isFraud": "int8",
        "isFlaggedFraud": "int8",
    }
    return validate_paysim_frame(pd.read_csv(path, dtype=dtypes), require_target=require_target)


def analyze_dataset(frame: pd.DataFrame) -> dict:
    validated = validate_paysim_frame(frame, require_target="isFraud" in frame.columns)
    numeric_columns = validated.select_dtypes(include="number").columns
    correlations = validated[numeric_columns].corr().fillna(0).round(6).to_dict()
    target_distribution = (
        validated["isFraud"].value_counts(dropna=False).sort_index().to_dict()
        if "isFraud" in validated
        else {}
    )
    majority_count = max(target_distribution.values(), default=0)
    minority_count = min(target_distribution.values(), default=0)
    return {
        "rows": int(len(validated)),
        "columns": list(validated.columns),
        "missing_values": {key: int(value) for key, value in validated.isna().sum().items()},
        "duplicate_rows": int(validated.duplicated().sum()),
        "fraud_distribution": {str(key): int(value) for key, value in target_distribution.items()},
        "fraud_rate": float(validated["isFraud"].mean()) if "isFraud" in validated else None,
        "class_imbalance_ratio": (
            float(majority_count / minority_count) if minority_count else None
        ),
        "transaction_type_distribution": {
            str(key): int(value) for key, value in validated["type"].value_counts(dropna=False).items()
        },
        "numeric_summary": json.loads(validated[numeric_columns].describe().to_json()),
        "numeric_correlations": correlations,
        "chronological_steps": {
            "min": int(validated["step"].min()),
            "max": int(validated["step"].max()),
            "unique": int(validated["step"].nunique()),
        },
    }


def chronological_split(
    frame: pd.DataFrame, train_fraction: float = 0.70, validation_fraction: float = 0.15
) -> tuple[pd.Index, pd.Index, pd.Index]:
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("Split fractions must be between zero and one")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("Training and validation fractions must sum to less than one")
    ordered_steps = sorted(frame["step"].dropna().unique())
    if len(ordered_steps) < 3:
        raise ValueError("At least three distinct chronological steps are required")
    train_end = max(1, int(len(ordered_steps) * train_fraction))
    validation_end = max(train_end + 1, int(len(ordered_steps) * (train_fraction + validation_fraction)))
    validation_end = min(validation_end, len(ordered_steps) - 1)
    train_steps = set(ordered_steps[:train_end])
    validation_steps = set(ordered_steps[train_end:validation_end])
    test_steps = set(ordered_steps[validation_end:])
    return (
        frame.index[frame["step"].isin(train_steps)],
        frame.index[frame["step"].isin(validation_steps)],
        frame.index[frame["step"].isin(test_steps)],
    )
