from __future__ import annotations

import numpy as np
from scipy.sparse import spmatrix
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.feature_engineering.historical import MODEL_FEATURES

NUMERIC_FEATURES = [column for column in MODEL_FEATURES if column != "type"]


def make_preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32)),
        ]
    )
    return ColumnTransformer(
        [("numeric", numeric, NUMERIC_FEATURES), ("categorical", categorical, ["type"])],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def positive_probability(model, values: np.ndarray | spmatrix) -> np.ndarray:
    classes = list(model.classes_)
    positive_index = classes.index(1)
    return model.predict_proba(values)[:, positive_index]
