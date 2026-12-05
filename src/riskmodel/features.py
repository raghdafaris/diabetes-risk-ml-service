"""Feature definitions and preprocessing shared by training and serving.

Keeping one source of truth for feature names, order and preprocessing
avoids training/serving skew: the API builds its input in exactly the order
the model was trained on.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES: list[str] = [
    "pregnancies",
    "glucose",
    "blood_pressure",
    "skin_thickness",
    "insulin",
    "bmi",
    "diabetes_pedigree",
    "age",
]
TARGET = "diabetes"

# In this dataset a value of 0 is physiologically impossible for these
# measurements; it means "not recorded", so it is treated as missing.
ZERO_MEANS_MISSING: list[str] = ["glucose", "blood_pressure", "skin_thickness", "insulin", "bmi"]


class ZeroAsMissing(BaseEstimator, TransformerMixin):
    """Replace 0 with NaN in the given columns (by position in FEATURES)."""

    def __init__(self, columns: list[str] | None = None):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.array(X, dtype=float, copy=True)
        cols = self.columns if self.columns is not None else ZERO_MEANS_MISSING
        for name in cols:
            j = FEATURES.index(name)
            X[X[:, j] == 0, j] = np.nan
        return X


def preprocessing_steps() -> list[tuple[str, object]]:
    return [
        ("zero_as_missing", ZeroAsMissing()),
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ]


def make_pipeline(estimator) -> Pipeline:
    return Pipeline(preprocessing_steps() + [("model", estimator)])


def load_dataset(path) -> tuple[pd.DataFrame, np.ndarray]:
    """Load the Pima CSV (no header, label in the last column)."""
    df = pd.read_csv(path, header=None, names=FEATURES + [TARGET], skipinitialspace=True)
    y = (df[TARGET].astype(str).str.strip() == "positive").astype(int).to_numpy()
    return df[FEATURES].astype(float), y
