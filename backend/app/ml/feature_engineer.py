"""Module 3: Leakage-safe scikit-learn ColumnTransformer & feature engineering builder."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    PolynomialFeatures,
    RobustScaler,
    StandardScaler,
)

from app.core.config import HIGH_CARDINALITY_THRESHOLD
from app.ml.profiler import _is_likely_datetime, coerce_numeric_strings


class DateFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extract calendar parts from datetime-like columns inside a sklearn Pipeline."""

    def __init__(self, columns: list[str] | None = None):
        self.columns = columns or []
        self.feature_names_out_: list[str] = []

    def fit(self, X: pd.DataFrame, y: Any = None):
        cols = list(X.columns) if hasattr(X, "columns") else self.columns
        self.feature_names_out_ = []
        for col in cols:
            for suffix in ("year", "month", "day", "dayofweek"):
                self.feature_names_out_.append(f"{col}__{suffix}")
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        df = pd.DataFrame(X)
        parts: list[np.ndarray] = []
        for idx in range(df.shape[1]):
            dt = pd.to_datetime(df.iloc[:, idx], errors="coerce")
            parts.extend([
                dt.dt.year.to_numpy(dtype=float),
                dt.dt.month.to_numpy(dtype=float),
                dt.dt.day.to_numpy(dtype=float),
                dt.dt.dayofweek.to_numpy(dtype=float),
            ])
        return np.column_stack(parts) if parts else np.empty((len(df), 0))

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.array(self.feature_names_out_, dtype=object)


class IQROutlierClipper(BaseEstimator, TransformerMixin):
    """Clip continuous numeric features to IQR bounds learned strictly on training data."""

    def __init__(self, factor: float = 1.5, min_unique: int = 11):
        self.factor = factor
        self.min_unique = min_unique
        self.lower_bounds_: np.ndarray | None = None
        self.upper_bounds_: np.ndarray | None = None

    def fit(self, X, y: Any = None):
        arr = np.asarray(X, dtype=float)
        n_cols = arr.shape[1]
        lower = np.full(n_cols, -np.inf, dtype=float)
        upper = np.full(n_cols, np.inf, dtype=float)
        for j in range(n_cols):
            col = arr[:, j]
            valid = col[~np.isnan(col)]
            if len(valid) < 10 or len(np.unique(valid)) < self.min_unique:
                continue
            q1, q3 = np.percentile(valid, [25.0, 75.0])
            iqr = q3 - q1
            if iqr > 0:
                lower[j] = q1 - self.factor * iqr
                upper[j] = q3 + self.factor * iqr
        self.lower_bounds_ = lower
        self.upper_bounds_ = upper
        return self

    def transform(self, X) -> np.ndarray:
        arr = np.asarray(X, dtype=float).copy()
        if self.lower_bounds_ is not None and self.upper_bounds_ is not None:
            arr = np.clip(arr, self.lower_bounds_, self.upper_bounds_)
        return arr

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        n = len(self.lower_bounds_) if self.lower_bounds_ is not None else 0
        return np.array([f"x{i}" for i in range(n)], dtype=object)


def split_feature_types(X: pd.DataFrame) -> dict[str, list[str]]:
    """Classify feature columns into numeric, low-card categorical, high-card categorical, and datetime."""
    X_clean, _ = coerce_numeric_strings(X)
    numeric_cols: list[str] = []
    low_cat_cols: list[str] = []
    high_cat_cols: list[str] = []
    datetime_cols: list[str] = []

    for col in X_clean.columns:
        s = X_clean[col]
        if _is_likely_datetime(col, s):
            datetime_cols.append(col)
        elif pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            numeric_cols.append(col)
        else:
            n_unique = s.dropna().nunique()
            if n_unique > HIGH_CARDINALITY_THRESHOLD:
                high_cat_cols.append(col)
            else:
                low_cat_cols.append(col)

    return {
        "numeric": numeric_cols,
        "low_categorical": low_cat_cols,
        "high_categorical": high_cat_cols,
        "datetime": datetime_cols,
    }


def _select_scaler(X: pd.DataFrame, numeric_cols: list[str], scaler_type: str):
    if scaler_type == "standard":
        return StandardScaler()
    if scaler_type == "robust":
        return RobustScaler()
    if scaler_type == "minmax":
        return MinMaxScaler()
    # Auto: choose RobustScaler if strong skewness is present
    if numeric_cols:
        skews = X[numeric_cols].skew(numeric_only=True).abs()
        if (skews > 2.0).any():
            return RobustScaler()
    return StandardScaler()


def build_preprocessor(
    X_train: pd.DataFrame,
    requires_scaling: bool = True,
    use_polynomial: bool = False,
    scaler_type: str = "auto",
    clip_outliers: bool = True,
) -> tuple[Pipeline, dict[str, list[str]]]:
    """
    Build a leakage-safe preprocessing Pipeline (ColumnTransformer + VarianceThreshold)
    using column metadata discovered strictly from X_train.
    """
    col_groups = split_feature_types(X_train)
    transformers = []

    if col_groups["numeric"]:
        num_steps: list[tuple[str, Any]] = [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ]
        if clip_outliers:
            num_steps.append(("iqr_clip", IQROutlierClipper()))
        if use_polynomial and len(col_groups["numeric"]) <= 12:
            num_steps.append(("poly", PolynomialFeatures(degree=2, include_bias=False)))
        if requires_scaling:
            num_steps.append(("scaler", _select_scaler(X_train, col_groups["numeric"], scaler_type)))
        transformers.append(("num", Pipeline(num_steps), col_groups["numeric"]))

    if col_groups["low_categorical"]:
        low_cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("cat_low", low_cat_pipe, col_groups["low_categorical"]))

    if col_groups["high_categorical"]:
        high_cat_steps: list[tuple[str, Any]] = [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ]
        if requires_scaling:
            high_cat_steps.append(("scaler", StandardScaler()))
        transformers.append(("cat_high", Pipeline(high_cat_steps), col_groups["high_categorical"]))

    if col_groups["datetime"]:
        dt_steps: list[tuple[str, Any]] = [
            ("date_extract", DateFeatureExtractor(col_groups["datetime"])),
            ("imputer", SimpleImputer(strategy="median")),
        ]
        if requires_scaling:
            dt_steps.append(("scaler", StandardScaler()))
        transformers.append(("dt", Pipeline(dt_steps), col_groups["datetime"]))

    col_transformer = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )

    preprocessor = Pipeline([
        ("col_transformer", col_transformer),
        ("var_filter", VarianceThreshold(threshold=0.0)),
    ])
    return preprocessor, col_groups
