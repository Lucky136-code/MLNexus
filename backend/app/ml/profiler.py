"""Module 1: Dataset loading, validation, profiling, leakage detection, and 0-100 quality scoring."""

import io
import re
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from app.core.config import HIGH_CARDINALITY_THRESHOLD, MIN_DATASET_COLS, MIN_DATASET_ROWS
from app.core.exceptions import DatasetValidationError

DIRTY_MISSING_TOKENS = {"", "na", "n/a", "null", "none", "nan", "?", "-", "--", "unknown", "missing"}
ID_NAME_KEYWORDS = {"id", "uuid", "guid", "identifier", "index", "row_id", "user_id", "customer_id", "hash"}
DATE_NAME_KEYWORDS = {"date", "time", "timestamp", "dt", "created", "updated", "dob"}
COMMON_TARGET_NAMES = (
    "target", "class", "label", "y", "outcome", "survived", "purchased",
    "churn", "fraud", "diagnosis", "species", "price", "salary", "revenue", "score", "value",
)


def _to_native(val: Any) -> Any:
    """Convert numpy/pandas scalars to JSON-safe Python primitives."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating,)):
        return None if np.isnan(val) or np.isinf(val) else float(val)
    if isinstance(val, (np.bool_,)):
        return bool(val)
    if isinstance(val, (pd.Timestamp,)):
        return val.isoformat()
    return val


def load_dataframe(source: bytes | str | Path, filename: str = "") -> pd.DataFrame:
    """Load CSV, TSV, or Excel files robustly with multi-encoding and delimiter fallback."""
    name = (filename or str(source)).lower()
    if isinstance(source, (str, Path)):
        raw_bytes = Path(source).read_bytes()
    else:
        raw_bytes = source

    if not raw_bytes:
        raise DatasetValidationError("Uploaded file is empty (0 bytes).")

    df: Optional[pd.DataFrame] = None
    last_error: Optional[Exception] = None

    if name.endswith((".xlsx", ".xls")):
        try:
            df = pd.read_excel(io.BytesIO(raw_bytes))
        except Exception as exc:
            raise DatasetValidationError(f"Could not read Excel file: {exc}") from exc
    else:
        encodings = ["utf-8-sig", "utf-8", "latin1", "cp1252"]
        delimiters = ["\t" if name.endswith(".tsv") else ",", ",", "\t", ";", "|"]
        for enc in encodings:
            for sep in delimiters:
                try:
                    candidate = pd.read_csv(io.BytesIO(raw_bytes), sep=sep, encoding=enc)
                    if candidate.shape[1] > 1 or sep == delimiters[-1]:
                        df = candidate
                        break
                except Exception as exc:
                    last_error = exc
            if df is not None:
                break

        if df is None:
            for enc in encodings:
                try:
                    df = pd.read_csv(io.BytesIO(raw_bytes), sep=None, engine="python", encoding=enc)
                    break
                except Exception as exc:
                    last_error = exc

    if df is None or df.empty:
        raise DatasetValidationError(f"Could not parse dataset: {last_error or 'no valid rows found'}")

    df = df.dropna(how="all").copy()
    df.columns = [str(c).strip() for c in df.columns]

    # Normalize common dirty missing tokens in object columns
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].apply(
            lambda v: np.nan if isinstance(v, str) and v.strip().lower() in DIRTY_MISSING_TOKENS else (v.strip() if isinstance(v, str) else v)
        )

    if df.shape[0] < MIN_DATASET_ROWS:
        raise DatasetValidationError(
            f"Dataset has {df.shape[0]} row(s); at least {MIN_DATASET_ROWS} rows are required."
        )
    if df.shape[1] < MIN_DATASET_COLS:
        raise DatasetValidationError(
            f"Dataset has {df.shape[1]} column(s); at least {MIN_DATASET_COLS} columns are required."
        )

    return df


def coerce_numeric_strings(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Coerce object columns containing formatted numbers (e.g. '$1,200.50') to numeric."""
    out = df.copy()
    coerced_cols: list[str] = []
    for col in out.select_dtypes(include=["object", "string"]).columns:
        non_null = out[col].dropna().astype(str)
        if non_null.empty:
            continue
        cleaned = non_null.str.replace(r"[,$€£%\s]", "", regex=True)
        parsed = pd.to_numeric(cleaned, errors="coerce")
        success_ratio = parsed.notna().mean()
        if success_ratio >= 0.85:
            full_cleaned = out[col].astype(str).str.replace(r"[,$€£%\s]", "", regex=True)
            out[col] = pd.to_numeric(full_cleaned.where(out[col].notna(), np.nan), errors="coerce")
            coerced_cols.append(col)
    return out, coerced_cols


def _is_likely_id(col_name: str, series: pd.Series) -> bool:
    col_lower = col_name.lower().strip()
    non_null = series.dropna()
    if non_null.empty:
        return False
    n_unique = non_null.nunique()
    n_total = len(non_null)
    if col_lower in ID_NAME_KEYWORDS:
        return True
    if n_total >= 20 and n_unique == n_total:
        if any(tok in col_lower for tok in ("id", "uuid", "code", "key", "hash", "serial")):
            if series.dtype == object or pd.api.types.is_integer_dtype(series):
                return True
    return False


def _is_likely_datetime(col_name: str, series: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    non_null = series.dropna()
    if non_null.empty or pd.api.types.is_numeric_dtype(series):
        return False
    col_lower = col_name.lower().strip()
    looks_like_date_col = any(k in col_lower for k in DATE_NAME_KEYWORDS)
    sample = non_null.astype(str).iloc[:50]
    if not looks_like_date_col:
        # Check regex pattern like YYYY-MM-DD or MM/DD/YYYY
        date_like_ratio = sample.str.match(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}|^\d{1,2}[-/]\d{1,2}[-/]\d{2,4}").mean()
        if date_like_ratio < 0.8:
            return False
    try:
        parsed = pd.to_datetime(sample, errors="coerce")
        return float(parsed.notna().mean()) >= 0.85
    except Exception:
        return False


def _detect_target_candidate(df: pd.DataFrame, id_cols: list[str], const_cols: list[str]) -> Optional[str]:
    eligible = [c for c in df.columns if c not in id_cols and c not in const_cols]
    if not eligible:
        return None
    for c in eligible:
        if c.lower().strip() in COMMON_TARGET_NAMES:
            return c
    return eligible[-1]


def profile_dataset(df: pd.DataFrame, target_col: Optional[str] = None) -> dict[str, Any]:
    """Generate comprehensive profiling stats, leakage/imbalance diagnostics, and 0-100 quality score."""
    working_df, _ = coerce_numeric_strings(df)
    n_rows, n_cols = working_df.shape

    duplicate_rows = int(working_df.duplicated().sum())
    duplicate_pct = round(100.0 * duplicate_rows / max(1, n_rows), 2)

    column_profiles: list[dict[str, Any]] = []
    constant_cols: list[str] = []
    id_cols: list[str] = []
    datetime_cols: list[str] = []
    high_card_cols: list[str] = []

    total_outliers = 0
    total_numeric_cells = 0

    for col in working_df.columns:
        s = working_df[col]
        missing_count = int(s.isna().sum())
        missing_pct = round(100.0 * missing_count / max(1, n_rows), 2)
        non_null = s.dropna()
        unique_count = int(non_null.nunique())
        card_ratio = round(unique_count / max(1, len(non_null)), 4)

        flags: list[str] = []
        outlier_count = 0
        outlier_pct = 0.0
        skewness: Optional[float] = None

        if unique_count <= 1:
            inferred_type = "constant"
            constant_cols.append(col)
            flags.append("constant_column")
        elif _is_likely_id(col, s):
            inferred_type = "id"
            id_cols.append(col)
            flags.append("likely_identifier")
        elif _is_likely_datetime(col, s):
            inferred_type = "datetime"
            datetime_cols.append(col)
        elif pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            inferred_type = "numeric"
            if len(non_null) >= 8 and unique_count > 5:
                q1 = float(non_null.quantile(0.25))
                q3 = float(non_null.quantile(0.75))
                iqr = q3 - q1
                if iqr > 0:
                    outliers = ((non_null < q1 - 1.5 * iqr) | (non_null > q3 + 1.5 * iqr)).sum()
                    outlier_count = int(outliers)
                    outlier_pct = round(100.0 * outlier_count / max(1, len(non_null)), 2)
                    total_outliers += outlier_count
                total_numeric_cells += len(non_null)
                skew_val = _to_native(non_null.skew())
                skewness = round(skew_val, 3) if skew_val is not None else None
                if skewness is not None and abs(skewness) > 1.5:
                    flags.append("high_skew")
        else:
            avg_len = float(non_null.astype(str).str.len().mean()) if not non_null.empty else 0.0
            if avg_len > 60 and card_ratio > 0.5:
                inferred_type = "text"
                flags.append("free_text")
            else:
                inferred_type = "categorical"
                if unique_count > HIGH_CARDINALITY_THRESHOLD:
                    high_card_cols.append(col)
                    flags.append("high_cardinality")

        if missing_pct > 25.0:
            flags.append("high_missing")

        samples = [_to_native(v) for v in non_null.iloc[:3].tolist()]
        column_profiles.append({
            "name": col,
            "inferred_type": inferred_type,
            "pandas_dtype": str(df[col].dtype),
            "missing_count": missing_count,
            "missing_pct": missing_pct,
            "unique_count": unique_count,
            "cardinality_ratio": card_ratio,
            "outlier_count": outlier_count,
            "outlier_pct": outlier_pct,
            "skewness": skewness,
            "sample_values": samples,
            "flags": flags,
        })

    overall_missing_pct = round(100.0 * float(working_df.isna().sum().sum()) / max(1, n_rows * n_cols), 2)
    overall_outlier_pct = round(100.0 * total_outliers / max(1, total_numeric_cells), 2) if total_numeric_cells else 0.0

    rec_target = target_col if target_col in working_df.columns else _detect_target_candidate(working_df, id_cols, constant_cols)
    leakage_warnings: list[str] = []
    imbalance_warning: Optional[str] = None
    rec_task = "clustering"

    if rec_target is not None:
        t_series = working_df[rec_target].dropna()
        t_unique = t_series.nunique()
        if pd.api.types.is_numeric_dtype(t_series) and t_unique > 20:
            rec_task = "regression"
        elif t_unique == 2:
            rec_task = "binary_classification"
        elif 2 < t_unique <= 50:
            rec_task = "multiclass_classification"
        else:
            rec_task = "regression" if pd.api.types.is_numeric_dtype(t_series) else "multiclass_classification"

        if "classification" in rec_task and t_unique >= 2:
            counts = t_series.value_counts(normalize=True)
            min_ratio = float(counts.min())
            if min_ratio < 0.15:
                imbalance_warning = (
                    f"Severe class imbalance in '{rec_target}': smallest class is {min_ratio*100:.1f}% of rows."
                )
            elif min_ratio < 0.30:
                imbalance_warning = (
                    f"Moderate class imbalance in '{rec_target}': smallest class is {min_ratio*100:.1f}% of rows."
                )

        # Leakage heuristic
        for col in working_df.columns:
            if col == rec_target or col in id_cols:
                continue
            if pd.api.types.is_numeric_dtype(working_df[col]) and pd.api.types.is_numeric_dtype(working_df[rec_target]):
                valid = working_df[[col, rec_target]].dropna()
                if len(valid) > 10 and valid[col].nunique() > 1 and valid[rec_target].nunique() > 1:
                    corr = abs(float(valid[col].corr(valid[rec_target])))
                    if corr >= 0.98:
                        leakage_warnings.append(
                            f"Column '{col}' has {corr:.3f} correlation with target '{rec_target}' (possible leakage)."
                        )
            elif working_df[col].astype(str).equals(working_df[rec_target].astype(str)):
                leakage_warnings.append(f"Column '{col}' is identical to target '{rec_target}' (direct leakage).")

    # Quality Score (0-100)
    score = 100.0
    score -= min(35.0, overall_missing_pct * 0.8)
    score -= min(15.0, duplicate_pct * 1.2)
    score -= min(15.0, len(constant_cols) * 5.0)
    score -= min(15.0, overall_outlier_pct * 0.8)
    score -= min(10.0, len(leakage_warnings) * 5.0)
    if imbalance_warning and "Severe" in imbalance_warning:
        score -= 10.0
    elif imbalance_warning:
        score -= 5.0
    quality_score = round(max(0.0, min(100.0, score)), 1)

    grade = (
        "Excellent" if quality_score >= 85
        else "Good" if quality_score >= 70
        else "Needs Improvement" if quality_score >= 50
        else "Poor"
    )

    # Numeric correlation matrix (top 15 numeric columns)
    num_cols = [p["name"] for p in column_profiles if p["inferred_type"] == "numeric"][:15]
    corr_matrix: dict[str, Any] = {}
    if len(num_cols) >= 2:
        corr_df = working_df[num_cols].corr().round(3).fillna(0.0)
        corr_matrix = {
            "columns": list(corr_df.columns),
            "values": corr_df.values.tolist(),
        }

    return {
        "columns": column_profiles,
        "quality_report": {
            "score": quality_score,
            "grade": grade,
            "missing_pct": overall_missing_pct,
            "duplicate_rows": duplicate_rows,
            "duplicate_pct": duplicate_pct,
            "outlier_pct": overall_outlier_pct,
            "constant_columns": constant_cols,
            "id_columns": id_cols,
            "datetime_columns": datetime_cols,
            "high_cardinality_columns": high_card_cols,
            "leakage_warnings": leakage_warnings,
            "imbalance_warning": imbalance_warning,
            "recommended_task": rec_task,
            "recommended_target": rec_target,
        },
        "correlations": corr_matrix,
        "suggested_cleaning": {
            "drop_duplicates": duplicate_rows > 0,
            "drop_constant_columns": len(constant_cols) > 0,
            "drop_columns": id_cols,
            "coerce_numeric_strings": True,
            "outlier_strategy": "clip_iqr" if overall_outlier_pct > 2.0 else "none",
            "impute_strategy": "none",
        },
    }
