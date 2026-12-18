"""Module 2: Auditable, reversible dataset cleaning before leakage-safe ML splits."""

from typing import Any

import numpy as np
import pandas as pd

from app.ml.profiler import coerce_numeric_strings, profile_dataset
from app.schemas.dataset import CleaningActionItem, CleaningPlanRequest


def apply_cleaning_plan(
    df: pd.DataFrame,
    plan: CleaningPlanRequest,
    profile: dict[str, Any],
) -> tuple[pd.DataFrame, list[CleaningActionItem], dict[str, Any]]:
    """
    Execute user-approved deterministic cleaning actions and return an auditable changelog.
    Statistical imputation and scaling are intentionally deferred to the CV pipeline
    to guarantee zero train-test data leakage.
    """
    cleaned = df.copy()
    actions: list[CleaningActionItem] = []

    if plan.coerce_numeric_strings:
        cleaned, coerced = coerce_numeric_strings(cleaned)
        if coerced:
            actions.append(
                CleaningActionItem(
                    action="coerce_numeric_strings",
                    target=", ".join(coerced),
                    detail=f"Converted {len(coerced)} formatted string column(s) to numeric.",
                )
            )

    if plan.drop_duplicates:
        dup_count = int(cleaned.duplicated().sum())
        if dup_count > 0:
            cleaned = cleaned.drop_duplicates().reset_index(drop=True)
            actions.append(
                CleaningActionItem(
                    action="drop_duplicates",
                    target="rows",
                    detail=f"Removed {dup_count} exact duplicate row(s).",
                )
            )

    to_drop: list[str] = []
    if plan.drop_constant_columns:
        const_cols = profile.get("quality_report", {}).get("constant_columns", [])
        for col in const_cols:
            if col in cleaned.columns and col not in to_drop:
                to_drop.append(col)

    for col in plan.drop_columns:
        if col in cleaned.columns and col not in to_drop:
            to_drop.append(col)

    if to_drop:
        cleaned = cleaned.drop(columns=to_drop)
        actions.append(
            CleaningActionItem(
                action="drop_columns",
                target=", ".join(to_drop),
                detail=f"Dropped {len(to_drop)} constant/identifier/excluded column(s).",
            )
        )

    if plan.outlier_strategy == "clip_iqr":
        actions.append(
            CleaningActionItem(
                action="defer_outlier_clip_iqr",
                target="numeric columns",
                detail="Scheduled leakage-free IQR outlier clipping inside training CV pipelines (fitted on train folds only).",
            )
        )
    elif plan.outlier_strategy == "remove_iqr":
        num_cols = [
            c for c in cleaned.select_dtypes(include=[np.number]).columns
            if cleaned[c].nunique() > 10
        ]
        affected_cols: list[str] = []
        removed_rows = 0
        for col in num_cols:
            s = cleaned[col].dropna()
            if len(s) < 10:
                continue
            q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
            iqr = q3 - q1
            if iqr <= 0:
                continue
            low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            mask = (cleaned[col] < low) | (cleaned[col] > high)
            if mask.any():
                affected_cols.append(col)
                before_len = len(cleaned)
                cleaned = cleaned[~mask].reset_index(drop=True)
                removed_rows += before_len - len(cleaned)

        if affected_cols:
            actions.append(
                CleaningActionItem(
                    action="outlier_remove_iqr",
                    target=", ".join(affected_cols),
                    detail=f"Removed {removed_rows} row(s) with IQR outliers across {len(affected_cols)} column(s).",
                )
            )

    new_profile = profile_dataset(cleaned, target_col=profile.get("quality_report", {}).get("recommended_target"))
    return cleaned, actions, new_profile
