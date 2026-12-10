"""Align saved treatment-series covariates for null and feature comparisons."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from .model_spec import get_model_spec


COHORT_KEYS = ["person_id", "series_num"]
COHORT_VALUES = ["cgi_change", "age", "sex"]
COHORT_COLUMNS = [*COHORT_KEYS, *COHORT_VALUES]


def canonical_cohort(
    frame: pd.DataFrame, *, model_variant: str = "legacy", include_baseline: bool = True, extra_columns=None,
) -> pd.DataFrame:
    """Collapse validated feature/configuration repeats, never distinct series.

    A source master repeats the same clinical values for many features and
    configurations. Conflicting repeated values are an error, not an averaging
    rule. The returned rows are exactly the variables used by the shared null.
    """
    get_model_spec(model_variant=model_variant, include_baseline=include_baseline)
    additional = [*(["cgi_start"] if include_baseline else []), "ef_sf"] if model_variant == "baseline_dose" else []
    if isinstance(extra_columns, (str, bytes)):
        raise ValueError("extra_columns must be a sequence of column names")
    extras = list(extra_columns or [])
    if any(not isinstance(column, str) or not column or column != column.strip() for column in extras):
        raise ValueError("extra_columns must contain complete unpadded column names")
    if {"E", "E_x_ef_sf"}.intersection(extras):
        raise ValueError("Feature-specific values cannot be shared cohort covariates")
    cohort_values = list(dict.fromkeys([*COHORT_VALUES, *additional, *[column for column in extras if column not in COHORT_KEYS]]))
    columns = [*COHORT_KEYS, *cohort_values]
    missing = set(columns) - set(frame)
    if missing or frame.empty:
        raise ValueError(f"Empty or invalid cohort; missing columns: {sorted(missing)}")
    if frame.columns.has_duplicates:
        raise ValueError("Duplicate cohort column names")
    data = frame[columns].copy()
    for column in ("person_id", "sex"):
        values = data[column].astype("string")
        if values.isna().any() or values.str.strip().eq("").any() or not values.eq(values.str.strip()).all():
            raise ValueError(f"Incomplete or padded cohort identity/category: {column}")
        data[column] = values.astype(str)
    numeric_columns = ["series_num", "cgi_change", "age", *additional]
    for column in extras:
        if column in {*COHORT_KEYS, *numeric_columns, "sex"}:
            continue
        if pd.api.types.is_numeric_dtype(data[column]) and not pd.api.types.is_bool_dtype(data[column]):
            numeric_columns.append(column)
        else:
            if data[column].isna().any():
                raise ValueError(f"Missing categorical cohort values in {column}")
            if pd.api.types.is_bool_dtype(data[column]):
                data[column] = data[column].astype(bool)
            else:
                labels = data[column].astype("string")
                if labels.str.strip().eq("").any() or not labels.eq(labels.str.strip()).all():
                    raise ValueError(f"Incomplete or padded categorical cohort values in {column}")
                data[column] = labels.astype(str)
    for column in numeric_columns:
        if data[column].map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise ValueError(f"Boolean cohort values are invalid in {column}")
        data[column] = pd.to_numeric(data[column], errors="raise").astype(float)
        if not np.isfinite(data[column]).all():
            raise ValueError(f"Nonfinite cohort values in {column}")
    if not (data.series_num.gt(0) & data.series_num.eq(np.floor(data.series_num))).all():
        raise ValueError("Cohort series numbers must be positive integers")
    data["series_num"] = data.series_num.astype(int)
    if data.age.lt(0).any():
        raise ValueError("Cohort age must be nonnegative")
    counts = data.groupby(COHORT_KEYS, dropna=False)[cohort_values].nunique(dropna=False)
    if conflicts := counts.columns[counts.gt(1).any()].tolist():
        raise ValueError(f"Conflicting repeated series covariates across features/configurations: {conflicts}")
    return data.drop_duplicates(COHORT_KEYS).sort_values(COHORT_KEYS).reset_index(drop=True)


def cohort_sha256(frame: pd.DataFrame, *, model_variant: str = "legacy", include_baseline: bool = True, extra_columns=None) -> str:
    canonical = canonical_cohort(frame, model_variant=model_variant, include_baseline=include_baseline, extra_columns=extra_columns)
    payload = json.dumps(canonical.to_dict("records"), sort_keys=True, allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def require_same_cohort(
    expected: pd.DataFrame, actual: pd.DataFrame, *, model_variant: str = "legacy", include_baseline: bool = True, extra_columns=None,
) -> None:
    """Require identical series and model covariates, allowing CSV roundoff."""
    left = canonical_cohort(expected, model_variant=model_variant, include_baseline=include_baseline, extra_columns=extra_columns)
    right = canonical_cohort(actual, model_variant=model_variant, include_baseline=include_baseline, extra_columns=extra_columns)
    if not left[COHORT_KEYS].equals(right[COHORT_KEYS]):
        raise ValueError("Cohort mismatch: null and feature model use different treatment-series keys")
    if not left.sex.equals(right.sex):
        raise ValueError("Cohort mismatch: saved sex categories differ")
    additional = [*(["cgi_start"] if include_baseline else []), "ef_sf"] if model_variant == "baseline_dose" else []
    numeric_values = ["cgi_change", "age", *additional]
    for column in numeric_values:
        if not np.allclose(left[column], right[column], rtol=1e-12, atol=1e-12):
            raise ValueError(f"Cohort mismatch: saved {column} differs")
    for column in list(extra_columns or []):
        if column in {*COHORT_KEYS, *numeric_values, "sex"}:
            continue
        if pd.api.types.is_numeric_dtype(left[column]) and not pd.api.types.is_bool_dtype(left[column]):
            equal = np.allclose(left[column], right[column], rtol=1e-12, atol=1e-12)
        else:
            equal = left[column].equals(right[column])
        if not equal:
            raise ValueError(f"Cohort mismatch: saved {column} differs")
