"""Resolve and apply global-field normalization to selected working predictors.

The source table is never changed. ``raw``/``normalized`` describe effective
field representations; ``as-is`` preserves historical prepared masters.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


NORMALIZATION_FIELDS = ("normalization_method", "normalization_column", "normed_global_field")
SOURCE_NORMALIZATION_FIELDS = ("source_normalization_method", "source_normalization_column")


def normalization_modes(mode):
    """Validate a batch mode and return its ordered single-analysis modes."""
    if mode not in ("as-is", "raw", "normalized", "both"):
        raise ValueError("global_field_normalization must be as-is, raw, normalized, or both")
    return ["raw", "normalized"] if mode == "both" else [mode]


def _text(value):
    return "" if pd.isna(value) else str(value)


def _boolean(value):
    if pd.isna(value) or str(value).lower() in ("", "nan", "none", "unknown"):
        return None
    if str(value).lower() in ("true", "yes", "1", "1.0"):
        return True
    if str(value).lower() in ("false", "no", "0", "0.0"):
        return False
    raise ValueError(f"Invalid normed_global_field boolean: {value!r}")


def normalize_global_field(frame, columns, *, field_name="magnE_mean", mode="as-is"):
    """Return selected predictors and effective provenance on a copied table.

Only selected columns are divided, including opaque explicit predictors.
Already-normalized inputs using this field's global mean are reused. Missing
ROI values need no divisor; a present predictor always requires a valid one.
"""
    if mode not in ("as-is", "raw", "normalized"):
        raise ValueError("Single-analysis global_field_normalization must be as-is, raw, or normalized")
    if not isinstance(field_name, str) or not field_name or field_name != field_name.strip():
        raise ValueError("field_name must be a nonempty, unpadded string")
    columns = list(dict.fromkeys(columns))
    if not columns or set(columns) - set(frame):
        raise ValueError("Normalization requires existing selected predictor columns")
    divisor_name = f"{field_name}_brain_mean"
    if mode == "normalized" and divisor_name in columns:
        raise ValueError("The global-field divisor cannot also be a selected predictor")
    result = frame.copy(deep=True)
    absent = all(name not in result for name in NORMALIZATION_FIELDS[:2])
    complete = all(name in result for name in NORMALIZATION_FIELDS[:2])
    methods = (result["normalization_method"].map(_text) if "normalization_method" in result
               else pd.Series("none" if absent else "unknown", index=result.index))
    divisors = (result["normalization_column"].map(_text) if "normalization_column" in result
                else pd.Series("", index=result.index))
    valid = ((methods.eq("none") & divisors.eq(""))
             | (methods.eq("divide") & divisors.ne("") & divisors.eq(divisors.str.strip())))
    if not absent and not complete:
        valid[:] = False
    if mode != "as-is" and not valid.all():
        raise ValueError("Explicit global-field normalization requires complete, consistent normalization_method/normalization_column metadata")
    flags = pd.Series([
        bool(method == "divide" and divisor == divisor_name) if known else None
        for method, divisor, known in zip(methods, divisors, valid)
    ], index=result.index, dtype=object)
    if "normed_global_field" in result:
        supplied = result["normed_global_field"].map(_boolean)
        for expected, actual in zip(flags, supplied):
            if actual is not None and expected is not None and actual != expected:
                raise ValueError("normed_global_field conflicts with saved normalization metadata")
        flags = pd.Series([expected if expected is not None else actual
                           for expected, actual in zip(flags, supplied)], index=result.index, dtype=object)
    for name, values in zip(SOURCE_NORMALIZATION_FIELDS, (methods, divisors)):
        if name not in result:
            result[name] = values
    if mode == "as-is" and not absent and not complete:
        # Adding a missing descriptor must not make an uncertain source look
        # complete on a later pass. Keep the supplied text in source metadata.
        methods = pd.Series("unknown", index=result.index)
    if mode == "raw" and methods.ne("none").any():
        raise ValueError("Raw analysis requires an unnormalized source master; use the original master")
    if mode == "normalized":
        incompatible = methods.eq("divide") & divisors.ne(divisor_name)
        if incompatible.any():
            raise ValueError("Source master is normalized by another divisor; use the original unnormalized master")
        needs_division = methods.eq("none")
        if divisor_name not in result:
            raise ValueError(f"Global-field normalization requires {divisor_name!r}; rebuild the master with its saved global mean (CAB-NP: include QOI volume_mean)")
        predictors = result[columns].apply(pd.to_numeric, errors="raise")
        if np.iscomplexobj(predictors.to_numpy()):
            raise ValueError("Selected predictors must be real numeric values")
        active = predictors.notna().any(axis=1)
        denominator = pd.Series(np.nan, index=result.index, dtype=float)
        try:
            selected_divisors = result.loc[active, divisor_name]
            if selected_divisors.map(lambda value: isinstance(value, (bool, np.bool_))).any():
                raise ValueError("Boolean divisor")
            numeric = pd.to_numeric(selected_divisors, errors="raise")
            if np.iscomplexobj(numeric.to_numpy()):
                raise ValueError("Complex divisor")
            numeric = numeric.to_numpy(dtype=float, na_value=np.nan)
            if not np.isfinite(numeric).all() or (numeric <= 0).any():
                raise ValueError("Nonpositive or nonfinite divisor")
            denominator.loc[active] = numeric
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"Global-field divisor {divisor_name!r} must be real, finite and positive wherever a selected predictor is present") from error
        if needs_division.any():
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                normalized = predictors.loc[needs_division].div(denominator.loc[needs_division], axis=0)
            if (np.isfinite(predictors.loc[needs_division].to_numpy(dtype=float))
                    & np.isinf(normalized.to_numpy(dtype=float))).any():
                raise ValueError("Global-field normalization overflowed")
            matrix = predictors.to_numpy(dtype=float, copy=True)
            matrix[needs_division.to_numpy(), :] = normalized.to_numpy(dtype=float)
            updates = pd.DataFrame(matrix, index=result.index, columns=columns)
            # Hundreds of ROI columns should remain a single numeric block.
            order = result.columns
            result = pd.concat([result.drop(columns=columns), updates], axis=1).reindex(columns=order)
        methods = pd.Series("divide", index=result.index)
        divisors = pd.Series(divisor_name, index=result.index)
        flags = pd.Series(True, index=result.index, dtype=object)
    result["normalization_method"] = methods
    result["normalization_column"] = divisors
    result["normed_global_field"] = flags
    return result
