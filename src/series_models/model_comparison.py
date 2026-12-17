"""Classical full/reference OLS comparisons without changing saved fits.

Partial F applies when the reference design is a strict subspace of the full
design. Automatic comparisons use Davidson--MacKinnon J tests in both
directions for nonnested designs. Strict ``partial_f`` comparisons reject
nonnested pairs and leave deficient designs unavailable. These classical
procedures are intentionally unavailable for mixed models and nonidentity links.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd
from scipy.stats import f as f_distribution, t as t_distribution

from .model_spec import _normalize_formula, formula_design


COMPARISON_FIELDS = (
    "comparison_version", "comparison_requested_method", "comparison_status", "comparison_reason",
    "comparison_method", "comparison_relation", "comparison_partial", "comparison_reference_distribution",
    "comparison_full_formula", "comparison_null_formula", "comparison_full_model_id", "comparison_null_model_id",
    "comparison_n_observations", "comparison_full_rank", "comparison_null_rank",
    "comparison_full_rss", "comparison_null_rss",
    "comparison_f_statistic", "comparison_f_p_value", "comparison_f_df_num", "comparison_f_df_den",
    "comparison_partial_r_squared", "comparison_cohens_f_squared",
    "comparison_j_full_into_null_statistic", "comparison_j_full_into_null_p_value",
    "comparison_j_full_into_null_df_den", "comparison_j_full_into_null_status", "comparison_j_full_into_null_reason",
    "comparison_j_null_into_full_statistic", "comparison_j_null_into_full_p_value",
    "comparison_j_null_into_full_df_den", "comparison_j_null_into_full_status", "comparison_j_null_into_full_reason",
)


@dataclass
class _OLS:
    design: np.ndarray
    basis: np.ndarray
    fitted: np.ndarray
    residual: np.ndarray
    rank: int
    rss: float


class _Ineligible(ValueError):
    """A recognized comparison cannot be reported for this saved fit."""


def _present(value):
    if value is None or (isinstance(value, str) and not value):
        return False
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return False
    return True


def _boolean(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str) and value.lower() in ("true", "false"):
        return value.lower() == "true"
    if isinstance(value, (int, float, np.integer, np.floating)) and value in (0, 1):
        return bool(value)
    return None


def _number(value, label):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{label} must be numeric")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{label} must be numeric") from error
    if not np.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def _scaled(values):
    """RMS-condition columns without changing their span or observations."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Comparison designs must be finite matrices")
    if not values.shape[1]:
        return values.copy()
    maximum = np.max(np.abs(values), axis=0)
    unit = values / np.where(maximum > 0, maximum, 1.0)
    rms = np.sqrt(np.mean(unit * unit, axis=0))
    return unit / np.where(rms > 0, rms, 1.0)


def _basis(values):
    if not values.shape[1]:
        return np.empty((len(values), 0)), 0
    left, singular, _ = np.linalg.svd(values, full_matrices=False)
    threshold = max(values.shape) * np.finfo(float).eps * singular.max() if singular.size else 0.0
    rank = int(np.count_nonzero(singular > threshold))
    return left[:, :rank], rank


def _ols(design, y):
    scaled = _scaled(design)
    basis, rank = _basis(scaled)
    fitted = basis @ (basis.T @ y)
    residual = y - fitted
    rss = float(residual @ residual)
    if not np.isfinite(rss):
        raise ValueError("Nonfinite OLS residual sum of squares")
    return _OLS(scaled, basis, fitted, residual, rank, rss)


def _relation(full, null):
    _, combined_rank = _basis(np.column_stack((full.design, null.design)))
    if combined_rank < max(full.rank, null.rank):
        raise _Ineligible("unstable_design_relation")
    null_in_full, full_in_null = combined_rank == full.rank, combined_rank == null.rank
    if null_in_full and full_in_null:
        return "equivalent"
    if null_in_full:
        return "null_nested_in_full"
    if full_in_null:
        return "full_nested_in_null"
    return "nonnested"


def _check_metadata(full_status, null_status, full_formula, null_formula, n):
    for label, status, formula in (("full", full_status, full_formula), ("null", null_status, null_formula)):
        if _boolean(status.get("converged")) is not True:
            raise _Ineligible(f"{label}_fit_not_converged")
        if _present(status.get("likelihood_valid")) and _boolean(status["likelihood_valid"]) is not True:
            raise _Ineligible(f"{label}_likelihood_invalid")
        for field, expected in (("sex_effect_choice", "fixed"), ("link_function", "identity"),
                                ("distribution_family", "gaussian"), ("fit_backend", "ols"),
                                ("estimation_convention", "gaussian_ml"), ("coefficient_scale", "cgi_change")):
            if _present(status.get(field)) and str(status[field]) != expected:
                raise ValueError(f"{label} saved {field} disagrees with the comparison model")
        if _present(status.get("reml")) and _boolean(status["reml"]) is not False:
            raise ValueError(f"{label} comparison status requires ML")
        if _present(status.get("fit_method")) and status["fit_method"] != "ML":
            raise ValueError(f"{label} comparison status requires ML")
        if _present(status.get("n_observations")) and _number(status["n_observations"], "n_observations") != n:
            raise ValueError(f"{label} saved observation count differs from the comparison cohort")
        saved_formula = status.get("fixed_formula") or status.get("formula")
        if _present(saved_formula) and _normalize_formula(saved_formula) != formula:
            raise ValueError(f"{label} saved formula differs from the requested comparison formula")
    for field in ("cohort_sha256", "cohort_id"):
        first, second = full_status.get(field), null_status.get(field)
        if _present(first) and _present(second) and first != second:
            raise ValueError(f"Full and null saved {field} identify different observations")


def _check_rss(status, fit, n, y, label):
    # Wald covariance availability is deliberately not an eligibility gate.
    # The saved ML residual scale identifies RSS even when Wald output failed.
    if _present(status.get("residual_variance")):
        variance = _number(status["residual_variance"], f"{label} residual_variance")
        if variance <= 0:
            raise _Ineligible(f"{label}_residual_variance_not_positive")
        saved_rss = n * variance
        tolerance = max(1e-10, 64 * np.finfo(float).eps * max(1.0, float(y @ y)))
        if not np.isclose(fit.rss, saved_rss, rtol=1e-8, atol=tolerance):
            raise ValueError(f"{label} recomputed RSS disagrees with saved ML residual variance")
    for field in ("design_rank", "n_fixed_effects"):
        if _present(status.get(field)) and _number(status[field], field) != fit.rank:
            raise ValueError(f"{label} recomputed design rank disagrees with saved {field}")


def _zero_rss_threshold(y):
    return (32 * np.finfo(float).eps * max(1.0, float(np.linalg.norm(y)))) ** 2


def _j_direction(base, alternative, y):
    result = {"status": "unavailable", "reason": "", "statistic": None, "p_value": None, "df_den": None}
    augmented = _scaled(np.column_stack((base.design, alternative.fitted)))
    _, rank = _basis(augmented)
    if rank != base.rank + 1:
        result["reason"] = "alternative_prediction_in_base_span"
        return result
    df = len(y) - rank
    result["df_den"] = df
    if df <= 0:
        result["reason"] = "insufficient_augmented_residual_degrees_of_freedom"
        return result
    # Frisch--Waugh--Lovell gives the same added-prediction t statistic as
    # OLS(y, [alternative.fitted, base.design]).fit(), without unstable units.
    prediction = augmented[:, -1]
    residual_prediction = prediction - base.basis @ (base.basis.T @ prediction)
    length = float(np.linalg.norm(residual_prediction))
    if not np.isfinite(length) or length <= 0:
        result["reason"] = "alternative_prediction_in_base_span"
        return result
    unit = residual_prediction / length
    projection = float(unit @ base.residual)
    residual = base.residual - projection * unit
    rss = float(residual @ residual)
    if not np.isfinite(rss) or rss <= _zero_rss_threshold(y):
        result["reason"] = "augmented_residual_variance_unavailable"
        return result
    statistic = projection / math.sqrt(rss / df)
    p_value = float(2 * t_distribution.sf(abs(statistic), df))
    if not np.isfinite(statistic) or not np.isfinite(p_value):
        result["reason"] = "nonfinite_auxiliary_test"
        return result
    result.update(status="ok", statistic=float(statistic), p_value=p_value)
    return result


def compare_model_pair(frame, *, full_status, null_status, full_formula, null_formula,
                       sex_effect, link_function, method="auto"):
    """Return one namespaced record containing an F test or both J directions.

    ``full_into_null`` tests adding the full model's fitted predictions to the
    null model, and therefore tests the null/reference model as the base.
    Missing rows are never dropped. Unsupported fitted model classes retain
    their identities and return an explicit unavailable comparison.
    ``partial_f`` requires the null design to be nested in the full design;
    it never substitutes a J test when the nesting requirement fails.
    """
    if method not in ("none", "auto", "partial_f"):
        raise ValueError("model comparison method must be none, auto, or partial_f")
    full_status, null_status = dict(full_status), dict(null_status)
    result = dict.fromkeys(COMPARISON_FIELDS)
    result["comparison_cohens_f_squared"] = float("nan")
    result.update(
        comparison_version="1", comparison_requested_method=method,
        comparison_status="unavailable", comparison_reason="", comparison_method="none",
        comparison_relation="undetermined", comparison_partial=False,
        comparison_full_formula=full_formula, comparison_null_formula=null_formula,
        comparison_full_model_id=full_status.get("model_id", ""),
        comparison_null_model_id=null_status.get("model_id", ""),
    )
    for direction in ("full_into_null", "null_into_full"):
        result[f"comparison_j_{direction}_status"] = "not_applicable"
        result[f"comparison_j_{direction}_reason"] = ""
    if method == "none":
        result["comparison_reason"] = "disabled"
        return result
    if sex_effect != "fixed" or link_function != "identity":
        result["comparison_reason"] = "unsupported_non_ols_model"
        return result
    if method == "partial_f":
        result.update(comparison_method="partial_f", comparison_reference_distribution="F")
    try:
        full_formula, null_formula = _normalize_formula(full_formula), _normalize_formula(null_formula)
        result.update(comparison_full_formula=full_formula, comparison_null_formula=null_formula)
        if "cgi_change" not in frame:
            raise ValueError("Missing comparison outcome: cgi_change")
        outcome = frame["cgi_change"].to_numpy()
        if np.iscomplexobj(outcome) or any(isinstance(value, (bool, np.bool_)) for value in outcome):
            raise ValueError("Comparison outcome must contain finite real numeric values")
        y = pd.to_numeric(frame["cgi_change"], errors="raise").to_numpy(dtype=float)
        if not len(y) and method == "partial_f":
            result["comparison_n_observations"] = 0
            raise _Ineligible("no_complete_case_observations")
        if not len(y) or not np.isfinite(y).all():
            raise ValueError("Comparison outcome must be nonempty and finite")
        n = len(y)
        result["comparison_n_observations"] = n
        _check_metadata(full_status, null_status, full_formula, null_formula, n)
        full_design, null_design = formula_design(full_formula, frame), formula_design(null_formula, frame)
        if not full_design.index.equals(frame.index) or not null_design.index.equals(frame.index):
            raise ValueError("Comparison designs do not retain the original observation order")
        full, null = _ols(full_design.to_numpy(float), y), _ols(null_design.to_numpy(float), y)
        result.update(comparison_full_rank=full.rank, comparison_null_rank=null.rank,
                      comparison_full_rss=full.rss, comparison_null_rss=null.rss)
        relation = _relation(full, null)
        result["comparison_relation"] = relation
        if method == "partial_f":
            if full.rank < full_design.shape[1]:
                raise _Ineligible("rank_deficient_full_design")
            if null.rank < null_design.shape[1]:
                raise _Ineligible("rank_deficient_null_design")
            if relation in ("nonnested", "full_nested_in_null"):
                raise ValueError("partial_f_requires_null_nested_in_full")
        _check_rss(full_status, full, n, y, "full")
        _check_rss(null_status, null, n, y, "null")
        if full.rss <= _zero_rss_threshold(y) or null.rss <= _zero_rss_threshold(y):
            raise _Ineligible("base_residual_variance_unavailable")
        if relation == "null_nested_in_full":
            result.update(comparison_method="partial_f", comparison_reference_distribution="F")
            numerator_df, denominator_df = full.rank - null.rank, n - full.rank
            result.update(comparison_f_df_num=numerator_df, comparison_f_df_den=denominator_df)
            if numerator_df <= 0 or denominator_df <= 0:
                raise _Ineligible("insufficient_partial_f_degrees_of_freedom")
            difference = null.rss - full.rss
            roundoff = 64 * np.finfo(float).eps * max(1.0, null.rss, full.rss, float(y @ y))
            if difference < -roundoff:
                raise ValueError("Nested full model has materially larger RSS than the null")
            statistic = max(0.0, difference) / numerator_df / (full.rss / denominator_df)
            p_value = float(f_distribution.sf(statistic, numerator_df, denominator_df))
            if not np.isfinite(statistic) or not np.isfinite(p_value):
                raise ValueError("Nonfinite partial F comparison")
            # Use RSS directly: partial R-squared can round to one for very
            # strong effects, making its odds transformation lose precision.
            cohens_f_squared = max(0.0, difference) / full.rss
            result.update(comparison_status="ok", comparison_f_statistic=float(statistic),
                          comparison_f_p_value=p_value,
                          comparison_partial_r_squared=float(max(0.0, difference) / null.rss),
                          comparison_cohens_f_squared=(float(cohens_f_squared)
                              if np.isfinite(cohens_f_squared) else float("nan")))
        elif relation in ("equivalent", "full_nested_in_null"):
            result["comparison_reason"] = ("equivalent_model_spaces" if relation == "equivalent"
                                             else "full_is_restricted_relative_to_null")
        else:
            result.update(comparison_method="davidson_mackinnon_j", comparison_reference_distribution="t")
            directions = {"full_into_null": _j_direction(null, full, y),
                          "null_into_full": _j_direction(full, null, y)}
            available = 0
            for direction, record in directions.items():
                for field, value in record.items():
                    result[f"comparison_j_{direction}_{field}"] = value
                available += record["status"] == "ok"
            if available:
                result.update(comparison_status="ok", comparison_partial=available == 1,
                              comparison_reason="one_j_direction_unavailable" if available == 1 else "")
            else:
                result["comparison_reason"] = "both_j_directions_unavailable"
    except _Ineligible as error:
        result.update(comparison_status="unavailable", comparison_reason=str(error))
    except (ValueError, TypeError, FloatingPointError, OverflowError, np.linalg.LinAlgError) as error:
        result.update(comparison_status="failed", comparison_reason=str(error))
    return result
