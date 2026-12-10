"""Shared ROI summary definitions and stable method descriptors."""

from __future__ import annotations

from decimal import Decimal
from numbers import Real
from pathlib import Path
import re

import numpy as np


ROI_METHODS = ("mean", "trimmean", "percentile")


def _percent(value, name, *, upper, inclusive=True):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real percentage.")
    value = float(value)
    if not np.isfinite(value) or value < 0 or (value > upper if inclusive else value >= upper):
        relation = "<=" if inclusive else "<"
        raise ValueError(f"{name} must satisfy 0 <= value {relation} {upper}.")
    return 0.0 if value == 0 else value


def _tag(value):
    return format(Decimal(str(value)).normalize(), "f")


def resolve_roi_statistics(methods=("mean",), trim_percent=5, percentile=95):
    """Return ordered method specs, validating both configurable percentages."""
    trim_percent = _percent(trim_percent, "trim_percent", upper=50, inclusive=False)
    percentile = _percent(percentile, "percentile", upper=100)
    if methods is None:
        methods = ("mean",)
    if isinstance(methods, str):
        raise ValueError("ROI methods must be a nonempty sequence of method names.")
    methods = list(methods)
    if not methods or any(not isinstance(method, str) or method not in ROI_METHODS for method in methods):
        raise ValueError(f"ROI methods must contain only {ROI_METHODS}.")
    if len(set(methods)) != len(methods):
        raise ValueError("ROI methods must be unique.")
    specs = []
    for method in methods:
        parameter = trim_percent if method == "trimmean" else percentile
        identifier = "mean" if method == "mean" else f"{method}_{_tag(parameter)}"
        specs.append({"roi_statistic": identifier, "method": method,
                      "trim_percent": trim_percent if method == "trimmean" else None,
                      "percentile": percentile if method == "percentile" else None})
    return specs


def roi_retained_mask(values, *, method, weights=None, trim_percent=5, percentile=95):
    """Return the selection used for averaging (percentiles retain all samples).

    Weighted trimming selects an inclusive ordinary-value percentile interval.
    Unweighted trimming removes a whole number of samples from each sorted end.
    """
    resolve_roi_statistics([method], trim_percent, percentile)
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("ROI values must be a finite one-dimensional real vector.")
    keep = np.ones(len(values), dtype=bool)
    if method == "trimmean" and len(values):
        if weights is not None:
            low, high = np.percentile(values, [trim_percent, 100 - trim_percent], method="linear")
            keep = (values >= low) & (values <= high)
        else:
            count = int(np.floor(len(values) * float(trim_percent) / 100))
            if count:
                order = np.argsort(values, kind="stable")
                keep[order[:count]] = False
                keep[order[-count:]] = False
    return keep


def compute_roi_statistic(values, *, method, weights=None, trim_percent=5, percentile=95):
    """Calculate an ordinary percentile or the requested weighted/unweighted mean."""
    resolve_roi_statistics([method], trim_percent, percentile)
    source = np.asarray(values)
    if np.iscomplexobj(source):
        raise ValueError("ROI values must be real numeric values.")
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("ROI values must be a finite one-dimensional real vector.")
    if weights is not None:
        source_weights = np.asarray(weights)
        if np.iscomplexobj(source_weights):
            raise ValueError("ROI weights must be finite positive real values.")
        weights = np.asarray(weights, dtype=float)
        if weights.shape != values.shape or not np.isfinite(weights).all() or np.any(weights <= 0):
            raise ValueError("ROI weights must match values and be finite and positive.")
    if not len(values):
        return float("nan")
    if method == "percentile":
        with np.errstate(over="ignore", invalid="ignore"):
            value = float(np.percentile(values, percentile, method="linear"))
        if not np.isfinite(value):
            raise ValueError("ROI percentile produced a nonfinite value.")
        return value
    keep = roi_retained_mask(values, method=method, weights=weights,
                             trim_percent=trim_percent, percentile=percentile)
    if not keep.any():
        return float("nan")
    with np.errstate(over="ignore", invalid="ignore"):
        value = float(np.mean(values[keep]) if weights is None
                      else np.average(values[keep], weights=weights[keep]))
    if not np.isfinite(value):
        raise ValueError("ROI summary produced a nonfinite mean.")
    return value


def statistic_directory(base, statistic):
    """Keep mean paths stable and place other methods beneath statistics/."""
    if not isinstance(statistic, str) or re.fullmatch(r"mean|(?:trimmean|percentile)_\d+(?:\.\d+)?", statistic) is None:
        raise ValueError(f"Invalid ROI statistic descriptor: {statistic!r}")
    base = Path(base)
    return base if statistic == "mean" else base / "statistics" / statistic


def resolve_roi_statistic(table, default="mean"):
    """Resolve one complete descriptor, accepting old masters without the column."""
    if "roi_statistic" not in table or table.empty:
        return default
    values = table["roi_statistic"]
    if not values.map(lambda value: isinstance(value, str) and bool(value) and value == value.strip()).all():
        raise ValueError("roi_statistic must contain complete nonempty string descriptors.")
    unique = values.unique().tolist()
    if len(unique) != 1:
        raise ValueError("Input must contain one roi_statistic; mixed ROI statistics require separate masters.")
    return unique[0]
