"""Keyed Spearman correlations and auditable outcome-pairing permutations.

Callers select one observation group and explicit feature columns before using
this module. Feature names and observation keys are opaque: atlas adaptation,
clinical grouping, annotations, and file serialization belong to the caller.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from numbers import Integral

import numpy as np
import pandas as pd
import scipy
from scipy.stats import permutation_test, rankdata, spearmanr


@dataclass(frozen=True)
class CorrelationResult:
    """Scalar results and numeric audit arrays in explicit feature/sample order.

    Rows in ``results`` and ``null_distributions`` follow predictor-column
    order. Rows in ``x_ranks`` and ``y_ranks`` follow ``sample_keys``; columns
    in ``x_ranks`` follow predictor-column order. Nulls have shape
    (n_features, n_resamples), keeping large arrays out of result CSVs.
    """

    results: pd.DataFrame
    null_distributions: np.ndarray
    x_ranks: np.ndarray
    y_ranks: np.ndarray
    sample_keys: pd.Index


def _integer(value: int, name: str, *, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    if value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(value)


def _exact_test_requested(n_samples: int, n_resamples: int) -> bool:
    """Compare n! with the request without constructing a large factorial."""
    pairings = 1
    for factor in range(2, n_samples + 1):
        pairings *= factor
        if pairings > n_resamples:
            return False
    return pairings <= n_resamples


def _validate_inputs(
    predictors: pd.DataFrame,
    outcome: pd.Series,
) -> tuple[pd.DataFrame, pd.Series]:
    if not isinstance(predictors, pd.DataFrame) or not isinstance(outcome, pd.Series):
        raise TypeError("predictors must be a DataFrame and outcome must be a Series.")
    if len(predictors) < 3:
        raise ValueError("At least three observations are required.")
    if predictors.shape[1] == 0:
        raise ValueError("No feature columns selected.")
    if predictors.columns.has_duplicates:
        raise ValueError("Feature labels must be unique.")
    if any(not isinstance(feature, str) or not feature for feature in predictors.columns):
        raise ValueError("Feature labels must be nonempty strings.")

    for label, index in (("predictors", predictors.index), ("outcome", outcome.index)):
        missing_keys = any(
            pd.isna(index.get_level_values(level)).any()
            for level in range(index.nlevels)
        )
        if index.has_duplicates or missing_keys:
            raise ValueError(f"{label} observation keys must be unique and nonmissing.")

    if predictors.index.nlevels != outcome.index.nlevels:
        raise ValueError("Predictors and outcome must contain the same observation keys.")
    missing = predictors.index.difference(outcome.index, sort=False)
    extra = outcome.index.difference(predictors.index, sort=False)
    if len(missing) or len(extra):
        raise ValueError(
            "Predictors and outcome must contain exactly the same observation keys; "
            f"missing outcomes={missing.tolist()!r}, extra outcomes={extra.tolist()!r}."
        )

    numeric = {}
    for feature in predictors.columns:
        try:
            values = pd.to_numeric(predictors[feature], errors="raise")
            if np.iscomplexobj(values.to_numpy()):
                raise ValueError("Complex values cannot be correlated.")
            array = values.to_numpy(dtype=np.float64, na_value=np.nan)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Feature {feature!r} must contain real numeric values.") from error
        if not np.isfinite(array).all():
            raise ValueError(f"Missing or non-finite values in feature {feature!r}.")
        if values.nunique() < 2:
            raise ValueError(f"Constant feature cannot be correlated: {feature!r}.")
        numeric[feature] = values

    try:
        numeric_outcome = pd.to_numeric(outcome.reindex(predictors.index), errors="raise")
        if np.iscomplexobj(numeric_outcome.to_numpy()):
            raise ValueError("Complex values cannot be correlated.")
        values = numeric_outcome.to_numpy(dtype=np.float64, na_value=np.nan)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Outcome {outcome.name!r} must contain real numeric values.") from error
    if not np.isfinite(values).all():
        raise ValueError(f"Missing or non-finite values in outcome {outcome.name!r}.")
    if numeric_outcome.nunique() < 2:
        raise ValueError(f"Constant outcome cannot be correlated: {outcome.name!r}.")
    return pd.DataFrame(numeric, index=predictors.index), numeric_outcome


def _observed_results(predictors: pd.DataFrame, outcome: pd.Series) -> pd.DataFrame:
    rows = []
    for feature in predictors:
        rho, p_value = spearmanr(predictors[feature], outcome, nan_policy="raise")
        rows.append({
            "x": feature,
            "y": outcome.name,
            "n": len(predictors),
            "rho": float(rho),
            "rho_abs": float(abs(rho)),
            "r_squared": float(rho ** 2),
            "p_value": float(p_value),
        })
    return pd.DataFrame(rows)


def run_spearman(
    df: pd.DataFrame,
    y: str,
    x: list[str] | str | None = None,
) -> pd.DataFrame:
    """Compatibility API for ordinary two-sided tests on explicit features."""
    if df.columns.has_duplicates:
        raise ValueError("Dataframe contains duplicate column names.")
    if y not in df.columns:
        raise KeyError(f"Outcome column {y!r} is missing.")
    features = [column for column in df if column != y] if x is None else (
        [x] if isinstance(x, str) else list(x)
    )
    if not features:
        raise ValueError("No feature columns selected.")
    if y in features or len(features) != len(set(features)):
        raise ValueError("Features must be unique and must not include y.")
    predictors, outcome = _validate_inputs(df[features], df[y])
    return _observed_results(predictors, outcome)


def correlate_predictors(
    predictors: pd.DataFrame,
    outcome: pd.Series,
    *,
    n_permutations: int = 9_999,
    seed: int = 42,
    batch_size: int = 256,
    skip_permutations: bool = False,
) -> CorrelationResult:
    """Calculate ordinary and permutation Spearman tests for one sample group.

    Observation keys must be unique, complete, and equal across both inputs.
    Canonical key sorting and keyed outcome alignment make seeded results
    independent of input row order. Composite keys are supported. Predictor
    column order is retained.

    Average-tie ranks are centered and L2-normalized. Predictor ranks remain
    fixed while SciPy permutes outcome pairings. Resetting the RNG for each
    feature preserves shared outcome shuffles. SciPy determines exact versus
    Monte Carlo inference, applies its add-one correction, and doubles the
    smaller one-sided tail for a two-sided p-value. P-values are unadjusted.

    With ``skip_permutations=True``, only ordinary Spearman inference runs.
    Rank inputs and sample ordering remain available for auditing, but no RNG
    is constructed and no permutations are generated. Uncomputed permutation
    statistics, p-values, and inference status are ``None``; null arrays have
    shape (n_features, 0). Requested numerical settings are still validated.
    """
    n_permutations = _integer(n_permutations, "n_permutations", minimum=1)
    batch_size = _integer(batch_size, "batch_size", minimum=1)
    seed = _integer(seed, "seed", minimum=0)
    if not isinstance(skip_permutations, (bool, np.bool_)):
        raise ValueError("skip_permutations must be a boolean.")
    enabled = not skip_permutations
    predictors, outcome = _validate_inputs(predictors, outcome)
    try:
        predictors = predictors.sort_index()
    except (TypeError, ValueError) as error:
        raise ValueError("Observation keys must support a stable canonical ordering.") from error
    outcome = outcome.reindex(predictors.index)
    observed = _observed_results(predictors, outcome)

    x_ranks = rankdata(predictors.to_numpy(dtype=float), axis=0, method="average")
    y_ranks = rankdata(outcome.to_numpy(dtype=float), method="average")
    x_ranks -= x_ranks.mean(axis=0)
    y_ranks -= y_ranks.mean()
    x_ranks /= np.linalg.norm(x_ranks, axis=0)
    y_ranks /= np.linalg.norm(y_ranks)

    exact = _exact_test_requested(len(predictors), n_permutations) if enabled else None
    rows = []
    nulls = []
    for feature_index, row in enumerate(observed.to_dict(orient="records")):
        fixed_x_ranks = x_ranks[:, feature_index]

        def statistic(permuted_y_ranks, axis=-1):
            samples = np.moveaxis(permuted_y_ranks, axis, -1)
            return np.sum(samples * fixed_x_ranks, axis=-1)

        row.update({
            "permutation_enabled": enabled,
            "permutation_statistic": None,
            "p_permutation": None,
            "permutation_type": "pairings",
            "permutation_vectorized": True,
            "permutation_n_resamples_requested": n_permutations,
            "permutation_n_resamples_actual": 0,
            "permutation_batch_requested": batch_size,
            "permutation_batch_effective": 0,
            "permutation_alternative": "two-sided",
            "permutation_axis": 0,
            "permutation_seed": seed,
            "permutation_rng_bit_generator": None,
            "permutation_rng_initial_state": None,
            "permutation_exact": exact,
            "permutation_statistic_definition": (
                "dot product of centered, L2-normalized average ranks"
            ),
            "permutation_two_sided_convention": "min(1, 2 * min(p_less, p_greater))",
            "permutation_add_one_correction": not exact if enabled else None,
            "permutation_multiple_testing_adjustment": "none",
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
        })
        null = np.empty(0, dtype=float)
        if enabled:
            rng = np.random.default_rng(seed)
            initial_state = json.dumps(rng.bit_generator.state)
            test = permutation_test(
                data=(y_ranks,),
                statistic=statistic,
                permutation_type="pairings",
                vectorized=True,
                n_resamples=n_permutations,
                batch=batch_size,
                alternative="two-sided",
                axis=0,
                rng=rng,
            )
            null = np.asarray(test.null_distribution, dtype=float).reshape(-1)
            row.update({
                "permutation_statistic": float(test.statistic),
                "p_permutation": float(test.pvalue),
                "permutation_n_resamples_actual": len(null),
                "permutation_batch_effective": min(batch_size, len(null)),
                "permutation_rng_bit_generator": type(rng.bit_generator).__name__,
                "permutation_rng_initial_state": initial_state,
            })
        rows.append(row)
        nulls.append(null)

    return CorrelationResult(
        results=pd.DataFrame(rows),
        null_distributions=np.stack(nulls),
        x_ranks=x_ranks,
        y_ranks=y_ranks,
        sample_keys=predictors.index.copy(),
    )
