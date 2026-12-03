#!/usr/bin/env python3
"""
mni_yeo2011_correlations_perm.py

Run Spearman correlations and permutation tests between cgi_change and ROI means,
separately within every observed model_type × step subset.

Each (person_id, series_num) is treated as an independent sample.

By default, features include:
    - Each regional ROI's mean.
    - Seven bilateral network means, calculated before correlation.

Saved results include:
    - Original Spearman rho and asymptotic two-sided p_value.
    - SciPy permutation statistic and two-sided p_permutation.
    - All permutation settings, seeds, RNG states, and software versions.
    - Exact/Monte Carlo status and actual permutation counts.
    - Complete null distributions, numeric permutation inputs, and sample keys.
      Array-valued fields are serialized as JSON inside the results CSV.

P-values are unadjusted. Missing/nonfinite values, constant features, duplicate
ROI observations, and incomplete ROI coverage raise errors.

Examples:
    export RESULTS_DIR=/path/to/results
    python cli/yeo2011/mni_yeo2011_correlations_perm.py

    python cli/yeo2011/mni_yeo2011_correlations_perm.py \
        --n-permutations 9999 --seed 42 --batch-size 256

    python cli/yeo2011/mni_yeo2011_correlations_perm.py \
        --no-network-means

    python cli/yeo2011/mni_yeo2011_correlations_perm.py \
        --master-path /path/to/master.csv \
        --output-path "$RESULTS_DIR/mni_yeo2011/data/permutation_results.csv"

Requires Python >= 3.10, numpy, pandas, and scipy >= 1.15.
"""

import json
from pathlib import Path
import re

from ._results import validate_output_path


import pandas as pd

from simnibs_parcel_analysis.correlations import (
    correlate_predictors,
    run_spearman as _shared_run_spearman,
)


DEFAULT_FIELD_NAME = "magnE_mean"
NETWORKS = (
    "Vis",
    "SomMot",
    "DorsAttn",
    "SalVentAttn",
    "Limbic",
    "Cont",
    "Default",
)


def load_roi_master(filename: str | Path) -> pd.DataFrame:
    """Read the existing master without filtering or altering its rows."""
    path = Path(filename)

    if not path.is_file():
        raise FileNotFoundError(f"Master CSV does not exist: {path}")

    master = pd.read_csv(path)

    if master.empty:
        raise ValueError(f"Master CSV contains no observations: {path}")

    return master


def summarize_spearman_results(results: pd.DataFrame) -> pd.DataFrame:
    """Report observation counts and regional/bilateral tests by configuration."""
    annotated = results.assign(
        is_regional=results["hemi"].isin(["LH", "RH"]),
        is_bilateral=results["hemi"].eq("both"),
    )

    return annotated.groupby(
        ["field_name", "metric", "model_type", "step"],
        sort=False,
    ).agg(
        n_series=("n", "first"),
        regional_roi_tests=("is_regional", "sum"),
        bilateral_network_tests=("is_bilateral", "sum"),
        total_tests=("x", "size"),
    )


def add_network_means_both_hemis(
    df: pd.DataFrame,
    field_name: str = DEFAULT_FIELD_NAME,
) -> pd.DataFrame:
    """Give every regional mean equal weight in its bilateral network mean."""
    result = df.copy()

    for network in NETWORKS:
        columns = []

        for hemisphere in ("LH", "RH"):
            prefix = f"{field_name}_7Networks_{hemisphere}_{network}"

            region_columns = [
                column
                for column in df.columns
                if column == prefix or column.startswith(prefix + "_")
            ]

            if not region_columns:
                raise ValueError(
                    f"No regional mean columns for {hemisphere} {network}."
                )

            columns.extend(region_columns)

        result[f"{field_name}_{network}_both_hemis"] = df[columns].mean(
            axis=1,
            skipna=False,
        )

    return result


def run_spearman(
    df: pd.DataFrame, y: str, x: list[str] | str | None = None
) -> pd.DataFrame:
    """Compute complete-observation tests through the shared numerical engine."""
    return _shared_run_spearman(df, y=y, x=x)[["x", "y", "n", "rho", "p_value"]]


def annotate_correlation_features(results: pd.DataFrame) -> pd.DataFrame:
    """Parse feature labels using the exact source field."""
    required = {"x", "field_name", "metric"}
    missing = required - set(results.columns)

    if missing:
        raise KeyError(f"Missing feature identity columns: {sorted(missing)}")

    result = results.copy()
    parents = "|".join(NETWORKS)
    metadata = []

    for feature, source_field, metric_name in result[
        ["x", "field_name", "metric"]
    ].itertuples(index=False, name=None):
        if (
            not isinstance(source_field, str)
            or not source_field
            or source_field != source_field.strip()
        ):
            raise ValueError(f"Invalid source field_name: {source_field!r}")

        if not isinstance(metric_name, str) or not metric_name:
            raise ValueError(f"Invalid ROI summary metric: {metric_name!r}")

        prefix = f"{source_field}_"

        if not isinstance(feature, str) or not feature.startswith(prefix):
            raise ValueError(
                f"Feature {feature!r} does not preserve "
                f"field_name={source_field!r}."
            )

        label = feature[len(prefix):]

        regional = re.fullmatch(
            rf"7Networks_(LH|RH)_({parents})(?:_(.+))?",
            label,
        )
        bilateral = re.fullmatch(
            rf"({parents})_both_hemis",
            label,
        )

        if regional:
            hemi, network, component = regional.groups()
            metadata.append((label, component or network, hemi, network))
        elif bilateral:
            network = bilateral.group(1)
            metadata.append((None, network, "both", network))
        else:
            raise ValueError(
                f"Unrecognized ROI/network label in feature {feature!r}."
            )

    parsed = pd.DataFrame(
        metadata,
        columns=["roi_org", "roi", "hemi", "network"],
        index=result.index,
    )

    for column in parsed:
        if column in result.columns:
            agrees = result[column].fillna("").eq(
                parsed[column].fillna("")
            )

            if not agrees.all():
                raise ValueError(
                    f"Existing {column!r} metadata conflicts with "
                    "x and field_name."
                )

        result[column] = parsed[column]

    return result


def save_spearman_table(
    df: pd.DataFrame,
    filename: str | Path,
) -> pd.DataFrame:
    """Save annotations and preserve every permutation parameter/result column."""
    output_path = validate_output_path(filename)
    columns = [
        "x",
        "y",
        "n",
        "rho",
        "p_value",
        "field_name",
        "metric",
        "model_type",
        "step",
    ]

    missing = set(columns) - set(df.columns)

    if missing:
        raise KeyError(f"Missing correlation columns: {sorted(missing)}")

    # Annotate the complete dataframe instead of selecting only fixed columns.
    result = annotate_correlation_features(df)

    leading = [*columns, "roi_org", "roi", "hemi", "network"]
    extra = [
        column for column in result.columns
        if column not in leading
    ]
    result = result[[*leading, *extra]]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)

    return result


def roi_master_to_mean_tables(
    master: pd.DataFrame,
    field_name: str = DEFAULT_FIELD_NAME,
    y: str = "cgi_change",
) -> dict:
    """Pivot ROI rows into one mean-feature table per model_type × step."""
    series_keys = ["person_id", "series_num"]
    config_keys = ["model_type", "step"]

    required = [
        *series_keys,
        *config_keys,
        "field_name",
        "roi_org",
        "mean",
        y,
    ]

    if master.columns.has_duplicates:
        raise ValueError("Master contains duplicate column names.")

    missing = set(required) - set(master.columns)

    if missing:
        raise KeyError(f"Missing master columns: {sorted(missing)}")

    selected = master.loc[master["field_name"].eq(field_name)].copy()

    if selected.empty:
        raise ValueError(f"No master rows for field_name={field_name!r}.")

    identity = [*series_keys, *config_keys, "roi_org"]

    if selected[identity].isna().any().any():
        raise ValueError("Missing series, configuration, or ROI identifiers.")

    if selected.duplicated(identity).any():
        raise ValueError("Duplicate series/configuration/ROI rows.")

    # Every ROI/configuration belonging to a series must have the same outcome.
    outcome_counts = selected.groupby(series_keys)[y].nunique(
        dropna=False
    )

    if outcome_counts.ne(1).any():
        raise ValueError(
            f"Inconsistent {y!r} values within treatment series."
        )

    roi_names = selected["roi_org"].drop_duplicates().tolist()
    tables = {}

    for configuration, group in selected.groupby(
        config_keys,
        sort=False,
    ):
        roi_counts = group.groupby(series_keys)["roi_org"].nunique()

        if roi_counts.ne(len(roi_names)).any():
            raise ValueError(
                f"{configuration}: incomplete ROI coverage for a series."
            )

        # Duplicate observations are rejected above, never averaged.
        wide = group.pivot(
            index=series_keys,
            columns="roi_org",
            values="mean",
        ).reindex(columns=roi_names)

        outcome = (
            group[series_keys + [y]]
            .drop_duplicates(series_keys)
            .set_index(series_keys)[y]
        )

        wide = wide.rename(
            columns=lambda roi: f"{field_name}_{roi}"
        )
        wide.columns.name = None

        # Align outcomes using the series identifiers.
        wide.insert(0, y, outcome.reindex(wide.index))
        tables[configuration] = wide

    return tables


def run_master_spearman_permutation(
    master: pd.DataFrame,
    field_name: str = DEFAULT_FIELD_NAME,
    y: str = "cgi_change",
    include_network_means: bool = True,
    n_permutations: int = 9_999,
    seed: int = 42,
    batch_size: int = 256,
) -> pd.DataFrame:
    """
    Run original Spearman tests plus SciPy permutation tests.

    Outcomes are shuffled freely across independent samples within each
    model_type × step subset.

    p_value:
        Original asymptotic two-sided Spearman p-value.

    p_permutation:
        SciPy's two-sided permutation p-value.
    """
    tables = roi_master_to_mean_tables(master, field_name=field_name, y=y)
    rows = []

    # Preserve the legacy result schema and column order, including JSON arrays.
    legacy_columns = [
        "x", "y", "n", "rho", "p_value", "field_name", "metric", "model_type",
        "step", "include_network_means", "sample_unit", "samples_assumed_independent",
        "permutation_statistic", "p_permutation", "permutation_null_distribution",
        "permutation_type", "permutation_vectorized", "permutation_n_resamples_requested",
        "permutation_n_resamples_actual", "permutation_batch_requested",
        "permutation_batch_effective", "permutation_alternative", "permutation_axis",
        "permutation_seed", "permutation_rng_bit_generator", "permutation_rng_initial_state",
        "permutation_exact", "permutation_statistic_definition", "permutation_data_y_ranks",
        "permutation_fixed_x_ranks", "permutation_sample_keys", "permutation_two_sided_convention",
        "permutation_add_one_correction", "permutation_multiple_testing_adjustment",
        "numpy_version", "scipy_version",
    ]

    for (model_type, step), table in tables.items():
        if include_network_means:
            table = add_network_means_both_hemis(table, field_name=field_name)
        features = [column for column in table if column != y]
        try:
            audit = correlate_predictors(
                table[features], table[y], n_permutations=n_permutations,
                seed=seed, batch_size=batch_size,
            )
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(
                f"model_type={model_type!r}, step={step!r}: {exc}"
            ) from exc

        sample_keys_json = audit.sample_keys.to_frame(index=False).to_json(orient="records")
        y_ranks_json = json.dumps(audit.y_ranks.tolist(), allow_nan=False)
        for feature_index, row in enumerate(audit.results.to_dict(orient="records")):
            row.update({
                "field_name": field_name,
                "metric": "mean",
                "model_type": model_type,
                "step": step,
                "include_network_means": include_network_means,
                "sample_unit": "person_id,series_num",
                "samples_assumed_independent": True,
                "permutation_null_distribution": json.dumps(
                    audit.null_distributions[feature_index].tolist(), allow_nan=False,
                ),
                "permutation_data_y_ranks": y_ranks_json,
                "permutation_fixed_x_ranks": json.dumps(
                    audit.x_ranks[:, feature_index].tolist(), allow_nan=False,
                ),
                "permutation_sample_keys": sample_keys_json,
            })
            rows.append(row)

    return annotate_correlation_features(pd.DataFrame(rows)[legacy_columns])
