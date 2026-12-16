"""Configuration-specific HCP Spearman analyses of a prepared clinical master.

Only the supplied master and atlas-label CSVs are read. Recorded scan,
stimulation, mesh and m2m identifiers remain provenance; their files are never opened.
Treatment series are independent samples, with no repeated-person adjustment.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
import csv
import io
import json
from pathlib import Path
import platform
import re
import shutil
from typing import Iterator
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import scipy

from .correlations import CorrelationResult, correlate_predictors
from .hcp_labels import HCPRegionLabels, annotate_hcp_regions, load_hcp_region_labels
from .hcp_rois import resolve_roi_level, validate_roi_identifiers
from .roi_statistics import resolve_roi_statistic


CONFIGURATION_COLUMNS = (
    "asf", "dataset_root", "model_type_dir", "step", "threshold", "field_name",
)
POOLED_CONFIGURATION_COLUMNS = tuple(
    column for column in CONFIGURATION_COLUMNS if column != "dataset_root"
)
SERIES_COLUMNS = ("person_id", "series_num")
EXCLUDED_PARCELS = ("lh.???", "rh.???")
VALUE_TYPES = ("raw", "scaled")
SIGNIFICANCE_SELECTION = {
    "expression": "p_value <= 0.05 OR r_squared >= 0.1",
    "p_value_max": 0.05,
    "r_squared_min": 0.1,
    "operator": "or",
}


@dataclass
class HCPResult:
    """One configuration and value family, with numeric audit data in memory."""

    configuration: dict
    value_type: str
    results: pd.DataFrame
    audit: CorrelationResult
    sample_metadata: pd.DataFrame
    excluded_parcels: tuple[str, ...]


def _json(value) -> str:
    def encode(item):
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(f"Cannot serialize {type(item).__name__}.")

    return json.dumps(value, default=encode, allow_nan=False, sort_keys=True)


def _families(values: str) -> tuple[str, ...]:
    if values == "both":
        return VALUE_TYPES
    if values in VALUE_TYPES:
        return (values,)
    raise ValueError("values must be raw, scaled, or both.")


def _select_features(master, field_name, families):
    """Use exact hemisphere prefixes so raw and scaled features cannot mix."""
    roi_level = resolve_roi_level(master)
    selections = {}
    for family in families:
        prefix = f"{field_name}_" + ("scaled_" if family == "scaled" else "")
        features = {}
        for column in master.columns:
            if not isinstance(column, str) or not column.startswith(prefix):
                continue
            label = column[len(prefix):]
            if not label.startswith(("lh.", "rh.", "lr.")):
                continue
            if not label[3:]:
                raise ValueError(f"Invalid parcel identifier in feature {column!r}.")
            validate_roi_identifiers([label], roi_level)
            if label not in EXCLUDED_PARCELS:
                features[label] = column
        if not features:
            raise ValueError(f"field_name={field_name!r}, value_type={family!r}: no labeled parcels.")
        # Stable feature order makes audit indexing independent of CSV columns.
        selections[family] = {label: features[label] for label in sorted(features)}
    if len(families) == 2 and set(selections["raw"]) != set(selections["scaled"]):
        raise ValueError("Raw/scaled parcel coverage differs; features cannot be silently omitted.")
    return selections


def _prepare_master(master, field_name, outcome, values, *, all_datasets=False):
    if not isinstance(all_datasets, (bool, np.bool_)):
        raise ValueError("all_datasets must be a boolean.")
    if not isinstance(master, pd.DataFrame):
        raise TypeError("master must be a DataFrame.")
    if master.columns.has_duplicates:
        raise ValueError("Master contains duplicate column names.")
    if not isinstance(field_name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", field_name):
        raise ValueError("field_name must be a nonempty field identifier without path separators.")
    required = {*CONFIGURATION_COLUMNS, *SERIES_COLUMNS, outcome}
    missing = required - set(master.columns)
    if missing:
        raise KeyError(f"Missing master columns: {sorted(missing)}")
    selected = master.loc[master["field_name"].eq(field_name)].copy()
    if selected.empty:
        raise ValueError(f"No master rows for field_name={field_name!r}.")
    # One legacy HCP/LMM input is one summary method. Validate this before
    # repeated methods can look like duplicate clinical courses.
    selected["roi_statistic"] = resolve_roi_statistic(selected)
    roi_level = resolve_roi_level(selected)
    selected["roi_level"] = roi_level
    # One input contains one spatial level, even when only one value family
    # is requested. A hidden scaled/raw family must not mix cortex and parcels.
    for column in selected.columns:
        for prefix in (f"{field_name}_scaled_", f"{field_name}_"):
            if isinstance(column, str) and column.startswith(prefix):
                label = column[len(prefix):]
                if label.startswith(("lh.", "rh.", "lr.")):
                    validate_roi_identifiers([label], roi_level)
                    break
    identity = [*CONFIGURATION_COLUMNS, *SERIES_COLUMNS]
    if selected[identity].isna().any().any():
        raise ValueError("Missing series or configuration identifiers.")
    for column in (*CONFIGURATION_COLUMNS, "person_id"):
        if selected[column].map(lambda v: isinstance(v, str) and not v.strip()).any():
            raise ValueError(f"Empty {column!r} identifiers.")
    if not selected["person_id"].map(lambda v: isinstance(v, str) and bool(v.strip())).all():
        raise ValueError("person_id identifiers must be nonempty strings.")
    try:
        series = pd.to_numeric(selected["series_num"], errors="raise")
        if np.iscomplexobj(series.to_numpy()):
            raise ValueError("Complex series number.")
        if not np.isfinite(series.to_numpy(dtype=float)).all() or series.mod(1).ne(0).any():
            raise ValueError("Noninteger series number.")
        selected["series_num"] = series.astype("int64")
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("series_num values must be finite integers.") from error
    duplicate = selected.duplicated(identity, keep=False)
    if duplicate.any():
        detail = selected.loc[duplicate, identity].to_dict(orient="records")
        raise ValueError(f"Duplicate treatment series within configuration: {detail!r}")
    if all_datasets:
        _validate_pooled_cohorts(selected)
    # This compares outcomes without constructing a pooled outcome vector.
    counts = selected.groupby(list(SERIES_COLUMNS))[outcome].nunique(dropna=False)
    if counts.ne(1).any():
        raise ValueError(f"Inconsistent {outcome!r} outcomes across configuration records for series {counts[counts.ne(1)].index.tolist()!r}.")
    families = _families(values)
    return selected, _select_features(selected, field_name, families)


def _groups(selected, *, all_datasets=False):
    # Dataset membership is omitted only by explicit request. All other
    # configuration dimensions are filtered before constructing numeric inputs.
    columns = POOLED_CONFIGURATION_COLUMNS if all_datasets else CONFIGURATION_COLUMNS
    for configuration, group in selected.groupby(list(columns), sort=True, observed=True):
        values = dict(zip(columns, configuration))
        configuration_values = {
            column: ("all_datasets" if column == "dataset_root" and all_datasets else values[column])
            for column in CONFIGURATION_COLUMNS
        }
        configuration_values["roi_statistic"] = resolve_roi_statistic(group)
        # Preserve source dataset_root values in group for sample provenance.
        yield configuration_values, group


def _validate_pooled_cohorts(selected):
    # Repeated configuration records are expected; only inspect memberships,
    # without deduplicating the observation data used for correlations.
    membership = selected[[*SERIES_COLUMNS, "dataset_root"]].drop_duplicates()
    overlap = membership.duplicated(list(SERIES_COLUMNS), keep=False)
    if overlap.any():
        detail = membership.loc[overlap].to_dict(orient="records")
        raise ValueError(
            "Cannot pool overlapping treatment series across datasets; "
            f"each (person_id, series_num) must belong to one source dataset: {detail!r}"
        )
    expected = set(selected["dataset_root"].unique())
    missing = []
    for configuration, group in _groups(selected, all_datasets=True):
        absent = expected - set(group["dataset_root"].unique())
        if absent:
            missing.append({"configuration": configuration,
                            "missing_dataset_roots": sorted(absent)})
    if missing:
        raise ValueError(
            "Cannot pool configurations with missing source datasets; "
            f"every configuration must include {sorted(expected)!r}: {missing!r}"
        )


def _dataset_provenance(group, *, all_datasets):
    counts = {}
    for dataset, records in group.groupby("dataset_root", sort=True, observed=True):
        # Counts are unique identities, including when reporting across many
        # configurations. This summary never replaces the observation table.
        series = records[list(SERIES_COLUMNS)].drop_duplicates()
        counts[dataset] = {
            "n_series": len(series), "n_people": int(series["person_id"].nunique()),
        }
    return {
        "roi_statistic": resolve_roi_statistic(group),
        "dataset_mode": "pooled" if all_datasets else "separate",
        "source_dataset_roots": sorted(counts),
        "source_dataset_counts": counts,
    }


def _print_cohort_summary(cohorts, source_metadata, *, values, skip_permutations):
    pooled = source_metadata["dataset_mode"] == "pooled"
    choice = "--all-datasets" if pooled else "default; datasets remain separate"
    print(f"Dataset mode: {source_metadata['dataset_mode']} ({choice}).", flush=True)
    columns = POOLED_CONFIGURATION_COLUMNS if pooled else CONFIGURATION_COLUMNS
    print(f"Grouping dimensions: {', '.join(columns)}; value families: {values}.", flush=True)
    print("Source datasets (unique series/people across configurations): "
          + _json(source_metadata["source_dataset_counts"]), flush=True)
    print("Recorded field values are used directly; dataset effects and repeated-person "
          "dependence are unadjusted.", flush=True)
    if skip_permutations:
        print("Permutation tests: skipped.", flush=True)
    else:
        print("Permutation shuffles: across all series in each analysis group; "
              "no source-dataset restrictions.", flush=True)
    for cohort in cohorts:
        print(f"Configuration {_json(cohort['configuration'])}: "
              f"{cohort['n_series']} series / {cohort['n_people']} people; "
              f"contributors={_json(cohort['source_dataset_counts'])}", flush=True)


def _group_inputs(group, configuration, selections, outcome):
    indexed = group.set_index(list(SERIES_COLUMNS)).sort_index()
    if indexed.index.has_duplicates:
        raise ValueError(f"configuration={configuration!r}: duplicate treatment-series observation keys.")
    if len(indexed) < 3:
        raise ValueError(f"configuration={configuration!r}: at least three observations are required.")
    columns = [outcome, *[c for features in selections.values() for c in features.values()]]
    if len(columns) != len(set(columns)):
        raise ValueError(f"configuration={configuration!r}: outcome must not be a selected predictor.")
    # Validation is deliberately local to this configuration, including errors.
    for column in columns:
        try:
            numeric = pd.to_numeric(indexed[column], errors="raise")
            if np.iscomplexobj(numeric.to_numpy()):
                raise ValueError("Complex values.")
            data = numeric.to_numpy(dtype=float, na_value=np.nan)
        except (TypeError, ValueError) as error:
            raise ValueError(f"configuration={configuration!r}, feature={column!r}: values must be real numeric values.") from error
        if not np.isfinite(data).all():
            raise ValueError(f"configuration={configuration!r}, feature={column!r}: missing or nonfinite values.")
        if np.all(data == data[0]):
            raise ValueError(f"configuration={configuration!r}, feature={column!r}: constant values cannot be correlated.")
        indexed[column] = numeric
    return indexed


def _prepare_region_labels(selections, region_labels_path, roi_level="parcel"):
    labels = load_hcp_region_labels(region_labels_path, roi_level=roi_level)
    # Validate selected feature identifiers before any numerical calculation or
    # output creation. This contains no observation rows or predictor values.
    for features in selections.values():
        annotate_hcp_regions(pd.DataFrame({
            "x": list(features.values()), "roi_level": roi_level,
        }), labels)
    return labels


def _analyze_groups(selected, selections, *, outcome, n_permutations, seed, batch_size,
                    region_labels: HCPRegionLabels,
                    skip_permutations=False, all_datasets=False):
    for configuration, group in _groups(selected, all_datasets=all_datasets):
        indexed = _group_inputs(group, configuration, selections, outcome)
        dataset_metadata = _dataset_provenance(group, all_datasets=all_datasets)
        for family, features in selections.items():
            try:
                audit = correlate_predictors(
                    indexed[list(features.values())], indexed[outcome],
                    n_permutations=n_permutations, seed=seed, batch_size=batch_size,
                    skip_permutations=skip_permutations,
                )
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"configuration={configuration!r}, value_type={family!r}: {error}") from error
            result = audit.results.copy()
            labels = {column: label for label, column in features.items()}
            for column, value in configuration.items():
                result[column] = value
            result["value_type"] = family
            result["roi_level"] = region_labels.roi_level
            result["roi_org"] = result["x"].map(labels)
            result["roi"] = result["roi_org"].str[3:]
            result["hemi"] = result["roi_org"].str[:2].str.upper()
            result = annotate_hcp_regions(result, region_labels)
            result["metric"] = configuration["roi_statistic"]
            result["n_series"] = len(indexed)
            result["n_people"] = indexed.index.get_level_values("person_id").nunique()
            result["dataset_mode"] = dataset_metadata["dataset_mode"]
            result["source_dataset_roots"] = _json(dataset_metadata["source_dataset_roots"])
            result["source_dataset_counts"] = _json(dataset_metadata["source_dataset_counts"])
            result["sample_unit"] = "person_id,series_num"
            result["samples_assumed_independent"] = True
            result["repeated_person_adjustment"] = "none"
            result["covariate_adjustment"] = "none"
            result["multiple_testing_adjustment"] = "none"
            result["excluded_parcels"] = _json(EXCLUDED_PARCELS)
            # Keep recorded metadata, never dereference any recorded path.
            feature_columns = [c for c in indexed.columns if isinstance(c, str) and re.search(r"_(?:scaled_)?(?:lh|rh)\.", c)]
            metadata = indexed.drop(columns=feature_columns).reindex(audit.sample_keys).reset_index()
            yield HCPResult(configuration, family, result, audit, metadata, EXCLUDED_PARCELS)


def iter_hcp_correlations(
    master: pd.DataFrame, *, field_name: str = "magnE_mean", outcome: str = "cgi_change",
    values: str = "both", n_permutations: int = 9999, seed: int = 42, batch_size: int = 256,
    skip_permutations: bool = False,
    all_datasets: bool = False,
    region_labels_path: str | Path | None = None,
) -> Iterator[HCPResult]:
    """Yield results per configuration/family, separating datasets by default.

    The ROI count and level are discovered from the master. Missing roi_level
    means legacy parcel input; parcel/cortex levels cannot be mixed. Only the
    two explicitly named unknown parcels are excluded from parcel inputs.
    Set skip_permutations=True for ordinary Spearman tests without resampling.
    With all_datasets=True, pool source datasets before calculating ranks while
    retaining every other configuration dimension. Overlapping series and
    configurations missing any source dataset raise errors.
    Labels are loaded once from region_labels_path, or the configured HCP region
    list. Cortex labels are grouped by Cortex_ID and hemisphere. Identifiers
    remain unchanged and display names are added as roi_name.
    """
    selected, selections = _prepare_master(master, field_name, outcome, values,
                                           all_datasets=all_datasets)
    region_labels = _prepare_region_labels(selections, region_labels_path,
                                           resolve_roi_level(selected))
    yield from _analyze_groups(selected, selections, outcome=outcome,
                              n_permutations=n_permutations, seed=seed, batch_size=batch_size,
                              region_labels=region_labels,
                              skip_permutations=skip_permutations, all_datasets=all_datasets)


def _new_output_dir(master_path, output_dir):
    if output_dir is not None:
        destination = Path(output_dir).expanduser().absolute()
        destination.mkdir(parents=True, exist_ok=False)
        return destination
    timestamp = datetime.now(ZoneInfo("America/Chicago")).strftime("%Y%m%d_%H%M%S")
    base = master_path.parent / f"spearman_{timestamp}"
    destination = base
    suffix = 1
    while True:
        try:
            destination.mkdir(parents=True, exist_ok=False)
            return destination
        except FileExistsError:
            destination = base.with_name(f"{base.name}_{suffix}")
            suffix += 1


def _filter_significant_results(results: pd.DataFrame) -> pd.DataFrame:
    """Keep rows meeting either the ordinary p-value or squared-rho threshold."""
    keep = (
        results["p_value"].le(SIGNIFICANCE_SELECTION["p_value_max"])
        | results["r_squared"].ge(SIGNIFICANCE_SELECTION["r_squared_min"])
    )
    return results.loc[keep].copy()


def _result_file_manifest(directory, counts):
    return {
        family: {
            "path": f"spearman_{family}.csv",
            "n_hypotheses": count,
            "sha256": sha256((directory / f"spearman_{family}.csv").read_bytes()).hexdigest(),
        }
        for family, count in counts.items()
    }


def run_hcp_correlations(
    master_path: str | Path, *, field_name: str = "magnE_mean", outcome: str = "cgi_change",
    values: str = "both", n_permutations: int = 9999, seed: int = 42, batch_size: int = 256,
    output_dir: str | Path | None = None,
    skip_permutations: bool = False,
    all_datasets: bool = False,
    region_labels_path: str | Path | None = None,
) -> Path:
    """Save separate CSVs and compressed per-configuration audit sidecars.

    A new output directory is mandatory, including when explicitly supplied.
    All input groups are validated before creating it. A complete manifest is
    written last; absence of that manifest identifies an interrupted run.
    Null distributions are saved as each group finishes to bound memory use.
    With skip_permutations=True, ordinary results are saved with blank
    permutation p-values and small audit sidecars containing no null samples.
    A significant/ mirror keeps CSV rows with p_value <= 0.05 OR
    r_squared >= 0.1 and copies full audit sidecars to preserve their indices.
    Dataset grouping and contributor counts are reported before calculation.
    all_datasets=True pools observations across source datasets only, without
    dataset adjustment or stratification of outcome permutations.
    Region-list labels are validated before output creation. The lookup path,
    hash and explicit aliases are recorded in manifests and audit sidecars.
    """
    source = Path(master_path).expanduser().resolve(strict=True)
    if output_dir is not None and Path(output_dir).expanduser().exists():
        raise FileExistsError(f"Output directory already exists; refusing to overwrite: {output_dir}")
    contents = source.read_bytes()
    header = next(csv.reader(io.StringIO(contents.decode("utf-8-sig"))), [])
    if len(header) != len(set(header)):
        raise ValueError("Master CSV contains duplicate column names.")
    master = pd.read_csv(io.BytesIO(contents), dtype={"person_id": str})
    selected, selections = _prepare_master(master, field_name, outcome, values,
                                           all_datasets=all_datasets)
    roi_level = resolve_roi_level(selected)
    region_labels = _prepare_region_labels(selections, region_labels_path, roi_level)
    cohort_summaries = []
    for configuration, group in _groups(selected, all_datasets=all_datasets):
        indexed = _group_inputs(group, configuration, selections, outcome)
        cohort_summaries.append({
            "configuration": configuration, "n_series": len(indexed),
            "n_people": int(indexed.index.get_level_values("person_id").nunique()),
            **_dataset_provenance(group, all_datasets=all_datasets),
        })
    for name, value in (("n_permutations", n_permutations), ("batch_size", batch_size)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")

    dataset_metadata = _dataset_provenance(selected, all_datasets=all_datasets)
    _print_cohort_summary(cohort_summaries, dataset_metadata, values=values,
                         skip_permutations=skip_permutations)
    print(f"ROI level: {roi_level}; ROIs per value family: "
          + _json({family: len(features) for family, features in selections.items()}),
          flush=True)
    label_description = ("regionLongName copied exactly" if roi_level == "parcel"
                         else "Cortex_ID groups; hemisphere-specific cortex names")
    print(f"ROI labels: {region_labels.provenance['source_path']} "
          f"({label_description}; aliases="
          + _json(region_labels.provenance["aliases"]) + ").", flush=True)
    print("Retained atlas columns: " + ", ".join(region_labels.metadata_columns) + ".",
          flush=True)
    destination = _new_output_dir(source, output_dir)
    audit_directory = destination / "audit"
    audit_directory.mkdir()
    significant_directory = destination / "significant"
    significant_directory.mkdir()
    (significant_directory / "audit").mkdir()
    source_hash = sha256(contents).hexdigest()
    settings = dict(field_name=field_name, outcome=outcome, values=values, roi_level=roi_level,
                    roi_statistic=resolve_roi_statistic(selected),
                    n_permutations=int(n_permutations), seed=int(seed), batch_size=int(batch_size),
                    skip_permutations=skip_permutations, all_datasets=bool(all_datasets))
    provenance = {"source_master_path": str(source), "source_master_sha256": source_hash}
    outputs = {}
    significant_outputs = {}
    configuration_numbers = {}
    summaries = []
    significant_summaries = []
    for group_result in _analyze_groups(selected, selections, outcome=outcome,
                                        n_permutations=n_permutations, seed=seed, batch_size=batch_size,
                                        region_labels=region_labels,
                                        skip_permutations=skip_permutations, all_datasets=all_datasets):
        config = group_result.configuration
        config_key = tuple(config.values())
        if config_key not in configuration_numbers:
            configuration_numbers[config_key] = len(configuration_numbers) + 1
        number = configuration_numbers[config_key]
        relative_path = f"audit/configuration_{number:04d}_{group_result.value_type}.npz"
        audit = group_result.audit
        group_metadata = _dataset_provenance(group_result.sample_metadata,
                                             all_datasets=all_datasets)
        results = group_result.results.assign(
            **provenance, permutation_audit_path=relative_path,
            permutation_feature_index=np.arange(len(audit.results)),
        )
        audit_metadata = {"configuration": config, "value_type": group_result.value_type,
                          "roi_level": roi_level,
                          **provenance, **group_metadata, "settings": settings,
                          "region_labels": region_labels.provenance,
                          "result_metadata": audit.results.to_dict(orient="records")}
        # No object arrays: all sidecars can be read with allow_pickle=False.
        with (destination / relative_path).open("xb") as handle:
            np.savez_compressed(
                handle, null_distributions=audit.null_distributions,
                x_ranks=audit.x_ranks, y_ranks=audit.y_ranks,
                feature_names=np.asarray(audit.results["x"].tolist(), dtype=str),
                feature_roi_names=np.asarray(results["roi_name"].tolist(), dtype=str),
                feature_atlas_metadata_json=np.asarray(
                    results[["roi_level", "roi_name", *region_labels.metadata_columns]].to_json(orient="records")
                ),
                sample_keys_json=np.asarray(audit.sample_keys.to_frame(index=False).to_json(orient="records")),
                sample_metadata_json=np.asarray(group_result.sample_metadata.to_json(orient="records", date_format="iso")),
                excluded_parcels_json=np.asarray(_json(EXCLUDED_PARCELS)),
                audit_metadata_json=np.asarray(_json(audit_metadata)),
            )
        family = group_result.value_type
        output_path = destination / f"spearman_{family}.csv"
        first = family not in outputs
        with output_path.open("x" if first else "a", newline="") as handle:
            results.to_csv(handle, index=False, header=first)
        outputs[family] = outputs.get(family, 0) + len(results)
        filtered = _filter_significant_results(results)
        filtered_path = significant_directory / output_path.name
        filtered_first = family not in significant_outputs
        with filtered_path.open("x" if filtered_first else "a", newline="") as handle:
            filtered.to_csv(handle, index=False, header=filtered_first)
        significant_outputs[family] = significant_outputs.get(family, 0) + len(filtered)
        # Keep complete audit arrays and original feature indices. The same
        # relative audit paths then resolve inside either output directory.
        shutil.copy2(destination / relative_path, significant_directory / relative_path)
        summary = {"configuration": config, "value_type": family, "roi_level": roi_level,
                   **group_metadata,
                   "n_series": int(results["n_series"].iloc[0]),
                   "n_people": int(results["n_people"].iloc[0]),
                   "n_features": len(results), "audit_path": relative_path,
                   "audit_sha256": sha256((destination / relative_path).read_bytes()).hexdigest()}
        summaries.append(summary)
        significant_summaries.append({**summary, "n_features": len(filtered),
                                      "audit_n_features": len(results)})

    manifest = {
        "schema_version": 1, "status": "complete",
        "created_at": datetime.now(ZoneInfo("America/Chicago")).isoformat(),
        **provenance, "settings": settings, "excluded_parcels": list(EXCLUDED_PARCELS),
        **dataset_metadata, "roi_level": roi_level,
        "region_labels": region_labels.provenance,
        "n_configurations": len(configuration_numbers),
        "n_hypotheses": sum(outputs.values()),
        "results": _result_file_manifest(destination, outputs),
        "groups": summaries,
        "software_versions": {"python": platform.python_version(), "numpy": np.__version__,
                              "pandas": pd.__version__, "scipy": scipy.__version__},
        "sample_unit": "person_id,series_num", "samples_assumed_independent": True,
        "repeated_person_adjustment": "none", "covariate_adjustment": "none",
        "multiple_testing_adjustment": "none",
        "sidecar_schema": {"null_distributions": "features x resamples",
                           "x_ranks": "samples x features", "y_ranks": "samples",
                           "feature_names": "original feature names indexed by CSV permutation_feature_index",
                           "feature_roi_names": "ROI display names in the same order as feature_names",
                           "feature_atlas_metadata_json": "ordered roi_level, roi_name and atlas/group metadata records (scalar JSON)",
                           "sample_keys_json": "ordered sample key records (scalar JSON)",
                           "sample_metadata_json": "ordered source metadata records (scalar JSON)",
                           "audit_metadata_json": "configuration, settings and scalar result audit (scalar JSON)"},
    }
    significant_manifest = {
        **manifest,
        "selection": SIGNIFICANCE_SELECTION.copy(),
        "source_run": "..",
        "source_n_hypotheses": manifest["n_hypotheses"],
        "n_hypotheses": sum(significant_outputs.values()),
        "results": _result_file_manifest(significant_directory, significant_outputs),
        "groups": significant_summaries,
        "audit_arrays": "Complete original feature arrays; index with permutation_feature_index, not filtered row position.",
    }
    with (significant_directory / "manifest.json").open("x") as handle:
        handle.write(_json(significant_manifest) + "\n")
    manifest["significant"] = {
        "path": "significant",
        "selection": SIGNIFICANCE_SELECTION.copy(),
        "n_hypotheses": significant_manifest["n_hypotheses"],
    }
    with (destination / "manifest.json").open("x") as handle:
        handle.write(_json(manifest) + "\n")
    return destination
