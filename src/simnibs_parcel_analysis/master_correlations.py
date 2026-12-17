"""Atlas-independent Spearman workflows for prepared wide master tables.

Clinical joins and field extraction are never reconstructed. Column selection,
configuration grouping, optional feature annotations, and serialization wrap
the shared keyed permutation engine in :mod:`.correlations`.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
import io
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import scipy

from .correlations import CorrelationResult, correlate_predictors
from .field_normalization import normalize_global_field


DEFAULT_GROUP_COLUMNS = (
    "atlas", "roi_level", "roi_statistic", "normalization_method", "normalization_column", "normed_global_field",
    "asf", "dataset_root", "model_type_dir", "step", "threshold", "field_name",
)
_SPATIAL_COLUMNS = ("atlas", "roi_level", "roi_statistic", "normalization_method", "normalization_column", "normed_global_field")
_RESULT_COLUMNS = {
    "x", "y", "n", "rho", "rho_abs", "r_squared", "p_value", "p_permutation",
    "numpy_version", "scipy_version", "group_id", "value_type", "n_input",
    "n_dropped", "n_people", "source_master_path", "source_master_sha256",
    "status", "reason", "sample_cohort_id",
}


@dataclass
class MasterCorrelationResult:
    """One configuration and feature family, with ordered numerical audits."""

    group_id: str
    configuration: dict
    value_type: str
    results: pd.DataFrame
    audit: CorrelationResult
    sample_metadata: pd.DataFrame
    dropped_samples: pd.DataFrame
    n_input: int
    cohort_index: int | None = None


def _json(value):
    def encode(item):
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(f"Cannot serialize {type(item).__name__}.")
    return json.dumps(value, default=encode, allow_nan=False, sort_keys=True)


def _names(names, label, *, allow_empty=False):
    if isinstance(names, str):
        raise ValueError(f"{label} must be a list of column names.")
    names = list(names)
    if ((not names and not allow_empty) or len(set(names)) != len(names)
            or any(not isinstance(name, str) or not name or name != name.strip() for name in names)):
        raise ValueError(f"{label} must contain unique nonempty column names without surrounding whitespace.")
    return names


def _read_csv(path, *, text_columns=(), all_text=False):
    contents = Path(path).read_bytes()
    header = next(csv.reader(io.StringIO(contents.decode("utf-8-sig"))), [])
    _names(header, "CSV header")
    return pd.read_csv(
        io.BytesIO(contents), dtype=str if all_text else {column: str for column in text_columns},
        keep_default_na=False, na_values=None if all_text else ["", "NaN", "nan"],
    ), contents


def _metadata_table(metadata):
    if metadata is None:
        return pd.DataFrame(columns=["x"])
    if not isinstance(metadata, pd.DataFrame) or metadata.columns.has_duplicates:
        raise ValueError("Feature metadata must be a table with unique columns.")
    if "x" not in metadata:
        raise ValueError("Feature metadata needs an x column containing exact feature column names.")
    if metadata["x"].isna().any():
        raise ValueError("Feature metadata contains missing x keys.")
    _names(metadata["x"].tolist(), "Feature metadata x keys", allow_empty=True)
    return metadata.copy()


def _select_features(master, field_name, values, features, feature_prefixes, metadata):
    if features is not None and feature_prefixes:
        raise ValueError("Use --features or --feature-prefix, not both.")
    if features is not None:
        selections = {"custom": _names(features, "features")}
    elif feature_prefixes:
        prefixes = _names(feature_prefixes, "feature_prefixes")
        unmatched = [prefix for prefix in prefixes if not any(column.startswith(prefix) for column in master)]
        if unmatched:
            raise ValueError(f"Feature prefixes match no columns: {unmatched}")
        selections = {"custom": sorted(column for column in master if column.startswith(tuple(prefixes)))}
    else:
        if values not in ("raw", "scaled", "both"):
            raise ValueError("values must be raw, scaled, or both.")
        if not isinstance(field_name, str) or not field_name or field_name != field_name.strip():
            raise ValueError("field_name must be nonempty without surrounding whitespace.")
        raw_prefix, scaled_prefix = f"{field_name}_", f"{field_name}_scaled_"
        # A supplied x-keyed lookup can describe arbitrary ROI naming schemes.
        # Without it, the established hemisphere prefixes avoid selecting global
        # means or other numeric covariates as ROI features.
        metadata_raw = [name for name in metadata["x"]
                        if name in master and name.startswith(raw_prefix) and not name.startswith(scaled_prefix)]
        conventional_raw = {name for name in master if name.startswith((raw_prefix + "lh.", raw_prefix + "rh."))
                            and name[len(raw_prefix):] not in ("lh.???", "rh.???")}
        conventional_scaled = {name for name in master if name.startswith((scaled_prefix + "lh.", scaled_prefix + "rh."))
                               and name[len(scaled_prefix):] not in ("lh.???", "rh.???")}
        # Optional annotations cannot remove otherwise discoverable features.
        raw = sorted(conventional_raw | set(metadata_raw))
        scaled = sorted(conventional_scaled | {
            scaled_prefix + name[len(raw_prefix):] for name in metadata_raw
            if scaled_prefix + name[len(raw_prefix):] in master
        })
        selections = {family: columns for family, columns in (("raw", raw), ("scaled", scaled))
                      if values == "both" or family == values}
        if values == "both" and {name[len(raw_prefix):] for name in raw} != {
                name[len(scaled_prefix):] for name in scaled}:
            raise ValueError("Raw/scaled feature coverage differs.")
    for family, columns in selections.items():
        if not columns:
            raise ValueError(f"No {family} features selected; supply --features, --feature-prefix, or x-keyed feature metadata.")
        if missing := set(columns) - set(master):
            raise ValueError(f"Selected feature columns are absent: {sorted(missing)}")
    return selections


def _feature_metadata(selections, metadata, field_name):
    lookup = metadata.set_index("x")
    rows = []
    for family, columns in selections.items():
        for column in columns:
            key = column
            if key not in lookup.index and column.startswith(f"{field_name}_scaled_"):
                key = f"{field_name}_" + column[len(f"{field_name}_scaled_"):]
            row = {"x": column}
            if key in lookup.index:
                row.update(lookup.loc[key].to_dict())
            rows.append(row)
    return pd.DataFrame(rows).drop_duplicates("x").reset_index(drop=True)


def _prepare(master, *, field_name, outcome, values, features, feature_prefixes,
             group_columns, sample_columns, all_datasets, feature_metadata, missing,
             global_field_normalization="as-is"):
    if not isinstance(master, pd.DataFrame):
        raise TypeError("master must be a DataFrame.")
    _names(master.columns, "Master columns")
    if master.empty:
        raise ValueError("Master contains no observations.")
    if missing not in ("error", "drop", "per-feature"):
        raise ValueError("missing must be error, drop, or per-feature.")
    if not isinstance(all_datasets, (bool, np.bool_)):
        raise ValueError("all_datasets must be a boolean.")
    if outcome not in master:
        raise ValueError(f"Outcome column is absent: {outcome!r}")
    selected = master.copy()
    if missing == "per-feature" and {"analysis_features", "analysis_value_type", "sample_cohort_id"}.intersection(selected):
        raise ValueError("Master columns conflict with per-feature sample audit columns.")
    if features is None and not feature_prefixes and "field_name" in selected:
        selected = selected.loc[selected["field_name"].eq(field_name)].copy()
        if selected.empty:
            raise ValueError(f"No master rows for field_name={field_name!r}.")
    if "roi_statistic" not in selected:
        selected["roi_statistic"] = "mean"
    elif not selected["roi_statistic"].map(
        lambda value: isinstance(value, str) and bool(value) and value == value.strip()
    ).all():
        raise ValueError("roi_statistic must contain complete, nonempty strings without surrounding whitespace.")
    metadata = _metadata_table(feature_metadata)
    selections = _select_features(selected, field_name, values, features, feature_prefixes, metadata)
    columns = list(dict.fromkeys(column for family in selections.values() for column in family))
    if outcome in columns:
        raise ValueError("Outcome must not be a selected feature.")
    selected = normalize_global_field(selected, columns, field_name=field_name,
                                      mode=global_field_normalization)
    if sample_columns is None:
        sample_columns = (["person_id", "series_num"] if {"person_id", "series_num"} <= set(selected)
                          else ["sample_id"] if "sample_id" in selected else None)
        if sample_columns is None:
            raise ValueError("Supply --sample-columns to identify unique observations.")
    sample_columns = _names(sample_columns, "sample_columns")
    if conflict := set(sample_columns).intersection({"group_id", "missing_columns"}):
        raise ValueError(f"Sample columns conflict with reserved audit columns: {sorted(conflict)}")
    if "group_id" in selected:
        raise ValueError("Master column 'group_id' conflicts with the generated audit group identifier; rename it before analysis.")
    groups = ([name for name in DEFAULT_GROUP_COLUMNS if name in selected] if group_columns is None
              else _names(group_columns, "group_columns", allow_empty=True))
    # Spatial/normalization metadata always separate hypotheses, even when the
    # caller customizes simulation grouping.
    groups += [name for name in _SPATIAL_COLUMNS if name in selected and name not in groups]
    pool_datasets = all_datasets and "dataset_root" in selected
    if pool_datasets:
        groups = [name for name in groups if name != "dataset_root"]
    required = set(groups + sample_columns)
    if absent := required - set(selected):
        raise ValueError(f"Grouping/sample columns are absent: {sorted(absent)}")
    metadata_columns = {f"feature_{name}" for name in metadata if name != "x"}
    conflicts = [name for name in groups if name in _RESULT_COLUMNS | metadata_columns or name.startswith("permutation_")]
    if conflicts:
        raise ValueError(f"Grouping columns conflict with reserved result columns: {conflicts}")
    if set(groups).intersection([outcome, *columns]) or set(sample_columns).intersection([outcome, *columns]):
        raise ValueError("Outcome/features cannot also be grouping or sample columns.")
    if "normalization_column" in selected:
        selected["normalization_column"] = selected["normalization_column"].fillna("")
        if ({"normalization_method", "normalization_column"}.issubset(master.columns)
                or global_field_normalization != "as-is"):
            invalid = (~selected["normalization_method"].isin(("none", "unknown"))
                       & selected["normalization_column"].eq(""))
            if invalid.any():
                raise ValueError("Normalized master rows require a nonempty normalization_column.")
    for name in required | ({"dataset_root"} if pool_datasets else set()):
        if name in ("normalization_column", "normed_global_field"):
            continue
        invalid = selected[name].isna() | selected[name].map(lambda value: isinstance(value, str) and not value.strip())
        if invalid.any():
            raise ValueError(f"Missing or blank grouping/sample identifiers in {name!r}.")
    numeric = [outcome, *columns]
    for name in numeric:
        try:
            column = pd.to_numeric(selected[name], errors="raise")
            if np.iscomplexobj(column.to_numpy()):
                raise ValueError("Complex values.")
            selected[name] = column.to_numpy(dtype=float, na_value=np.nan)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"Column {name!r} must contain real numeric values.") from error
        if missing == "per-feature" and np.isinf(selected[name].to_numpy()).any():
            raise ValueError(f"Column {name!r} contains infinite values; per-feature mode permits NaN only.")
    # The same keyed sample cannot acquire different outcomes in another run,
    # even when the caller elects to discard incomplete observations later.
    counts = selected.groupby(sample_columns, dropna=False)[outcome].nunique(dropna=False)
    if counts.gt(1).any():
        raise ValueError("Inconsistent outcomes for the same sample across configuration records.")
    grouped = (selected.groupby(groups, dropna=False, sort=True, observed=True)
               if groups else [((), selected)])
    prepared = []
    for number, (key, frame) in enumerate(grouped, start=1):
        configuration = dict(zip(groups, key if isinstance(key, tuple) else (key,)))
        if "normed_global_field" in configuration:
            flag = configuration["normed_global_field"]
            configuration["normed_global_field"] = None if pd.isna(flag) else bool(flag)
        for name in ("source_normalization_method", "source_normalization_column"):
            observed = frame[name].drop_duplicates().tolist()
            if len(observed) == 1:
                configuration[name] = observed[0]
        if pool_datasets:
            configuration["dataset_root"] = "all_datasets"
        group_id = f"group_{number:04d}"
        indexed = frame.set_index(sample_columns, drop=False)
        if indexed.index.has_duplicates:
            raise ValueError(f"configuration={configuration}: duplicate sample keys; pooling cannot duplicate observations.")
        try:
            indexed = indexed.sort_index()
        except TypeError as error:
            raise ValueError("Sample keys must support stable sorting.") from error
        if missing == "per-feature":
            # Keep every observation here. Each predictor gets its own finite
            # outcome/predictor cohort, including an empty audited cohort.
            dropped = pd.DataFrame(columns=[*sample_columns, "missing_columns"])
            prepared.append((group_id, configuration, indexed, dropped, len(indexed)))
            continue
        invalid = ~np.isfinite(indexed[numeric].to_numpy(dtype=float))
        incomplete = invalid.any(axis=1)
        if incomplete.any() and missing == "error":
            bad_columns = [numeric[index] for index in np.flatnonzero(invalid.any(axis=0))]
            raise ValueError(f"configuration={configuration}: missing or nonfinite values in {bad_columns}; use --missing drop for complete-case analysis.")
        dropped = indexed.loc[incomplete, sample_columns].reset_index(drop=True)
        dropped["missing_columns"] = [
            _json([numeric[index] for index in np.flatnonzero(mask)]) for mask in invalid[incomplete]
        ]
        complete = indexed.loc[~incomplete].copy()
        if len(complete) < 3:
            raise ValueError(f"configuration={configuration}: at least three complete observations are required.")
        for name in numeric:
            if complete[name].nunique() < 2:
                raise ValueError(f"configuration={configuration}: constant column cannot be correlated: {name!r}.")
        prepared.append((group_id, configuration, complete, dropped, len(indexed)))
    if not prepared:
        raise ValueError("No observed configuration groups remain.")
    return selections, prepared, sample_columns, groups, _feature_metadata(selections, metadata, field_name)


def _settings(n_permutations, seed, batch_size, skip_permutations):
    for name, value, minimum in (("n_permutations", n_permutations, 1), ("seed", seed, 0), ("batch_size", batch_size, 1)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    if not isinstance(skip_permutations, (bool, np.bool_)):
        raise ValueError("skip_permutations must be a boolean.")


def _untested_audit(frame, features, outcome, reason, *, n_permutations, seed, batch_size,
                    skip_permutations):
    """Keep an explicit row and keyed empty numerical audit for an untestable ROI."""
    row = {
        "y": outcome, "n": len(frame), "status": "skipped", "reason": reason,
        **{name: np.nan for name in ("rho", "rho_abs", "r_squared", "p_value", "p_permutation",
                                     "permutation_statistic")},
        "permutation_enabled": not skip_permutations,
        "permutation_type": "pairings", "permutation_vectorized": True,
        "permutation_n_resamples_requested": n_permutations,
        "permutation_n_resamples_actual": 0,
        "permutation_batch_requested": batch_size, "permutation_batch_effective": 0,
        "permutation_alternative": "two-sided", "permutation_axis": 0,
        "permutation_seed": seed, "permutation_rng_bit_generator": None,
        "permutation_rng_initial_state": None, "permutation_exact": None,
        "permutation_add_one_correction": None,
        "permutation_statistic_definition": "dot product of centered, L2-normalized average ranks",
        "permutation_two_sided_convention": "min(1, 2 * min(p_less, p_greater))",
        "permutation_multiple_testing_adjustment": "none",
        "numpy_version": np.__version__, "scipy_version": scipy.__version__,
    }
    return CorrelationResult(
        pd.DataFrame([dict(row, x=feature) for feature in features]),
        np.empty((len(features), 0)), np.full((len(frame), len(features)), np.nan),
        np.full(len(frame), np.nan), frame.index.copy(),
    )


def _feature_cohorts(frame, columns, sample_columns, outcome):
    # Features with the same observation mask can share the existing matrix
    # audit and seeded shuffles. Different masks always receive separate audits.
    cohorts = {}
    predictors = frame[columns].to_numpy(dtype=float)
    response = frame[outcome].to_numpy(dtype=float)
    missing_response = np.isnan(response)
    for feature, predictor in zip(columns, predictors.T):
        missing_predictor = np.isnan(predictor)
        incomplete = missing_response | missing_predictor
        complete = ~incomplete
        if missing_predictor.all():
            reason = "all_missing_predictor"
        elif missing_response.all():
            reason = "all_missing_outcome"
        elif complete.sum() < 3:
            reason = "insufficient_observations"
        elif np.unique(predictor[complete]).size < 2:
            reason = "constant_predictor"
        elif np.unique(response[complete]).size < 2:
            reason = "constant_outcome"
        else:
            reason = ""
        key = (incomplete.tobytes(), reason)
        if key not in cohorts:
            cohorts[key] = ([], incomplete, reason)
        cohorts[key][0].append(feature)
    for index, (features, incomplete, reason) in enumerate(cohorts.values(), start=1):
        numeric = frame[[outcome, *features]]
        dropped = frame.loc[incomplete, sample_columns].reset_index(drop=True)
        dropped["missing_columns"] = [
            _json([name for name, absent in zip(numeric, mask) if absent])
            for mask in numeric.loc[incomplete].isna().to_numpy()
        ]
        yield index, features, frame.loc[~incomplete], dropped, reason


def _analyze(selections, prepared, sample_columns, metadata, *, outcome, n_permutations,
             seed, batch_size, skip_permutations, missing):
    selected_predictors = {column for columns in selections.values() for column in columns}
    for group_id, configuration, frame, dropped, n_input in prepared:
        for family, columns in selections.items():
            cohorts = (_feature_cohorts(frame, columns, sample_columns, outcome)
                       if missing == "per-feature" else [(None, columns, frame, dropped, "")])
            for cohort_index, selected_columns, complete, excluded, reason in cohorts:
                if reason:
                    audit = _untested_audit(
                        complete, selected_columns, outcome, reason,
                        n_permutations=n_permutations, seed=seed, batch_size=batch_size,
                        skip_permutations=skip_permutations,
                    )
                else:
                    audit = correlate_predictors(
                        complete[selected_columns], complete[outcome], n_permutations=n_permutations,
                        seed=seed, batch_size=batch_size, skip_permutations=skip_permutations,
                    )
                results = audit.results.copy()
                results["status"] = "skipped" if reason else "ok"
                results["reason"] = reason
                for column, value in configuration.items():
                    if column in results:
                        raise ValueError(f"Grouping column conflicts with a result column: {column!r}")
                    results[column] = value
                results["group_id"] = group_id
                results["value_type"] = family
                results["n_input"] = n_input
                results["n_dropped"] = len(excluded)
                if cohort_index is not None:
                    results["sample_cohort_id"] = f"{group_id}_{family}_cohort_{cohort_index:04d}"
                if "person_id" in complete:
                    results["n_people"] = complete["person_id"].nunique()
                extra = metadata.rename(columns={name: f"feature_{name}" for name in metadata if name != "x"})
                results = results.merge(extra, on="x", how="left", sort=False, validate="one_to_one")
                sample_metadata_columns = (
                    [column for column in complete
                     if column not in selected_predictors or column in selected_columns]
                    if missing == "per-feature" else complete.columns
                )
                yield MasterCorrelationResult(
                    group_id, configuration, family, results, audit,
                    complete.loc[audit.sample_keys, sample_metadata_columns].reset_index(drop=True),
                    excluded, n_input, cohort_index,
                )


def iter_master_correlations(
    master, *, field_name="magnE_mean", outcome="cgi_change", values="both",
    features=None, feature_prefixes=None, group_columns=None, sample_columns=None,
    all_datasets=True, feature_metadata=None, missing="error", n_permutations=9999,
    seed=42, batch_size=256, skip_permutations=False,
    global_field_normalization="as-is",
):
    """Yield tested feature families without any atlas, CSV, or filesystem access.

    Observation keys are explicit. Default grouping uses available simulation,
    atlas, spatial-level, ROI-statistic, and normalization columns, pooling source datasets
    by default. Pass ``all_datasets=False`` to separate them. Complete-case dropping,
    when requested with ``missing='drop'``, uses all selected families together
    within each group. ``missing='per-feature'`` uses finite pairs independently
    for each predictor and keeps untestable predictors with NaN statistics.
    """
    _settings(n_permutations, seed, batch_size, skip_permutations)
    selections, prepared, samples, _, metadata = _prepare(
        master, field_name=field_name, outcome=outcome, values=values, features=features,
        feature_prefixes=feature_prefixes, group_columns=group_columns, sample_columns=sample_columns,
        all_datasets=all_datasets, feature_metadata=feature_metadata, missing=missing,
        global_field_normalization=global_field_normalization,
    )
    yield from _analyze(selections, prepared, samples, metadata, outcome=outcome,
                        n_permutations=n_permutations, seed=seed, batch_size=batch_size,
                        skip_permutations=skip_permutations, missing=missing)


def _new_output(source, output_dir):
    if output_dir is not None:
        destination = Path(output_dir).expanduser().resolve()
        destination.mkdir(parents=True, exist_ok=False)
        return destination
    stamp = datetime.now(ZoneInfo("America/Chicago")).strftime("%Y%m%d_%H%M%S")
    base = source.parent / f"spearman_{stamp}"
    for number in range(10000):
        destination = base if number == 0 else base.with_name(f"{base.name}_{number}")
        try:
            destination.mkdir(parents=True, exist_ok=False)
            return destination
        except FileExistsError:
            continue
    raise FileExistsError(f"Cannot create a fresh correlation run beside {source}")


def run_master_correlations(
    master_path, *, field_name="magnE_mean", outcome="cgi_change", values="both",
    features=None, feature_prefixes=None, group_columns=None, sample_columns=None,
    all_datasets=True, feature_metadata_path=None, missing="error", n_permutations=9999,
    seed=42, batch_size=256, skip_permutations=False, output_dir=None,
    global_field_normalization="as-is", dry_run=False,
):
    """Save a fresh, auditable correlation run from any prepared wide master.

    Explicit columns/prefixes are opaque and use the ``custom`` family. Automatic
    raw/scaled selection uses an optional x-keyed metadata lookup, or established
    ``<field>_lh.``/``<field>_rh.`` prefixes. Source assets are never opened.
    Source datasets are pooled by default; ``all_datasets=False`` separates them.
    All groups are validated before output creation; a completion manifest is
    written last. Permutation null arrays are serialized one family at a time.
    """
    _settings(n_permutations, seed, batch_size, skip_permutations)
    source = Path(master_path).expanduser().resolve(strict=True)
    if output_dir is not None and Path(output_dir).expanduser().exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    sample_hints = sample_columns or ["person_id", "series_num", "sample_id"]
    master, contents = _read_csv(source, text_columns=sample_hints)
    metadata_path = (Path(feature_metadata_path).expanduser().resolve(strict=True)
                     if feature_metadata_path is not None else source.parent / "roi_labels.csv")
    if feature_metadata_path is not None and not metadata_path.is_file():
        raise ValueError(f"Feature metadata must be a regular CSV file: {metadata_path}")
    metadata, metadata_provenance = None, None
    if metadata_path.is_file():
        metadata, lookup_contents = _read_csv(metadata_path, all_text=True)
        metadata_provenance = {"path": str(metadata_path), "sha256": sha256(lookup_contents).hexdigest()}
    selections, prepared, samples, groups, annotated = _prepare(
        master, field_name=field_name, outcome=outcome, values=values, features=features,
        feature_prefixes=feature_prefixes, group_columns=group_columns, sample_columns=sample_columns,
        all_datasets=all_datasets, feature_metadata=metadata, missing=missing,
        global_field_normalization=global_field_normalization,
    )
    if dry_run:
        return {"source_master_path": str(source), "global_field_normalization": global_field_normalization,
                "features": selections, "n_groups": len(prepared),
                "configurations": [configuration for _, configuration, *_ in prepared]}
    destination = _new_output(source, output_dir)
    (destination / "audits").mkdir()
    settings = {
        "field_name": field_name, "outcome": outcome, "values": values,
        "features": features, "feature_prefixes": feature_prefixes,
        "group_columns": groups, "sample_columns": samples,
        "all_datasets": bool(all_datasets), "missing": missing,
        "n_permutations": int(n_permutations), "seed": int(seed), "batch_size": int(batch_size),
        "skip_permutations": bool(skip_permutations),
        "global_field_normalization": global_field_normalization,
    }
    provenance = {"source_master_path": str(source), "source_master_sha256": sha256(contents).hexdigest()}
    outputs, summaries, sample_tables, dropped_tables = [], [], [], []
    seen_groups = set()
    for result in _analyze(
        selections, prepared, samples, annotated, outcome=outcome, n_permutations=n_permutations,
        seed=seed, batch_size=batch_size, skip_permutations=skip_permutations, missing=missing,
    ):
        suffix = f"_cohort_{result.cohort_index:04d}" if result.cohort_index is not None else ""
        relative = f"audits/{result.group_id}_{result.value_type}{suffix}.npz"
        rows = result.results
        rows["permutation_audit_path"] = relative
        rows["permutation_feature_index"] = np.arange(len(rows))
        for name, value in provenance.items():
            rows[name] = value
        keys = result.audit.sample_keys.to_frame(index=False)
        np.savez_compressed(
            destination / relative, null_distributions=result.audit.null_distributions,
            x_ranks=result.audit.x_ranks, y_ranks=result.audit.y_ranks,
            feature_names=np.asarray(result.audit.results["x"].tolist(), dtype=str),
            sample_keys_json=np.asarray(keys.to_json(orient="records")),
            sample_metadata_json=np.asarray(result.sample_metadata.to_json(orient="records")),
            audit_metadata_json=np.asarray(_json({**provenance, "configuration": result.configuration,
                                                  "settings": settings, "value_type": result.value_type,
                                                  "status": rows["status"].tolist(),
                                                  "reason": rows["reason"].tolist()})),
        )
        outputs.append(rows)
        summaries.append({"group_id": result.group_id, **result.configuration,
                          "value_type": result.value_type, "n_input": result.n_input,
                          "n": len(result.sample_metadata), "n_dropped": len(result.dropped_samples),
                          "n_features": len(rows), "permutation_audit_path": relative})
        if missing == "per-feature":
            cohort_id = rows["sample_cohort_id"].iloc[0]
            features = _json(rows["x"].tolist())
            summaries[-1].update(sample_cohort_id=cohort_id, analysis_features=features,
                                 status=rows["status"].iloc[0], reason=rows["reason"].iloc[0])
            sample_tables.append(result.sample_metadata.copy().assign(
                group_id=result.group_id, sample_cohort_id=cohort_id,
                analysis_value_type=result.value_type, analysis_features=features))
            dropped_tables.append(result.dropped_samples.assign(
                group_id=result.group_id, sample_cohort_id=cohort_id,
                analysis_value_type=result.value_type, analysis_features=features))
        elif result.group_id not in seen_groups:
            sample_tables.append(result.sample_metadata.copy().assign(group_id=result.group_id))
            dropped_tables.append(result.dropped_samples.assign(group_id=result.group_id))
        seen_groups.add(result.group_id)
        print(f"{result.group_id} {result.value_type}: n={len(result.sample_metadata)}, "
              f"features={len(rows)}, dropped={len(result.dropped_samples)}", flush=True)
    combined = pd.concat(outputs, ignore_index=True)
    combined.to_csv(destination / "spearman.csv", index=False, na_rep="NaN")
    result_files = ["spearman.csv"]
    for family, rows in combined.groupby("value_type", sort=False):
        filename = f"spearman_{family}.csv"
        rows.to_csv(destination / filename, index=False, na_rep="NaN")
        result_files.append(filename)
    pd.DataFrame(summaries).to_csv(destination / "group_summary.csv", index=False, na_rep="NaN")
    pd.concat(sample_tables, ignore_index=True).to_csv(destination / "samples.csv", index=False, na_rep="NaN")
    pd.concat(dropped_tables, ignore_index=True).to_csv(destination / "dropped_samples.csv", index=False)
    annotated.to_csv(destination / "feature_metadata.csv", index=False)
    manifest = {
        "status": "complete", **provenance, "settings": settings,
        "feature_metadata": metadata_provenance, "n_groups": len(seen_groups),
        "roi_statistics": list(dict.fromkeys(configuration["roi_statistic"]
                                              for _, configuration, *_ in prepared)),
        "n_hypotheses": len(combined), "features": selections,
        "n_tested": int(combined["status"].eq("ok").sum()),
        "n_skipped": int(combined["status"].eq("skipped").sum()),
        "created_at": datetime.now(ZoneInfo("America/Chicago")).isoformat(),
        "sample_unit": samples, "samples_assumed_independent": True,
        "repeated_person_adjustment": "none", "covariate_adjustment": "none",
        "permutation_scheme": (
            "unrestricted outcome pairings within each feature's finite-pair cohort"
            if missing == "per-feature" else
            "unrestricted outcome pairings within each configuration; shared shuffles across features"),
        "permutation_alternative": "two-sided", "multiple_testing_adjustment": "none",
        "results": {name: {"path": name, "sha256": sha256((destination / name).read_bytes()).hexdigest()}
                    for name in result_files},
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__},
        "sidecar_schema": {"null_distributions": "features x resamples", "x_ranks": "samples x features",
                           "y_ranks": "samples", "feature_names": "ordered original feature columns",
                           "sample_keys_json": "ordered sample key records (scalar JSON)",
                           "untested_features": "zero null resamples and NaN rank arrays; see status/reason",
                           "per_feature_cohorts": "sample_cohort_id joins results, group_summary, samples and dropped_samples; analysis_features lists each cohort's predictors",
                           "per_feature_sample_metadata": "sample keys, outcome, non-predictor metadata and only the predictors tested in each cohort; other selected predictors are omitted"},
    }
    (destination / "manifest.json").write_text(_json(manifest) + "\n")
    return destination
