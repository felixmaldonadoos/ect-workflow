"""Append CAB-NP measurements to saved clinical mappings without rematching."""
from __future__ import annotations

from pathlib import Path
import json
import re
import shutil
import numpy as np
import pandas as pd

from _common import digest, fresh_dir, read_csv, source, write_csv, write_json
from simnibs_parcel_analysis.hcp_clinical import CONFIGURATION_COLUMNS, SERIES_COLUMNS
from simnibs_parcel_analysis.roi_statistics import (
    resolve_roi_statistic, resolve_roi_statistics, statistic_directory,
)
from series_models.hcp_adapter import adapt_hcp_master

ATLAS = "cabnp_volume"
DESCRIPTORS = dict(atlas=ATLAS, roi_level="parcel", roi_statistic="mean",
                   normalization_method="none", normalization_column="")


def statistic_spec(identifier):
    """Validate the canonical descriptor used by extraction and registry rows."""
    if not isinstance(identifier, str):
        raise ValueError(f"Unsupported CAB-NP roi_statistic: {identifier!r}")
    if identifier == "mean":
        return resolve_roi_statistics(["mean"])[0]
    match = re.fullmatch(r"(trimmean|percentile)_(\d+(?:\.\d+)?)", identifier or "")
    if match is None:
        raise ValueError(f"Unsupported CAB-NP roi_statistic: {identifier!r}")
    option = "trim_percent" if match[1] == "trimmean" else "percentile"
    spec = resolve_roi_statistics([match[1]], **{option: float(match[2])})[0]
    if spec["roi_statistic"] != identifier:
        raise ValueError(f"Noncanonical CAB-NP roi_statistic: {identifier!r}")
    return spec


def load_labels(path, field_name):
    labels = read_csv(path)
    required = {"x", "roi_org", "roi_name", "hemi", "KEYVALUE", "sampling_domain"}
    if missing := required - set(labels):
        raise ValueError(f"ROI labels are missing columns: {sorted(missing)}")
    if labels.empty or labels.x.duplicated().any() or labels.roi_org.duplicated().any():
        raise ValueError("ROI labels require nonempty, unique x and roi_org keys.")
    if not labels.roi_name.map(lambda value: isinstance(value, str) and bool(value.strip())).all():
        raise ValueError("ROI names must be nonempty strings.")
    keys = pd.to_numeric(labels.KEYVALUE, errors="raise")
    if not np.isfinite(keys).all() or (keys <= 0).any() or keys.mod(1).ne(0).any() or keys.duplicated().any():
        raise ValueError("CAB-NP KEYVALUE identifiers must be unique positive integers.")
    labels["KEYVALUE"] = keys.astype(int)
    if not labels.x.eq(field_name + "_" + labels.roi_org).all() or not labels.sampling_domain.eq("volume").all():
        raise ValueError("ROI metadata must describe the requested raw field and volume domain.")
    for row in labels.itertuples():
        match = re.fullmatch(r"(lh|rh|lr)\.cabnp_([1-9][0-9]*)", row.roi_org)
        if match is None or int(match[2]) != row.KEYVALUE:
            raise ValueError(f"Invalid canonical CAB-NP ROI: {row.roi_org}")
        if row.hemi != {"lh": "LH", "rh": "RH", "lr": "LR"}[match[1]]:
            raise ValueError(f"CAB-NP hemisphere mismatch for {row.roi_org}")
    if len(labels) != 358 or labels.hemi.value_counts().to_dict() != {"LH": 180, "RH": 167, "LR": 11}:
        raise ValueError("Canonical CAB-NP volume metadata requires 358 parcels (180 LH, 167 RH, 11 LR).")
    return labels


def append_measurements(clinical, qoi, labels, *, field_name="magnE_mean"):
    statistic = statistic_spec(resolve_roi_statistic(qoi))["roi_statistic"]
    identity = [*SERIES_COLUMNS, *CONFIGURATION_COLUMNS]
    required = {*identity, "simulation_id", "ef_sf"}
    if clinical.empty or clinical.columns.has_duplicates or required - set(clinical):
        raise ValueError(f"Invalid ROI-free clinical master; required columns: {sorted(required)}")
    if clinical.duplicated(identity).any():
        raise ValueError("Duplicate clinical courses within a simulation configuration.")
    if clinical[identity].isna().any(axis=None):
        raise ValueError("Clinical course/configuration identifiers must be complete.")
    for column in (*CONFIGURATION_COLUMNS, "person_id"):
        if not clinical[column].map(lambda value: isinstance(value, str) and bool(value.strip())
                                    and value == value.strip()).all() and column != "threshold":
            raise ValueError(f"Clinical identifiers must be nonempty, unpadded strings: {column}")
    series = pd.to_numeric(clinical.series_num, errors="raise").to_numpy(float)
    if not np.isfinite(series).all() or np.mod(series, 1).any():
        raise ValueError("Clinical series_num must contain finite integers.")
    covariates = [name for name in ("cgi_start", "cgi_end", "cgi_change", "age", "sex", "ef_sf") if name in clinical]
    if clinical.groupby(list(SERIES_COLUMNS), dropna=False)[covariates].nunique(dropna=False).gt(1).any(axis=None):
        raise ValueError("Clinical covariates disagree across configuration copies of the same course.")
    rois = labels.roi_org.tolist()
    if qoi.columns.has_duplicates or "simulation_id" not in qoi or qoi.simulation_id.isna().any() or qoi.simulation_id.duplicated().any():
        raise ValueError("ROI results require unique, nonmissing simulation_id values.")
    observed = {column for column in qoi if column.startswith(("lh.", "rh.", "lr."))}
    if observed != set(rois):
        raise ValueError("Extracted ROI columns and canonical label metadata disagree.")
    if absent := set(clinical.simulation_id.dropna()) - set(qoi.simulation_id):
        raise ValueError(f"Extraction is missing {len(absent)} pinned simulation(s).")
    indexed = qoi.set_index("simulation_id")
    for row in clinical.loc[clinical.simulation_id.notna()].itertuples():
        record = indexed.loc[row.simulation_id]
        pairs = [("modeled_subjid", "subject_dir"), ("simulation_electrode_placement", "electrode_configuration"),
                 ("full_file_path", "full_file_path"), ("query_m2m_dir", "m2m_dir")]
        pairs += [(name, name) for name in CONFIGURATION_COLUMNS]
        for left_name, right_name in pairs:
            if hasattr(row, left_name) and right_name in record:
                left, right = getattr(row, left_name), record[right_name]
                if pd.notna(left) and pd.notna(right):
                    equal = float(left) == float(right) if left_name == "threshold" else str(left) == str(right)
                    if not equal:
                        raise ValueError(f"Saved simulation assignment disagrees on {left_name}.")
    raw_names = {roi: f"{field_name}_{roi}" for roi in rois}
    brain_column = f"{field_name}_brain_mean"
    generated = {*raw_names.values(), *(f"{field_name}_scaled_{roi}" for roi in rois), *DESCRIPTORS, "field_name", brain_column}
    if conflict := generated.intersection(clinical.columns):
        raise ValueError(f"Clinical input contains generated ROI/atlas columns: {sorted(conflict)}")
    global_columns = ["volume_mean"] if "volume_mean" in qoi else []
    values = qoi[["simulation_id", *rois, *global_columns]].copy()
    for roi in rois:
        values[roi] = pd.to_numeric(values[roi], errors="raise")
        if np.iscomplexobj(values[roi].to_numpy()):
            raise ValueError("Extracted ROI values must be real numbers or missing.")
    if np.isinf(values[rois].to_numpy(float)).any():
        raise ValueError("Extracted ROI values must be finite or missing.")
    master = clinical.merge(values.rename(columns={**raw_names, "volume_mean": brain_column}), on="simulation_id", how="left",
                            sort=False, validate="many_to_one")
    sf = pd.to_numeric(master.ef_sf, errors="raise")
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = master[list(raw_names.values())].mul(sf, axis=0)
    scaled.columns = [f"{field_name}_scaled_{roi}" for roi in rois]
    if np.isinf(scaled.to_numpy(float)).any():
        raise ValueError("Stimulation-scaled ROI values overflow.")
    metadata = pd.DataFrame({**DESCRIPTORS, "roi_statistic": statistic,
                             "field_name": field_name}, index=master.index)
    result = pd.concat([master, scaled, metadata], axis=1)
    if len(result) != len(clinical) or result.columns.has_duplicates:
        raise ValueError("Clinical row alignment changed while attaching ROI values.")
    return result


def model_readiness(master, labels, *, field_name="magnE_mean", missing="per-feature"):
    """Validate model inputs while reporting unavailable ROI observations explicitly."""
    raw = master[labels.x.tolist()].to_numpy(float)
    missing_values = np.isnan(raw)
    negative = np.isfinite(raw) & (raw < 0)
    missing_rois = {column: int(count) for column, count in zip(labels.x, missing_values.sum(axis=0)) if count}
    negative_rois = {column: int(count) for column, count in zip(labels.x, negative.sum(axis=0)) if count}
    covariates = {}
    for name in ("cgi_start", "cgi_end", "cgi_change", "age", "sex", "ef_sf"):
        if name not in master:
            covariates[name] = {"column_missing": True, "n_missing_or_invalid": len(master)}
            continue
        if name == "sex":
            text = master[name].astype("string")
            invalid = text.isna() | text.str.casefold().isin(("", "nan", "none", "null", "<na>", "unknown", "n/a"))
            invalid |= text.ne(text.str.strip()).fillna(False)
            count = int(invalid.sum())
        else:
            numeric = pd.to_numeric(master[name], errors="coerce").to_numpy(float)
            count = int((~np.isfinite(numeric)).sum())
        if count:
            covariates[name] = {"column_missing": False, "n_missing_or_invalid": count}
    readiness = {"status": "passed", "error": "", "n_selected_rois": len(labels),
                 "missing_policy": missing,
                 "n_missing_roi_cells": int(missing_values.sum()), "n_rois_with_missing_values": len(missing_rois),
                 "missing_roi_values": missing_rois, "n_negative_roi_cells": int(negative.sum()),
                 "negative_roi_values": negative_rois, "covariate_diagnostics": covariates,
                 "roi_availability": [], "minimum_correlation_observations": 3,
                 "preflight": "wide-master adapter; ROI availability only, no models were fitted"}
    try:
        prepared = adapt_hcp_master(master, field_name=field_name, all_datasets=True,
                                    missing=missing)
        for configuration in prepared.configurations:
            frame = configuration.frame
            for roi, column in prepared.features.items():
                n_available = int(np.isfinite(frame[column].to_numpy(float)).sum())
                if n_available == len(frame) and n_available >= 3:
                    continue
                status = "all_missing" if not n_available else "too_few" if n_available < 3 else "partial"
                readiness["roi_availability"].append({
                    **configuration.identity, "roi_org": roi, "x": column,
                    "n_observations": len(frame), "n_available": n_available,
                    "n_missing": len(frame) - n_available, "status": status,
                })
    except (ValueError, KeyError, TypeError) as error:
        readiness.update(status="failed", error=str(error))
    return readiness


def _assert_stable_inputs(inputs):
    if any(digest(item["path"]) != item["sha256"] for item in inputs.values()):
        raise ValueError("An input changed during clinical-master assembly; retry with stable inputs.")


def _prepare_assembly(clinical_master, qoi_path, *, field_name="magnE_mean", exclude_rois=(), labels_path=None):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", field_name):
        raise ValueError("Invalid field identifier.")
    clinical_master, qoi_path = Path(clinical_master).expanduser().resolve(), Path(qoi_path).expanduser().resolve()
    labels_path = Path(labels_path) if labels_path else qoi_path.parent / "roi_labels.csv"
    extraction_manifest = qoi_path.parent / "manifest.json"
    inputs = {"clinical_master": source(clinical_master), "qoi": source(qoi_path),
              "roi_labels": source(labels_path), "extraction_manifest": source(extraction_manifest)}
    extraction = json.loads(extraction_manifest.read_text())
    if (extraction.get("status") != "complete" or extraction.get("analysis") != "cabnp_volume_extraction"
            or extraction.get("field_name") != field_name or extraction.get("n_roi_columns") != 358):
        raise ValueError("Master assembly requires a completed canonical 358-parcel extraction for the requested field.")
    output_hashes = extraction.get("output_sha256", {})
    if (output_hashes.get(qoi_path.name) != inputs["qoi"]["sha256"]
            or output_hashes.get("roi_labels.csv") != inputs["roi_labels"]["sha256"]):
        raise ValueError("Extraction output checksums disagree with the QOI or label files.")
    labels = load_labels(labels_path, field_name)
    exclusions = [int(key) for key in exclude_rois]
    if len(set(exclusions)) != len(exclusions) or set(exclusions) - set(labels.KEYVALUE):
        raise ValueError("Excluded ROI keys must be unique and present in this volumetric atlas.")
    retained = labels.loc[~labels.KEYVALUE.isin(exclusions)].copy()
    if retained.empty:
        raise ValueError("At least one ROI must remain for analysis.")
    clinical, qoi = read_csv(clinical_master), read_csv(qoi_path)
    statistic = statistic_spec(resolve_roi_statistic(qoi))["roi_statistic"]
    declared = statistic_spec(extraction.get("roi_statistic", "mean"))["roi_statistic"]
    if declared != statistic:
        raise ValueError("Extraction manifest and QOI disagree on roi_statistic.")
    statistic_metadata = extraction.get("roi_statistic_metadata")
    if statistic_metadata is not None and (not isinstance(statistic_metadata, dict)
            or statistic_metadata.get("roi_statistic", statistic) != statistic):
        raise ValueError("Extraction statistic metadata and QOI disagree on roi_statistic.")
    if resolve_roi_statistic(labels, default=statistic) != statistic:
        raise ValueError("ROI label metadata and QOI disagree on roi_statistic.")
    master = append_measurements(clinical, qoi, labels, field_name=field_name)
    excluded_ids = labels.loc[labels.KEYVALUE.isin(exclusions), "roi_org"]
    remove = [column for roi in excluded_ids for column in
              (f"{field_name}_{roi}", f"{field_name}_scaled_{roi}")]
    analysis = master.drop(columns=remove)
    copies = {}
    for filename in ("match_summary.csv", "unassigned_clinical_series.csv", "simulation_summary.csv"):
        path = clinical_master.parent / filename
        if path.is_file():
            inputs[filename] = source(path)
            copies[filename] = inputs[filename]
    for filename in ("roi_summary_diagnostics.csv", "manifest.json"):
        path = qoi_path.parent / filename
        if path.is_file():
            key = f"extraction_{filename}"
            inputs[key] = source(path)
            copies["extraction_manifest.json" if filename == "manifest.json" else filename] = inputs[key]
    readiness = model_readiness(analysis, retained, field_name=field_name)
    _assert_stable_inputs(inputs)
    return master, analysis, labels, retained, qoi, inputs, copies, exclusions, readiness


def preview_master(clinical_master, qoi_path, *, field_name="magnE_mean", exclude_rois=(), labels_path=None):
    master, _, labels, retained, _, _, _, exclusions, readiness = _prepare_assembly(
        clinical_master, qoi_path, field_name=field_name, exclude_rois=exclude_rois, labels_path=labels_path)
    return {"n_series_rows": len(master), "n_canonical_features": len(labels),
            "n_features": len(retained), "excluded_roi_keys": exclusions, "model_validation": readiness,
            "roi_statistic": resolve_roi_statistic(master)}


def _write_prepared(prepared, destination, *, field_name, publish_registry=True):
    master, analysis, labels, retained, qoi, inputs, copies, exclusions, readiness = prepared
    statistic = resolve_roi_statistic(master)
    extraction = json.loads(Path(inputs["extraction_manifest"]["path"]).read_text())
    name = f"{field_name}_clinical_master.csv"
    write_csv(destination / "raw" / name, master)
    write_csv(destination / "raw/roi_labels.csv", labels)
    write_csv(destination / f"{field_name}_all.csv", qoi)
    write_csv(destination / "excluded_rois.csv", labels.loc[labels.KEYVALUE.isin(exclusions)])
    for filename, item in copies.items():
        target = destination / filename
        shutil.copyfile(item["path"], target)
        if digest(target) != item["sha256"]:
            raise ValueError("An input changed while copying clinical-master provenance.")
    manifest = {"analysis": "cabnp_volume_clinical_master", **DESCRIPTORS,
                "roi_statistic": statistic,
                "roi_statistic_metadata": extraction.get("roi_statistic_metadata", statistic_spec(statistic)),
                "field_name": field_name, "inputs": inputs, "n_features": len(retained),
                "n_canonical_features": len(labels), "n_series_rows": len(master),
                "excluded_roi_keys": exclusions, "raw_master": str(destination / "raw" / name),
                "clinical_mapping": "preserved from the supplied ROI-free clinical master",
                "roi_sampling": "native tetrahedral barycenters; native-volume weights for averages, ordinary value percentiles",
                "model_validation": readiness, "readiness_path": str(destination / "readiness.json")}
    if f"{field_name}_brain_mean" in master:
        manifest["global_field"] = {
            "column": f"{field_name}_brain_mean", "source_column": "volume_mean",
            "reference": "volume-weighted mean across finite native GM/WM tetrahedra, including zeros; independent of atlas coverage",
        }
    _assert_stable_inputs(inputs)
    write_csv(destination / name, analysis)
    write_csv(destination / "roi_labels.csv", retained)
    for number, (_, frame) in enumerate(analysis.groupby(list(CONFIGURATION_COLUMNS), sort=True), 1):
        write_csv(destination / "configurations" / f"configuration_{number:04d}.csv", frame)
    manifest.update(status="complete", clinical_master=str(destination / name),
                    n_configurations=analysis.groupby(list(CONFIGURATION_COLUMNS)).ngroups)
    _assert_stable_inputs(inputs)
    write_json(destination / "readiness.json", readiness)
    write_json(destination / "manifest.json", manifest)
    if publish_registry:
        with (destination / "masters.tsv").open("x", encoding="utf-8") as output:
            output.write(f"atlas\troi_statistic\tmaster_path\n{ATLAS}\t{statistic}\t{destination / name}\n")
    return destination / name


def assemble_master(clinical_master, qoi_path, *, results_root, output_dir=None,
                    field_name="magnE_mean", exclude_rois=(), labels_path=None):
    prepared = _prepare_assembly(clinical_master, qoi_path, field_name=field_name,
                                 exclude_rois=exclude_rois, labels_path=labels_path)
    destination = fresh_dir(results_root, output_dir)
    return _write_prepared(prepared, destination, field_name=field_name)


def assemble_masters(clinical_master, qoi_path, *, results_root, output_dir=None,
                     field_name="magnE_mean", exclude_rois=(), labels_path=None,
                     roi_methods=("mean",), trim_percent=5, percentile=95, dry_run=False):
    """Prepare separate statistic masters and publish their shared registry last."""
    specs = resolve_roi_statistics(roi_methods, trim_percent, percentile)
    qoi_path = Path(qoi_path).expanduser().resolve()
    prepared_runs = []
    for spec in specs:
        statistic = spec["roi_statistic"]
        path = statistic_directory(qoi_path.parent, statistic) / qoi_path.name
        prepared = _prepare_assembly(clinical_master, path, field_name=field_name,
                                     exclude_rois=exclude_rois, labels_path=labels_path)
        if resolve_roi_statistic(prepared[0]) != statistic:
            raise ValueError(f"Requested roi_statistic {statistic!r} disagrees with extraction {path}.")
        prepared_runs.append((spec, prepared))
    if dry_run:
        return [{"roi_statistic": spec["roi_statistic"], "n_series_rows": len(prepared[0]),
                 "n_canonical_features": len(prepared[2]), "n_features": len(prepared[3]),
                 "excluded_roi_keys": prepared[7], "model_validation": prepared[8]}
                for spec, prepared in prepared_runs]
    destination = fresh_dir(results_root, output_dir)
    paths = []
    for spec, prepared in prepared_runs:
        target = statistic_directory(destination, spec["roi_statistic"])
        if target != destination:
            target.mkdir(parents=True, exist_ok=False)
        path = _write_prepared(prepared, target, field_name=field_name,
                               publish_registry=target != destination)
        paths.append((spec["roi_statistic"], path))
    for _, prepared in prepared_runs:
        _assert_stable_inputs(prepared[5])
    with (destination / "masters.tsv").open("x", encoding="utf-8") as output:
        output.write("atlas\troi_statistic\tmaster_path\n")
        for statistic, path in paths:
            output.write(f"{ATLAS}\t{statistic}\t{path}\n")
    return paths
