"""Wide Yeo2011 NIfTI features using the shared clinical-master conventions."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .hcp_clinical import CONFIGURATION_COLUMNS
from .identifiers import base_subject_id
from .roi_statistics import resolve_roi_statistic, resolve_roi_statistics


ATLAS_NAME = "mni_yeo2011"
MATCH_STATUSES = ("matched", "matched_bl_bt_fallback", "missing_session2", "missing_simulation")


class YeoQoiStatistics(dict):
    """Statistic-keyed tables with sidecar diagnostics kept outside pandas attrs."""

    def __init__(self):
        super().__init__()
        self.diagnostics = {}


def _summary_metadata_from_descriptor(identifier):
    """Recover method metadata when an extracted table was round-tripped via CSV."""
    if identifier == "mean":
        spec = resolve_roi_statistics()[0]
    else:
        match = re.fullmatch(r"(trimmean|percentile)_(\d+(?:\.\d+)?)", identifier)
        if match is None:
            return {"roi_statistic": identifier, "method": "unknown"}
        method, parameter = match.groups()
        option = "trim_percent" if method == "trimmean" else "percentile"
        spec = resolve_roi_statistics([method], **{option: float(parameter)})[0]
    return {
        **spec, "roi_statistic": identifier, "quantile_interpolation": "linear",
        "trim_selection": "remove floor(N * trim_percent / 100) values from each sorted tail",
        "weighting": "equal nonzero GM/WM voxel weights",
    }


def extract_yeo_qoi(query, atlas_path, lut_path, *, field_name="magnE_mean",
                    steps=None, exclude_subjects=None):
    """Compatibility API returning the existing mean inventory and ROI labels."""
    tables, labels = extract_yeo_qoi_statistics(
        query, atlas_path, lut_path, field_name=field_name,
        steps=steps, exclude_subjects=exclude_subjects,
    )
    return tables["mean"], labels


def extract_yeo_qoi_statistics(query, atlas_path, lut_path, *, field_name="magnE_mean",
                               steps=None, exclude_subjects=None, roi_methods=("mean",),
                               trim_percent=5, percentile=95):
    """Extract each unique field once, returning wide inventory and label tables.

    Regional means use the existing Yeo extractor: nearest-neighbor atlas
    alignment, then the intersection with nonzero GM/WM field support. Missing
    support remains NaN. ``brain_mean`` is the arithmetic mean of all nonzero
    field voxels, including voxels outside this cortical atlas.
    """
    from networks.mni_yeo2011_prep_data import (
        extract_region_stats, load_label_atlas, load_scalar_img,
    )
    specs = resolve_roi_statistics(roi_methods, trim_percent=trim_percent, percentile=percentile)

    if not isinstance(field_name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", field_name):
        raise ValueError("field_name must be a nonempty field identifier without path separators.")
    required = {*CONFIGURATION_COLUMNS, "subject_dir", "electrode_configuration",
                "full_file_path", "step_result"}
    if query.columns.has_duplicates:
        raise ValueError("Query contains duplicate column names.")
    if missing := required - set(query.columns):
        raise ValueError(f"Query is missing columns: {sorted(missing)}")
    if steps is not None and (not steps or len(set(steps)) != len(steps)
                              or any(not isinstance(step, str) or not re.fullmatch(r"step_\d+", step)
                                     for step in steps)):
        raise ValueError("steps must contain unique step_N labels.")

    filename = f"tdcs_uq_gpc_MNI_{field_name}.nii.gz"
    selected = query.loc[
        query["step_result"].eq("mni_volumes")
        & query["full_file_path"].map(lambda path: isinstance(path, str) and Path(path).name == filename)
    ].copy()
    excluded = set(exclude_subjects or ())
    if excluded:
        selected = selected.loc[
            ~selected["subject_dir"].isin(excluded)
            & ~selected["subject_dir"].map(base_subject_id).isin(excluded)
        ].copy()
    if steps is not None:
        missing = set(steps) - set(selected["step"])
        if missing:
            raise ValueError(f"Requested steps have no matching MNI field files: {sorted(missing)}")
        selected = selected.loc[selected["step"].isin(steps)].copy()
    if selected.empty:
        raise ValueError(f"No matching MNI field files remain for {filename}.")
    selected = selected.drop_duplicates().reset_index(drop=True)
    if selected.duplicated("full_file_path", keep=False).any():
        raise ValueError("Conflicting query metadata for the same full_file_path.")
    for path in selected["full_file_path"]:
        if not Path(path).is_absolute() or not Path(path).is_file():
            raise ValueError(f"MNI field must be an existing absolute file: {path}")

    _, names = load_label_atlas(atlas_path, lut_path)
    label_rows = []
    for label_id, original in names.items():
        match = re.fullmatch(r"7Networks_(LH|RH)_([A-Za-z0-9_]+)", original)
        if match is None:
            raise ValueError(f"Unrecognized Yeo2011 ROI name: {original!r}")
        hemisphere, code = match.groups()
        roi = f"{hemisphere.lower()}.{code}"
        label_rows.append({
            "x": f"{field_name}_{roi}", "roi_org": roi, "roi": code,
            "hemi": hemisphere, "roi_level": "parcel", "roi_name": original,
            "atlas": ATLAS_NAME, "atlas_label": int(label_id),
            "network": code.split("_", 1)[0], "region": code,
            "LR": hemisphere[0], "regionLongName": original,
        })
    labels = pd.DataFrame(label_rows)
    if labels["roi_org"].duplicated().any():
        raise ValueError("Yeo2011 atlas names produce duplicate ROI feature identifiers.")
    generated = {"brain_mean", "roi_level", "atlas", "roi_statistic", *labels["roi_org"]}
    if overlap := generated.intersection(selected.columns):
        raise ValueError(f"Query columns conflict with generated Yeo features: {sorted(overlap)}")

    statistics = extract_region_stats(
        selected, atlas_path, lut_path, roi_methods=[spec["method"] for spec in specs],
        trim_percent=trim_percent, percentile=percentile,
    )
    brain_means = []
    for path in selected["full_file_path"]:
        values = load_scalar_img(path).get_fdata()
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite E-field values: {path}")
        supported = values[values != 0]
        if not supported.size:
            raise ValueError(f"MNI field has no nonzero GM/WM support: {path}")
        mean = float(supported.mean())
        if not np.isfinite(mean) or mean <= 0:
            raise ValueError(f"MNI field must have a finite positive nonzero brain mean: {path}")
        brain_means.append(mean)
    tables = YeoQoiStatistics()
    for spec in specs:
        identifier = spec["roi_statistic"]
        roi_values = statistics[identifier].rename(columns={
            f"E_{identifier}_{row.roi_name}": row.roi_org for row in labels.itertuples()
        })
        if list(roi_values.columns) != labels["roi_org"].tolist():
            raise ValueError("Extracted Yeo ROI columns disagree with the atlas lookup.")
        qoi = pd.concat([selected, roi_values], axis=1)
        qoi["brain_mean"] = brain_means
        qoi["roi_level"] = "parcel"
        qoi["atlas"] = ATLAS_NAME
        qoi["roi_statistic"] = identifier
        qoi.attrs["roi_summary"] = {
            **spec, "quantile_interpolation": "linear",
            "trim_selection": "remove floor(N * trim_percent / 100) values from each sorted tail",
            "weighting": "equal nonzero GM/WM voxel weights",
        }
        diagnostics = []
        for row_number, path in enumerate(selected["full_file_path"]):
            for label in labels.itertuples():
                count = int(statistics["n_voxels"].iloc[row_number][f"E_n_voxels_{label.roi_name}"])
                retained = (count - 2 * int(np.floor(count * trim_percent / 100))
                            if spec["method"] == "trimmean" else count)
                diagnostics.append({
                    "full_file_path": path, "roi_org": label.roi_org,
                    "roi_statistic": identifier, "n_voxels": count,
                    "n_voxels_retained": retained,
                    "missing_reason": "empty_nonzero_gmwm_support" if retained == 0 else "",
                })
        tables.diagnostics[identifier] = diagnostics
        tables[identifier] = qoi
    return tables, labels


def create_run_dir(results_root, output_dir=None):
    """Reserve a fresh run without replacing an existing master."""
    if output_dir is not None:
        destination = Path(output_dir).expanduser().resolve()
        destination.mkdir(parents=True, exist_ok=False)
        return destination
    base = Path(results_root).expanduser().resolve() / ATLAS_NAME
    stamp = datetime.now(ZoneInfo("America/Chicago")).strftime("%Y%m%d_%H%M%S")
    for suffix in range(10000):
        destination = base / (f"yeo2011_{stamp}" + (f"_{suffix}" if suffix else ""))
        try:
            destination.mkdir(parents=True, exist_ok=False)
            return destination
        except FileExistsError:
            continue
    raise FileExistsError(f"Cannot reserve a fresh Yeo2011 run under {base}")


def save_yeo_clinical_tables(tables, qoi, labels, courses, destination, *, field_name, provenance,
                            diagnostics=None):
    """Write HCP-compatible masters, label lookup, and clinical matching audits."""
    if not tables:
        raise ValueError("No clinical configuration tables to save.")
    destination = Path(destination)
    identifier = resolve_roi_statistic(qoi)
    master_filename = f"{field_name}_clinical_master.csv"
    outputs = ("configurations", master_filename, f"{field_name}_all.csv", "roi_labels.csv",
               "region_labels.csv", "match_summary.csv", "unassigned_clinical_series.csv",
               "roi_summary_diagnostics.csv", "manifest.json")
    if any((destination / name).exists() for name in outputs):
        raise FileExistsError(f"Yeo clinical output already exists: {destination}")
    master = pd.concat(tables.values(), ignore_index=True)
    master["atlas"] = ATLAS_NAME
    if "roi_statistic" in master and not master["roi_statistic"].eq(identifier).all():
        raise ValueError("Clinical tables disagree with the extracted roi_statistic.")
    master["roi_statistic"] = identifier
    configuration_dir = destination / "configurations"
    configuration_dir.mkdir()
    summaries = []
    for number, (configuration, table) in enumerate(tables.items(), start=1):
        filename = f"configuration_{number:04d}.csv"
        table.assign(atlas=ATLAS_NAME, roi_statistic=identifier).to_csv(configuration_dir / filename, index=False)
        counts = table["simulation_match_status"].value_counts()
        summaries.append({
            **dict(zip(CONFIGURATION_COLUMNS, configuration)),
            "field_name": field_name, "roi_level": "parcel", "atlas": ATLAS_NAME,
            "roi_statistic": identifier,
            "normalization_method": table["normalization_method"].iloc[0] if len(table) else provenance["normalization_method"],
            "normalization_column": provenance["normalization_column"],
            "total_series": len(table),
            **{status: int(counts.get(status, 0)) for status in MATCH_STATUSES},
            "configuration_table": f"configurations/{filename}",
        })
    master_path = destination / master_filename
    qoi.to_csv(destination / f"{field_name}_all.csv", index=False)
    master.to_csv(master_path, index=False)
    # Includes the source-lookup columns required by the existing --region-labels option.
    labels.assign(roi_statistic=identifier).to_csv(destination / "roi_labels.csv", index=False)
    labels[["region", "LR", "regionLongName"]].to_csv(destination / "region_labels.csv", index=False)
    pd.DataFrame(summaries).to_csv(destination / "match_summary.csv", index=False)
    participants = set(qoi["subject_dir"].map(base_subject_id))
    unassigned = courses.loc[~courses["person_id"].isin(participants)].copy()
    unassigned["dataset_assignment_reason"] = "Participant is absent from every dataset in the supplied MNI inventory."
    unassigned.to_csv(destination / "unassigned_clinical_series.csv", index=False)
    pd.DataFrame(diagnostics or [], columns=[
        "full_file_path", "roi_org", "roi_statistic", "n_voxels", "n_voxels_retained", "missing_reason",
    ]).to_csv(destination / "roi_summary_diagnostics.csv", index=False)
    manifest = {
        **provenance, "status": "complete", "atlas": ATLAS_NAME, "roi_level": "parcel",
        "roi_statistic": identifier,
        "roi_summary": qoi.attrs.get("roi_summary", _summary_metadata_from_descriptor(identifier)),
        "clinical_master": str(master_path), "n_features": len(labels),
        "n_series_rows": len(master), "n_configurations": len(tables),
        "roi_sampling": "atlas intersection with nonzero GM/WM field support",
        "brain_mean_method": "arithmetic mean of all nonzero GM/WM field voxels",
        "created_at": datetime.now(ZoneInfo("America/Chicago")).isoformat(),
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return master_path
