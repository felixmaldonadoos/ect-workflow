"""Adapt cached HCP parcel fields to independent treatment-course models."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from hashlib import sha256
import io
from pathlib import Path

import numpy as np
import pandas as pd

from simnibs_parcel_analysis.hcp_correlations import (
    _dataset_provenance, _groups, _prepare_master,
)
from simnibs_parcel_analysis.field_normalization import normalize_global_field
from simnibs_parcel_analysis.roi_statistics import resolve_roi_statistic

from .adapters import _read_csv
from .cohort import canonical_cohort, cohort_sha256
from .model_spec import get_model_spec, resolve_formula_options


MODEL_VARIANT = "baseline_dose"
CONFIGURATION_COLUMNS = ["asf", "dataset_root", "model_type_dir", "step", "threshold", "field_name"]
COURSE_COLUMNS = ["person_id", "series_num"]
NORMALIZATION_COLUMNS = (
    "normalization_method", "normalization_column", "normed_global_field",
    "source_normalization_method", "source_normalization_column",
)


@dataclass
class HCPConfiguration:
    identity: dict
    frame: pd.DataFrame
    cohort: pd.DataFrame
    cohort_sha256: str
    provenance: dict


@dataclass
class PreparedHCP:
    master: pd.DataFrame
    configurations: list[HCPConfiguration]
    features: dict[str, str]
    unassigned_courses: pd.DataFrame
    feature_metadata: dict[str, dict] = field(default_factory=dict)
    region_labels_provenance: dict = field(default_factory=dict)


def adapt_hcp_master(master, *, field_name="magnE_mean", all_datasets=False, features=None,
                     include_baseline=True, include_ef_interaction=True, age_sex_interaction=False,
                     formula=None, null_formula=None, cohort_options=None, missing="error",
                     global_field_normalization="as-is"):
    """Validate clinical covariates and separate configurations before modeling.

    The unscaled column family is selected by exact hemisphere prefixes, then
    optional global-field division is applied once before building designs.
    Already stimulation-scaled columns never become E. Person IDs are keys only.
    """
    if missing not in ("error", "per-feature"):
        raise ValueError("missing must be error or per-feature")
    # Normalization variants belong to separate runs, not repeated observations
    # within one model master. Check this before duplicate-course validation.
    if isinstance(master, pd.DataFrame) and "field_name" in master:
        source = master.loc[master.field_name.eq(field_name)]
        for name in ("normalization_method", "normalization_column", "normed_global_field"):
            if name in source and source[name].fillna("").nunique(dropna=False) > 1:
                raise ValueError("One model master must contain one consistent source normalization; "
                                 f"mixed {name} values require separate analyses")
    options = resolve_formula_options(
        include_baseline=include_baseline, include_ef_interaction=include_ef_interaction,
        age_sex_interaction=age_sex_interaction, formula=formula, null_formula=null_formula,
    )
    spec = get_model_spec("fixed", model_variant=MODEL_VARIANT, **options)
    if cohort_options is None:
        cohort_options = {"model_variant": MODEL_VARIANT, "include_baseline": options["include_baseline"],
                          "extra_columns": spec.get("cohort_extra_columns", [])}
    elif (not isinstance(cohort_options, dict)
          or set(cohort_options) != {"model_variant", "include_baseline", "extra_columns"}
          or cohort_options.get("model_variant") != MODEL_VARIANT):
        raise ValueError("cohort_options must specify the shared baseline_dose cohort and its covariates")
    else:
        cohort_options = dict(cohort_options)
    selected, selections = _prepare_master(
        master, field_name, "cgi_change", "raw", all_datasets=all_datasets,
    )
    roi_statistic = resolve_roi_statistic(selected)
    numeric = ["cgi_start", "cgi_end", "cgi_change", "age", "ef_sf"]
    for column in [*numeric, "sex"]:
        if column not in selected:
            raise ValueError(f"Missing HCP model covariate: {column}")
    for column in numeric:
        if selected[column].map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise ValueError(f"Boolean model covariate: {column}")
        selected[column] = pd.to_numeric(selected[column], errors="raise")
        if not np.isfinite(selected[column].to_numpy(float)).all():
            raise ValueError(f"Missing or nonfinite HCP model covariate: {column}")
    if not np.allclose(selected.cgi_change, selected.cgi_start - selected.cgi_end, rtol=0, atol=1e-12):
        raise ValueError("cgi_change must equal cgi_start - cgi_end; supplied outcomes were not changed")
    if selected.age.lt(0).any() or selected.ef_sf.le(0).any():
        raise ValueError("HCP age must be nonnegative and ef_sf must be positive")
    sex = selected.sex.astype("string")
    if (sex.isna().any() or not sex.eq(sex.str.strip()).all()
            or sex.str.casefold().isin(["", "nan", "none", "null", "<na>", "unknown", "n/a"]).any()):
        raise ValueError("sex must contain complete, unpadded categories")
    selected["sex"] = sex.astype(str)
    # Validate all null covariates across every repeated configuration copy.
    canonical_cohort(selected, **cohort_options)
    chosen = selections["raw"]
    if features is not None:
        requested = list(features)
        if not requested or len(set(requested)) != len(requested):
            raise ValueError("Requested parcel names must be nonempty and unique")
        missing_features = set(requested) - set(chosen)
        if missing_features:
            raise ValueError(f"Requested labeled parcels are absent: {sorted(missing_features)}")
        chosen = {label: chosen[label] for label in sorted(requested)}
    selected = normalize_global_field(
        selected, list(chosen.values()), field_name=field_name, mode=global_field_normalization,
    )
    for name in NORMALIZATION_COLUMNS:
        if selected[name].nunique(dropna=False) != 1:
            raise ValueError("One model master must contain one consistent normalization; "
                             f"mixed {name} values require separate analyses")
    configurations = []
    for identity, group in _groups(selected, all_datasets=all_datasets):
        identity["roi_statistic"] = roi_statistic
        identity.update({name: group[name].iloc[0] for name in NORMALIZATION_COLUMNS})
        group = group.sort_values(COURSE_COLUMNS).reset_index(drop=True)
        for label, column in chosen.items():
            values = pd.to_numeric(group[column], errors="raise").to_numpy(float)
            invalid = ~np.isfinite(values) if missing == "error" else np.isinf(values)
            if invalid.any() or (values < 0).any():
                raise ValueError(f"configuration={identity}, parcel={label}: raw E must be finite and nonnegative")
            products = values * group.ef_sf.to_numpy(float)
            if not np.isfinite(products[np.isfinite(values)]).all():
                raise ValueError(f"configuration={identity}, parcel={label}: E * ef_sf overflow")
            group[column] = values
        cohort = canonical_cohort(group, **cohort_options)
        if len(cohort) != len(group):
            raise ValueError(f"Duplicate course observations in configuration={identity}")
        configurations.append(HCPConfiguration(
            identity, group, cohort, cohort_sha256(cohort, **cohort_options),
            _dataset_provenance(group, all_datasets=all_datasets),
        ))
    return PreparedHCP(selected, configurations, chosen, pd.DataFrame())


def load_hcp_inputs(master_path, *, field_name="magnE_mean", all_datasets=False, features=None,
                    include_baseline=True, include_ef_interaction=True, age_sex_interaction=False,
                    formula=None, null_formula=None, cohort_options=None, missing="error",
                    global_field_normalization="as-is"):
    """Read saved postprocessing outputs without reconstructing clinical joins.

    Recorded scan choices, placement fallbacks, stimulation settings, outcomes,
    and mesh paths are kept exactly as supplied. No workbook or mesh is opened.
    """
    path = Path(master_path)
    prepared = adapt_hcp_master(
        _read_csv(path), field_name=field_name,
        all_datasets=all_datasets, features=features,
        include_baseline=include_baseline, include_ef_interaction=include_ef_interaction,
        age_sex_interaction=age_sex_interaction, formula=formula, null_formula=null_formula,
        cohort_options=cohort_options, missing=missing,
        global_field_normalization=global_field_normalization,
    )
    audit = path.parent / "unassigned_clinical_series.csv"
    if audit.is_file():
        prepared.unassigned_courses = pd.read_csv(audit)
    labels = path.parent / "roi_labels.csv"
    if labels.is_file():
        contents = labels.read_bytes()
        header = next(csv.reader(io.StringIO(contents.decode("utf-8-sig"))), [])
        if not header or len(set(header)) != len(header) or any(not name or name != name.strip() for name in header):
            raise ValueError("roi_labels.csv requires unique nonempty unpadded column names")
        metadata = pd.read_csv(io.BytesIO(contents), keep_default_na=False)
        if metadata.columns.has_duplicates or not {"x", "roi_name"}.issubset(metadata):
            raise ValueError("roi_labels.csv requires unique columns including x and roi_name")
        for column in ("x", "roi_name"):
            values = metadata[column]
            if not values.map(lambda value: isinstance(value, str) and bool(value.strip())
                              and value == value.strip()).all():
                raise ValueError(f"roi_labels.csv {column} values must be nonempty unpadded strings")
        if metadata.x.duplicated().any():
            raise ValueError("roi_labels.csv contains duplicate x keys")
        lookup = metadata.set_index("x")
        missing = set(prepared.features.values()) - set(lookup.index)
        if missing:
            raise ValueError(f"roi_labels.csv lacks selected feature x keys: {sorted(missing)}")
        for label, column in prepared.features.items():
            record = lookup.loc[column].to_dict()
            if record.get("roi_org", label) != label:
                raise ValueError(f"roi_labels.csv roi_org disagrees with x key: {column}")
            hemisphere = label.split(".", 1)[0].upper()
            supplied = record.get("hemi", hemisphere)
            if supplied not in {hemisphere, {"LH": "L", "RH": "R", "LR": "LR"}[hemisphere]}:
                raise ValueError(f"roi_labels.csv hemi disagrees with x key: {column}")
            if "HEMISPHERE" in record and record["HEMISPHERE"] != {"LH": "L", "RH": "R", "LR": "LR"}[hemisphere]:
                raise ValueError(f"roi_labels.csv HEMISPHERE disagrees with x key: {column}")
            if record.get("roi_level", prepared.master.roi_level.iloc[0]) != prepared.master.roi_level.iloc[0]:
                raise ValueError(f"roi_labels.csv roi_level disagrees with master: {column}")
            record.update(x=column, roi_org=label, hemi=hemisphere)
            record.setdefault("roi_level", prepared.master.roi_level.iloc[0])
            prepared.feature_metadata[label] = record
        prepared.region_labels_provenance = {
            "path": str(labels.expanduser().resolve()), "sha256": sha256(contents).hexdigest(),
        }
    return prepared


def feature_frame(frame, feature_id, column):
    """Build one complete numeric design, without adding observation rows."""
    # Keep source columns so each fit can be traced to its modeled scan/mesh.
    field_name = frame.field_name.iloc[0]
    prefixes = tuple(f"{field_name}_{family}{hemisphere}." for family in ("", "scaled_")
                     for hemisphere in ("lh", "rh", "lr"))
    data = frame[[name for name in frame if not name.startswith(prefixes)]].copy()
    data["feature_id"] = feature_id
    data["E"] = pd.to_numeric(frame[column], errors="raise").astype(float)
    data["E_x_ef_sf"] = data.E * data.ef_sf
    return data
