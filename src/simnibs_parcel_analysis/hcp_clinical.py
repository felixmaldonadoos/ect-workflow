"""Attach cached HCP ROI fields to each dataset's clinical treatment series."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .clinical import compute_ef_scaling_factor
from .identifiers import base_subject_id
from .hcp_rois import resolve_roi_level, validate_roi_identifiers
from .roi_statistics import resolve_roi_statistic
from .utils.prepare_session_file_table import map_session_files


CONFIGURATION_COLUMNS = ("asf", "dataset_root", "model_type_dir", "step", "threshold")
SERIES_COLUMNS = ("person_id", "series_num")
_STIMULATION_COLUMNS = ("pulse_width_ms", "frequency_hz", "percent_charge")
_MAPPING_INPUT_COLUMNS = (*SERIES_COLUMNS, "subjid", "electrode_placement")
_MATCH_COLUMNS = ("simulation_match_status", "simulation_match_reason")
_MODELED_SUBJECT_IN_PATH = re.compile(
    r"(?<![A-Za-z0-9-])subj-[A-Za-z0-9]+-\d{3}-\d{3}(?![A-Za-z0-9-])"
)


def _require_columns(table: pd.DataFrame, columns, name: str) -> None:
    if table.columns.has_duplicates:
        raise ValueError(f"{name} contains duplicate column names.")
    if any(not isinstance(column, str) or not column or column != column.strip()
           for column in table.columns):
        raise ValueError(f"{name} requires nonempty column names without surrounding whitespace.")
    missing = set(columns).difference(table.columns)
    if missing:
        raise ValueError(f"{name} is missing columns: {sorted(missing)}")


def _validate_clinical_participants(table: pd.DataFrame, name: str) -> None:
    """Keep clinical participant keys consistent with their source identifiers."""
    _require_columns(table, ("person_id", "subjid"), name)
    participants = table["subjid"].map(base_subject_id)
    mismatch = table["person_id"].isna() | table["person_id"].ne(participants).fillna(True)
    if mismatch.any():
        details = table.loc[mismatch, ["person_id", "subjid"]].to_string(index=False)
        raise ValueError(f"{name} person_id must match the participant portion of subjid:\n{details}")


def _validate_series_keys(table: pd.DataFrame, name: str) -> pd.DataFrame:
    _require_columns(table, (*SERIES_COLUMNS, "subjid"), name)
    result = table.copy(deep=True)
    if result[list(SERIES_COLUMNS)].isna().any(axis=None):
        raise ValueError(f"{name} contains missing treatment-series keys.")
    if not result["person_id"].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
        raise ValueError(f"{name} contains invalid person_id values.")
    _validate_clinical_participants(result, name)
    series = pd.to_numeric(result["series_num"], errors="raise")
    if not np.isfinite(series.to_numpy(dtype=float)).all() or series.mod(1).ne(0).any():
        raise ValueError(f"{name} series_num values must be finite integers.")
    result["series_num"] = series
    duplicate = result.duplicated(list(SERIES_COLUMNS), keep=False)
    if duplicate.any():
        diagnostic_columns = [*SERIES_COLUMNS, "subjid"]
        diagnostic_columns.extend(
            column for column in ("date", "date_start", "date_end")
            if column in result.columns
        )
        details = result.loc[duplicate, diagnostic_columns].to_string(index=False)
        raise ValueError(f"{name} contains duplicate treatment-series keys:\n{details}")
    return result


def _prepare_clinical(courses: pd.DataFrame, stimulus: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    courses = _validate_series_keys(courses, "Clinical courses")
    if courses.empty:
        raise ValueError("No eligible clinical courses are available.")
    _require_columns(
        stimulus,
        (*SERIES_COLUMNS, "subjid", "session_num", "electrode_placement", *_STIMULATION_COLUMNS),
        "Stimulation table",
    )
    if "ef_sf" in courses.columns or "ef_sf" in stimulus.columns:
        raise ValueError("Clinical inputs already contain the generated ef_sf column.")

    session_numbers = pd.to_numeric(stimulus["session_num"], errors="raise")
    sessions = stimulus.loc[session_numbers.eq(2)].copy()
    _validate_clinical_participants(sessions, "Stimulation session 2")
    sessions["series_num"] = pd.to_numeric(sessions["series_num"], errors="raise")
    eligible_keys = pd.MultiIndex.from_frame(courses[list(SERIES_COLUMNS)])
    session_keys = pd.MultiIndex.from_frame(sessions[list(SERIES_COLUMNS)])
    sessions = sessions.loc[session_keys.isin(eligible_keys)]
    sessions = _validate_series_keys(sessions, "Stimulation session 2").reset_index(drop=True)
    sessions = compute_ef_scaling_factor(sessions)
    positive_columns = [*_STIMULATION_COLUMNS, "ef_sf"]
    values = sessions[positive_columns].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Session-2 stimulation settings and ef_sf must be finite and positive.")

    shared_demographics = [column for column in ("age", "sex", "dob")
                           if column in courses.columns and column in sessions.columns]
    base = courses.merge(
        sessions.drop(columns=shared_demographics),
        on=list(SERIES_COLUMNS), how="left", sort=False, validate="one_to_one",
        suffixes=("_cgi", "_stim"),
    )
    if base.columns.has_duplicates:
        raise ValueError("Clinical source columns conflict after applying _cgi/_stim suffixes.")
    return base.reset_index(drop=True), sessions


def _validate_modeled_asset_ids(qoi: pd.DataFrame) -> None:
    """Check scan identities in inventory strings without opening any assets."""
    asset_columns = [column for column in ("full_file_path", "m2m_dir") if column in qoi.columns]
    for index, row in qoi.iterrows():
        modeled_subject = row["subject_dir"]
        if not isinstance(modeled_subject, str) or modeled_subject != modeled_subject.strip():
            raise ValueError(f"HCP ROI row {index}: subject_dir must be a full modeled scan ID.")
        base_subject_id(modeled_subject, require_scan=True)
        for column in asset_columns:
            path = row[column]
            if not isinstance(path, (str, Path)) or not str(path):
                raise ValueError(f"HCP ROI row {index}: {column} must identify the modeled scan.")
            scan_ids = sorted(set(_MODELED_SUBJECT_IN_PATH.findall(str(path))))
            if scan_ids != [modeled_subject]:
                raise ValueError(
                    f"HCP ROI row {index}: {column} scan IDs {scan_ids} do not match "
                    f"subject_dir {modeled_subject!r}: {path}"
                )


def _prepare_qoi(qoi: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    _require_columns(
        qoi,
        (*CONFIGURATION_COLUMNS, "subject_dir", "electrode_configuration", "full_file_path"),
        "HCP ROI results",
    )
    if qoi.empty:
        raise ValueError("No HCP ROI result rows are available.")
    if "brain_mean" not in qoi:
        raise ValueError(
            "HCP ROI results are missing brain_mean. Rerun extract_roi_values.py "
            "to compute the area-weighted global cortical surface mean."
        )
    result = qoi.copy(deep=True)
    try:
        brain_mean = pd.to_numeric(result["brain_mean"], errors="raise")
        if np.iscomplexobj(brain_mean.to_numpy()):
            raise ValueError("Complex brain_mean values.")
        brain_values = brain_mean.to_numpy(dtype=float, na_value=np.nan)
        if not np.isfinite(brain_values).all():
            raise ValueError("Nonfinite brain_mean values.")
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("HCP ROI brain_mean values must be finite real numeric values.") from error
    result["brain_mean"] = brain_values
    roi_level = resolve_roi_level(result)
    result["roi_level"] = roi_level
    result["roi_statistic"] = resolve_roi_statistic(result)
    roi_columns = [column for column in result.columns if column.startswith(("lh.", "rh."))]
    if not roi_columns:
        raise ValueError("HCP ROI results need ROI columns beginning with lh. or rh.")
    validate_roi_identifiers(roi_columns, roi_level)
    result[roi_columns] = result[roi_columns].apply(pd.to_numeric, errors="raise")
    if np.isinf(result[roi_columns].to_numpy(dtype=float, na_value=np.nan)).any():
        raise ValueError("HCP ROI values must be finite or missing.")
    if result[list(CONFIGURATION_COLUMNS)].isna().any(axis=None):
        raise ValueError("HCP ROI results contain missing configuration values.")
    for column in CONFIGURATION_COLUMNS[:-1]:
        if not result[column].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
            raise ValueError(f"HCP ROI configuration {column} requires nonempty strings.")
    if not result["step"].map(lambda value: bool(re.fullmatch(r"step_\d+", value))).all():
        raise ValueError("HCP ROI steps must use step_N labels, for example step_0.")
    result["threshold"] = pd.to_numeric(result["threshold"], errors="raise")
    if not np.isfinite(result["threshold"].to_numpy(dtype=float)).all():
        raise ValueError("HCP ROI thresholds must be finite numeric values.")
    paths = result["full_file_path"]
    if not paths.map(lambda value: isinstance(value, (str, Path)) and bool(str(value))
                     and Path(value).is_absolute()).all():
        raise ValueError("HCP ROI full_file_path values must be nonempty absolute paths.")
    result["full_file_path"] = paths.map(lambda value: str(Path(value)))
    _validate_modeled_asset_ids(result)
    result = result.drop_duplicates().reset_index(drop=True)
    conflicting = result.duplicated("full_file_path", keep=False)
    if conflicting.any():
        paths = result.loc[conflicting, "full_file_path"].drop_duplicates().tolist()
        raise ValueError(f"Conflicting ROI values or metadata for mesh paths: {paths}")
    return result, roi_columns


def dataset_participants(qoi: pd.DataFrame) -> dict[str, set[str]]:
    """Get participant membership from all inventoried scans and configurations.

    Only the membership key omits the scan suffix. Modeled identifiers and
    asset paths in the supplied inventory are left unchanged.
    """
    _require_columns(qoi, ("dataset_root", "subject_dir"), "HCP ROI results")
    participants = {}
    for dataset, modeled_subject in zip(qoi["dataset_root"], qoi["subject_dir"]):
        if not isinstance(dataset, str) or not dataset.strip():
            raise ValueError("HCP ROI dataset_root requires nonempty strings.")
        participants.setdefault(dataset, set()).add(base_subject_id(modeled_subject))
    return participants


def _map_series(sessions: pd.DataFrame, inventory: pd.DataFrame, subject_scan_map,
                *, file_type: str = "msh") -> pd.DataFrame:
    selected = sessions[list(_MAPPING_INPUT_COLUMNS)].copy()
    # Clinical scan suffixes do not select modeled scans. The source IDs remain
    # in the clinical base; only this temporary mapper input uses participant IDs.
    selected["subjid"] = selected["person_id"]
    mapped = map_session_files(
        selected, inventory, subject_scan_map=subject_scan_map,
        file_type=file_type, allow_unmatched=True, include_provenance=True,
    )
    mapped["simulation_match_status"] = np.where(
        mapped["full_file_path"].notna(), "matched", "missing_simulation"
    )
    mapped["simulation_match_reason"] = mapped["mapping_reason"]
    retry_mask = mapped["full_file_path"].isna() & selected["electrode_placement"].str.strip().str.upper().isin(["BL", "BT"])
    if retry_mask.any():
        retries = selected.loc[retry_mask].copy()
        retries["electrode_placement"] = retries["electrode_placement"].str.strip().str.upper().replace({"BL": "BT", "BT": "BL"})
        # A retry must keep the scan selected from the original full set of placements.
        pinned = mapped.loc[retry_mask, "modeled_subjid"].dropna()
        retries.loc[pinned.index, "subjid"] = pinned
        fallback = map_session_files(
            retries, inventory, subject_scan_map=subject_scan_map,
            file_type=file_type, allow_unmatched=True, include_provenance=True,
        )
        generated = [column for column in fallback.columns if column not in _MAPPING_INPUT_COLUMNS]
        mapped.loc[retry_mask, generated] = fallback[generated]
        succeeded = fallback.index[fallback["full_file_path"].notna()]
        mapped.loc[succeeded, "simulation_match_status"] = "matched_bl_bt_fallback"
        mapped.loc[succeeded, "simulation_match_reason"] = "Used BL/BT fallback because the exact placement had no simulation."
        failed = fallback.index[fallback["full_file_path"].isna()]
        mapped.loc[failed, "simulation_match_reason"] = (
            "No exact placement match; BL/BT fallback also failed: " + fallback.loc[failed, "mapping_reason"].astype(str)
        )
    mapped.loc[mapped["full_file_path"].isna(), "simulation_electrode_placement"] = pd.NA
    return mapped.drop(columns=["subjid", "electrode_placement", "mapping_status", "mapping_reason"])


def _normalization_divisor(
    table: pd.DataFrame, column: str, configuration: tuple,
) -> pd.Series:
    """Validate the selected divisor only where a simulation was matched."""
    if column not in table:
        raise ValueError(
            f"Normalization column {column!r} is absent for configuration {configuration}. "
            "Use a final joined non-ROI column name, including any _cgi/_stim suffix."
        )
    matched = table["full_file_path"].notna()
    selected = table.loc[matched, column]
    complex_values = selected.map(np.iscomplexobj).astype(bool)
    numeric = pd.to_numeric(selected.astype(object).mask(complex_values), errors="coerce")
    values = numeric.to_numpy(dtype=float, na_value=np.nan)
    invalid = complex_values.to_numpy() | ~np.isfinite(values) | (values <= 0)
    if invalid.any():
        details = table.loc[selected.index[invalid], list(SERIES_COLUMNS)].copy()
        details["normalization_value"] = selected.loc[details.index]
        raise ValueError(
            f"Normalization column {column!r} must contain finite positive real numeric "
            f"values for matched rows in configuration {configuration}:\n"
            f"{details.to_string(index=False)}"
        )
    divisor = pd.Series(np.nan, index=table.index, dtype=float)
    divisor.loc[selected.index] = values
    return divisor


def build_clinical_tables(
    courses: pd.DataFrame,
    stimulus: pd.DataFrame,
    qoi: pd.DataFrame,
    *,
    field_name: str = "magnE_mean",
    subject_scan_map: Mapping[str, str] | str | Path | None = None,
    normalization_column: str | None = None,
    file_type: str = "msh",
) -> dict[tuple, pd.DataFrame]:
    """Build one wide table per configuration, preserving its dataset's cohort.

    ``courses`` and ``stimulus`` are the outputs of ``load_course_data`` and
    ``load_stimulation_data``. They already contain validated person IDs and,
    for courses, eligibility filtering and CGI change. All inputs remain unchanged.
    Dataset membership uses every inventory configuration; a missing individual
    configuration does not remove an otherwise eligible series from its dataset.
    ``normalization_column`` names a numeric non-ROI column after the clinical
    join. When supplied, divide unscaled ROI values before applying ``ef_sf``;
    the global surface mean and the divisor itself retain their source values.
    ``file_type`` selects the mapper's asset kind; NIfTI atlas workflows use
    ``"nifti"`` with the same clinical matching and scaling rules.
    """
    if not isinstance(field_name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", field_name):
        raise ValueError("field_name must be a nonempty field identifier without path separators.")
    if normalization_column is not None and (
        not isinstance(normalization_column, str)
        or not normalization_column
        or normalization_column != normalization_column.strip()
    ):
        raise ValueError("normalization_column must be a nonempty column name without surrounding whitespace.")
    base, sessions = _prepare_clinical(courses, stimulus)
    qoi, roi_columns = _prepare_qoi(qoi)
    roi_level = resolve_roi_level(qoi)
    roi_statistic = resolve_roi_statistic(qoi)
    raw_names = {roi: f"{field_name}_{roi}" for roi in roi_columns}
    scaled_names = {roi: f"{field_name}_scaled_{roi}" for roi in roi_columns}
    brain_column = f"{field_name}_brain_mean"
    if normalization_column in {*roi_columns, *raw_names.values(), *scaled_names.values()}:
        raise ValueError(
            f"normalization_column {normalization_column!r} must name a non-ROI column, "
            "not a raw or scaled ROI feature."
        )
    normalization_metadata = {
        "normalization_method": "none" if normalization_column is None else "divide",
        "normalization_column": "" if normalization_column is None else normalization_column,
    }
    roi_values = qoi[["full_file_path", "brain_mean", *roi_columns]].rename(
        columns={**raw_names, "brain_mean": brain_column},
    )
    # Level belongs to every series, including rows without a mesh match.
    # Keep it out of optional query_* match provenance.
    inventory = qoi.drop(columns=[*roi_columns, "brain_mean", "roi_level", "roi_statistic"])
    clinical_cohorts = {
        dataset: (
            base.loc[base["person_id"].isin(participants)],
            sessions.loc[sessions["person_id"].isin(participants)],
        )
        for dataset, participants in dataset_participants(inventory).items()
    }
    configurations = list(inventory.groupby(list(CONFIGURATION_COLUMNS), sort=False))
    configurations.sort(key=lambda item: (
        str(item[0][0]), str(item[0][1]), str(item[0][2]),
        int(item[0][3].split("_", 1)[1]), float(item[0][4]),
    ))
    tables = {}
    for configuration, configuration_inventory in configurations:
        configuration_values = dict(zip(CONFIGURATION_COLUMNS, configuration))
        dataset_base, dataset_sessions = clinical_cohorts[configuration_values["dataset_root"]]
        mapped = _map_series(dataset_sessions, configuration_inventory, subject_scan_map,
                             file_type=file_type)
        generated = [column for column in mapped.columns if column not in SERIES_COLUMNS]
        reserved = {*generated, *CONFIGURATION_COLUMNS, "field_name", "roi_level", "roi_statistic",
                    brain_column, *normalization_metadata, *raw_names.values(), *scaled_names.values()}
        overlap = reserved.intersection(base.columns)
        if overlap:
            raise ValueError(f"Clinical columns conflict with generated simulation/ROI columns: {sorted(overlap)}")
        table = dataset_base.merge(mapped, on=list(SERIES_COLUMNS), how="left", sort=False, validate="one_to_one")
        absent_session = table["simulation_match_status"].isna()
        table.loc[absent_session, "simulation_match_status"] = "missing_session2"
        table.loc[absent_session, "simulation_match_reason"] = "No stimulation session 2 exists for this treatment series."
        table = table.merge(roi_values, on="full_file_path", how="left", sort=False, validate="many_to_one")
        metadata = pd.DataFrame(
            {**configuration_values, "field_name": field_name, "roi_level": roi_level,
             "roi_statistic": roi_statistic,
             **normalization_metadata},
            index=table.index,
        )
        table = pd.concat([table, metadata], axis=1)
        if normalization_column is not None:
            divisor = _normalization_divisor(table, normalization_column, configuration)
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                normalized = table[list(raw_names.values())].div(divisor, axis=0)
            if np.isinf(normalized.to_numpy(dtype=float, na_value=np.nan)).any():
                raise ValueError(
                    f"Normalized ROI values overflow for normalization column "
                    f"{normalization_column!r} in configuration {configuration}."
                )
            table[list(raw_names.values())] = normalized
        with np.errstate(over="ignore", invalid="ignore"):
            scaled = table[list(raw_names.values())].mul(table["ef_sf"], axis=0)
        scaled.columns = list(scaled_names.values())
        if np.isinf(scaled.to_numpy(dtype=float, na_value=np.nan)).any():
            raise ValueError(f"Scaled ROI values overflow for configuration {configuration}.")
        table = pd.concat([table, scaled], axis=1)
        if table.columns.has_duplicates or len(table) != len(dataset_base) or table.duplicated(list(SERIES_COLUMNS)).any():
            raise ValueError(f"Treatment-series/ROI alignment failed for configuration {configuration}.")
        first = [*SERIES_COLUMNS, *CONFIGURATION_COLUMNS, "field_name", "roi_level", "roi_statistic", *_MATCH_COLUMNS]
        tables[configuration] = table[first + [column for column in table.columns if column not in first]]
    return tables
