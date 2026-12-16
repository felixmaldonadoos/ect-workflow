"""Prepare reusable clinical/simulation inputs without reading spatial fields."""

from __future__ import annotations

from collections import defaultdict
import csv
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import re
import shutil

import pandas as pd

from simnibs_parcel_analysis.hcp_clinical import (
    CONFIGURATION_COLUMNS, SERIES_COLUMNS, _map_series, _prepare_clinical,
    dataset_participants,
)
from simnibs_parcel_analysis.identifiers import base_subject_id
from simnibs_parcel_analysis.utils.loader import load_course_data, load_stimulation_data


ANCHOR_NAME = "tdcs_uq_gpc.msh"
IDENTITY_COLUMNS = (
    "results_root", "asf", "dataset_root", "model_type_dir", "subject_dir",
    "electrode_configuration", "threshold", "sim_result", "step",
)
SUMMARY_COLUMNS = ("simulation_id", "simulation_run_path", "simulation_step_path", "volume_mesh_path")


def _digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_query(path):
    path = Path(path).expanduser().resolve(strict=True)
    # Configuration identifiers must survive CSV round trips without numeric inference.
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), [])
    if not header or len(header) != len(set(header)) or any(not name.strip() or name != name.strip() for name in header):
        raise ValueError("Query must contain unique, nonempty column names without surrounding whitespace.")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if frame.columns.has_duplicates:
        raise ValueError("Query contains duplicate column names.")
    if missing := set((*IDENTITY_COLUMNS, "full_file_path", "m2m_dir")) - set(frame):
        raise ValueError(f"Query is missing columns: {sorted(missing)}")
    return frame


def _threshold(value):
    try:
        number = Decimal(str(value).strip())
        if not number.is_finite() or not 0 <= number <= 100:
            raise ValueError
    except (InvalidOperation, ValueError):
        raise ValueError(f"Invalid percentile threshold: {value!r}") from None
    return format(number.normalize(), "f")


def _simulation_rows(query):
    if query.columns.has_duplicates:
        raise ValueError("Query contains duplicate column names.")
    if missing := set((*IDENTITY_COLUMNS, "full_file_path", "m2m_dir")) - set(query):
        raise ValueError(f"Query is missing columns: {sorted(missing)}")
    frame = query.copy(deep=True)
    for column in IDENTITY_COLUMNS:
        frame[column] = frame[column].astype("string").str.strip()
    # Auxiliary catalog records may lack simulation context; they remain in the snapshot.
    present = frame[list(IDENTITY_COLUMNS)].notna().all(axis=1)
    present &= frame[list(IDENTITY_COLUMNS)].ne("").all(axis=1)
    anchors = frame.full_file_path.map(lambda value: Path(str(value)).name == ANCHOR_NAME)
    if (anchors & ~present).any():
        raise ValueError("Whole-head anchor is missing simulation identity metadata.")
    frame = frame.loc[present].copy()
    if not frame.empty:
        frame["threshold"] = frame["threshold"].map(_threshold)
        for subject in frame.subject_dir.unique():
            base_subject_id(subject, require_scan=True)
        if not frame.step.str.fullmatch(r"step_\d+").all():
            raise ValueError("Simulation steps must use step_N labels.")
    return frame


def _identity(record):
    values = [str(record[column]) for column in IDENTITY_COLUMNS]
    values[IDENTITY_COLUMNS.index("threshold")] = _threshold(record["threshold"])
    return "simulation_" + hashlib.sha256(
        json.dumps(values, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def _physical_path(value, label):
    if not isinstance(value, str) or not value.strip() or not Path(value).expanduser().is_absolute():
        raise ValueError(f"{label} must be a nonempty absolute path.")
    return Path(value).expanduser().resolve()


def _validate_anchor(record):
    mesh = _physical_path(record["full_file_path"], "Whole-head mesh")
    m2m = _physical_path(record["m2m_dir"], "m2m_dir")
    if mesh.name != ANCHOR_NAME or mesh.parent.name != record["step"]:
        raise ValueError("Whole-head anchor must be tdcs_uq_gpc.msh directly inside its step directory.")
    if mesh.parent.parent.name != record["sim_result"]:
        raise ValueError("Whole-head anchor run directory disagrees with sim_result.")
    # Ordered path components permit configured extra directory levels while detecting cross-run metadata.
    components = list(mesh.parent.parent.parent.parts)
    expected = ("asf", "dataset_root", "model_type_dir", "subject_dir", "electrode_configuration", "threshold")
    position = 0
    for column in expected:
        wanted = _threshold(record[column]) if column == "threshold" else str(record[column])
        candidates = []
        for index in range(position, len(components)):
            actual = components[index]
            if column == "threshold":
                try:
                    actual = _threshold(actual)
                except ValueError:
                    continue
            if actual == wanted:
                candidates.append(index)
        if not candidates:
            raise ValueError(f"Whole-head anchor path disagrees with {column} metadata.")
        position = candidates[0] + 1
    modeled = record["subject_dir"]
    scans = set(re.findall(r"subj-[A-Za-z0-9]+-\d{3}-\d{3}(?![A-Za-z0-9-])", str(m2m)))
    if scans != {modeled}:
        raise ValueError("m2m_dir must identify the same modeled scan as its simulation.")
    if record["model_type_dir"] not in m2m.parts:
        raise ValueError("m2m_dir must identify the same model_type_dir as its simulation.")
    return mesh, m2m


def simulation_inventory(query: pd.DataFrame) -> pd.DataFrame:
    """Return whole-head anchors with stable run/step IDs; never choose between runs."""
    rows = _simulation_rows(query)
    # Runs are selected before choosing a representation. A refreshed volume must not select a new run.
    conditions = [*CONFIGURATION_COLUMNS, "subject_dir", "electrode_configuration"]
    runs = rows[[*IDENTITY_COLUMNS]].drop_duplicates()
    if runs.duplicated(conditions, keep=False).any():
        raise ValueError("Competing simulation runs within a configuration/scan/placement; supply explicit query filters.")
    anchors = rows.loc[rows.full_file_path.map(lambda value: Path(str(value)).name == ANCHOR_NAME)].copy()
    for column in SUMMARY_COLUMNS:
        if column in anchors:
            raise ValueError(f"Raw query contains reserved generated column: {column}")
    anchors = anchors.drop_duplicates().reset_index(drop=True)
    identities, run_paths, step_paths = [], [], []
    for record in anchors.to_dict(orient="records"):
        mesh, _ = _validate_anchor(record)
        identities.append(_identity(record))
        run_paths.append(str(mesh.parent.parent))
        step_paths.append(str(mesh.parent))
    anchors["simulation_id"] = identities
    anchors["simulation_run_path"] = run_paths
    anchors["simulation_step_path"] = step_paths
    anchors["volume_mesh_path"] = anchors.full_file_path
    if anchors.simulation_id.duplicated().any():
        raise ValueError("Multiple whole-head anchors or conflicting metadata identify the same simulation.")
    return anchors


def resolve_simulations(summary: pd.DataFrame, query_path: Path) -> pd.DataFrame:
    """Resolve refreshed artifacts only for pinned simulation IDs and anatomical paths."""
    if missing := set((*IDENTITY_COLUMNS, "simulation_id", "full_file_path", "m2m_dir")) - set(summary):
        raise ValueError(f"Simulation summary is missing columns: {sorted(missing)}")
    if summary.simulation_id.duplicated().any():
        raise ValueError("Simulation summary must contain one row per simulation_id.")
    query = _simulation_rows(_read_query(query_path))
    query["_pinned_id"] = query.apply(_identity, axis=1) if not query.empty else pd.Series(dtype=str)
    resolved = []
    for pinned in summary.to_dict(orient="records"):
        if pinned["simulation_id"] != _identity(pinned):
            raise ValueError("Simulation summary identity disagrees with its pinned metadata.")
        selected = query.loc[query._pinned_id.eq(pinned["simulation_id"])].drop(columns="_pinned_id")
        anchors = simulation_inventory(selected)
        if len(anchors) != 1:
            raise ValueError(f"Refreshed query must contain exactly one pinned whole-head anchor: {pinned['simulation_id']}")
        record = anchors.iloc[0].to_dict()
        current_mesh, current_m2m = _validate_anchor(record)
        pinned_mesh, pinned_m2m = _validate_anchor(pinned)
        if current_mesh != pinned_mesh or current_m2m != pinned_m2m:
            raise ValueError("Refreshed query changes a pinned simulation mesh or m2m identity.")
        for column in ("simulation_run_path", "simulation_step_path"):
            if column in pinned and _physical_path(pinned[column], column) != Path(record[column]):
                raise ValueError(f"Pinned {column} disagrees with the selected simulation.")
        resolved.append(record)
    return pd.DataFrame(resolved, columns=[*query.drop(columns="_pinned_id").columns, *SUMMARY_COLUMNS])


def _filters(query, items):
    selections = defaultdict(list)
    for item in items:
        key, separator, value = item.partition("=")
        key, value = key.strip(), value.strip()
        if not separator or not key or not value:
            raise ValueError("Query filters must use COLUMN=VALUE.")
        if key not in query:
            raise ValueError(f"Unknown query filter column: {key}")
        selections[key].append(_threshold(value) if key == "threshold" else value)
    frame = query.copy()
    for column, values in selections.items():
        actual = frame[column].astype("string").str.strip()
        if column == "threshold":
            actual = actual.map(lambda value: _threshold(value) if pd.notna(value) and value else "")
        frame = frame.loc[actual.isin(values)]
    return frame, dict(selections)


def _prepare_tables(query_path, clinical_path, *, subject_scan_map=None, query_filters=(), check_files=False):
    query_path, clinical_path = (Path(path).expanduser().resolve(strict=True) for path in (query_path, clinical_path))
    sources = {"query": query_path, "clinical": clinical_path}
    if subject_scan_map is not None:
        subject_scan_map = Path(subject_scan_map).expanduser().resolve(strict=True)
        sources["subject_scan_map"] = subject_scan_map
    hashes = {key: _digest(path) for key, path in sources.items()}
    raw_query = _read_query(query_path)
    selected, filters = _filters(raw_query, query_filters)
    context = _simulation_rows(selected)
    if context.empty:
        raise ValueError("No simulation records remain after query selection.")
    inventory = simulation_inventory(context)
    if check_files:
        for record in inventory.to_dict(orient="records"):
            mesh, m2m = _validate_anchor(record)
            if not mesh.is_file() or not m2m.is_dir():
                raise FileNotFoundError("A selected whole-head mesh or m2m directory does not exist.")
    courses = load_course_data(clinical_path)
    base, sessions = _prepare_clinical(courses, load_stimulation_data(clinical_path))
    memberships = dataset_participants(context)
    all_people = set().union(*memberships.values())
    unassigned = courses.loc[~courses.person_id.isin(all_people)].copy()
    unassigned["dataset_assignment_reason"] = "Participant is absent from every dataset in the selected simulation inventory."
    tables, audit = [], []
    configuration_columns = list(CONFIGURATION_COLUMNS)
    for configuration, _ in context.groupby(configuration_columns, sort=True, observed=True):
        values = dict(zip(configuration_columns, configuration))
        members = memberships[values["dataset_root"]]
        clinical = base.loc[base.person_id.isin(members)].copy()
        selected_sessions = sessions.loc[sessions.person_id.isin(members)]
        matching = inventory
        for column, value in values.items():
            matching = matching.loc[matching[column].eq(value)]
        mapped = _map_series(selected_sessions, matching, subject_scan_map, file_type="msh")
        generated = [column for column in mapped if column not in SERIES_COLUMNS]
        if overlap := set([*generated, *configuration_columns, *SUMMARY_COLUMNS, "m2m_dir"]) & set(base):
            raise ValueError(f"Clinical columns conflict with generated simulation columns: {sorted(overlap)}")
        table = clinical.merge(mapped, on=list(SERIES_COLUMNS), how="left", validate="one_to_one", sort=False)
        absent = table.simulation_match_status.isna()
        table.loc[absent, "simulation_match_status"] = "missing_session2"
        table.loc[absent, "simulation_match_reason"] = "No stimulation session 2 exists for this treatment series."
        for column in (*SUMMARY_COLUMNS, "m2m_dir"):
            table[column] = table[f"query_{column}"]
        for column, value in values.items():
            table[column] = value
        counts = table.simulation_match_status.value_counts()
        audit.append({**values, "total_series": len(table), **{status: int(counts.get(status, 0)) for status in
                     ("matched", "matched_bl_bt_fallback", "missing_session2", "missing_simulation")}})
        tables.append(table)
    master = pd.concat(tables, ignore_index=True)
    if master.empty:
        raise ValueError("No eligible clinical courses belong to the selected simulation datasets.")
    if master.duplicated([*SERIES_COLUMNS, *configuration_columns]).any():
        raise ValueError("Clinical master contains duplicate courses within a configuration.")
    first = [*SERIES_COLUMNS, *configuration_columns, "simulation_id", "simulation_match_status", "simulation_match_reason"]
    master = master[first + [column for column in master if column not in first]]
    summary = inventory.loc[inventory.simulation_id.isin(master.simulation_id.dropna())].copy().reset_index(drop=True)
    if any(_digest(path) != hashes[key] for key, path in sources.items()):
        raise ValueError("An input changed during clinical preparation; retry with stable inputs.")
    metadata = {"schema_version": 1, "analysis": "clinical_simulation_inputs", "status": "complete",
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "inputs": {key: {"path": str(path), "sha256": hashes[key]} for key, path in sources.items()},
                "query_filters": filters, "check_files": check_files, "anchor_filename": ANCHOR_NAME,
                "identity_columns": list(IDENTITY_COLUMNS), "row_keys": [*SERIES_COLUMNS, *configuration_columns],
                "n_clinical_rows": len(master), "n_simulations": len(summary), "n_inventory_artifacts": len(raw_query),
                "n_unassigned_courses": len(unassigned)}
    return master, summary, pd.DataFrame(audit), unassigned, metadata


def prepare_inputs(query_path, clinical_path, output_dir, *, subject_scan_map=None, query_filters=(), check_files=False) -> Path:
    """Publish a new reusable ROI-free clinical master and its simulation summary."""
    destination = Path(output_dir).expanduser().resolve()
    if destination.exists():
        raise FileExistsError(f"Output directory already exists: {destination}")
    master, summary, audit, unassigned, metadata = _prepare_tables(
        query_path, clinical_path, subject_scan_map=subject_scan_map,
        query_filters=query_filters, check_files=check_files,
    )
    destination.mkdir(parents=True, exist_ok=False)
    for name, frame in (("clinical_master", master), ("simulation_summary", summary),
                        ("match_summary", audit), ("unassigned_clinical_series", unassigned)):
        frame.to_csv(destination / f"{name}.csv", index=False)
    shutil.copyfile(metadata["inputs"]["query"]["path"], destination / "query_snapshot.csv")
    if _digest(destination / "query_snapshot.csv") != metadata["inputs"]["query"]["sha256"]:
        raise ValueError("Query changed while saving its inventory snapshot.")
    metadata["artifacts"] = {path.name: {"sha256": _digest(path)} for path in sorted(destination.iterdir())}
    (destination / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return destination
