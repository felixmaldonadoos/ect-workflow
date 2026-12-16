"""Vertexwise population maps with one equally weighted observation per course.

The clinical master owns representative-session and simulation selection.
Source datasets are pooled within each simulation configuration. A shared mesh
path can represent several courses: reads are reused, observations are not
deduplicated. Population SD describes variation across course maps, not
conductivity uncertainty within a simulation.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
import csv
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
import gc
from hashlib import sha256
import io
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd


CONFIGURATION_COLUMNS = ("asf", "dataset_root", "model_type_dir", "step", "threshold")
GROUP_COLUMNS = tuple(column for column in CONFIGURATION_COLUMNS if column != "dataset_root")
COURSE_COLUMNS = ("person_id", "series_num")
DEFAULT_RESULTS_ROOT = Path("/projects/p32903/Alex2/results/fsaverage")
OUTPUT_MESH_NAME = "population_fsavg.msh"
COORDINATE_ATOL_MM = 1e-5


@dataclass(frozen=True)
class PopulationInput:
    source_path: Path
    source_sha256: str
    field_name: str
    courses: pd.DataFrame
    summary: pd.DataFrame
    source_n_rows: int


@dataclass(frozen=True)
class PopulationMaps:
    mean: np.ndarray
    std: np.ndarray
    n_courses: int
    n_unique_meshes: int


def _field_identifier(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError("field_name must be a nonempty field identifier without path separators.")
    return value


def _read_master(path: Path) -> tuple[pd.DataFrame, str]:
    contents = path.read_bytes()
    try:
        reader = csv.reader(io.StringIO(contents.decode("utf-8-sig")), strict=True)
        columns = next(reader, [])
        if (not columns or len(columns) != len(set(columns))
                or any(not c or c != c.strip() for c in columns)):
            raise ValueError("Clinical master must have unique, nonempty, unpadded column names.")
        if {"source_row_number", "group_id"}.intersection(columns):
            raise ValueError("Clinical master uses reserved columns source_row_number or group_id.")
        records, row_numbers = [], []
        for number, row in enumerate(reader, start=2):
            if not row:
                continue
            if len(row) != len(columns):
                raise ValueError(f"Clinical master row {number} has an unexpected number of columns.")
            records.append(row)
            row_numbers.append(number)
    except (UnicodeError, csv.Error) as error:
        raise ValueError(f"Cannot read clinical master {path}: {error}") from error
    frame = pd.DataFrame(records, columns=columns, dtype=str)
    frame.insert(0, "source_row_number", row_numbers)
    return frame, sha256(contents).hexdigest()


def _series_number(value: str) -> int:
    try:
        number = Decimal(value)
        if (value != value.strip() or not number.is_finite() or number < 1
                or number != number.to_integral_value()
                or number > np.iinfo(np.int64).max):
            raise ValueError
        return int(number)
    except (InvalidOperation, ValueError, TypeError, OverflowError) as error:
        raise ValueError(f"series_num must be a finite positive integer for an acute course; got {value!r}.") from error


def prepare_population_master(
    master_path: str | Path, *, field_name: str = "magnE_mean",
) -> PopulationInput:
    """Validate course membership and paths without importing SimNIBS or writing.

    All selected acute-course rows are retained, including recorded placement
    fallbacks and review flags. No CGI completeness or stimulation covariates
    are required. A malformed or nonacute course fails rather than disappearing
    from the denominator. Datasets are pooled, with one contribution per course
    within each pooled configuration. Mesh contents are validated during
    calculation.
    """
    field_name = _field_identifier(field_name)
    source = Path(master_path).expanduser().resolve(strict=True)
    frame, source_hash = _read_master(source)
    required = {*CONFIGURATION_COLUMNS, *COURSE_COLUMNS, "field_name", "full_file_path"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Clinical master is missing required columns: {sorted(missing)}")
    selected = frame.loc[frame["field_name"].eq(field_name)].copy()
    if selected.empty:
        raise ValueError(f"No clinical master rows for field_name={field_name!r}.")
    for column in (*CONFIGURATION_COLUMNS, "person_id", "full_file_path"):
        valid = selected[column].map(lambda value: bool(value) and value == value.strip())
        if not valid.all():
            rows = selected.loc[~valid, "source_row_number"].tolist()
            raise ValueError(f"Missing or padded {column!r} in clinical master rows {rows}.")
    selected["series_num"] = selected["series_num"].map(_series_number).astype("int64")
    identity = [*GROUP_COLUMNS, *COURSE_COLUMNS]
    duplicate = selected.duplicated(identity, keep=False)
    if duplicate.any():
        detail = selected.loc[duplicate, ["source_row_number", "dataset_root", *identity]].to_dict("records")
        raise ValueError(
            "Duplicate acute course within pooled simulation configuration; each "
            f"course must contribute once across source datasets: {detail!r}"
        )
    for filename in selected["full_file_path"].unique():
        path = Path(filename)
        if not path.is_absolute() or path.suffix.lower() != ".msh":
            raise ValueError(f"full_file_path must be an absolute .msh path: {filename!r}")
        if not path.is_file():
            raise FileNotFoundError(f"Course fsaverage mesh does not exist: {filename}")

    selected["group_id"] = ""
    records = []
    output_fields = set()
    for index, (identity_values, group) in enumerate(
        selected.groupby(list(GROUP_COLUMNS), sort=True, observed=True), start=1,
    ):
        group_id = f"group_{index:03d}"
        selected.loc[group.index, "group_id"] = group_id
        prefix = "_".join(str(value) for value in identity_values)
        mean_name = _field_identifier(f"{prefix}_mean")
        std_name = _field_identifier(f"{prefix}_std")
        if output_fields.intersection((mean_name, std_name)):
            raise ValueError(f"Configuration field name collision after joining with underscores: {prefix!r}")
        output_fields.update((mean_name, std_name))
        dataset_counts = {
            dataset: {
                "n_courses": len(members),
                "n_patients": int(members["person_id"].nunique()),
                "n_unique_meshes": int(members["full_file_path"].nunique()),
            }
            for dataset, members in group.groupby("dataset_root", sort=True, observed=True)
        }
        records.append({
            "group_id": group_id, **dict(zip(GROUP_COLUMNS, identity_values)),
            "dataset_root": "all_datasets", "dataset_mode": "pooled",
            "source_dataset_roots": json.dumps(sorted(dataset_counts)),
            "source_dataset_counts": json.dumps(dataset_counts, sort_keys=True),
            "n_courses": len(group), "n_patients": int(group["person_id"].nunique()),
            "n_unique_meshes": int(group["full_file_path"].nunique()),
            "mesh_path": OUTPUT_MESH_NAME,
            "mean_field": mean_name, "std_field": std_name,
        })
    selected = selected.sort_values(["group_id", *COURSE_COLUMNS]).reset_index(drop=True)
    return PopulationInput(source, source_hash, field_name, selected, pd.DataFrame(records), len(frame))


def _standard_template():
    # Keep all SimNIBS/MPI imports out of master inspection and dry-run.
    from simnibs.mesh_tools import mesh_io
    from simnibs.utils.mesh_element_properties import ElementTags

    hemispheres = mesh_io.load_fsaverage_template("central", resolution=7)
    for side, tag in (("lh", ElementTags.LH_CENTRAL_SURFACE),
                      ("rh", ElementTags.RH_CENTRAL_SURFACE)):
        hemispheres[side].elm.tag1[:] = tag
        hemispheres[side].elm.tag2[:] = tag
    template = hemispheres["lh"].join_mesh(hemispheres["rh"])
    template.nodedata = []
    template.elmdata = []
    return template


def _load_mesh(path):
    import simnibs

    return simnibs.read_msh(str(path))


def _write_mesh(mesh, path):
    from simnibs.mesh_tools import mesh_io

    mesh_io.write_msh(mesh, str(path))


def _validate_template(template):
    coordinates = np.asarray(template.nodes.node_coord)
    if (int(template.nodes.nr) < 1 or coordinates.shape != (int(template.nodes.nr), 3)
            or np.iscomplexobj(coordinates) or not np.isfinite(coordinates).all()):
        raise ValueError("Reference fsaverage template has invalid node coordinates.")
    if int(template.elm.nr) < 1 or not np.all(np.asarray(template.elm.elm_type) == 2):
        raise ValueError("Reference fsaverage template must be a nonempty triangle-only surface.")


def _read_validated_values(filename, *, template, field_name, mesh_loader):
    mesh = mesh_loader(filename)
    if int(mesh.nodes.nr) != int(template.nodes.nr) or int(mesh.elm.nr) != int(template.elm.nr):
        raise ValueError(f"{filename}: mesh size does not match standard fsaverage geometry.")
    coordinates = np.asarray(mesh.nodes.node_coord)
    reference = np.asarray(template.nodes.node_coord)
    if (coordinates.shape != reference.shape or np.iscomplexobj(coordinates)
            or not np.isfinite(coordinates).all()
            or not np.allclose(coordinates, reference, rtol=0, atol=COORDINATE_ATOL_MM)):
        raise ValueError(f"{filename}: node coordinates/order do not match standard fsaverage geometry.")
    for name in ("elm_type", "node_number_list", "tag1", "tag2"):
        if not np.array_equal(np.asarray(getattr(mesh.elm, name)),
                              np.asarray(getattr(template.elm, name))):
            raise ValueError(f"{filename}: {name} does not match fsaverage topology/hemisphere ordering.")
    fields = [field for field in mesh.nodedata if field.field_name == field_name]
    if len(fields) != 1 or any(field.field_name == field_name for field in mesh.elmdata):
        raise ValueError(f"{filename}: {field_name!r} must occur exactly once as a nodal field.")
    raw = np.asarray(fields[0].value)
    if np.iscomplexobj(raw):
        raise ValueError(f"{filename}: {field_name!r} must contain real scalar values.")
    try:
        values = np.array(raw, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{filename}: {field_name!r} must contain numeric scalar values.") from error
    if values.shape == (int(template.nodes.nr), 1):
        values = values[:, 0]
    if values.shape != (int(template.nodes.nr),) or not np.isfinite(values).all():
        raise ValueError(f"{filename}: {field_name!r} must contain one finite scalar per fsaverage node.")
    return values


def average_course_meshes(
    courses: pd.DataFrame, *, template, field_name: str = "magnE_mean", mesh_loader=None,
) -> PopulationMaps:
    """Stream distinct meshes through multiplicity-weighted Welford updates.

    Multiplicity is the number of courses using a path, so this is equivalent
    to averaging all course rows separately. Memory does not grow with the
    number of meshes. Injected templates/loaders allow small numerical tests.
    """
    field_name = _field_identifier(field_name)
    if courses.empty or "full_file_path" not in courses:
        raise ValueError("At least one course with full_file_path is required.")
    paths = courses["full_file_path"]
    if not paths.map(lambda value: isinstance(value, str) and bool(value.strip())).all():
        raise ValueError("Every course must have a nonempty full_file_path.")
    _validate_template(template)
    loader = _load_mesh if mesh_loader is None else mesh_loader
    mean = np.zeros(int(template.nodes.nr), dtype=np.float64)
    m2 = np.zeros_like(mean)
    n = 0
    counts = Counter(paths)
    for filename, weight in sorted(counts.items()):
        values = _read_validated_values(filename, template=template,
                                        field_name=field_name, mesh_loader=loader)
        # SimNIBS fields reference their mesh. Reclaim those cycles after each
        # read rather than retaining hundreds of unrelated UQ fields in RAM.
        gc.collect()
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                delta = values - mean
                new_n = n + weight
                mean += delta * (weight / new_n)
                m2 += weight * delta * (values - mean)
                n = new_n
        except FloatingPointError as error:
            raise ValueError(f"{filename}: population mean/variance calculation overflowed.") from error
    std = np.sqrt(np.maximum(m2 / n, 0.0))
    return PopulationMaps(mean, std, n, len(counts))


def _new_run_dir(results_root: Path) -> Path:
    stamp = datetime.now(ZoneInfo("America/Chicago")).strftime("%Y%m%d_%H%M%S")
    base = results_root / f"population_{stamp}"
    destination, suffix = base, 0
    while True:
        try:
            destination.mkdir(parents=True, exist_ok=False)
            return destination
        except FileExistsError:
            suffix += 1
            destination = base.with_name(f"{base.name}_{suffix}")


def _membership(courses: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "source_row_number", "group_id", *CONFIGURATION_COLUMNS,
        *COURSE_COLUMNS, "field_name", "full_file_path", "modeled_subjid",
        "subjid_base", "session_num", "date", "electrode_placement",
        "simulation_electrode_placement", "simulation_match_status",
        "simulation_match_reason", "needs_review", "query_sim_result", "query_m2m_dir", "ef_sf",
    ]
    return courses[[column for column in columns if column in courses]].copy()


def run_population_average(
    prepared: PopulationInput, *, results_root: str | Path = DEFAULT_RESULTS_ROOT,
    mesh_loader=None, template=None, mesh_writer=None,
) -> Path:
    """Write pooled mean/SD fields for all configurations on one fsaverage mesh.

    The input master and source meshes are never modified. Failed runs may
    contain partial output but never a completed manifest. Loader/template/
    writer injection is intended for tests; normal runs use SimNIBS fsaverage.
    """
    if not isinstance(prepared, PopulationInput):
        raise TypeError("prepared must be the result of prepare_population_master().")
    reference = _standard_template() if template is None else template
    _validate_template(reference)
    writer = _write_mesh if mesh_writer is None else mesh_writer
    destination = _new_run_dir(Path(results_root).expanduser().resolve())
    print(f"Population output directory: {destination}", flush=True)
    summary = prepared.summary.copy()
    output = deepcopy(reference)
    output.nodedata = []
    output.elmdata = []
    for record in summary.to_dict("records"):
        group = prepared.courses.loc[prepared.courses["group_id"].eq(record["group_id"])]
        maps = average_course_meshes(group, template=reference, field_name=prepared.field_name,
                                     mesh_loader=mesh_loader)
        output.add_node_field(maps.mean, record["mean_field"])
        output.add_node_field(maps.std, record["std_field"])
        gc.collect()
        print(f"{record['group_id']}: N={maps.n_courses} courses, "
              f"{maps.n_unique_meshes} distinct meshes -> "
              f"{record['mean_field']}, {record['std_field']}", flush=True)

    mesh_path = destination / OUTPUT_MESH_NAME
    writer(output, str(mesh_path))
    print(f"Visualization mesh: {mesh_path} ({len(output.nodedata)} fields)", flush=True)
    del output
    gc.collect()

    summary.to_csv(destination / "group_summary.csv", index=False)
    _membership(prepared.courses).to_csv(destination / "membership.csv", index=False)
    manifest = {
        "status": "complete", "analysis": "fsaverage_course_population",
        "master": {"source_path": str(prepared.source_path), "sha256": prepared.source_sha256,
                   "n_source_rows": prepared.source_n_rows,
                   "n_selected_rows": len(prepared.courses)},
        "settings": {"field_name": prepared.field_name,
                     "group_columns": list(GROUP_COLUMNS), "dataset_mode": "pooled",
                     "course_columns": list(COURSE_COLUMNS), "sample_unit": "acute_course",
                     "weighting": "equal_course", "variance_ddof": 0,
                     "normalization": "none", "stimulation_scaling": "none",
                     "output_layout": "single_mesh"},
        "geometry": {"template": "SimNIBS fsaverage central", "resolution": 7,
                     "hemisphere_order": ["lh", "rh"], "n_nodes": int(reference.nodes.nr),
                     "n_triangles": int(reference.elm.nr),
                     "coordinate_atol_mm": COORDINATE_ATOL_MM},
        "n_groups": len(summary),
        "n_courses": len(prepared.courses[list(COURSE_COLUMNS)].drop_duplicates()),
        "n_patients": int(prepared.courses["person_id"].nunique()),
        "n_unique_meshes": int(prepared.courses["full_file_path"].nunique()),
        "outputs": {"summary": "group_summary.csv", "membership": "membership.csv",
                    "mesh": OUTPUT_MESH_NAME},
        "groups": [
            {**record,
             "source_dataset_roots": json.loads(record["source_dataset_roots"]),
             "source_dataset_counts": json.loads(record["source_dataset_counts"])}
            for record in summary.to_dict("records")
        ], "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "standard_deviation": "Across acute-course maps, not within-simulation conductivity uncertainty.",
    }
    with (destination / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return destination
