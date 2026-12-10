"""Exact HCP region-name annotation, including copies of completed saved runs.

This module reads label/result tables and saved-run manifests only. It never
imports the correlation workflow, computes statistics, or opens paths recorded
inside clinical or simulation metadata. Numeric audit sidecars are copied
unchanged when annotating a saved run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import csv
import io
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import stat

import pandas as pd

from .hcp_rois import ROI_LEVELS, resolve_roi_level, validate_roi_identifiers


DEFAULT_REGION_LABELS_PATH = (
    Path(__file__).resolve().parents[2]
    / "atlases" / "hcp" / "HCP-MMP1_UniqueRegionList.csv"
)
REGION_ALIASES = {"7PL": "7Pl"}
_FEATURE_SUFFIX = re.compile(r"_(lh|rh)\.([^.]+)$")
_KEY_COLUMNS = ("region", "LR")
_SOURCE_COLUMN = "regionLongName"
_OUTPUT_COLUMN = "roi_name"
_RETAINED_COLUMNS = (
    "regionName", "regionLongName", "regionIdLabel", "LR", "region",
    "Lobe", "cortex", "regionID", "Cortex_ID",
)
_CORTEX_COLUMNS = (
    "LR", "cortex", "Cortex_ID", "Lobe", "member_regions", "member_lobes",
    "source_cortex_names",
)
_CORTEX_NAME_ALIASES = {
    "15": {"Temporo-Parieto_Occipital_Junction": "Temporo-Parieto-Occipital_Junction"},
}


@dataclass(frozen=True)
class HCPRegionLabels:
    """Exact ``(region, LR)`` lookup and the provenance of its source CSV."""

    labels: dict[tuple[str, str], str]
    provenance: dict
    metadata: dict[tuple[str, str], dict[str, str]] = field(default_factory=dict)
    metadata_columns: tuple[str, ...] = ()
    roi_level: str = "parcel"


def _csv_strings(contents: bytes, *, context: str) -> pd.DataFrame:
    """Read every value as text, rejecting ambiguous or malformed headers."""
    try:
        reader = csv.reader(io.StringIO(contents.decode("utf-8-sig")), strict=True)
        header = next(reader, [])
        for row_number, row in enumerate(reader, start=2):
            if row and len(row) != len(header):
                raise ValueError(
                    f"CSV row {row_number} has {len(row)} values for {len(header)} "
                    f"columns: {context}"
                )
    except (UnicodeError, csv.Error) as error:
        raise ValueError(f"Cannot read CSV header for {context}: {error}") from error
    if not header or any(not name.strip() for name in header):
        raise ValueError(f"CSV header contains missing column names: {context}")
    if len(header) != len(set(header)):
        raise ValueError(f"CSV header contains duplicate column names: {context}")
    try:
        return pd.read_csv(io.BytesIO(contents), dtype=str, keep_default_na=False)
    except (ValueError, UnicodeError, pd.errors.ParserError) as error:
        raise ValueError(f"Cannot read CSV {context}: {error}") from error


def load_hcp_region_labels(
    path: str | Path | None = None, *, roi_level: str = "parcel",
) -> HCPRegionLabels:
    """Load exact names and available atlas annotations from a source CSV.

    ``HCP_REGION_LABELS_PATH`` overrides the default only when ``path`` is None.
    Keys are case-sensitive, and only the explicitly approved ``7PL -> 7Pl``
    fallback is permitted by :func:`annotate_hcp_regions`. Approved name,
    category, and identifier fields retain their source header order and string
    values. Coordinates and volumes are not retained.
    """
    if not isinstance(roi_level, str) or roi_level not in ROI_LEVELS:
        raise ValueError(f"roi_level must be parcel or cortex, got {roi_level!r}.")
    if path is None:
        path = os.environ.get("HCP_REGION_LABELS_PATH") or DEFAULT_REGION_LABELS_PATH
    if not isinstance(path, (str, Path)) or not str(path).strip():
        raise ValueError("Region labels path must be a nonempty path.")
    source = Path(path).expanduser().resolve(strict=True)
    if not source.is_file():
        raise ValueError(f"Region labels CSV is not a regular file: {source}")
    contents = source.read_bytes()
    table = _csv_strings(contents, context=str(source))
    required = {*_KEY_COLUMNS, _SOURCE_COLUMN}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"Region labels CSV {source} is missing columns: {sorted(missing)!r}")
    if table.empty:
        raise ValueError(f"Region labels CSV contains no region rows: {source}")
    labels = {}
    metadata = {}
    metadata_columns = tuple(column for column in table.columns if column in _RETAINED_COLUMNS)
    for row_number, record in enumerate(
        table[list(metadata_columns)].to_dict(orient="records"), start=2,
    ):
        region, hemisphere, name = (record[column] for column in (*_KEY_COLUMNS, _SOURCE_COLUMN))
        if any(not isinstance(value, str) or not value.strip()
               for value in (region, hemisphere, name)):
            raise ValueError(f"Blank region/LR/regionLongName in {source}, CSV row {row_number}.")
        if region != region.strip() or hemisphere not in ("L", "R"):
            raise ValueError(
                f"Invalid region/LR key in {source}, CSV row {row_number}: "
                f"{(region, hemisphere)!r}; region must be exact and LR must be L or R."
            )
        key = (region, hemisphere)
        if key in labels:
            raise ValueError(f"Duplicate region/LR lookup key {key!r} in {source}, CSV row {row_number}.")
        labels[key] = name
        metadata[key] = record
    parcel_labels = HCPRegionLabels(labels, {
        "source_path": str(source),
        "sha256": sha256(contents).hexdigest(),
        "key_columns": list(_KEY_COLUMNS),
        "source_column": _SOURCE_COLUMN,
        "output_column": _OUTPUT_COLUMN,
        "aliases": REGION_ALIASES.copy(),
        "retained_columns": list(metadata_columns),
        "output_columns": [_OUTPUT_COLUMN, *metadata_columns],
        "roi_level": "parcel",
    }, metadata, metadata_columns)
    return build_cortex_region_labels(parcel_labels) if roi_level == "cortex" else parcel_labels


def build_cortex_region_labels(parcel_labels: HCPRegionLabels) -> HCPRegionLabels:
    """Group original lookup parcels by Cortex_ID and hemisphere.

    Cortex identifiers are canonical positive integer strings. The approved
    Cortex_ID 15 spelling repair affects its display name only; every original
    source name and member parcel identifier remains in the group metadata.
    No field values or parcel averages are consumed by this lookup builder.
    """
    if not isinstance(parcel_labels, HCPRegionLabels) or parcel_labels.roi_level != "parcel":
        raise ValueError("Cortex labels must be built from parcel-level HCPRegionLabels.")
    required = {"region", "LR", "cortex", "Cortex_ID", "Lobe"}
    missing_columns = required - set(parcel_labels.metadata_columns)
    if missing_columns:
        raise ValueError(f"Cortex labels require atlas columns: {sorted(missing_columns)!r}")
    groups = {}
    id_names = {}
    name_ids = {}
    for key in parcel_labels.labels:
        region, side = key
        prefix = "lh" if side == "L" else "rh" if side == "R" else None
        if prefix is None:
            raise ValueError(f"Invalid parcel lookup hemisphere: {key!r}.")
        validate_roi_identifiers([f"{prefix}.{region}"], "parcel")
        record = parcel_labels.metadata.get(key)
        if not isinstance(record, dict) or not required.issubset(record):
            raise ValueError(f"Parcel lookup {key!r} is missing cortex metadata columns.")
        if record["region"] != region or record["LR"] != side:
            raise ValueError(f"Parcel lookup key {key!r} conflicts with its region/LR metadata.")
        cortex_id, source_name, lobe = (record[column] for column in ("Cortex_ID", "cortex", "Lobe"))
        if not isinstance(cortex_id, str) or re.fullmatch(r"[1-9][0-9]*", cortex_id) is None:
            raise ValueError(f"Parcel {key!r}: Cortex_ID must be a canonical positive integer string.")
        if any(not isinstance(value, str) or not value.strip() for value in (source_name, lobe)):
            raise ValueError(f"Parcel {key!r}: cortex and Lobe must be nonblank strings.")
        name = _CORTEX_NAME_ALIASES.get(cortex_id, {}).get(source_name, source_name)
        if cortex_id in id_names and id_names[cortex_id] != name:
            raise ValueError(
                f"Cortex_ID {cortex_id!r} has conflicting cortex names across parcels/hemispheres: "
                f"{id_names[cortex_id]!r}, {source_name!r}."
            )
        if name in name_ids and name_ids[name] != cortex_id:
            raise ValueError(f"Cortex name {name!r} is assigned to multiple Cortex_ID values.")
        id_names[cortex_id] = name
        name_ids[name] = cortex_id
        group = groups.setdefault((cortex_id, side), {"regions": [], "lobes": set(), "names": set()})
        group["regions"].append(f"{prefix}.{region}")
        group["lobes"].add(lobe)
        group["names"].add(source_name)
    if not groups:
        raise ValueError("Cannot build cortex labels from an empty parcel lookup.")
    hemisphere_ids = {side: {cortex_id for cortex_id, hemisphere in groups if hemisphere == side}
                      for side in ("L", "R")}
    if hemisphere_ids["L"] != hemisphere_ids["R"]:
        raise ValueError(
            "Cortex_ID groups must match across hemispheres; "
            f"missing from L={sorted(hemisphere_ids['R'] - hemisphere_ids['L'], key=int)!r}, "
            f"missing from R={sorted(hemisphere_ids['L'] - hemisphere_ids['R'], key=int)!r}."
        )
    names = {}
    metadata = {}
    for (cortex_id, side), group in sorted(groups.items(), key=lambda item: (item[0][1], int(item[0][0]))):
        key = (f"cortex_{cortex_id}", side)
        cortex = id_names[cortex_id]
        lobes = sorted(group["lobes"])
        names[key] = f"{cortex}_{side}"
        metadata[key] = {
            "LR": side, "cortex": cortex, "Cortex_ID": cortex_id,
            "Lobe": lobes[0] if len(lobes) == 1 else "",
            "member_regions": json.dumps(sorted(group["regions"]), ensure_ascii=False),
            "member_lobes": json.dumps(lobes, ensure_ascii=False),
            "source_cortex_names": json.dumps(sorted(group["names"]), ensure_ascii=False),
        }
    provenance = {
        **parcel_labels.provenance,
        "roi_level": "cortex", "source_roi_level": "parcel",
        "key_columns": ["Cortex_ID", "LR"], "source_column": "cortex",
        "roi_name_rule": "cortex + '_' + LR",
        "cortex_name_aliases": {key: value.copy() for key, value in _CORTEX_NAME_ALIASES.items()},
        "retained_columns": list(_CORTEX_COLUMNS),
        "output_columns": [_OUTPUT_COLUMN, *_CORTEX_COLUMNS],
    }
    return HCPRegionLabels(names, provenance, metadata, _CORTEX_COLUMNS, "cortex")


def annotate_hcp_regions(results: pd.DataFrame, labels: HCPRegionLabels) -> pd.DataFrame:
    """Add exact source names/atlas fields without changing sample statistics.

    Feature ``x`` is authoritative: its terminal ``_lh.CODE``/``_rh.CODE``
    suffix provides the source code and side. Existing ROI metadata must agree
    with that suffix. The alias changes lookup behavior only, never identifiers.
    Available atlas fields follow ``roi_name`` in source header order, retaining
    blank optional values and string IDs. Existing copies of those fields are
    refreshed from the same resolved lookup row.
    """
    if not isinstance(results, pd.DataFrame):
        raise TypeError("results must be a DataFrame.")
    if not isinstance(labels, HCPRegionLabels):
        raise TypeError("labels must be HCPRegionLabels.")
    if results.columns.has_duplicates:
        raise ValueError("Result table contains duplicate column names.")
    if "x" not in results:
        raise ValueError("Result table is missing authoritative feature column 'x'.")
    if not isinstance(labels.roi_level, str) or labels.roi_level not in ROI_LEVELS:
        raise ValueError(f"Invalid label roi_level: {labels.roi_level!r}.")
    level = resolve_roi_level(results, default=labels.roi_level)
    if level != labels.roi_level:
        raise ValueError(f"Result roi_level={level!r} conflicts with label roi_level={labels.roi_level!r}.")
    metadata_columns = tuple(labels.metadata_columns)
    allowed_metadata = _CORTEX_COLUMNS if level == "cortex" else _RETAINED_COLUMNS
    if (len(metadata_columns) != len(set(metadata_columns))
            or any(column not in allowed_metadata for column in metadata_columns)):
        raise ValueError("Atlas metadata columns must be unique approved name/category/identifier fields.")
    names = []
    atlas_values = {column: [] for column in metadata_columns}
    missing = []
    for position, row in enumerate(results.to_dict(orient="records"), start=2):
        feature = row["x"]
        match = _FEATURE_SUFFIX.search(feature) if isinstance(feature, str) else None
        if match is None:
            raise ValueError(
                f"Feature {feature!r} at CSV row {position} must end in _lh.CODE or _rh.CODE."
            )
        hemisphere, code = match.groups()
        validate_roi_identifiers([f"{hemisphere}.{code}"], level)
        expected = {"roi_org": f"{hemisphere}.{code}", "roi": code, "hemi": hemisphere.upper()}
        for column, value in expected.items():
            if column in row and (not isinstance(row[column], str) or row[column] != value):
                raise ValueError(
                    f"Feature {feature!r} at CSV row {position} conflicts with "
                    f"{column}={row[column]!r}; expected {value!r}."
                )
        side = "L" if hemisphere == "lh" else "R"
        key = (code, side)
        if level == "parcel" and key not in labels.labels and code in REGION_ALIASES:
            key = (REGION_ALIASES[code], side)
        if key not in labels.labels:
            missing.append({"x": feature, "region": code, "LR": side})
            continue
        name = labels.labels[key]
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Lookup key {key!r} has a blank or invalid roi_name.")
        names.append(name)
        if metadata_columns:
            record = labels.metadata.get(key)
            if not isinstance(record, dict):
                raise ValueError(f"Lookup key {key!r} has no atlas metadata record.")
            for column in metadata_columns:
                if column not in record or not isinstance(record[column], str):
                    raise ValueError(f"Lookup key {key!r} requires string atlas metadata {column!r}.")
                atlas_values[column].append(record[column])
    if missing:
        raise ValueError(f"No {level} ROI label lookup matches for result features: {missing!r}")
    annotated = results.copy(deep=True)
    for column in (_OUTPUT_COLUMN, *metadata_columns):
        if column in annotated:
            annotated.pop(column)
    anchor = "roi" if "roi" in annotated else "x"
    position = annotated.columns.get_loc(anchor) + 1
    annotated.insert(position, _OUTPUT_COLUMN, names)
    for offset, column in enumerate(metadata_columns, start=1):
        annotated.insert(position + offset, column, atlas_values[column])
    if "roi_level" not in annotated:
        annotated["roi_level"] = level
    return annotated


def _raise_walk_error(error):
    raise error


def _source_tree(source: Path) -> tuple[list[Path], list[Path]]:
    """List regular entries without following any internal symlink."""
    directories = []
    files = []
    for current, directory_names, file_names in os.walk(
        source, topdown=True, followlinks=False, onerror=_raise_walk_error,
    ):
        base = Path(current)
        for name in sorted(directory_names + file_names):
            entry = base / name
            mode = entry.lstat().st_mode
            if stat.S_ISLNK(mode):
                raise ValueError(f"Saved run contains an internal symlink; refusing to follow it: {entry}")
            relative = entry.relative_to(source)
            if stat.S_ISDIR(mode):
                directories.append(relative)
            elif stat.S_ISREG(mode):
                files.append(relative)
            else:
                raise ValueError(f"Saved run contains a nonregular entry: {entry}")
    return sorted(directories, key=lambda path: (len(path.parts), str(path))), sorted(files)


def _relative_path(value, *, context: str) -> Path:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"Expected a contained relative path for {context}: {value!r}")
    pure = PurePosixPath(value)
    if pure.is_absolute() or PureWindowsPath(value).drive or not pure.parts or ".." in pure.parts:
        raise ValueError(f"Expected a contained relative path for {context}: {value!r}")
    return Path(*pure.parts)


def _validate_audit_reference(value, *, manifest_relative: Path,
                              source_files: set[Path], context: str) -> None:
    """Check a saved audit reference without opening any referenced file."""
    local = _relative_path(value, context=context)
    relative = manifest_relative.parent / local
    if relative not in source_files:
        raise ValueError(f"Saved audit reference is missing from the run tree for {context}: {value!r}")


def _manifest(source: Path, relative: Path, source_files: set[Path]):
    if relative not in source_files:
        raise ValueError(f"Completed saved run is missing manifest: {source / relative}")
    contents = (source / relative).read_bytes()
    try:
        manifest = json.loads(contents)
    except (ValueError, UnicodeError) as error:
        raise ValueError(f"Invalid saved-run manifest {source / relative}: {error}") from error
    if not isinstance(manifest, dict) or manifest.get("status") != "complete":
        raise ValueError(f"Saved-run manifest must have status='complete': {source / relative}")
    result_entries = manifest.get("results")
    if (not isinstance(result_entries, dict) or not result_entries
            or not set(result_entries).issubset({"raw", "scaled"})):
        raise ValueError(f"Manifest must declare raw and/or scaled result CSVs: {source / relative}")
    return manifest, sha256(contents).hexdigest()


def _manifest_roi_level(manifest: dict, *, context: str) -> str:
    level = manifest.get("roi_level", "parcel")
    if not isinstance(level, str) or level not in ROI_LEVELS:
        raise ValueError(f"Invalid roi_level in {context}: {level!r}.")
    settings = manifest.get("settings", {})
    if isinstance(settings, dict) and "roi_level" in settings and settings["roi_level"] != level:
        raise ValueError(f"Manifest and settings roi_level conflict in {context}.")
    return level


def _saved_cortex_membership(table: pd.DataFrame, annotated: pd.DataFrame,
                             labels: HCPRegionLabels, manifest: dict) -> None:
    """Prevent a relabeling copy from redefining an already computed cortex ROI."""
    if table.empty:
        return
    if "member_regions" not in table:
        original_labels = manifest.get("region_labels", {})
        if (not isinstance(original_labels, dict)
                or original_labels.get("sha256") != labels.provenance["sha256"]):
            raise ValueError(
                "Saved cortex results lack member_regions and their original lookup hash "
                "does not match; cortex membership cannot be verified."
            )
        return
    known_members = {
        member for record in labels.metadata.values()
        for member in json.loads(record["member_regions"])
    }

    def member_set(value, feature):
        try:
            members = json.loads(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid saved cortex member_regions JSON for {feature!r}.") from error
        if not isinstance(members, list) or not members:
            raise ValueError(f"Cortex member_regions must be a nonempty list for {feature!r}.")
        validate_roi_identifiers(members, "parcel")
        canonical = []
        for member in members:
            if member not in known_members:
                hemisphere, code = member.split(".", 1)
                if code in REGION_ALIASES:
                    alias = f"{hemisphere}.{REGION_ALIASES[code]}"
                    if alias in known_members:
                        member = alias
            canonical.append(member)
        if len(canonical) != len(set(canonical)):
            raise ValueError(f"Duplicate cortex member_regions for {feature!r}.")
        return frozenset(canonical)

    for feature, old_value, new_value in zip(
        table["x"], table["member_regions"], annotated["member_regions"],
    ):
        old_members = member_set(old_value, feature)
        new_members = member_set(new_value, feature)
        if old_members != new_members:
            raise ValueError(
                f"Saved cortex membership changed for {feature!r}; "
                f"removed={sorted(old_members - new_members)!r}, "
                f"added={sorted(new_members - old_members)!r}. "
                "Relabeling cannot change the parcels used to compute a cortex value."
            )


def _new_destination(source: Path, output_dir: str | Path | None) -> Path:
    if output_dir is None:
        destination = source.with_name(source.name + "_labeled")
        suffix = 1
        while destination.exists() or destination.is_symlink():
            destination = source.with_name(f"{source.name}_labeled_{suffix}")
            suffix += 1
    else:
        initial = Path(output_dir).expanduser()
        if initial.exists() or initial.is_symlink():
            raise FileExistsError(f"Labeled output directory already exists: {initial}")
        destination = initial.resolve(strict=False)
    if destination == source or source in destination.parents:
        raise ValueError("Labeled output directory must be outside the input run tree.")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Labeled output directory already exists: {destination}")
    return destination


def label_saved_hcp_run(
    run_dir: str | Path,
    *,
    region_labels_path: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> Path:
    """Copy and label a completed run without computing or changing statistics.

    The root and any significant mirror tables are validated and annotated
    before creating a new sibling directory (or a new explicit directory
    outside the source tree). Older root-only runs are supported. All source
    columns are read as strings to preserve numeric text. Audit files and other
    non-result files retain their original bytes.
    Updated child/root manifests are written last, with the root written last
    of all, so an interrupted copy has no complete root manifest.
    """
    initial = Path(run_dir).expanduser().absolute()
    if initial.is_symlink():
        raise ValueError(f"Input run directory must not be a symlink: {initial}")
    source = initial.resolve(strict=True)
    if not source.is_dir():
        raise ValueError(f"Input run is not a directory: {source}")
    destination = _new_destination(source, output_dir)
    directories, files = _source_tree(source)
    source_files = set(files)
    root_relative = Path("manifest.json")
    significant_relative = Path("significant") / "manifest.json"
    root, root_hash = _manifest(source, root_relative, source_files)
    roi_level = _manifest_roi_level(root, context=str(root_relative))
    manifest_specs = [(root_relative, root, root_hash)]
    if Path("significant") in source_files:
        raise ValueError("The saved run's significant mirror must be a directory.")
    has_significant = Path("significant") in directories
    if has_significant:
        significant, significant_hash = _manifest(source, significant_relative, source_files)
        if _manifest_roi_level(significant, context=str(significant_relative)) != roi_level:
            raise ValueError("Root and significant manifests declare different roi_level values.")
        if set(root["results"]) != set(significant["results"]):
            raise ValueError("Root and significant manifests declare different result value families.")
        manifest_specs.append((significant_relative, significant, significant_hash))
    link = root.get("significant")
    if link is not None:
        if not has_significant:
            raise ValueError("Root manifest declares a missing significant/ mirror.")
        if not isinstance(link, dict) or _relative_path(
            link.get("path"), context="significant mirror",
        ) != Path("significant"):
            raise ValueError("Root significant mirror must point to the contained significant/ directory.")
    labels = load_hcp_region_labels(region_labels_path, roi_level=roi_level)
    annotated_files = {}
    prepared_manifests = []
    for manifest_relative, manifest, original_hash in manifest_specs:
        groups = manifest.get("groups", [])
        if not isinstance(groups, list):
            raise ValueError(f"Saved audit groups must be a list in {manifest_relative}.")
        for group_number, group in enumerate(groups):
            if not isinstance(group, dict):
                raise ValueError(f"Invalid saved audit group {group_number} in {manifest_relative}.")
            if "roi_level" in group and group["roi_level"] != roi_level:
                raise ValueError(f"Saved audit group {group_number} has a conflicting roi_level in {manifest_relative}.")
            if "audit_path" in group:
                _validate_audit_reference(
                    group["audit_path"], manifest_relative=manifest_relative,
                    source_files=source_files,
                    context=f"{manifest_relative}:groups[{group_number}].audit_path",
                )
        result_count = 0
        for family, record in manifest["results"].items():
            if not isinstance(record, dict):
                raise ValueError(f"Invalid {family!r} result record in {manifest_relative}.")
            local = _relative_path(record.get("path"), context=f"{manifest_relative}:{family}")
            if local.name != f"spearman_{family}.csv":
                raise ValueError(f"Unexpected {family!r} result CSV name in {manifest_relative}: {local}")
            relative = manifest_relative.parent / local
            if relative not in source_files or relative in annotated_files:
                raise ValueError(f"Missing or multiply referenced saved result CSV: {source / relative}")
            contents = (source / relative).read_bytes()
            if record.get("sha256") != sha256(contents).hexdigest():
                raise ValueError(f"Saved result CSV hash does not match its manifest: {source / relative}")
            table = _csv_strings(contents, context=str(source / relative))
            if "permutation_audit_path" in table:
                for audit_path in table["permutation_audit_path"].unique():
                    _validate_audit_reference(
                        audit_path, manifest_relative=manifest_relative,
                        source_files=source_files,
                        context=f"{relative}:permutation_audit_path",
                    )
            expected_count = record.get("n_hypotheses")
            if (isinstance(expected_count, bool) or not isinstance(expected_count, int)
                    or expected_count != len(table)):
                raise ValueError(f"Saved result row count does not match its manifest: {source / relative}")
            try:
                annotated = annotate_hcp_regions(table, labels)
                if roi_level == "cortex":
                    _saved_cortex_membership(table, annotated, labels, manifest)
            except (TypeError, ValueError) as error:
                raise ValueError(f"Cannot annotate {source / relative}: {error}") from error
            output_contents = annotated.to_csv(index=False).encode("utf-8")
            annotated_files[relative] = output_contents
            record["sha256"] = sha256(output_contents).hexdigest()
            record["n_hypotheses"] = len(annotated)
            result_count += len(annotated)
        total = manifest.get("n_hypotheses")
        if isinstance(total, bool) or not isinstance(total, int) or total != result_count:
            raise ValueError(f"Total saved result count does not match manifest: {source / manifest_relative}")
        manifest["region_labels"] = labels.provenance.copy()
        manifest["roi_level"] = roi_level
        manifest["label_annotation"] = {
            "source_run": str(source), "source_manifest_sha256": original_hash,
        }
        if manifest_relative == significant_relative:
            manifest["source_run"] = ".."
        # Serialize now so invalid metadata cannot create a partial output tree.
        serialized = (json.dumps(manifest, indent=2, allow_nan=False) + "\n").encode("utf-8")
        prepared_manifests.append((manifest_relative, serialized))

    destination.mkdir(parents=True, exist_ok=False)
    for relative in directories:
        if (source / relative).is_symlink():
            raise ValueError(f"Source run changed to contain a symlink: {source / relative}")
        (destination / relative).mkdir(exist_ok=False)
    omitted = {root_relative, significant_relative, *annotated_files}
    for relative in files:
        if relative in omitted:
            continue
        original = source / relative
        for ancestor in (relative, *relative.parents):
            if ancestor != Path(".") and (source / ancestor).is_symlink():
                raise ValueError(f"Source run changed to contain a symlink: {source / ancestor}")
        shutil.copy2(original, destination / relative, follow_symlinks=False)
        if (destination / relative).is_symlink():
            raise ValueError(f"Source run changed to contain a symlink: {original}")
    for relative, contents in annotated_files.items():
        with (destination / relative).open("xb") as handle:
            handle.write(contents)
    # A complete root manifest is the final write and completion marker.
    for relative, contents in reversed(prepared_manifests):
        with (destination / relative).open("xb") as handle:
            handle.write(contents)
    return destination
