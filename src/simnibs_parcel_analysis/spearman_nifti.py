"""Paint saved Spearman coefficients onto native volumetric atlas labels.

This is a visualization export: coefficients, cohorts, and statistics are never
recomputed. HCP and Yeo retain their different MNI reference templates.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import tempfile
from zoneinfo import ZoneInfo
import xml.etree.ElementTree as ET

import nibabel as nib
import numpy as np

from .hcp_labels import REGION_ALIASES


_ATLAS_ROOT = Path(__file__).resolve().parents[2] / "atlases"
DEFAULT_YEO_ATLAS = _ATLAS_ROOT / "Yeo2011/Yeo2011_7Networks_N1000.split_components.FSL_MNI152_1mm.nii.gz"
DEFAULT_HCP_ATLAS = _ATLAS_ROOT / "hcp/mni/MNI_Glasser_HCP_v1.0.nii.gz"
DEFAULT_HCP_LUT = _ATLAS_ROOT / "hcp/mni/HCP-Multi-Modal-Parcellation-1.0.xml"
CONFIGURATION_COLUMNS = ("asf", "model_type_dir", "step", "threshold")
_SAFE_COMPONENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_ATLASES = {"mni_yeo2011": "parcel", "hcp_parcel": "parcel", "hcp_cortex": "cortex"}
_DIMENSIONS = ("dataset_root", "y", "field_name", "normalization_method", "normalization_column", "normed_global_field")


@dataclass(frozen=True)
class _Atlas:
    image: nib.Nifti1Image
    labels: np.ndarray
    ids: frozenset[int]
    roi_labels: dict[str, int]
    provenance: dict


def _digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _table(path: Path, *, delimiter=",") -> tuple[list[dict], str]:
    contents = path.read_bytes()
    try:
        reader = csv.DictReader(io.StringIO(contents.decode("utf-8-sig")), delimiter=delimiter, strict=True)
        header = reader.fieldnames
        rows = list(reader)
    except (UnicodeError, csv.Error) as error:
        raise ValueError(f"Cannot read table {path}: {error}") from error
    if (not header or len(set(header)) != len(header)
            or any(not value or value != value.strip() for value in header)):
        raise ValueError(f"Table must have unique nonempty, unpadded headers: {path}")
    if not rows or any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError(f"Empty or malformed table: {path}")
    return rows, sha256(contents).hexdigest()


def _component(value: str) -> str:
    if not isinstance(value, str) or not _SAFE_COMPONENT.fullmatch(value):
        raise ValueError(f"Invalid filename component: {value!r}")
    return value


def _master_identity(value: str, root: Path) -> Path:
    # Paths identify registry rows only; conversion never opens clinical masters.
    if not value or value != value.strip():
        raise ValueError("Registry master_path must be nonempty without surrounding whitespace.")
    path = Path(value).expanduser()
    return (path if path.is_absolute() else root / path).resolve()


def _registry(run: Path) -> tuple[list[dict], dict]:
    inputs, input_hash = _table(run / "input_masters.tsv", delimiter="\t")
    saved, saved_hash = _table(run / "masters.tsv", delimiter="\t")
    required = {"atlas", "roi_statistic", "master_path"}
    if not required.issubset(inputs[0]) or not (required | {"analysis"}).issubset(saved[0]):
        raise ValueError("Run registries require atlas, roi_statistic, master_path; masters.tsv also requires analysis.")
    if len(inputs) != len(saved):
        raise ValueError("Registry disagreement: input_masters.tsv and masters.tsv have different row counts.")
    entries, seen, names = [], set(), set()
    for source, resolved in zip(inputs, saved):
        pair = tuple(_component(source[key]) for key in ("atlas", "roi_statistic"))
        if pair[0] not in _ATLASES:
            raise ValueError(f"Unsupported atlas in registry: {pair[0]!r}")
        if (any(source[key] != resolved[key] for key in ("atlas", "roi_statistic"))
                or _master_identity(source["master_path"], run) != _master_identity(resolved["master_path"], run)):
            raise ValueError("Registry disagreement between input_masters.tsv and masters.tsv.")
        analysis = _component(resolved["analysis"])
        child = (run / analysis).resolve()
        if child.parent != run or pair in seen or analysis in names:
            raise ValueError(f"Duplicate or unsafe registry analysis: {analysis!r}")
        seen.add(pair)
        names.add(analysis)
        entries.append({"analysis": analysis, "atlas": pair[0], "roi_statistic": pair[1]})
    hashes = {"input_masters.tsv": input_hash, "masters.tsv": saved_hash}
    inventory = run / "analyses.tsv"
    if not inventory.is_file():
        return entries, hashes
    analyses, hashes["analyses.tsv"] = _table(inventory, delimiter="\t")
    if not (required | {"analysis", "global_field_normalization"}).issubset(analyses[0]):
        raise ValueError("analyses.tsv requires analysis, atlas, roi_statistic, master_path, and global_field_normalization.")
    sources = {(row["atlas"], row["roi_statistic"], _master_identity(row["master_path"], run))
               for row in saved}
    expanded, identities, names, covered = [], set(), set(), set()
    for row in analyses:
        source = (row["atlas"], row["roi_statistic"], _master_identity(row["master_path"], run))
        mode = row["global_field_normalization"]
        if source not in sources or mode not in ("as-is", "raw", "normalized"):
            raise ValueError("Expanded analysis disagrees with its source master or normalization mode.")
        analysis = _component(row["analysis"])
        identity = (*source, mode)
        if (run / analysis).resolve().parent != run or analysis in names or identity in identities:
            raise ValueError(f"Duplicate or unsafe expanded analysis: {analysis!r}")
        names.add(analysis)
        identities.add(identity)
        covered.add(source)
        expanded.append({"analysis": analysis, "atlas": source[0], "roi_statistic": source[1],
                         "global_field_normalization": mode})
    if covered != sources:
        raise ValueError("Expanded analysis registry omits a source master.")
    return expanded, hashes


def _canonical_roi(roi: str) -> str:
    match = re.fullmatch(r"(lh|rh)\.([A-Za-z0-9_-]+)", roi)
    if match is None:
        raise ValueError(f"Invalid hemisphere-specific HCP parcel: {roi!r}")
    side, name = match.groups()
    return f"{side}.{REGION_ALIASES.get(name, name)}"


def _load_atlas(path: Path, *, hcp_lut: Path | None = None) -> _Atlas:
    path = path.expanduser().resolve(strict=True)
    image = nib.load(str(path))
    labels = np.asanyarray(image.dataobj)
    if labels.ndim == 4 and labels.shape[-1] == 1:
        image = image.slicer[..., 0]
        labels = labels[..., 0]
    if labels.ndim != 3 or np.iscomplexobj(labels):
        raise ValueError(f"Atlas must be a real 3D label volume: {path}")
    values = np.unique(labels)
    if (not np.isfinite(values).all() or not np.equal(values, np.rint(values)).all()
            or np.any(values < 0) or np.any(values > np.iinfo(np.int32).max)):
        raise ValueError(f"Atlas must contain nonnegative finite integer labels: {path}")
    affine = np.asarray(image.affine)
    if not np.isfinite(affine).all() or np.isclose(np.linalg.det(affine[:3, :3]), 0):
        raise ValueError(f"Atlas has an invalid spatial affine: {path}")
    if not np.issubdtype(labels.dtype, np.integer):
        labels = labels.astype(np.int32)
    ids = frozenset(int(value) for value in values if value != 0)
    if not ids:
        raise ValueError(f"Atlas contains no ROI labels: {path}")
    roi_labels = {}
    provenance = {
        "path": str(path), "sha256": _digest(path), "shape": list(image.shape),
        "voxel_sizes_mm": [float(value) for value in image.header.get_zooms()[:3]],
        "affine": image.affine.tolist(),
        "reference_space": "MNI152NLin2009cAsym" if hcp_lut is not None else "FSL_MNI152",
    }
    if hcp_lut is not None:
        hcp_lut = hcp_lut.expanduser().resolve(strict=True)
        assigned_ids = set()
        try:
            elements = ET.parse(hcp_lut).getroot().findall("./data/label")
        except ET.ParseError as error:
            raise ValueError(f"Invalid HCP atlas XML: {hcp_lut}") from error
        for element in elements:
            label = int(element.attrib["index"])
            if label == 0:
                continue
            match = re.fullmatch(r"([LR])_(.+)", (element.text or "").strip())
            if match is None:
                raise ValueError(f"Unrecognized HCP label name in {hcp_lut}: {element.text!r}")
            side, name = match.groups()
            roi = _canonical_roi(f"{'lh' if side == 'L' else 'rh'}.{name}")
            if roi in roi_labels or label in assigned_ids:
                raise ValueError(f"Duplicate HCP atlas mapping for {roi!r} or voxel label {label}.")
            roi_labels[roi] = label
            assigned_ids.add(label)
        if assigned_ids != ids:
            raise ValueError("HCP atlas labels and lookup must match exactly.")
        provenance.update({"lookup_path": str(hcp_lut), "lookup_sha256": _digest(hcp_lut)})
    return _Atlas(image, labels, ids, roi_labels, provenance)


def _row_labels(row: dict, atlas_name: str, atlas: _Atlas) -> list[int]:
    if atlas_name == "mni_yeo2011":
        try:
            label = int(row["feature_atlas_label"])
        except (KeyError, ValueError) as error:
            raise ValueError("Yeo results require an integer feature_atlas_label.") from error
        labels = [label]
    elif atlas_name == "hcp_parcel":
        roi = _canonical_roi(row["feature_roi_org"])
        if roi not in atlas.roi_labels:
            raise ValueError(f"Unmapped HCP parcel: {roi!r}")
        labels = [atlas.roi_labels[roi]]
    else:
        roi = row["feature_roi_org"]
        if re.fullmatch(r"(lh|rh)\.cortex_[1-9][0-9]*", roi) is None:
            raise ValueError(f"Invalid HCP cortex ROI: {roi!r}")
        try:
            members = json.loads(row["feature_member_regions"])
        except (KeyError, ValueError) as error:
            raise ValueError(f"Cortex ROI {roi!r} requires saved feature_member_regions.") from error
        if not isinstance(members, list) or not members or not all(isinstance(member, str) for member in members):
            raise ValueError(f"Invalid saved cortex members for {roi!r}.")
        canonical = [_canonical_roi(member) for member in members]
        if len(set(canonical)) != len(canonical) or any(member[:3] != roi[:3] for member in canonical):
            raise ValueError(f"Duplicate or mixed-hemisphere cortex members for {roi!r}.")
        missing = set(canonical) - set(atlas.roi_labels)
        if missing:
            raise ValueError(f"Unmapped HCP cortex member parcels: {sorted(missing)}")
        labels = [atlas.roi_labels[member] for member in canonical]
    if not set(labels).issubset(atlas.ids):
        raise ValueError(f"Unmapped atlas label(s): {sorted(set(labels) - atlas.ids)}")
    return labels


def _analysis_maps(run: Path, entry: dict, atlas: _Atlas):
    directory = run / entry["analysis"]
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "complete":
        raise ValueError(f"Spearman analysis is not complete: {directory}")
    path = directory / "spearman.csv"
    rows, digest = _table(path)
    required = {*CONFIGURATION_COLUMNS, "value_type", "rho", "feature_roi_org"}
    if missing := required - set(rows[0]):
        raise ValueError(f"Spearman results missing columns {sorted(missing)}: {path}")
    dimensions = {}
    for key in _DIMENSIONS:
        values = {row.get(key, "") for row in rows}
        if len(values) != 1:
            raise ValueError(f"Additional {key} dimensions would merge distinct results in {path}.")
        dimensions[key] = next(iter(values))
    mode = entry.get("global_field_normalization", "as-is")
    if mode == "raw" and (dimensions["normalization_method"] != "none"
                           or dimensions["normalization_column"] != ""):
        raise ValueError(f"Raw analysis has incompatible saved normalization metadata: {path}")
    if mode == "normalized" and (
        dimensions["normalization_method"] != "divide"
        or dimensions["normalization_column"] != f"{dimensions['field_name']}_brain_mean"
    ):
        raise ValueError(f"Normalized analysis has incompatible saved normalization metadata: {path}")
    flag = dimensions["normed_global_field"].lower()
    if mode != "as-is" and flag and flag not in (
        ("true", "1", "1.0") if mode == "normalized" else ("false", "0", "0.0")
    ):
        raise ValueError(f"Analysis normalization disagrees with normed_global_field: {path}")
    for key, expected in (("roi_statistic", entry["roi_statistic"]), ("roi_level", _ATLASES[entry["atlas"]])):
        if key in rows[0] and {row[key] for row in rows} != {expected}:
            raise ValueError(f"Result {key} disagrees with registry atlas/statistic: {path}")
    if "atlas" in rows[0] and {row["atlas"] for row in rows} != {entry["atlas"]}:
        raise ValueError(f"Result atlas disagrees with registry: {path}")
    grouped, spatial_identities = {}, {}
    for row in rows:
        if not row["feature_roi_org"] or row["feature_roi_org"] != row["feature_roi_org"].strip():
            raise ValueError(f"Missing or padded feature_roi_org in {path}.")
        config = tuple(_component(row[key]) for key in CONFIGURATION_COLUMNS)
        family = row["value_type"]
        if family not in ("raw", "scaled"):
            raise ValueError(f"Unsupported value_type {family!r} in {path}")
        try:
            rho = float(row["rho"])
        except ValueError as error:
            raise ValueError(f"Invalid rho in {path}: {row['rho']!r}") from error
        if not np.isfinite(rho) or abs(rho) > 1:
            raise ValueError(f"rho must be finite and within [-1, 1]: {path}")
        labels = _row_labels(row, entry["atlas"], atlas)
        identity = row["feature_roi_org"]
        label_identity = tuple(sorted(labels))
        if spatial_identities.setdefault(identity, label_identity) != label_identity:
            raise ValueError(f"Inconsistent saved spatial mapping for ROI {identity!r}: {path}")
        key = (*config, family)
        group = grouped.setdefault(key, {"coefficients": {}, "rois": set()})
        if identity in group["rois"] or set(labels).intersection(group["coefficients"]):
            raise ValueError(f"Duplicate ROI/label assignment within output map: {identity!r}, {key!r}")
        group["rois"].add(identity)
        group["coefficients"].update(dict.fromkeys(labels, rho))
    specs = []
    for key, group in sorted(grouped.items()):
        prefix = (entry["atlas"], entry["roi_statistic"])
        if mode != "as-is":
            prefix += (mode,)
        filename = "_".join((*prefix, *key)) + ".nii.gz"
        if len(filename.encode()) > 255:
            raise ValueError(f"Output filename is too long: {filename}")
        record = {
            **entry, **dict(zip((*CONFIGURATION_COLUMNS, "value_type"), key)),
            "path": filename, "n_rois": len(group["rois"]),
            "source_table": str(path), "source_table_sha256": digest,
            "reference_space": atlas.provenance["reference_space"], **dimensions,
        }
        specs.append((record, group["coefficients"], atlas))
    return specs, {"path": str(path), "sha256": digest, "manifest_sha256": _digest(manifest_path)}


def _write_volume(path: Path, atlas: _Atlas, coefficients: dict[int, float]):
    # Compact lookup indexing avoids allocating by a potentially sparse label ID.
    ids = np.array([0, *sorted(atlas.ids)])
    values = np.array([0., *(coefficients.get(label, 0.) for label in ids[1:])], dtype=np.float32)
    volume = values[np.searchsorted(ids, atlas.labels)]
    header = atlas.image.header.copy()
    # Atlas extensions can contain AFNI integer-label tables and color maps.
    # They do not describe a continuous rho overlay.
    header.extensions.clear()
    header.set_data_dtype(np.float32)
    header.set_intent("estimate", (), "Spearman rho")
    header["cal_min"], header["cal_max"] = -1., 1.
    image = nib.Nifti1Image(volume, atlas.image.affine, header=header)
    for kind in ("qform", "sform"):
        transform, code = getattr(atlas.image, f"get_{kind}")(coded=True)
        getattr(image, f"set_{kind}")(transform, int(code))
    image.header.set_slope_inter(1., 0.)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".spearman_", suffix=".nii.gz", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        nib.save(image, str(temporary))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def export_spearman_niftis(
    run_dir: str | Path, *, dry_run: bool = False, overwrite: bool = False,
    yeo_atlas_path: str | Path = DEFAULT_YEO_ATLAS,
    hcp_atlas_path: str | Path = DEFAULT_HCP_ATLAS,
    hcp_lut_path: str | Path = DEFAULT_HCP_LUT,
) -> dict:
    """Validate a saved batch, then export native atlas rho volumes to ``mri``.

    Atlas path overrides support small fixtures and explicit Python callers.
    All registry/result/spatial checks complete before any output is created.
    ``dry_run`` performs the same preflight without writing. Existing planned
    outputs require ``overwrite``; unrelated files are never removed.
    """
    run = Path(run_dir).expanduser().resolve(strict=True)
    entries, registry_hashes = _registry(run)
    atlases = {}
    if any(entry["atlas"] == "mni_yeo2011" for entry in entries):
        atlases["mni_yeo2011"] = _load_atlas(Path(yeo_atlas_path))
    if any(entry["atlas"].startswith("hcp_") for entry in entries):
        hcp = _load_atlas(Path(hcp_atlas_path), hcp_lut=Path(hcp_lut_path))
        atlases.update({"hcp_parcel": hcp, "hcp_cortex": hcp})
    specs, sources = [], []
    for entry in entries:
        analysis_specs, source = _analysis_maps(run, entry, atlases[entry["atlas"]])
        specs.extend(analysis_specs)
        sources.append(source)
    names = [record["path"] for record, _, _ in specs]
    if len(set(names)) != len(names):
        raise ValueError("Output filename collision after joining configuration values with underscores.")
    destination = run / "mri"
    if destination.is_symlink() or (destination.exists() and not destination.is_dir()):
        raise ValueError(f"Output directory must be a directory within the run: {destination}")
    targets = [destination / name for name in (*names, "manifest.json")]
    for target in targets:
        if target.is_symlink() or (target.exists() and not target.is_file()):
            raise ValueError(f"Output target is not a regular file: {target}")
        if target.exists() and not overwrite:
            raise FileExistsError(f"Output already exists; use --overwrite to replace export files: {target}")
    manifest = {
        "status": "planned" if dry_run else "complete", "analysis": "spearman_nifti_visualization",
        "run_directory": str(run), "output_directory": str(destination),
        "n_outputs": len(specs), "registry_sha256": registry_hashes,
        "sources": sources,
        "atlases": {name: atlas.provenance for name, atlas in atlases.items()
                    if any(entry["atlas"] == name for entry in entries)},
        "settings": {"statistic": "rho", "significance_filter": "none", "background": 0,
                     "dtype": "float32", "display_range": [-1, 1],
                     "geometry": "native_atlas_template", "group_columns": list(CONFIGURATION_COLUMNS)},
        "outputs": [record for record, _, _ in specs],
    }
    if dry_run:
        return manifest
    destination.mkdir(exist_ok=True)
    # An overwritten batch must not retain a stale completed manifest on failure.
    (destination / "manifest.json").unlink(missing_ok=True)
    for record, coefficients, atlas in specs:
        _write_volume(destination / record["path"], atlas, coefficients)
        print(f"Wrote {record['path']}", flush=True)
    manifest["created_at"] = datetime.now(ZoneInfo("America/Chicago")).isoformat()
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    return manifest
