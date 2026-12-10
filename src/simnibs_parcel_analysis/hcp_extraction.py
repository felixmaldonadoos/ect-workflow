"""Extract area-weighted HCP parcel and cortex values from fsaverage meshes.

Masks are assumed to use the standard fsaverage node ordering of the supplied
mesh. Cortex values weight the original nodal field over the union of member
parcel masks; they never average parcel means. The brain mean weights all mesh
nodes, including unknown parcels and nodes outside the atlas. SimNIBS is imported
only by the default mesh/atlas loaders, so callers can inject small synthetic fixtures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from hashlib import sha256
import csv
import io
import json
from multiprocessing import Pool
from numbers import Integral
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .hcp_labels import (
    HCPRegionLabels, REGION_ALIASES, build_cortex_region_labels,
    load_hcp_region_labels,
)
from .hcp_rois import validate_roi_identifiers
from .roi_statistics import (
    compute_roi_statistic, resolve_roi_statistics, roi_retained_mask, statistic_directory,
)


ROI_LEVELS = ("parcel", "cortex", "both")
UNKNOWN_PARCELS = ("lh.???", "rh.???")


@dataclass(frozen=True)
class HCPExtractionResult:
    parcel_values: dict[str, float]
    cortex_values: dict[str, float]
    group_metadata: list[dict]
    n_nodes: int
    brain_mean: float
    statistic_values: dict = field(default_factory=dict)
    statistic_diagnostics: dict = field(default_factory=dict)


def _roi_level(value: str) -> str:
    if value not in ROI_LEVELS:
        raise ValueError(f"roi_level must be parcel, cortex, or both; got {value!r}.")
    return value


def _real_vector(value, *, name: str) -> np.ndarray:
    raw = np.asarray(value)
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must contain real scalar nodal values.")
    if raw.ndim == 2 and raw.shape[1] == 1:
        raw = raw[:, 0]
    if raw.ndim != 1 or raw.size == 0:
        raise ValueError(f"{name} must be a nonempty scalar nodal vector.")
    try:
        result = raw.astype(np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must contain real numeric values.") from error
    if not np.isfinite(result).all():
        raise ValueError(f"{name} contains nonfinite nodal values.")
    return result


def _default_mesh_loader(path):
    import simnibs
    return simnibs.read_msh(str(path))


def _default_atlas():
    import simnibs
    return simnibs.get_atlas("HCP_MMP1", hemi="both")


def _mesh_inputs(mesh, field_name: str):
    nodal = [data for data in mesh.nodedata if data.field_name == field_name]
    elemental = [data for data in mesh.elmdata if data.field_name == field_name]
    if len(nodal) != 1 or elemental:
        raise ValueError(
            f"Field {field_name!r} requires exactly one matching NodeData entry "
            f"and no matching ElementData; found {len(nodal)} nodal and {len(elemental)} element entries."
        )
    field = nodal[0]
    element_types = np.asarray(mesh.elm.elm_type)
    if (element_types.ndim != 1 or element_types.size == 0
            or np.iscomplexobj(element_types) or not np.all(element_types == 2)):
        raise ValueError("Extraction requires a nonempty triangle-only surface mesh.")
    values = _real_vector(field.value, name=f"field {field_name!r}")
    areas = _real_vector(mesh.nodes_areas().value, name="node areas")
    if values.shape != areas.shape:
        raise ValueError(f"Field {field_name!r} and node areas have different lengths.")
    node_count = mesh.nodes.nr
    if (isinstance(node_count, bool) or not isinstance(node_count, Integral)
            or node_count < 1 or node_count != len(areas)):
        raise ValueError(f"Field {field_name!r} and areas must match the mesh's node count.")
    if np.any(areas <= 0):
        raise ValueError("All node areas must be strictly positive.")
    return values, areas


def _atlas_masks(atlas, n_nodes: int, *, allow_empty_unknown: bool = False):
    if not isinstance(atlas, dict) or not atlas:
        raise ValueError("HCP atlas must be a nonempty mapping of ROI names to masks.")
    validate_roi_identifiers(list(atlas), "parcel")
    masks = {}
    occupied = np.zeros(n_nodes, dtype=bool)
    for roi, raw in atlas.items():
        mask = np.asarray(raw)
        if mask.dtype != np.dtype(bool) or mask.ndim != 1 or mask.shape != (n_nodes,):
            raise ValueError(f"Atlas mask {roi!r} must be a Boolean vector of {n_nodes} nodes.")
        if not np.any(mask) and not (allow_empty_unknown and roi in UNKNOWN_PARCELS):
            raise ValueError(f"Atlas parcel {roi!r} has an empty node mask.")
        if np.any(occupied & mask):
            raise ValueError(f"Atlas parcel mask {roi!r} overlaps another parcel.")
        occupied |= mask
        masks[roi] = mask
    return masks


def _weighted_value(values, areas, mask, *, roi: str):
    count = int(np.count_nonzero(mask))
    if count == 0:
        raise ValueError(f"ROI {roi!r} has an empty node mask.")
    area = float(np.sum(areas[mask], dtype=np.float64))
    if not np.isfinite(area) or area <= 0:
        raise ValueError(f"ROI {roi!r} must have finite positive total node area.")
    with np.errstate(over="ignore", invalid="ignore"):
        mean = float(np.average(values[mask], weights=areas[mask]))
    if not np.isfinite(mean):
        raise ValueError(f"ROI {roi!r} produced a nonfinite area-weighted field value.")
    return mean, count, area


def _mapped_parcels(masks, labels: HCPRegionLabels):
    mapped = {}
    for roi in masks:
        if roi in UNKNOWN_PARCELS:
            continue
        hemisphere, code = roi.split(".", 1)
        side = "L" if hemisphere == "lh" else "R"
        key = (code, side)
        if key not in labels.labels and code in REGION_ALIASES:
            key = (REGION_ALIASES[code], side)
        if key not in labels.labels:
            raise ValueError(f"Atlas parcel {roi!r} has no region/LR lookup record.")
        canonical_roi = f"{hemisphere}.{key[0]}"
        if canonical_roi in mapped:
            raise ValueError(f"Atlas contains duplicate parcel identity after approved alias: {roi!r}.")
        mapped[canonical_roi] = roi
    return mapped


def extract_hcp_roi_values(
    mesh_file,
    field_name: str = "magnE_mean",
    *,
    atlas: dict,
    region_labels: HCPRegionLabels,
    roi_level: str = "both",
    mesh_loader=None,
    roi_methods=("mean",),
    trim_percent=5,
    percentile=95,
) -> HCPExtractionResult:
    """Read one mesh once and return ROI means and the whole-surface brain mean."""
    roi_level = _roi_level(roi_level)
    specs = resolve_roi_statistics(roi_methods, trim_percent, percentile)
    if not isinstance(region_labels, HCPRegionLabels):
        raise TypeError("region_labels must be HCPRegionLabels.")
    if region_labels.roi_level != "parcel":
        raise ValueError("Extraction requires parcel-level region lookup metadata.")
    loader = mesh_loader or _default_mesh_loader
    try:
        mesh = loader(mesh_file)
        values, areas = _mesh_inputs(mesh, field_name)
        brain_mean = _weighted_value(
            values, areas, np.ones(len(values), dtype=bool), roi="brain_mean",
        )[0]
        masks = _atlas_masks(atlas, len(values), allow_empty_unknown=roi_level == "cortex")
        mapped = _mapped_parcels(masks, region_labels)
        roi_masks = {"parcel": {}, "cortex": {}}
        parcels = {}
        if roi_level in ("parcel", "both"):
            for roi, mask in masks.items():
                parcels[roi] = _weighted_value(values, areas, mask, roi=roi)[0]
                roi_masks["parcel"][roi] = mask
        cortex_values = {}
        group_metadata = []
        if roi_level in ("cortex", "both"):
            cortex_labels = build_cortex_region_labels(region_labels)
            ordered_groups = sorted(
                cortex_labels.labels.items(),
                key=lambda entry: (entry[0][1], int(entry[0][0].removeprefix("cortex_"))),
            )
            for (code, side), name in ordered_groups:
                record = cortex_labels.metadata[(code, side)]
                members = json.loads(record["member_regions"])
                if (not isinstance(members, list) or not members
                        or len(members) != len(set(members))):
                    raise ValueError(f"Cortex group {(code, side)!r} has invalid member regions.")
                missing = [member for member in members if member not in mapped]
                if missing:
                    raise ValueError(f"Cortex group {(code, side)!r} has missing atlas masks: {missing!r}.")
                hemisphere = "lh" if side == "L" else "rh"
                if any(not member.startswith(hemisphere + ".") for member in members):
                    raise ValueError(f"Cortex group {(code, side)!r} mixes hemispheres.")
                union = np.zeros(len(values), dtype=bool)
                for member in members:
                    union |= masks[mapped[member]]
                roi = f"{hemisphere}.{code}"
                mean, count, area = _weighted_value(values, areas, union, roi=roi)
                cortex_values[roi] = mean
                roi_masks["cortex"][roi] = union
                group_metadata.append({
                    "roi_org": roi, "roi_name": name, **record,
                    "n_nodes": count, "total_node_area": area, "area_units": "mm^2",
                    "member_atlas_rois": [mapped[member] for member in members],
                    "member_regions": members,
                    "member_lobes": json.loads(record["member_lobes"]),
                    "source_cortex_names": json.loads(record["source_cortex_names"]),
                })
        statistic_values, diagnostics = {}, {}
        for spec in specs:
            identifier, method = spec["roi_statistic"], spec["method"]
            statistic_values[identifier], diagnostics[identifier] = {}, {}
            for level, level_masks in roi_masks.items():
                if not level_masks:
                    continue
                level_values, level_diagnostics = {}, {}
                for roi, mask in level_masks.items():
                    sampled_values, sampled_areas = values[mask], areas[mask]
                    level_values[roi] = (
                        (parcels if level == "parcel" else cortex_values)[roi]
                        if method == "mean" else compute_roi_statistic(
                            sampled_values, method=method, weights=sampled_areas,
                            trim_percent=trim_percent, percentile=percentile,
                        )
                    )
                    retained = roi_retained_mask(
                        sampled_values, method=method, weights=sampled_areas,
                        trim_percent=trim_percent, percentile=percentile,
                    )
                    level_diagnostics[roi] = {"n_input": len(sampled_values),
                                              "n_retained": int(retained.sum())}
                statistic_values[identifier][level] = level_values
                diagnostics[identifier][level] = level_diagnostics
        return HCPExtractionResult(parcels, cortex_values, group_metadata, len(values), brain_mean,
                                   statistic_values, diagnostics)
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise ValueError(f"Mesh {str(mesh_file)!r}, field {field_name!r}: {error}") from error


def _init_worker(field_name, atlas, labels, roi_level, mesh_loader,
                 roi_methods=("mean",), trim_percent=5, percentile=95):
    global _worker_settings
    _worker_settings = (field_name, atlas, labels, roi_level, mesh_loader,
                        roi_methods, trim_percent, percentile)


def _extract_worker(mesh_file):
    field_name, atlas, labels, roi_level, mesh_loader, methods, trim_percent, percentile = _worker_settings
    return extract_hcp_roi_values(
        mesh_file, field_name=field_name, atlas=atlas, region_labels=labels,
        roi_level=roi_level, mesh_loader=mesh_loader, roi_methods=methods,
        trim_percent=trim_percent, percentile=percentile,
    )


def _query(path: Path):
    contents = path.read_bytes()
    try:
        reader = csv.reader(io.StringIO(contents.decode("utf-8-sig")), strict=True)
        columns = next(reader, [])
        if not columns or len(columns) != len(set(columns)) or any(not c.strip() for c in columns):
            raise ValueError("Query CSV must have unique nonempty column names.")
        for number, row in enumerate(reader, start=2):
            if row and len(row) != len(columns):
                raise ValueError(f"Query CSV row {number} has an unexpected number of columns.")
        query = pd.read_csv(io.BytesIO(contents), dtype=str, keep_default_na=False)
    except (UnicodeError, csv.Error, pd.errors.ParserError) as error:
        raise ValueError(f"Cannot read query CSV {path}: {error}") from error
    if query.empty or "full_file_path" not in query:
        raise ValueError("Query CSV must contain at least one full_file_path row.")
    if not query["full_file_path"].map(lambda x: isinstance(x, str) and bool(x.strip())).all():
        raise ValueError("Query CSV contains missing or invalid full_file_path values.")
    return query, sha256(contents).hexdigest()


def _new_run_dir(results_root: Path):
    base = results_root / "hcp" / f"hcp_{datetime.now():%Y%m%d}"
    destination = base
    suffix = 1
    while True:
        try:
            destination.mkdir(parents=True, exist_ok=False)
            return destination
        except FileExistsError:
            destination = base.with_name(f"{base.name}_{suffix}")
            suffix += 1


def run_hcp_extraction(
    query_path: str | Path,
    *,
    field_name: str = "magnE_mean",
    cpus: int = 1,
    roi_level: str = "both",
    region_labels_path: str | Path | None = None,
    results_root: str | Path = "/projects/p32903/Alex2/results",
    atlas: dict | None = None,
    mesh_loader=None,
    region_labels: HCPRegionLabels | None = None,
    roi_methods=("mean",),
    trim_percent=5,
    percentile=95,
) -> Path:
    """Extract all query rows and save separate levels in one unique run.

    Duplicate path strings share one mesh load; all original query rows remain
    in their original order. Inputs are fully extracted before output creation.
    A complete manifest is written last and identifies a finished run.
    """
    roi_level = _roi_level(roi_level)
    specs = resolve_roi_statistics(roi_methods, trim_percent, percentile)
    if (isinstance(cpus, bool) or not isinstance(cpus, Integral) or cpus < 1):
        raise ValueError("cpus must be a positive integer.")
    if not isinstance(field_name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", field_name):
        raise ValueError("field_name must be a nonempty field identifier without path separators.")
    source = Path(query_path).expanduser().resolve(strict=True)
    query, query_hash = _query(source)
    labels = (region_labels if region_labels is not None
              else load_hcp_region_labels(region_labels_path, roi_level="parcel"))
    selected_atlas = atlas if atlas is not None else _default_atlas()
    levels = ("parcel", "cortex") if roi_level == "both" else (roi_level,)
    cortex_labels = build_cortex_region_labels(labels) if "cortex" in levels else None
    expected_columns = {}
    if "parcel" in levels:
        expected_columns["parcel"] = list(selected_atlas)
    if "cortex" in levels:
        expected_columns["cortex"] = [
            f"{'lh' if side == 'L' else 'rh'}.{code}"
            for code, side in sorted(
                cortex_labels.labels,
                key=lambda key: (key[1], int(key[0].removeprefix("cortex_"))),
            )
        ]
    for level, columns in expected_columns.items():
        collision = set(query.columns) & {"roi_level", "roi_statistic", "brain_mean", *columns}
        if collision:
            raise ValueError(f"Query metadata collides with generated {level} columns: {sorted(collision)!r}.")
    mesh_paths = list(dict.fromkeys(query["full_file_path"].tolist()))
    worker_count = min(int(cpus), len(mesh_paths))
    print(
        f"Extracting {roi_level} values for {field_name} from {len(mesh_paths)} unique meshes "
        f"({len(query)} query rows) with {worker_count} worker(s).",
        flush=True,
    )
    settings = (field_name, selected_atlas, labels, roi_level, mesh_loader,
                [spec["method"] for spec in specs], trim_percent, percentile)
    if worker_count == 1:
        _init_worker(*settings)
        extractions = [_extract_worker(path) for path in mesh_paths]
    else:
        with Pool(processes=worker_count, initializer=_init_worker, initargs=settings) as pool:
            extractions = pool.map(_extract_worker, mesh_paths, chunksize=1)
    by_path = dict(zip(mesh_paths, extractions))
    tables = {}
    for spec in specs:
        identifier = spec["roi_statistic"]
        tables[identifier] = {}
        for level in levels:
            records = [by_path[path].statistic_values[identifier][level] for path in query["full_file_path"]]
            if any(list(record) != expected_columns[level] for record in records):
                raise ValueError(f"Extracted {level} feature order differs between meshes or atlas definitions.")
            numeric = pd.DataFrame(records, index=query.index, columns=expected_columns[level])
            table = pd.concat([query.copy(), numeric], axis=1)
            table["brain_mean"] = [by_path[path].brain_mean for path in query["full_file_path"]]
            table["roi_level"] = level
            table["roi_statistic"] = identifier
            tables[identifier][level] = table
    manifest = {
        "status": "complete", "analysis": "hcp_roi_extraction",
        "settings": {"field_name": field_name, "roi_level": roi_level,
                     "cpus_requested": int(cpus), "cpus_effective": worker_count,
                     "roi_methods": [spec["method"] for spec in specs],
                     "trim_percent": float(trim_percent), "percentile": float(percentile)},
        "query": {"source_path": str(source), "sha256": query_hash,
                  "n_rows": len(query), "n_unique_meshes": len(mesh_paths)},
        "region_labels": labels.provenance.copy(),
        "geometry_assumption": "standard fsaverage geometry and node ordering",
        "area_units": "mm^2",
        "weighting": "original nodal field weighted by node area over union of member parcel masks",
        "global_features": {
            "brain_mean": {
                "field_name": field_name,
                "domain": "all fsaverage cortical surface nodes from both hemispheres",
                "weighting": "original nodal field weighted by node area",
                "includes_unknown_parcels": True,
                "includes_unassigned_nodes": True,
            },
        },
        "cortex_excluded_parcels": list(UNKNOWN_PARCELS),
        "aliases": REGION_ALIASES.copy(),
        "meshes": [
            {"full_file_path": path, "n_nodes": extracted.n_nodes,
             "brain_mean": extracted.brain_mean,
             "cortex_groups": extracted.group_metadata}
            for path, extracted in zip(mesh_paths, extractions)
        ],
        "results": {}, "statistics": {},
        "numpy_version": np.__version__, "pandas_version": pd.__version__,
    }
    if cortex_labels is not None:
        manifest["cortex_region_labels"] = cortex_labels.provenance.copy()
    statistic_metadata = {}
    for spec in specs:
        identifier, method = spec["roi_statistic"], spec["method"]
        empty = [
            {"full_file_path": path, "roi_level": level, "roi": roi, **diagnostic}
            for path, extracted in zip(mesh_paths, extractions)
            for level, records in extracted.statistic_diagnostics[identifier].items()
            for roi, diagnostic in records.items() if diagnostic["n_retained"] == 0
        ]
        statistic_metadata[identifier] = {
            **spec, "domain": "original surface vertices within each ROI mask",
            "selection": ("inclusive ordinary percentile cutoffs" if method == "trimmean"
                          else "all ROI vertices"),
            "aggregation": ("ordinary unweighted percentile" if method == "percentile"
                            else "surface-area-weighted mean"),
            "quantile_method": "linear", "empty_retained_count": len(empty),
            "empty_retained": empty,
        }
    # Validate manifest serialization before creating the output directory.
    json.dumps(manifest, allow_nan=False)
    json.dumps(statistic_metadata, allow_nan=False)
    destination = _new_run_dir(Path(results_root).expanduser().resolve(strict=False))
    for spec in specs:
        identifier = spec["roi_statistic"]
        directory = statistic_directory(destination, identifier)
        if directory != destination:
            directory.mkdir(parents=True, exist_ok=False)
        results = {}
        for level, table in tables[identifier].items():
            filename = f"{field_name}_{'cortex_' if level == 'cortex' else ''}all.csv"
            contents = table.to_csv(index=False).encode("utf-8")
            with (directory / filename).open("xb") as handle:
                handle.write(contents)
            results[level] = {
                "path": filename, "sha256": sha256(contents).hexdigest(),
                "n_rows": len(table), "n_roi_columns": len(expected_columns[level]),
                "roi_columns": expected_columns[level], "columns": table.columns.tolist(),
            }
        manifest["statistics"][identifier] = {
            "path": str(directory.relative_to(destination)),
            "roi_statistic_metadata": statistic_metadata[identifier], "results": results,
        }
        if identifier == "mean":
            manifest.update(roi_statistic=identifier, results=results,
                            roi_statistic_metadata=statistic_metadata[identifier])
        else:
            method_manifest = {
                **manifest, "roi_statistic": identifier,
                "roi_statistic_metadata": statistic_metadata[identifier],
                "weighting": statistic_metadata[identifier]["aggregation"],
                "settings": {**manifest["settings"], "roi_methods": [spec["method"]]},
                "results": results,
            }
            # The root manifest is the complete method registry; each local
            # manifest describes only its own independently consumable tables.
            method_manifest.pop("statistics", None)
            with (directory / "manifest.json").open("x", encoding="utf-8") as handle:
                json.dump(method_manifest, handle, indent=2, allow_nan=False)
                handle.write("\n")
    with (destination / "manifest.json").open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, allow_nan=False)
        handle.write("\n")
    return destination
