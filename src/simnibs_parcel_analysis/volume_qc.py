"""Volumetric ROI sample-count preflight reports."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from .atlas_volume import (
    DEFAULT_SUBCORTICAL_STRUCTURES,
    load_label_volume,
    read_freesurfer_lut,
    resolve_volume_atlas_path,
    sample_volume_labels,
    select_volume_roi_labels,
    transform_points,
)
from .identifiers import resolve_freesurfer_subjects
from .mesh_io import build_hdf5_inventory, element_geometry, load_hdf5_mesh


def build_resolved_scan_inventory(
    inventory: pd.DataFrame, subjects_dirs: Mapping[str, str | Path],
    *, subject_map: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Resolve each selected HDF5 file to its FreeSurfer subject directory."""
    frames = []
    for dataset_root, subjects_dir in subjects_dirs.items():
        source = inventory.loc[inventory["dataset_root"].eq(dataset_root)]
        if source.empty:
            raise ValueError(f"No selected scans remain for dataset {dataset_root!r}")

        scans = build_hdf5_inventory(source["full_file_path"].tolist(), require_files=True)
        scans = resolve_freesurfer_subjects(scans, subjects_dir, subject_map=subject_map)
        scans.insert(0, "dataset_root", dataset_root)
        frames.append(scans)

    scans = pd.concat(frames, ignore_index=True)
    if scans["subjid"].duplicated().any():
        duplicates = scans.loc[scans["subjid"].duplicated(keep=False), "subjid"].unique().tolist()
        raise ValueError(f"Duplicate modeled-scan IDs across data sources: {duplicates}")
    return scans


def count_volume_roi_samples(
    scans: pd.DataFrame,
    atlas_names: Sequence[str],
    freesurfer_lut: str | Path,
    exclude_rois_by_atlas: Mapping[str, Sequence[str]],
    minimum_samples: int,
    *,
    mesh_key: str = "mesh_roi",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Count mesh tetrahedra assigned to every selected ROI for every scan."""
    lut = read_freesurfer_lut(freesurfer_lut)
    count_rows = []
    scan_qc_rows = []
    schema_rows = []
    expected_rois_by_atlas: dict[str, tuple[str, ...]] = {}

    for scan_number, row in enumerate(scans.itertuples(index=False), start=1):
        print(f"[{scan_number}/{len(scans)}] Loading mesh for {row.subjid}")
        mesh = load_hdf5_mesh(row.hdf5_file, mesh_key=mesh_key)
        centers, _, element_types = element_geometry(mesh)
        tetrahedra = element_types == 4
        if not tetrahedra.any():
            raise ValueError(f"No tetrahedra found for {row.subjid}")
        tetrahedron_centers = centers[tetrahedra]

        for atlas_name in atlas_names:
            atlas_file = resolve_volume_atlas_path(row.fs_subject_dir, atlas_name)
            atlas_data, voxel_to_ras = load_label_volume(atlas_file)
            points_ras = transform_points(tetrahedron_centers, None)
            sampled_labels, inside = sample_volume_labels(points_ras, atlas_data, voxel_to_ras)
            exclude_roi_names = tuple(exclude_rois_by_atlas.get(atlas_name, ()))
            label_names = select_volume_roi_labels(
                np.unique(atlas_data),
                lut,
                include_cortex=True,
                subcortical_structures=DEFAULT_SUBCORTICAL_STRUCTURES,
                include_brainstem=False,
                exclude_roi_names=exclude_roi_names,
            )

            roi_names_current = tuple(sorted(label_names.values()))
            if atlas_name not in expected_rois_by_atlas:
                expected_rois_by_atlas[atlas_name] = roi_names_current
            elif roi_names_current != expected_rois_by_atlas[atlas_name]:
                expected = set(expected_rois_by_atlas[atlas_name])
                current = set(roi_names_current)
                schema_rows.extend(
                    {
                        "dataset_root": row.dataset_root,
                        "subjid": row.subjid,
                        "atlas_name": atlas_name,
                        "issue": issue,
                        "roi_name": roi_name,
                    }
                    for issue, roi_names in (
                        ("missing", sorted(expected - current)),
                        ("extra", sorted(current - expected)),
                    )
                    for roi_name in roi_names
                )

            present_ids, present_counts = np.unique(sampled_labels, return_counts=True)
            samples_by_label = dict(zip(present_ids.astype(int), present_counts.astype(int), strict=True))
            selected_ids = np.fromiter(label_names, dtype=int)
            n_selected_samples = int(np.isin(sampled_labels, selected_ids).sum())

            for label_id, roi_name in label_names.items():
                n_samples = samples_by_label.get(label_id, 0)
                count_rows.append(
                    {
                        "dataset_root": row.dataset_root,
                        "subjid": row.subjid,
                        "atlas_name": atlas_name,
                        "roi_name": roi_name,
                        "label_id": label_id,
                        "n_samples": n_samples,
                        "minimum_samples": minimum_samples,
                        "below_minimum": n_samples < minimum_samples,
                        "hdf5_file": row.hdf5_file,
                        "atlas_file": str(atlas_file),
                    }
                )

            scan_qc_rows.append(
                {
                    "dataset_root": row.dataset_root,
                    "subjid": row.subjid,
                    "atlas_name": atlas_name,
                    "n_tetrahedra": int(tetrahedra.sum()),
                    "n_centers_inside_atlas": int(inside.sum()),
                    "n_nonzero_atlas_samples": int((sampled_labels != 0).sum()),
                    "n_selected_roi_samples": n_selected_samples,
                    "n_selected_rois": len(label_names),
                    "excluded_roi_names": ";".join(exclude_roi_names),
                }
            )

    counts = pd.DataFrame(count_rows)
    scan_qc = pd.DataFrame(scan_qc_rows)
    schema = pd.DataFrame(schema_rows, columns=["dataset_root", "subjid", "atlas_name", "issue", "roi_name"])
    return counts, scan_qc, schema


def write_reports(
    counts: pd.DataFrame,
    scan_qc: pd.DataFrame,
    schema: pd.DataFrame,
    output_dir: str | Path,
) -> pd.DataFrame:
    """Write complete and issue-only preflight reports."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    low_counts = counts.loc[counts["below_minimum"]].sort_values(["n_samples", "atlas_name", "subjid", "roi_name"])
    counts.sort_values(["atlas_name", "subjid", "roi_name"]).to_csv(
        output_dir / "volume_roi_sample_counts.csv", index=False
    )
    low_counts.to_csv(output_dir / "volume_roi_low_sample_rois.csv", index=False)
    scan_qc.sort_values(["atlas_name", "subjid"]).to_csv(output_dir / "volume_roi_scan_qc.csv", index=False)
    schema.sort_values(["atlas_name", "subjid", "issue", "roi_name"]).to_csv(
        output_dir / "volume_roi_schema_mismatches.csv", index=False
    )
    return low_counts


