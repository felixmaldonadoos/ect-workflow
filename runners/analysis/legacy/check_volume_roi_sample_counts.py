#!/usr/bin/env python3
"""Run the project's volume-ROI preflight with explicit model and step choices."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(_REPOSITORY_ROOT / "src"), str(Path(__file__).resolve().parent)]

from run_pca_weighted_global_E_job_synthsr import (
    EXCLUDED_SUBJIDS, EXCLUDE_VOLUME_ROIS_BY_ATLAS, FREESURFER_LUT,
    MIN_VOLUME_ELEMENTS_PER_ROI, SUBJECT_MAP, SUBJECTS_DIR_BY_DATASET,
    exclude_subject_results, load_hdf5_inventory, resolve_analysis_config,
)
from simnibs_parcel_analysis.volume_qc import (
    build_resolved_scan_inventory, count_volume_roi_samples, write_reports,
)

DEFAULT_ATLASES = ("aparc", "a2009s")

def parse_args() -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--minimum-samples",
        type=int,
        default=MIN_VOLUME_ELEMENTS_PER_ROI,
        help=f"Flag ROIs with fewer samples than this value (default: {MIN_VOLUME_ELEMENTS_PER_ROI}).",
    )
    parser.add_argument(
        "--atlases",
        nargs="+",
        choices=DEFAULT_ATLASES,
        default=list(DEFAULT_ATLASES),
        help="Volume atlases to inspect.",
    )
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for CSV reports.")
    parser.add_argument("--model-type", choices=("skin_single", "skin_double"), required=True)
    parser.add_argument("--analysis-mode", choices=("static", "adaptive"), required=True)
    args = parser.parse_args()
    if args.minimum_samples < 1:
        parser.error("--minimum-samples must be at least 1")
    if len(set(args.atlases)) != len(args.atlases):
        parser.error("--atlases contains duplicates")
    return args


def main() -> None:
    """Run the exact volume-ROI sample-count preflight."""
    args = parse_args()
    step, query_path, output_dir = resolve_analysis_config(args.model_type, args.analysis_mode)
    args.output_dir = args.output_dir or output_dir / "volume_roi_sample_count_preflight"
    inventory = load_hdf5_inventory(query_path, SUBJECTS_DIR_BY_DATASET, args.model_type, step)
    if EXCLUDED_SUBJIDS:
        inventory = exclude_subject_results(inventory, list(EXCLUDED_SUBJIDS))
    scans = build_resolved_scan_inventory(inventory, SUBJECTS_DIR_BY_DATASET, subject_map=SUBJECT_MAP)

    print(f"Checking {len(scans)} scans; atlases={args.atlases}; minimum samples={args.minimum_samples}")
    for atlas_name in args.atlases:
        excluded = tuple(EXCLUDE_VOLUME_ROIS_BY_ATLAS.get(atlas_name, ()))
        if excluded:
            print(f"Excluding {atlas_name} ROIs from every scan: {list(excluded)}")

    counts, scan_qc, schema = count_volume_roi_samples(
        scans,
        args.atlases,
        FREESURFER_LUT,
        EXCLUDE_VOLUME_ROIS_BY_ATLAS,
        args.minimum_samples,
    )
    low_counts = write_reports(counts, scan_qc, schema, args.output_dir)

    print(f"\nChecked {len(scans)} scans across {len(args.atlases)} atlases.")
    print(f"ROIs below {args.minimum_samples} samples: {len(low_counts)}")
    print(f"ROI schema mismatches: {len(schema)}")
    print(f"Reports: {args.output_dir.resolve()}")

    if not low_counts.empty:
        print("\nLow-sample ROIs:")
        report_columns = ["dataset_root", "subjid", "atlas_name", "roi_name", "label_id", "n_samples"]
        print(low_counts[report_columns].to_string(index=False))
    if not schema.empty:
        print("\nROI schema mismatches:")
        print(schema.to_string(index=False))


if __name__ == "__main__":
    main()
