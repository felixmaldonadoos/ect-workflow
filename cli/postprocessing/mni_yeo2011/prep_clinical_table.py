#!/usr/bin/env python3
"""Extract MNI Yeo2011 ROI summaries and build separate wide clinical masters."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _bootstrap import configure_imports

REPO_ROOT = configure_imports()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--query-path", type=Path, required=True)
    parser.add_argument("--clinical-path", type=Path, required=True)
    parser.add_argument("--atlas-path", type=Path, default=REPO_ROOT / "atlases/Yeo2011/Yeo2011_7Networks_N1000.split_components.FSL_MNI152_1mm.nii.gz")
    parser.add_argument("--lut-path", type=Path, default=REPO_ROOT / "atlases/Yeo2011/7Networks_ColorLUT_freeview.txt")
    parser.add_argument("--field-name", default="magnE_mean")
    parser.add_argument("--roi-methods", nargs="+", choices=("mean", "trimmean", "percentile"), default=["mean"])
    parser.add_argument("--trim-percent", type=float, default=5,
                        help="Percentage removed from each sorted voxel tail for trimmean (default: 5).")
    parser.add_argument("--percentile", type=float, default=95,
                        help="Ordinary ROI percentile, using linear interpolation (default: 95).")
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, help="Fresh output directory; an existing directory is never overwritten.")
    parser.add_argument("--subject-scan-map", type=Path)
    parser.add_argument("--normalization-column", help="Divide ROI means by this joined non-ROI column before stimulation scaling.")
    parser.add_argument("--steps", nargs="+")
    parser.add_argument("--exclude-subject", action="append", default=[], help="Exclude a full modeled scan ID or all scans for a participant ID.")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.field_name):
        parser.error("--field-name requires a nonempty field identifier without path separators.")
    if args.normalization_column is not None and (not args.normalization_column or args.normalization_column != args.normalization_column.strip()):
        parser.error("--normalization-column must be nonempty without surrounding whitespace.")
    from simnibs_parcel_analysis.roi_statistics import resolve_roi_statistics
    try:
        resolve_roi_statistics(args.roi_methods, trim_percent=args.trim_percent, percentile=args.percentile)
    except ValueError as error:
        parser.error(str(error))
    return args


def main(argv=None):
    args = parse_args(argv)
    from simnibs_parcel_analysis.hcp_clinical import build_clinical_tables
    from simnibs_parcel_analysis.utils.loader import load_course_data, load_query_results, load_stimulation_data
    from simnibs_parcel_analysis.yeo_clinical import create_run_dir, extract_yeo_qoi_statistics, save_yeo_clinical_tables
    from simnibs_parcel_analysis.roi_statistics import statistic_directory

    try:
        # Fail before extraction when the caller explicitly selected an existing run.
        if args.output_dir is not None and args.output_dir.expanduser().exists():
            raise FileExistsError(f"Output directory already exists: {args.output_dir}")
        qoi_tables, labels = extract_yeo_qoi_statistics(
            load_query_results(args.query_path.expanduser()), args.atlas_path.expanduser(), args.lut_path.expanduser(),
            field_name=args.field_name, steps=args.steps, exclude_subjects=args.exclude_subject,
            roi_methods=args.roi_methods, trim_percent=args.trim_percent, percentile=args.percentile,
        )
        courses = load_course_data(args.clinical_path.expanduser())
        stimulus = load_stimulation_data(args.clinical_path.expanduser())
        clinical_tables = {
            identifier: build_clinical_tables(
                courses, stimulus, qoi, field_name=args.field_name, file_type="nifti",
                subject_scan_map=args.subject_scan_map.expanduser() if args.subject_scan_map is not None else None,
                normalization_column=args.normalization_column,
            )
            for identifier, qoi in qoi_tables.items()
        }
        destination = create_run_dir(args.results_root, args.output_dir)
        provenance = {
            "query_path": str(args.query_path.expanduser().resolve()),
            "clinical_path": str(args.clinical_path.expanduser().resolve()),
            "atlas_path": str(args.atlas_path.expanduser().resolve()),
            "lut_path": str(args.lut_path.expanduser().resolve()),
            "subject_scan_map": str(args.subject_scan_map.expanduser().resolve()) if args.subject_scan_map else None,
            "field_name": args.field_name, "steps": args.steps,
            "excluded_subjects": args.exclude_subject,
            "normalization_method": "none" if args.normalization_column is None else "divide",
            "normalization_column": args.normalization_column or "",
        }
        for identifier, qoi in qoi_tables.items():
            method_destination = statistic_directory(destination, identifier)
            if method_destination != destination:
                method_destination.mkdir(parents=True, exist_ok=False)
            master_path = save_yeo_clinical_tables(
                clinical_tables[identifier], qoi, labels, courses, method_destination,
                field_name=args.field_name, provenance=provenance,
                diagnostics=qoi_tables.diagnostics[identifier],
            )
            print(f"ROI statistic: {identifier}")
            print(f"Clinical master: {master_path}")
            print(f"ROI labels: {method_destination / 'roi_labels.csv'}")
            print(f"Match summary: {method_destination / 'match_summary.csv'}")
    except (OSError, ValueError, KeyError) as error:
        print(f"Yeo2011 clinical master: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
