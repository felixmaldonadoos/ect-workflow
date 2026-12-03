#!/usr/bin/env python3
"""Command-line entry point for mni_yeo2011_prep_data."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _bootstrap import configure_imports
REPO_ROOT = configure_imports()

from _yeo_arguments import add_analysis_argument, bootstrap_cli
if __name__ == "__main__" and not {"-h", "--help"}.intersection(sys.argv[1:]):
    bootstrap_cli()

import argparse
import os
from networks._results import default_master_path, validate_output_path
import re
from networks.mni_yeo2011_prep_data import build_series_roi_master, parse_roi_metadata, save_roi_master


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Prepare the Yeo2011 series/ROI master under RESULTS_DIR.",
        allow_abbrev=False,
    )
    add_analysis_argument(parser)
    parser.add_argument("--field-name", default="magnE_mean")
    parser.add_argument(
        '--debug', action='store_true',
        help='Save raw input and sampled-field PNGs for each unique NIfTI in this analysis\'s debug/roi_extraction/ directory.',
    )
    parser.add_argument(
        "--output-path", type=Path,
        help="Master CSV inside RESULTS_DIR/<analysis_name>/ (default: data/yeo2011_<field>_series_ROI_master.csv).",
    )
    parser.add_argument("--query-path", type=Path, default=os.environ.get("YEO_QUERY_PATH"),
                        help="Simulation query CSV; may also be set with YEO_QUERY_PATH.")
    parser.add_argument("--clinical-path", type=Path, default=os.environ.get("YEO_CLINICAL_PATH"),
                        help="Clinical workbook; may also be set with YEO_CLINICAL_PATH.")
    parser.add_argument("--atlas-path", type=Path, default=REPO_ROOT / "atlases/Yeo2011/Yeo2011_7Networks_N1000.split_components.FSL_MNI152_1mm.nii.gz")
    parser.add_argument("--lut-path", type=Path, default=REPO_ROOT / "atlases/Yeo2011/7Networks_ColorLUT_freeview.txt")
    parser.add_argument("--subject-scan-map", type=Path, default=os.environ.get("YEO_SUBJECT_SCAN_MAP"))
    parser.add_argument("--steps", nargs="+", default=os.environ.get("YEO_STEPS", "").split() or None)
    parser.add_argument("--exclude-subject", action="append", default=os.environ.get("YEO_EXCLUDE_SUBJECTS", "").split())
    args = parser.parse_args(argv)
    if args.query_path is None or args.clinical_path is None:
        parser.error("--query-path and --clinical-path are required (or set YEO_QUERY_PATH and YEO_CLINICAL_PATH).")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.field_name):
        parser.error("--field-name must be a nonempty field identifier without path separators.")
    return args


def main(argv=None):
    args = parse_args(argv)
    field_name = args.field_name
    output_path = validate_output_path(
        args.output_path if args.output_path is not None else default_master_path(args.analysis_name, field_name),
        args.analysis_name,
    )
    debug_dir = None
    if args.debug:
        debug_dir = validate_output_path(
            default_master_path(args.analysis_name, field_name).parent.parent / 'debug/roi_extraction',
            args.analysis_name,
        )

    print(f"Processing field:   {field_name}")
    print(f"Steps:              {args.steps}")
    print(f"Excluding subjects: {args.exclude_subject}")

    df_series_roi_master = build_series_roi_master(
        fn_query=args.query_path,
        fn_cgi=args.clinical_path,
        atlas_path=args.atlas_path,
        lut_path=args.lut_path,
        subject_scan_map=args.subject_scan_map,
        field_name=field_name,
        steps=args.steps,
        subj_exclude=args.exclude_subject,
        debug_dir=debug_dir,
    )

    df_series_roi_master = parse_roi_metadata(df_series_roi_master)

    save_roi_master(
        df_series_roi_master,
        output_path,
        analysis_name=args.analysis_name,
    )
    return 0



if __name__ == "__main__":
    raise SystemExit(main())
