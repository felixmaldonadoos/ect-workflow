#!/usr/bin/env python3
"""Run NIfTI PCA and series-level correlations under RESULTS_DIR/analysis_name."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True

from _bootstrap import configure_imports

configure_imports()


def environment_path(name: str) -> Path | None:
    value = os.environ.get(name, "").strip()
    return Path(value).expanduser() if value else None


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--stage", choices=["all", "prepare", "correlate", "variance", "plot"], default="all")
    parser.add_argument("--analysis-name", default="mni_nifti_pca")
    parser.add_argument("--field-name", default="magnE_mean")
    parser.add_argument("--series-csv", type=Path, help="Series manifest or existing ROI master; raw NIfTI paths are used.")
    parser.add_argument("--query-path", type=Path, default=environment_path("NIFTI_QUERY_PATH"), help="Clinical/query route: query CSV, or NIFTI_QUERY_PATH.")
    parser.add_argument("--clinical-path", type=Path, default=environment_path("NIFTI_CLINICAL_PATH"), help="Clinical/query route: workbook, or NIFTI_CLINICAL_PATH.")
    parser.add_argument("--subject-scan-map", type=Path, default=environment_path("NIFTI_SUBJECT_SCAN_MAP"))
    step_options = parser.add_mutually_exclusive_group()
    step_options.add_argument("--steps", nargs="+", default=None)
    step_options.add_argument("--all-steps", action="store_true", help="Clinical/query route: discover steps separately per model.")
    parser.add_argument("--exclude-subjects", nargs="*", default=[], help="Exclusions for the clinical/query route.")
    parser.add_argument("--brain-mask", type=Path, default=environment_path("NIFTI_BRAIN_MASK"),
                        help="Positive voxels define the PCA domain; may also use NIFTI_BRAIN_MASK.")
    parser.add_argument("--normalizations", nargs="+", choices=["raw", "brain_mean"], default=["raw", "brain_mean"])
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--variance-threshold", type=float, help="Cumulative variance for selecting correlation PCs (default: 0.96).")
    selection.add_argument("--n-components", type=int, help="Number of leading PCs to correlate; all nonzero PCs are exported.")
    parser.add_argument("--resample", action="store_true", help="Linearly resample mismatched fields onto the fixed brain-mask grid.")
    parser.add_argument("--n-permutations", type=int, default=9999, help="0 disables permutation testing.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--plot", action="store_true", help="Also render component maps and correlation plots in the all stage; variance plots are always saved after preparation.")
    parser.add_argument("--background-path", type=Path, default=environment_path("NIFTI_BACKGROUND_PATH"))
    parser.add_argument("--dpi", type=int, default=150)
    args = parser.parse_args(argv)
    if args.variance_threshold is None:
        args.variance_threshold = 0.96
    if not 0 < args.variance_threshold <= 1:
        parser.error("--variance-threshold must be in (0, 1].")
    if args.n_components is not None and args.n_components < 1:
        parser.error("--n-components must be positive.")
    if args.n_permutations < 0 or args.seed < 0 or args.batch_size < 1 or args.dpi < 1:
        parser.error("Require nonnegative permutations/seed and positive batch-size/dpi.")
    if len(args.normalizations) != len(set(args.normalizations)):
        parser.error("--normalizations must not repeat a mode.")
    if not args.field_name or args.field_name != args.field_name.strip() or any(c in args.field_name for c in "/\\"):
        parser.error("--field-name must be nonempty and cannot contain path separators.")
    if args.stage in {"all", "prepare"}:
        if args.brain_mask is None:
            parser.error("--brain-mask or NIFTI_BRAIN_MASK is required for PCA preparation.")
        if args.series_csv is None and (args.query_path is None or args.clinical_path is None):
            parser.error("Provide --series-csv, or both --query-path and --clinical-path for PCA preparation.")
    return args


def main(argv=None):
    args = parse_args(argv)
    from nifti_pca.workflow import run_analysis

    output = run_analysis(args)
    print(f"Analysis results: {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
