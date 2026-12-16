#!/usr/bin/env python3
"""Append CAB-NP volume statistics to a saved ROI-free clinical master."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _bootstrap import configure_imports
configure_imports()
from _master import assemble_master, assemble_masters, preview_master
from simnibs_parcel_analysis.roi_statistics import resolve_roi_statistics


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--clinical-master", type=Path, required=True)
    parser.add_argument("--qoi-path", type=Path, required=True)
    parser.add_argument("--region-labels", type=Path)
    parser.add_argument("--field-name", default="magnE_mean")
    parser.add_argument("--roi-methods", nargs="+", choices=("mean", "trimmean", "percentile"),
                        help="Read separate statistic extractions beneath the base --qoi-path directory.")
    parser.add_argument("--trim-percent", type=float, default=5,
                        help="Percentage trimmed from each value tail (default: 5).")
    parser.add_argument("--percentile", type=float, default=95)
    parser.add_argument("--results-root", type=Path,
                        default=Path("/projects/p32903/Alex2/results/clinical_masters/cabnp_volume"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--exclude-roi", type=int, action="append", default=[], metavar="KEYVALUE")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        resolve_roi_statistics(args.roi_methods, args.trim_percent, args.percentile)
    except ValueError as error:
        parser.error(str(error))
    return args


def print_plan(plan):
    readiness = plan["model_validation"]
    print(f"CAB-NP master plan ({plan['roi_statistic']}): {plan['n_series_rows']} clinical rows, "
          f"{plan['n_features']} selected of {plan['n_canonical_features']} canonical parcels; "
          f"{readiness['n_missing_roi_cells']} missing ROI values, "
          f"{readiness['n_negative_roi_cells']} signed negative values; no writes.")
    print(f"Model preflight: {readiness['status']}" + (f"; {readiness['error']}" if readiness["error"] else ""))


def main(argv=None):
    args = parse_args(argv)
    try:
        if args.roi_methods is not None:
            result = assemble_masters(
                args.clinical_master, args.qoi_path, results_root=args.results_root,
                output_dir=args.output_dir, field_name=args.field_name,
                exclude_rois=args.exclude_roi, labels_path=args.region_labels,
                roi_methods=args.roi_methods, trim_percent=args.trim_percent,
                percentile=args.percentile, dry_run=args.dry_run)
            if args.dry_run:
                for plan in result:
                    print_plan(plan)
            else:
                for statistic, path in result:
                    print(f"Clinical master ({statistic}): {path}")
                statistic, path = result[0]
                root = path.parent if statistic == "mean" else path.parents[2]
                print(f"Master registry: {root / 'masters.tsv'}")
            return 0
        if args.dry_run:
            plan = preview_master(args.clinical_master, args.qoi_path, field_name=args.field_name,
                                  exclude_rois=args.exclude_roi, labels_path=args.region_labels)
            print_plan(plan)
            return 0
        path = assemble_master(args.clinical_master, args.qoi_path, results_root=args.results_root,
                               output_dir=args.output_dir, field_name=args.field_name,
                               exclude_rois=args.exclude_roi, labels_path=args.region_labels)
        print(f"Clinical master: {path}")
        print(f"Master registry: {path.parent / 'masters.tsv'}")
        return 0
    except (ValueError, KeyError, TypeError, OSError) as error:
        print(f"CAB-NP clinical master: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
