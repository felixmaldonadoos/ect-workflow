#!/usr/bin/env python3
"""Extract area-weighted HCP parcel and cortex values from every query mesh."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _bootstrap import configure_imports

configure_imports()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--field-name", default="magnE_mean", help="Original nodal field name.")
    parser.add_argument("--cpus", type=int, default=1, help="Worker process count.")
    parser.add_argument("--roi-level", choices=("parcel", "cortex", "both"), default="both",
                        help="Write separate requested ROI levels (default: %(default)s).")
    parser.add_argument("--roi-methods", nargs="+", choices=("mean", "trimmean", "percentile"), default=["mean"],
                        help="ROI summaries to extract together; mean is the default.")
    parser.add_argument("--trim-percent", type=float, default=5,
                        help="Ordinary percentile cutoff removed from each HCP tail before area-weighted averaging.")
    parser.add_argument("--percentile", type=float, default=95,
                        help="Ordinary unweighted ROI percentile (default: 95).")
    parser.add_argument("--region-labels", type=Path,
                        help="Region metadata CSV; default uses HCP_REGION_LABELS_PATH or bundled atlas metadata.")
    parser.add_argument("--query-path", type=Path,
                        default=Path(__file__).resolve().with_name("sample.csv"),
                        help="Query CSV containing full_file_path.")
    parser.add_argument("--results-root", type=Path,
                        default=Path("/projects/p32903/Alex2/results"),
                        help="Parent of unique dated extraction run directories.")
    parser.add_argument("--result-path-file", type=Path,
                        help="New receipt file for the absolute completed extraction directory; parent must exist.")
    args = parser.parse_args(argv)
    if args.cpus < 1:
        parser.error("--cpus must be a positive integer.")
    if not args.field_name or args.field_name != args.field_name.strip():
        parser.error("--field-name must be nonempty without surrounding whitespace.")
    from simnibs_parcel_analysis.roi_statistics import resolve_roi_statistics
    try:
        resolve_roi_statistics(args.roi_methods, args.trim_percent, args.percentile)
    except ValueError as error:
        parser.error(str(error))
    return args


def _receipt_target(path):
    if path is None:
        return None
    target = path.expanduser()
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Extraction result-path receipt already exists: {target}")
    if not target.parent.is_dir():
        raise FileNotFoundError(f"Extraction result-path receipt parent must be an existing directory: {target.parent}")
    return target.absolute()


def _write_result_path(target, destination):
    completed = Path(destination).expanduser().resolve(strict=True)
    if not completed.is_dir():
        raise ValueError(f"Extraction result is not a completed run directory: {completed}")
    manifest_path = completed / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_bytes())
    except (ValueError, UnicodeError) as error:
        raise ValueError(f"Extraction completion manifest is invalid: {manifest_path}") from error
    if not isinstance(manifest, dict) or manifest.get("status") != "complete":
        raise ValueError(f"Extraction manifest must have status='complete' before writing a receipt: {manifest_path}")
    # Exclusive creation also guards against another process creating a target
    # between preflight and the end of extraction.
    with target.open("x", encoding="utf-8") as handle:
        handle.write(str(completed) + "\n")


def main(argv=None):
    args = parse_args(argv)
    receipt = _receipt_target(args.result_path_file)
    from simnibs_parcel_analysis.hcp_extraction import run_hcp_extraction

    options = {}
    if args.roi_methods != ["mean"] or args.trim_percent != 5 or args.percentile != 95:
        options = dict(roi_methods=args.roi_methods, trim_percent=args.trim_percent,
                       percentile=args.percentile)
    destination = run_hcp_extraction(
        args.query_path, field_name=args.field_name, cpus=args.cpus,
        roi_level=args.roi_level, region_labels_path=args.region_labels,
        results_root=args.results_root, **options,
    )
    if receipt is not None:
        _write_result_path(receipt, destination)
    print(f"HCP extraction results: {destination}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
