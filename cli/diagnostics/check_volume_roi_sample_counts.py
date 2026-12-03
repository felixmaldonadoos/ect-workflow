#!/usr/bin/env python3
"""Count volume ROI samples using a query CSV and explicit FreeSurfer roots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _bootstrap import configure_imports

configure_imports()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query-path", required=True, type=Path)
    parser.add_argument("--subjects-dir", required=True, action="append", metavar="DATASET=PATH")
    parser.add_argument("--model-type", required=True, choices=("skin_single", "skin_double"))
    parser.add_argument("--simulation-type", required=True, choices=("static", "adaptive"))
    parser.add_argument("--freesurfer-lut", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--subject-map", type=Path, help="JSON mapping modeled scans to FreeSurfer subject IDs")
    parser.add_argument("--minimum-samples", type=int, default=20)
    parser.add_argument("--atlases", nargs="+", choices=("aparc", "a2009s"), default=["aparc", "a2009s"])
    parser.add_argument("--exclude-roi", action="append", default=[], metavar="ATLAS=NAME")
    args = parser.parse_args(argv)
    if args.minimum_samples < 1:
        parser.error("--minimum-samples must be positive")
    if len(set(args.atlases)) != len(args.atlases):
        parser.error("--atlases contains duplicates")
    roots = {}
    for item in args.subjects_dir:
        dataset, separator, directory = item.partition("=")
        if not separator or not dataset or not directory or dataset in roots:
            parser.error("--subjects-dir requires a unique DATASET=PATH")
        roots[dataset] = Path(directory).expanduser()
    exclusions = {}
    for item in args.exclude_roi:
        atlas, separator, name = item.partition("=")
        if not separator or atlas not in ("aparc", "a2009s") or not name:
            parser.error("--exclude-roi requires ATLAS=NAME")
        exclusions.setdefault(atlas, []).append(name)
    from simnibs_parcel_analysis.clinical import load_hdf5_query
    from simnibs_parcel_analysis.volume_qc import build_resolved_scan_inventory, count_volume_roi_samples, write_reports

    inventory = load_hdf5_query(args.query_path, model_type=args.model_type, simulation_type=args.simulation_type)
    if "dataset_root" not in inventory:
        parser.error("Query CSV must contain dataset_root")
    inventory = inventory.loc[inventory["dataset_root"].isin(roots)]
    subject_map = json.loads(args.subject_map.read_text()) if args.subject_map else None
    scans = build_resolved_scan_inventory(inventory, roots, subject_map=subject_map)
    counts, qc, schema = count_volume_roi_samples(scans, args.atlases, args.freesurfer_lut, exclusions, args.minimum_samples)
    low = write_reports(counts, qc, schema, args.output_dir)
    print(f"Checked {len(scans)} scans; low-sample ROIs={len(low)}; schema mismatches={len(schema)}")
    print(f"Reports: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
