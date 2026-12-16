#!/usr/bin/env python3
"""Prepare a reusable ROI-free clinical master and pinned simulation inventory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _bootstrap import configure_imports

configure_imports()

from _inputs import _prepare_tables, prepare_inputs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--query-path", type=Path, required=True)
    parser.add_argument("--clinical-path", type=Path, required=True)
    parser.add_argument("--subject-scan-map", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--query-filter", action="append", default=[], metavar="COLUMN=VALUE")
    parser.add_argument("--check-files", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Validate clinical joins and simulation choices without writing outputs.")
    args = parser.parse_args(argv)
    options = dict(subject_scan_map=args.subject_scan_map, query_filters=args.query_filter, check_files=args.check_files)
    try:
        if args.dry_run:
            *_, metadata = _prepare_tables(args.query_path, args.clinical_path, **options)
            metadata.update(status="validated", output_dir=str(args.output_dir.expanduser().resolve()))
            print(json.dumps(metadata, indent=2))
        else:
            destination = prepare_inputs(args.query_path, args.clinical_path, args.output_dir, **options)
            print(f"Clinical master: {destination / 'clinical_master.csv'}")
            print(f"Simulation summary: {destination / 'simulation_summary.csv'}")
    except (OSError, ValueError, KeyError, ImportError) as error:
        print(f"Clinical simulation inputs: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
