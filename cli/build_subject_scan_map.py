#!/usr/bin/env python3
"""Create preferred scan IDs from a results-query CSV."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
from typing import Sequence

from _bootstrap import configure_imports

configure_imports()

from ect_workflow.scan_map import (
    STEPS, build_subject_scan_map, read_subject_scans, write_subject_scan_map,
)


def _parse_filters(values: Sequence[str]) -> dict[str, str]:
    filters = {}
    for value in values:
        key, separator, expected = value.partition("=")
        key, expected = key.strip(), expected.strip()
        if not separator or not key or not expected:
            raise ValueError(f"Invalid --filter {value!r}; expected COLUMN=VALUE")
        if key in filters:
            raise ValueError(f"Duplicate --filter column: {key!r}")
        filters[key] = expected
    return filters


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("query_csv", type=Path, help="Results-query CSV with subject_dir and full_file_path")
    parser.add_argument("-o", "--output", type=Path, default=Path("subject_scan_map.json"))
    parser.add_argument("--model-type", choices=["all", "skin_single", "skin_double"], default="all")
    parser.add_argument("--simulation-type", choices=["all", *STEPS], default="all")
    parser.add_argument("--filter", action="append", default=[], metavar="COLUMN=VALUE",
                        help="Repeat for extra filters")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output map")
    args = parser.parse_args(argv)
    try:
        source, output = args.query_csv.expanduser(), args.output.expanduser()
        if source.resolve() == output.resolve() or (output.exists() and source.samefile(output)):
            raise ValueError("Output must not overwrite the input query CSV")
        filters = _parse_filters(args.filter)
        scans = read_subject_scans(source, model_type=args.model_type, simulation_type=args.simulation_type,
                                   filters=filters)
        mapping = build_subject_scan_map(scans)
        output = write_subject_scan_map(mapping, output, overwrite=args.overwrite)
    except (OSError, ValueError, csv.Error) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(f"Patients represented: {len(scans)}")
    print(f"Patients with multiple scans: {len(mapping)}")
    for base, scan in mapping.items():
        print(f"  {base} -> {scan} ({len(scans[base])} distinct scans)")
    print(f"Wrote: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
