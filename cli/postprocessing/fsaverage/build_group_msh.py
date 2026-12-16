#!/usr/bin/env python3
"""Write pooled fsaverage mean/SD maps as configuration fields in one mesh."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _bootstrap import configure_imports

configure_imports()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--master-path", required=True, type=Path,
        help="Clinical master CSV with one selected fsaverage mesh per course/configuration; datasets are pooled.",
    )
    parser.add_argument(
        "--results-root", type=Path,
        default=Path("/projects/p32903/Alex2/results/fsaverage"),
        help="Parent of a unique population-average run directory (default: %(default)s).",
    )
    parser.add_argument(
        "--field-name", default="magnE_mean",
        help="Raw scalar nodal field to average (default: %(default)s).",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Validate the master and mesh paths and report groups without loading meshes or writing files.",
    )
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.field_name):
        parser.error("--field-name must be a nonempty field identifier without path separators.")
    return args


def _print_summary(prepared):
    columns = [
        "group_id", "asf", "model_type_dir", "step", "threshold", "source_dataset_roots",
        "n_courses", "n_patients", "n_unique_meshes",
    ]
    print(f"Clinical master: {prepared.source_path}", flush=True)
    print("Dataset mode: pooled; grouping: asf × model_type_dir × step × threshold.", flush=True)
    print(prepared.summary[columns].to_string(index=False), flush=True)
    n_courses = len(prepared.courses[["person_id", "series_num"]].drop_duplicates())
    print(
        f"Configurations: {len(prepared.summary)}; distinct acute courses: {n_courses}; "
        f"course/configuration rows: {len(prepared.courses)}; "
        f"distinct fsaverage mesh paths: {prepared.courses['full_file_path'].nunique()}",
        flush=True,
    )
    print("Weighting: one contribution per acute course across datasets; population SD uses N (ddof=0).", flush=True)
    print(
        f"Output: {prepared.summary['mesh_path'].iloc[0]} with "
        f"{2 * len(prepared.summary)} configuration fields (mean and SD per combination).",
        flush=True,
    )


def main(argv=None):
    args = parse_args(argv)
    try:
        from simnibs_parcel_analysis.fsaverage_population import (
            prepare_population_master, run_population_average,
        )

        prepared = prepare_population_master(args.master_path, field_name=args.field_name)
        _print_summary(prepared)
        if args.dry_run:
            print("Dry run complete: input paths validated; no mesh data loaded or results written.", flush=True)
            return 0
        destination = run_population_average(prepared, results_root=args.results_root)
    except (OSError, ValueError, KeyError, ImportError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr, flush=True)
        return 1
    print(f"Population-average results: {destination}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
