#!/usr/bin/env python3
"""Validate the first selected query rows and print the array task count."""

import argparse
import csv
from pathlib import Path

from msh2cortex_single import absolute_path


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer (0 means all rows)")
    return number


def task_count(query_path, max_jobs):
    if max_jobs < 0:
        raise ValueError("max_jobs must be nonnegative (0 means all rows)")
    query_path = query_path.expanduser().absolute()
    with query_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        missing = {"full_file_path", "m2m_dir"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing required CSV columns: {', '.join(sorted(missing))}")
        rows = list(reader)
        if max_jobs > 0:
            rows = rows[:max_jobs]
    if not rows:
        raise ValueError("The query CSV contains no data rows")

    output_directories = set()
    for index, row in enumerate(rows, start=1):
        if None in row or any(not (row.get(column) or "").strip() for column in ("full_file_path", "m2m_dir")):
            raise ValueError(f"Data row {index}: full_file_path and m2m_dir must be nonempty")
        source = absolute_path(row["full_file_path"].strip(), query_path.parent)
        m2m_dir = absolute_path(row["m2m_dir"].strip(), query_path.parent)
        if source.suffix.lower() not in {".msh", ".hdf5", ".h5"}:
            raise ValueError(f"Data row {index}: input must be .msh, .hdf5, or .h5: {source}")
        if not source.is_file():
            raise FileNotFoundError(f"Data row {index}: input file not found: {source}")
        if not m2m_dir.is_dir():
            raise FileNotFoundError(f"Data row {index}: m2m directory not found: {m2m_dir}")
        output_dir = source.parent.resolve()
        if output_dir in output_directories:
            raise ValueError(f"Data row {index}: selected rows share an output directory: {output_dir}")
        output_directories.add(output_dir)
    return len(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query_path", type=Path)
    parser.add_argument("--max-jobs", type=nonnegative_int, default=0, help="Maximum rows to select; 0 selects all rows (default)")
    args = parser.parse_args(argv)
    try:
        print(task_count(args.query_path, args.max_jobs))
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"Error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
