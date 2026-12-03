#!/usr/bin/env python3
"""Run msh2cortex for one file or one selected query CSV row."""

import argparse
import csv
from pathlib import Path
import shlex
import shutil
import subprocess
import sys


DEFAULT_QUERY = Path("/projects/p32903/Alex2/ect-results-tools/query_result_5.csv")
HDF5_TO_MSH = Path(__file__).resolve().parents[1] / "hdf5_to_msh.py"


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def absolute_path(value, parent):
    path = Path(value).expanduser()
    return path.absolute() if path.is_absolute() else (parent / path).absolute()


def select_input(args):
    if args.input_file is not None and (args.row is not None or args.subject is not None):
        raise ValueError("Select a file, --row, or --subject; use only one selector")
    if args.m2m_dir is not None:
        if args.input_file is None or args.query_path is not None:
            raise ValueError("--m2m-dir requires a direct input file without --query-path")
        return absolute_path(args.input_file, Path.cwd()), absolute_path(args.m2m_dir, Path.cwd())

    query_path = (args.query_path or DEFAULT_QUERY).expanduser().absolute()
    with query_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        required = {"full_file_path", "m2m_dir"}
        if args.subject is not None:
            required.add("subject_dir")
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing required CSV columns: {', '.join(sorted(missing))}")
        rows = list(enumerate(reader, start=1))

    if args.row is not None:
        if args.row > len(rows):
            raise ValueError(f"Row {args.row} is out of range; CSV has {len(rows)} data rows")
        matches = [rows[args.row - 1]]
    elif args.subject is not None:
        matches = [(index, row) for index, row in rows if (row.get("subject_dir") or "").strip() == args.subject]
    elif args.input_file is not None:
        selected = absolute_path(args.input_file, Path.cwd()).resolve()
        matches = [
            (index, row) for index, row in rows
            if row.get("full_file_path")
            and absolute_path(row["full_file_path"].strip(), query_path.parent).resolve() == selected
        ]
    else:
        matches = rows
    if not matches:
        raise ValueError("No matching CSV row found")
    if len(matches) != 1:
        raise ValueError(f"Selection matches {len(matches)} rows; choose one with --row (1-based, excluding the header)")

    index, row = matches[0]
    if None in row or any(not (row.get(column) or "").strip() for column in ("full_file_path", "m2m_dir")):
        raise ValueError(f"Data row {index}: full_file_path and m2m_dir must be nonempty")
    return (
        absolute_path(row["full_file_path"].strip(), query_path.parent),
        absolute_path(row["m2m_dir"].strip(), query_path.parent),
    )


def process_file(source, m2m_dir, *, dry_run=False):
    suffix = source.suffix.lower()
    if suffix not in {".msh", ".hdf5", ".h5"}:
        raise ValueError("Input must be an .msh, .hdf5, or .h5 file")
    if not source.is_file():
        raise FileNotFoundError(f"Input file not found: {source}")
    if not m2m_dir.is_dir():
        raise FileNotFoundError(f"m2m directory not found: {m2m_dir}")

    executable = "msh2cortex"
    if not dry_run:
        executable = shutil.which(executable)
        if executable is None:
            sibling = Path(sys.executable).parent / "msh2cortex"
            if not sibling.is_file():
                raise FileNotFoundError("msh2cortex not found; activate the SimNIBS environment")
            executable = str(sibling)

    subject_msh = source
    if suffix in {".hdf5", ".h5"}:
        if not HDF5_TO_MSH.is_file():
            raise FileNotFoundError(f"HDF5 converter not found: {HDF5_TO_MSH}")
        subject_msh = source.with_suffix(".msh")
        conversion = [sys.executable, "-B", str(HDF5_TO_MSH), str(source)]
        print(shlex.join(conversion), flush=True)
        if not dry_run:
            subprocess.run(conversion, check=True)
            if not subject_msh.is_file():
                raise FileNotFoundError(f"Converter did not create mesh: {subject_msh}")

    step_dir = source.parent
    command = [
        executable, "-i", str(subject_msh), "-m", str(m2m_dir),
        "-o", str(step_dir / "subject_overlays"),
        "-f", str(step_dir / "fsavg_overlays"),
    ]
    print(shlex.join(command), flush=True)
    if not dry_run:
        subprocess.run(command, check=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_file", nargs="?", type=Path, help="Input file; looked up in the query CSV unless --m2m-dir is given")
    parser.add_argument("--m2m-dir", type=Path, help="m2m directory for a direct file, without using the query CSV")
    parser.add_argument("--query-path", type=Path, help=f"Query CSV containing full_file_path and m2m_dir (default: {DEFAULT_QUERY})")
    selector = parser.add_mutually_exclusive_group()
    selector.add_argument("--row", type=positive_int, help="1-based CSV data row, excluding the header")
    selector.add_argument("--subject", help="Exact subject_dir value; must identify a single CSV row")
    parser.add_argument("--dry-run", action="store_true", help="Validate and print commands without running them")
    args = parser.parse_args(argv)
    try:
        source, m2m_dir = select_input(args)
        process_file(source, m2m_dir, dry_run=args.dry_run)
    except (OSError, ValueError, csv.Error, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
