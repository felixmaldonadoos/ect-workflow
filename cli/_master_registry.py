"""Read the common atlas/statistic master registry using only the standard library."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import re
import sys


_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_COLUMNS = ("atlas", "roi_statistic", "master_path")


def _validate_master_statistic(path, statistic):
    """Check descriptors without interpreting ROI fields or clinical covariates."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames
        if not header or len(header) != len(set(header)) or any(not name.strip() for name in header):
            raise ValueError(f"Master CSV needs a nonempty, unique header: {path}")
        if "roi_statistic" not in header and statistic != "mean":
            raise ValueError(f"Master without roi_statistic can only be registered as mean: {path}")
        count = 0
        for count, row in enumerate(reader, start=1):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Malformed master CSV record {count}: {path}")
            actual = row.get("roi_statistic", "mean")
            if actual != statistic:
                raise ValueError(
                    f"roi_statistic mismatch in {path}: registry declares {statistic!r}, "
                    f"CSV record {count} declares {actual!r}."
                )
        if not count:
            raise ValueError(f"Master CSV contains no observations: {path}")


def load_master_registry(registry_path):
    """Return ordered analysis/atlas/statistic/absolute-path records.

    Relative master paths resolve against the TSV's directory. Source CSVs
    without roi_statistic retain the legacy mean interpretation. Atlas names
    are output labels; they need not match an atlas column inside the CSV.
    """
    source = Path(registry_path).expanduser().resolve(strict=True)
    entries, pairs, names, paths = [], set(), set(), set()
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        header = reader.fieldnames
        if not header or len(header) != len(set(header)) or any(not name.strip() for name in header):
            raise ValueError("Master registry needs a nonempty, unique TSV header.")
        if missing := set(_COLUMNS) - set(header):
            raise ValueError(f"Master registry is missing columns: {sorted(missing)}")
        for number, row in enumerate(reader, start=2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Malformed master registry row {number}.")
            atlas, statistic, raw_path = (row[name] for name in _COLUMNS)
            for label, value in zip(_COLUMNS, (atlas, statistic, raw_path)):
                if not value or value != value.strip() or any(char in value for char in "\t\r\n"):
                    raise ValueError(f"Invalid {label} in master registry row {number}.")
            if not _LABEL.fullmatch(atlas) or not _LABEL.fullmatch(statistic):
                raise ValueError(f"Atlas/statistic labels must be filename-safe in registry row {number}.")
            pair = (atlas, statistic)
            name = re.sub(r"_+", "_", f"{atlas}_{statistic}")
            if pair in pairs or name in names:
                raise ValueError(f"Duplicate analysis name or atlas/statistic pair in registry row {number}: {name}")
            path = Path(raw_path).expanduser()
            if not path.is_absolute():
                path = source.parent / path
            path = path.resolve(strict=True)
            if not path.is_file():
                raise ValueError(f"Master is not a readable CSV file: {path}")
            if path in paths:
                raise ValueError(f"Duplicate master path in registry row {number}: {path}")
            if any(char in str(path) for char in "\t\r\n"):
                raise ValueError(f"Master path contains a tab or newline: {path!s}")
            _validate_master_statistic(path, statistic)
            entries.append(dict(analysis=name, atlas=atlas, roi_statistic=statistic, master_path=str(path)))
            pairs.add(pair)
            names.add(name)
            paths.add(path)
    if not entries:
        raise ValueError("Master registry contains no master rows.")
    return entries


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("registry", type=Path)
    args = parser.parse_args(argv)
    try:
        entries = load_master_registry(args.registry)
    except (OSError, ValueError, UnicodeError, csv.Error) as error:
        print(f"Master registry: {error}", file=sys.stderr)
        return 2
    for entry in entries:
        # Fields have no tabs/newlines; emit them literally for Bash read -r.
        sys.stdout.write("\t".join(entry[name] for name in ("analysis", *_COLUMNS)) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
