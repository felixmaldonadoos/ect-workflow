#!/usr/bin/env python3
"""Command-line entry point for add_region_means."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _bootstrap import configure_imports
REPO_ROOT = configure_imports()

from _yeo_arguments import add_analysis_argument, bootstrap_cli
if __name__ == "__main__" and not {"-h", "--help"}.intersection(sys.argv[1:]):
    bootstrap_cli()

import argparse
from networks._results import data_dir, validate_output_path
import pandas as pd
from networks.add_region_means import extract_region_stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_analysis_argument(parser)
    parser.add_argument("input_csv", help="CSV already filtered to E-field NIfTIs")
    parser.add_argument("atlas", help="3D label atlas NIfTI")
    parser.add_argument("lut", help="Freeview/FreeSurfer color lookup table")
    parser.add_argument(
        "output_csv", nargs="?", type=Path,
        help="Destination inside the selected analysis directory; default: data/efield_by_region.csv.",
    )
    parser.add_argument("--mode-decimals", type=int, default=None)
    args = parser.parse_args(argv)
    output_path = validate_output_path(
        args.output_csv if args.output_csv is not None else data_dir(args.analysis_name) / "efield_by_region.csv",
        args.analysis_name,
    )

    # Preserve text fields such as IDs, leading zeros, and empty cells.
    df = pd.read_csv(args.input_csv, dtype=str, keep_default_na=False)
    stats = extract_region_stats(
        df, args.atlas, args.lut, mode_decimals=args.mode_decimals,
    )
    result = pd.concat([df, *stats.values()], axis=1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    print(
        f"Saved {len(result)} rows and {result.shape[1] - df.shape[1]} "
        f"region-statistic columns ({len(stats)} statistics)."
    )



if __name__ == "__main__":
    raise SystemExit(main())
