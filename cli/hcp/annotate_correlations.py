#!/usr/bin/env python3
"""Add HCP region names to a new copy of a saved correlation run."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _bootstrap import configure_imports

configure_imports()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--run-dir", type=Path, required=True,
        help="Existing completed HCP correlation run to copy and label.",
    )
    parser.add_argument(
        "--region-labels", type=Path,
        help=(
            "HCP region-name CSV; default uses HCP_REGION_LABELS_PATH or the "
            "bundled HCP-MMP1_UniqueRegionList.csv."
        ),
    )
    parser.add_argument(
        "--output-dir", type=Path,
        help=(
            "New directory outside the source run tree; default is a unique "
            "sibling named <source_run>_labeled."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from simnibs_parcel_analysis.hcp_labels import label_saved_hcp_run

    destination = label_saved_hcp_run(
        args.run_dir,
        region_labels_path=args.region_labels,
        output_dir=args.output_dir,
    )
    print(f"Labeled HCP correlation results: {destination}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
