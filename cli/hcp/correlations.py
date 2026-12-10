#!/usr/bin/env python3
"""Correlate HCP parcel or cortex values within each simulation configuration."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _bootstrap import configure_imports

configure_imports()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--master-path", type=Path, required=True,
        help=("Prepared HCP parcel or cortex clinical master CSV; roi_level is "
              "read from the table and clinical joins are not reconstructed."),
    )
    parser.add_argument(
        "--field-name", default="magnE_mean",
        help="Source field identifier, preserved in feature names (default: %(default)s).",
    )
    parser.add_argument(
        "--outcome", default="cgi_change",
        help="Outcome column in the prepared master (default: %(default)s).",
    )
    parser.add_argument(
        "--region-labels", type=Path,
        help=(
            "HCP parcel names and cortex-group metadata CSV; default uses HCP_REGION_LABELS_PATH or the "
            "bundled HCP-MMP1_UniqueRegionList.csv."
        ),
    )
    parser.add_argument(
        "--values", choices=("raw", "scaled", "both"), default="both",
        help="Value families to analyze separately (default: %(default)s).",
    )
    parser.add_argument(
        "--all-datasets", action="store_true",
        help=(
            "Pool all observed source datasets within each otherwise identical "
            "configuration; default analyzes datasets separately."
        ),
    )
    parser.add_argument(
        "--n-permutations", type=int, default=9_999,
        help="Requested SciPy resample count (default: %(default)s).",
    )
    parser.add_argument(
        "--skip-permutations", action="store_true",
        help="Compute ordinary Spearman rho and p-values without permutation tests.",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Nonnegative random seed (default: %(default)s).",
    )
    parser.add_argument(
        "--batch-size", type=int, default=256,
        help="Permutations processed per batch (default: %(default)s).",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        help="New output directory; default is a unique dated directory beside the master.",
    )
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.field_name):
        parser.error("--field-name must be a nonempty field identifier without path separators.")
    if not args.outcome or args.outcome != args.outcome.strip():
        parser.error("--outcome must be nonempty with no surrounding whitespace.")
    if args.n_permutations < 1:
        parser.error("--n-permutations must be positive.")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    if args.seed < 0:
        parser.error("--seed must be nonnegative.")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from simnibs_parcel_analysis.hcp_correlations import run_hcp_correlations

    destination = run_hcp_correlations(
        args.master_path,
        field_name=args.field_name,
        outcome=args.outcome,
        region_labels_path=args.region_labels,
        values=args.values,
        all_datasets=args.all_datasets,
        n_permutations=args.n_permutations,
        skip_permutations=args.skip_permutations,
        seed=args.seed,
        batch_size=args.batch_size,
        output_dir=args.output_dir,
    )
    print(f"HCP correlation results: {destination}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
