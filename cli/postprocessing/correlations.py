#!/usr/bin/env python3
"""Run atlas-independent Spearman and permutation tests on a prepared wide master."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _bootstrap import configure_imports

configure_imports()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--master-path", type=Path, required=True)
    parser.add_argument("--field-name", default="magnE_mean", help="Automatic feature field tag and optional field_name row filter.")
    parser.add_argument("--outcome", default="cgi_change")
    parser.add_argument("--values", choices=("raw", "scaled", "both"), default="both")
    parser.add_argument("--global-field-normalization", choices=("as-is", "raw", "normalized"), default="as-is",
                        help="Preserve saved fields, require raw fields, or divide selected predictors by <field>_brain_mean once.")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--features", nargs="+", help="Explicit, opaque predictor column names; overrides --values.")
    selection.add_argument("--feature-prefix", dest="feature_prefixes", action="append", help="Select all columns with this prefix; repeatable, overrides --values.")
    parser.add_argument("--feature-metadata", dest="feature_metadata_path", type=Path,
                        help="Optional CSV keyed by x (exact feature names); defaults to sibling roi_labels.csv when present.")
    parser.add_argument("--group-columns", nargs="*", help="Configuration columns; default uses available simulation metadata. Atlas/normalization columns always separate groups.")
    parser.add_argument("--sample-columns", nargs="+", help="Unique observation key; default person_id series_num, or sample_id.")
    datasets = parser.add_mutually_exclusive_group()
    datasets.add_argument("--all-datasets", dest="all_datasets", action="store_true", help="Pool source datasets within each other configuration (default); duplicate sample keys are rejected.")
    datasets.add_argument("--separate-datasets", dest="all_datasets", action="store_false", help="Analyze source datasets separately within each configuration.")
    parser.set_defaults(all_datasets=True)
    parser.add_argument("--missing", choices=("error", "drop", "per-feature"), default="error",
                        help="Reject missing data (error), use joint complete cases (drop), or finite pairs per predictor (per-feature); untestable predictors retain NaN statistics and an audited reason.")
    parser.add_argument("--n-permutations", type=int, default=9999)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--skip-permutations", action="store_true", help="Calculate ordinary Spearman results only.")
    parser.add_argument("--output-dir", type=Path, help="Fresh output directory; default a dated spearman directory beside the master.")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs and print the analysis plan without writes or permutations.")
    args = parser.parse_args(argv)
    if args.n_permutations < 1 or args.batch_size < 1 or args.seed < 0:
        parser.error("Permutation count and batch size must be positive; seed must be nonnegative.")
    return args


def main(argv=None):
    args = parse_args(argv)
    from simnibs_parcel_analysis.master_correlations import run_master_correlations
    try:
        destination = run_master_correlations(**vars(args))
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Master correlations: {error}", file=sys.stderr)
        return 2
    if args.dry_run:
        print(json.dumps(destination, allow_nan=False))
    else:
        print(f"Correlation results: {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
