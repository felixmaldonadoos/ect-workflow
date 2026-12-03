#!/usr/bin/env python3
"""Command-line entry point for mni_yeo2011_normalize_brain."""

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
from networks._results import data_dir, default_master_path, validate_output_path
import pandas as pd
from networks.mni_yeo2011_normalize_brain import normalize_master, DEFAULT_FIELD_NAME


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Divide each ROI mean by the mean of nonzero values in the "
            "corresponding GM/WM-only MNI field (SimNIBS labels 1,2)."
        ),
        allow_abbrev=False,
    )
    add_analysis_argument(parser)

    parser.add_argument(
        "--master-path",
        type=Path,
        help="Raw ROI master CSV.",
    )
    parser.add_argument(
        "--field-name",
        default=DEFAULT_FIELD_NAME,
        help="Source field name (default: %(default)s).",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        help=(
            "Normalized master CSV under RESULTS_DIR/<analysis-name>/. "
            "Default: data/yeo2011_<field-name>_series_ROI_master_"
            "normed_brain_<field-name>_mean.csv."
        ),
    )

    args = parser.parse_args(argv)

    if (
        not args.field_name
        or args.field_name != args.field_name.strip()
    ):
        parser.error(
            "--field-name must be nonempty without surrounding whitespace."
        )

    return args


def main(argv=None):
    args = parse_args(argv)

    master_path = args.master_path
    if master_path is None:
        master_path = default_master_path(args.analysis_name, args.field_name)
    master_path = master_path.expanduser().resolve()

    norm_tag = f"normed_brain_{args.field_name}_mean"

    output_path = args.output_path
    if output_path is None:
        output_path = data_dir(args.analysis_name) / (
            f"yeo2011_{args.field_name}_series_ROI_master_{norm_tag}.csv"
        )
    output_path = validate_output_path(output_path, args.analysis_name)

    if output_path == master_path:
        raise ValueError(
            "Output path must differ from the raw master CSV."
        )

    if not master_path.is_file():
        raise FileNotFoundError(
            f"Raw master CSV does not exist: {master_path}"
        )

    master = pd.read_csv(master_path)

    normalized = normalize_master(
        master,
        field_name=args.field_name,
    )
    normalized["raw_master_path"] = str(master_path)

    output_path = validate_output_path(output_path, args.analysis_name)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    normalized.to_csv(output_path, index=False)

    print(
        f"Saved {len(normalized):,} normalized ROI rows "
        f"to {output_path}",
        flush=True,
    )

    return 0



if __name__ == "__main__":
    raise SystemExit(main())
