#!/usr/bin/env python3
"""Command-line entry point for mni_yeo2011_correlations_perm."""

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
from networks._results import correlation_output_path, default_master_path, normalization_metadata, validate_output_path
from networks.mni_yeo2011_correlations_perm import load_roi_master, summarize_spearman_results, save_spearman_table, run_master_spearman_permutation, DEFAULT_FIELD_NAME


def parse_args(
    argv: list[str] | None = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        description=(
            "Run Spearman correlations and permutation tests between "
            "cgi_change and ROI means, separately for every "
            "model_type × step subset."
        )
    )

    add_analysis_argument(parser)
    parser.add_argument(
        "--field-name",
        default=DEFAULT_FIELD_NAME,
        help="Source field to select (default: %(default)s).",
    )
    parser.add_argument(
        "--master-path",
        type=Path,
        help=(
            "Master CSV (default: $RESULTS_DIR/<analysis-name>/data/"
            "yeo2011_<field-name>_series_ROI_master.csv)."
        ),
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        help=(
            "Results CSV inside $RESULTS_DIR/<analysis-name>/ "
            "(default: normalization-aware permutation filename in data/)."
        ),
    )
    parser.add_argument(
        "--no-network-means",
        action="store_true",
        help="Test regional ROI means only.",
    )

    # Additional command-line options for permutation testing.
    parser.add_argument(
        "--n-permutations",
        type=int,
        default=9_999,
        help="Requested SciPy resample count (default: %(default)s).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: %(default)s).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Permutations processed per batch (default: %(default)s).",
    )

    args = parser.parse_args(argv)

    if not args.field_name or args.field_name != args.field_name.strip():
        parser.error(
            "--field-name must be nonempty with no surrounding whitespace."
        )

    if args.n_permutations < 1:
        parser.error("--n-permutations must be positive.")

    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")

    if args.seed < 0:
        parser.error("--seed must be nonnegative.")

    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    field_name = args.field_name

    master_path = args.master_path
    if master_path is None:
        master_path = default_master_path(args.analysis_name, field_name)

    if args.output_path is not None:
        validate_output_path(args.output_path, analysis_name=args.analysis_name)

    master = load_roi_master(master_path)
    metadata = normalization_metadata(master, field_name, source_path=master_path)

    include_network_means = not args.no_network_means

    scope = (
        "ROImean_and_network"
        if include_network_means
        else "ROImean_only"
    )

    output_path = args.output_path
    if output_path is None:
        output_path = correlation_output_path(
            args.analysis_name, field_name, scope, metadata, permutation=True,
        )

    output_path = validate_output_path(output_path, analysis_name=args.analysis_name)

    if output_path.resolve() == master_path.resolve():
        raise ValueError(
            "Output path must differ from the input master CSV."
        )

    print(
        f"Loaded {len(master):,} ROI rows from {master_path}",
        flush=True,
    )

    results = run_master_spearman_permutation(
        master,
        field_name=field_name,
        y="cgi_change",
        include_network_means=include_network_means,
        n_permutations=args.n_permutations,
        seed=args.seed,
        batch_size=args.batch_size,
    )

    results["master_path"] = str(master_path.resolve())
    for column, value in metadata.items():
        results[column] = value

    annotated = save_spearman_table(
        results,
        output_path,
    )

    print(
        summarize_spearman_results(annotated).to_string(),
        flush=True,
    )
    print(
        f"Saved {len(annotated):,} correlations to {output_path}",
        flush=True,
    )

    return 0



if __name__ == "__main__":
    raise SystemExit(main())
