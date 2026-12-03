#!/usr/bin/env python3
"""Command-line entry point for mni_yeo2011_plot_correlations."""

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
from networks._results import data_dir, normalization_metadata, plot_output_dir, validate_output_path
from networks.mni_yeo2011_plot_correlations import load_correlation_results, plot_correlation_configurations


DEFAULT_ATLAS = REPO_ROOT / "atlases/Yeo2011/Yeo2011_7Networks_N1000.split_components.FSL_MNI152_1mm.nii.gz"
DEFAULT_TEMPLATE = REPO_ROOT / "resources/templates/MNI152_T1_1mm.nii.gz"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_analysis_argument(parser)
    parser.add_argument("--field-name", default="magnE_mean")
    parser.add_argument("--metric", default="mean")
    parser.add_argument("--outcome", default="cgi_change")
    parser.add_argument(
        "--correlations-path",
        type=Path,
        help="Original or permutation correlation CSV.",
    )
    parser.add_argument("--atlas-path", type=Path, default=DEFAULT_ATLAS)
    parser.add_argument("--lut-path", type=Path)
    parser.add_argument(
        "--template-path", type=Path, default=DEFAULT_TEMPLATE
    )
    parser.add_argument(
        "--output-dir", type=Path,
        help="Plot directory under RESULTS_DIR/<analysis-name>/.",
    )
    parser.add_argument(
        "--networks",
        nargs="+",
        help="Parents to plot, e.g. Default Cont. Overview maps remain complete.",
    )
    parser.add_argument("--no-overviews", action="store_true")
    parser.add_argument("--no-parents", action="store_true")
    parser.add_argument("--dpi", type=int, default=300)

    args = parser.parse_args(argv)

    if args.no_overviews and args.no_parents:
        parser.error("Enable at least one plot family.")
    if args.dpi < 1:
        parser.error("--dpi must be positive.")

    return args


def main(argv=None):
    args = parse_args(argv)

    correlations_path = args.correlations_path
    if correlations_path is None:
        correlations_path = data_dir(args.analysis_name) / (
            f"spearman_{args.field_name}_ROImean_and_network_annotated.csv"
        )
    correlations_path = correlations_path.expanduser().resolve()

    lut_path = args.lut_path
    if lut_path is None:
        lut_path = args.atlas_path.parent / "7Networks_ColorLUT_freeview.txt"

    output_dir = args.output_dir
    if output_dir is not None:
        output_dir = validate_output_path(output_dir, args.analysis_name)

    results = load_correlation_results(correlations_path)
    metadata = normalization_metadata(
        results, args.field_name, source_path=correlations_path
    )
    if output_dir is None:
        output_dir = plot_output_dir(args.analysis_name, metadata)
    output_dir = validate_output_path(output_dir, args.analysis_name)
    manifest_path = validate_output_path(
        output_dir / "plot_manifest.csv", args.analysis_name
    )
    print(
        f"Loaded {len(results):,} correlations from {correlations_path}",
        flush=True,
    )

    manifest = plot_correlation_configurations(
        results,
        atlas_path=args.atlas_path,
        lut_path=lut_path,
        template_path=args.template_path,
        output_dir=output_dir,
        field_name=args.field_name,
        metric=args.metric,
        outcome=args.outcome,
        networks=args.networks,
        plot_overviews=not args.no_overviews,
        plot_parents=not args.no_parents,
        dpi=args.dpi,
        analysis_name=args.analysis_name,
    )

    for column, value in metadata.items():
        manifest[column] = value
    manifest["correlations_path"] = str(correlations_path.resolve())
    manifest_path = validate_output_path(manifest_path, args.analysis_name)
    manifest.to_csv(manifest_path, index=False)

    summary = (
        manifest.groupby(
            ["field_name", "metric", "model_type", "step", "family"],
            sort=False,
        )
        .size()
        .unstack("family", fill_value=0)
        .rename_axis(columns=None)
    )

    print(summary.to_string())
    print(f"Saved {len(manifest):,} map sets under {output_dir}")
    print(f"Saved manifest to {manifest_path}")



if __name__ == "__main__":
    raise SystemExit(main())
