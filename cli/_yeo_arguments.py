"""Shared Yeo2011 command arguments and process setup."""

import argparse
import os
from pathlib import Path

from analysis_paths import resolve_analysis_dir, validate_output_path
from networks._results import DEFAULT_ANALYSIS_NAME


def add_analysis_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--analysis-name", default=DEFAULT_ANALYSIS_NAME,
        help="Results subdirectory under RESULTS_DIR (default: %(default)s).",
    )


def bootstrap_cli(argv=None) -> Path:
    """Fail early and configure caches before heavy command-line imports.

    Call this only when executing an entrypoint, never merely when importing its
    numerical functions. Full parsers subsequently validate remaining flags.
    """
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    add_analysis_argument(parser)
    args, _ = parser.parse_known_args(argv)
    try:
        root = resolve_analysis_dir(args.analysis_name)
        cache = validate_output_path(root / "logs/matplotlib_cache", args.analysis_name)
    except ValueError as exc:
        parser.error(str(exc))
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(cache)
    os.environ["MPLBACKEND"] = "Agg"
    return root
