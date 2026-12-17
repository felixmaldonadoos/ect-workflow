#!/usr/bin/env python3
"""Prepare, fit, and finalize LMM analyses for one saved wide clinical master."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _bootstrap import configure_imports

configure_imports()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--master-path", type=Path, required=True)
    parser.add_argument("--analysis-name", required=True,
                        help="Fresh name under RESULTS_DIR/lmm/.")
    parser.add_argument("--field-name", default="magnE_mean")
    parser.add_argument("--global-field-normalization", choices=("as-is", "raw", "normalized"),
                        default="as-is", help="Preserve saved ROI values (default), require raw values, or divide by the saved global field mean.")
    parser.add_argument("--atlas", help="Atlas label for standalone report discovery.")
    parser.add_argument("--link-function", choices=("identity", "log"), default="identity")
    parser.add_argument("--model-comparison", choices=("none", "auto", "partial_f"), default="none",
                        help="Optional full/null comparison; partial_f requires nested fixed-sex identity models.")
    parser.add_argument("--comparison-block", choices=("efield", "dosage", "electrode_placement"))
    parser.add_argument("--comparison-age-view", choices=("standard", "binned"))
    parser.add_argument("--interaction-null-formula",
                        help="Additional interaction-only reference for the efield partial-F experiment.")
    parser.add_argument("--sex-effect", choices=("fixed", "random", "both"), default="both")
    parser.add_argument("--features", nargs="+", help="Optional ROI identifiers, for example lh.Vis rh.Vis.")
    parser.add_argument("--missing", choices=("error", "per-feature"), default="error",
                        help="Reject missing E values, or fit each ROI and its null on that ROI's observed courses.")
    parser.add_argument("--formula", help="Full fixed-effects Patsy formula; pair with --null-formula.")
    parser.add_argument("--null-formula", help="Matching null/reference formula on the same cohort; may be nonnested.")
    for sex in ("fixed", "random"):
        parser.add_argument(f"--{sex}-formula", help=f"Exact full formula for {sex} sex; overrides --formula.")
        parser.add_argument(f"--{sex}-null-formula", help=f"Matching null formula for {sex} sex.")
    parser.add_argument("--baseline", dest="include_baseline", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ef-interaction", dest="include_ef_interaction", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--age-sex-interaction", action="store_true")
    datasets = parser.add_mutually_exclusive_group()
    datasets.add_argument("--all-datasets", dest="all_datasets", action="store_true",
                          help="Pool source datasets within configurations (default).")
    datasets.add_argument("--separate-datasets", dest="all_datasets", action="store_false")
    parser.set_defaults(all_datasets=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true", help="Export designs without fitting.")
    mode.add_argument("--dry-run", action="store_true", help="Validate and print the plan without writes or fitting.")
    args = parser.parse_args(argv)
    for prefix in ("", "fixed_", "random_"):
        if (getattr(args, prefix + "formula") is None) != (getattr(args, prefix + "null_formula") is None):
            option = prefix.replace("_", "-")
            parser.error(f"--{option}formula and --{option}null-formula must be supplied together.")
    return args


def main(argv=None):
    args = parse_args(argv)
    os.environ.setdefault("MPLBACKEND", "Agg")
    from series_models.hcp_workflow import prepare_run, preview_plan

    try:
        if args.dry_run:
            print(json.dumps(preview_plan(args), allow_nan=False))
            return 0
        prepared = prepare_run(args)
        if args.prepare_only:
            print(json.dumps(prepared, allow_nan=False))
            return 0
        tasks = prepared["tasks"]
        if not tasks or [task["task_id"] for task in tasks] != list(range(len(tasks))):
            raise ValueError("Preparation must produce consecutive task IDs starting at zero.")
        # Fit and finalize with the exact code frozen during preparation.
        runtime = Path(prepared["runtime_script_dir"]) / "lmm.py"
        if not runtime.is_file():
            raise FileNotFoundError(f"Prepared LMM runtime is missing: {runtime}")
        for task in tasks:
            print(f"Fitting task {task['task_id'] + 1}/{len(tasks)}: {args.analysis_name}", flush=True)
            subprocess.run([
                sys.executable, "-B", "-u", str(runtime), "fit",
                "--analysis-name", args.analysis_name, "--task-id", str(task["task_id"]),
            ], check=True)
        subprocess.run([
            sys.executable, "-B", "-u", str(runtime), "finalize",
            "--analysis-name", args.analysis_name,
        ], check=True)
        print(f"LMM complete: {prepared['output_root']}", flush=True)
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.CalledProcessError) as error:
        print(f"Master LMM: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
