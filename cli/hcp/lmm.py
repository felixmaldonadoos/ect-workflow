#!/usr/bin/env python3
"""Independent-course HCP parcel models, matching nulls, and AIC comparisons."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _bootstrap import configure_imports

configure_imports()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Validate and export inputs; fit shared nulls", allow_abbrev=False)
    prepare.add_argument("--master-path", type=Path, required=True,
                         help="Existing HCP postprocessing clinical master CSV; clinical joins are preserved")
    prepare.add_argument("--field-name", default="magnE_mean")
    prepare.add_argument("--global-field-normalization", choices=("as-is", "raw", "normalized"),
                         default="as-is", help="Preserve saved ROI values (default), require raw values, or divide by the saved global field mean")
    prepare.add_argument("--atlas", help="Atlas label for standalone report discovery")
    prepare.add_argument("--link-function", choices=("identity", "log"), default="identity")
    prepare.add_argument("--model-comparison", choices=("none", "auto", "partial_f"), default="none",
                         help="Optional full/null comparison; partial_f requires nested fixed-sex identity models")
    prepare.add_argument("--comparison-block", choices=("efield", "dosage", "electrode_placement"))
    prepare.add_argument("--comparison-age-view", choices=("standard", "binned"))
    prepare.add_argument("--interaction-null-formula",
                         help="Additional interaction-only reference for the efield partial-F experiment")
    prepare.add_argument("--sex-effect", choices=["fixed", "random", "both"], default="both")
    prepare.add_argument("--formula", help="Exact full fixed-effects Patsy formula; pair with --null-formula")
    prepare.add_argument("--null-formula", help="Matching null/reference fixed-effects formula; may be nonnested")
    for sex in ("fixed", "random"):
        prepare.add_argument(f"--{sex}-formula", help=f"Exact full formula for {sex} sex; overrides --formula")
        prepare.add_argument(f"--{sex}-null-formula", help=f"Matching null formula for {sex} sex")
    prepare.add_argument("--baseline", dest="include_baseline", action=argparse.BooleanOptionalAction,
                         default=True, help="Include baseline CGI in the preset formulas (cgi_start)")
    prepare.add_argument("--ef-interaction", dest="include_ef_interaction", action=argparse.BooleanOptionalAction,
                         default=True, help="Include E:ef_sf in the preset full formula")
    prepare.add_argument("--age-sex-interaction", action="store_true",
                         help="Add age*C(sex) to both preset full and null formulas")
    prepare.add_argument("--all-datasets", action="store_true", help="Pool datasets within each simulation configuration")
    prepare.add_argument("--features", nargs="+", help="Complete parcel IDs, for example lh.V1 rh.V1")
    prepare.add_argument("--missing", choices=("error", "per-feature"), default="error",
                         help="Reject missing E values, or use ROI-specific observed courses with matching nulls")
    prepare.add_argument("--analysis-name", required=True, help="Fresh run name under RESULTS_DIR/lmm/")
    prepare.add_argument("--prepare-only", action="store_true", help="Export designs without any fitting or jobs")
    prepare.add_argument("--dry-run", action="store_true", help="Validate and print the plan as JSON without writes or fitting")
    fit = commands.add_parser("fit", help="Fit all selected parcels in one scheduled task", allow_abbrev=False)
    fit.add_argument("--analysis-name", required=True)
    fit.add_argument("--task-id", type=int, required=True)
    finalize = commands.add_parser("finalize", help="Reconcile tasks, compare AIC, and export summaries", allow_abbrev=False)
    finalize.add_argument("--analysis-name", required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        for prefix in ("", "fixed_", "random_"):
            if (getattr(args, prefix + "formula") is None) != (getattr(args, prefix + "null_formula") is None):
                option = prefix.replace("_", "-")
                parser.error(f"--{option}formula and --{option}null-formula must be supplied together")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.field_name):
            parser.error("--field-name requires a nonempty field identifier")
        if args.features and (len(set(args.features)) != len(args.features)
                              or any(not name or name != name.strip() for name in args.features)):
            parser.error("--features must contain unique unpadded parcel identifiers")
    if args.command == "fit" and args.task_id < 0:
        parser.error("--task-id must be nonnegative")
    return args


def preview_plan(args):
    from series_models.hcp_workflow import preview_plan as preview
    return preview(args)


def main(argv=None):
    args = parse_args(argv)
    try:
        from series_models.hcp_workflow import prepare_run, fit_task, finalize_run
        if args.command == "prepare":
            result = preview_plan(args) if args.dry_run else prepare_run(args)
        elif args.command == "fit":
            result = fit_task(args.analysis_name, args.task_id)
        else:
            result = finalize_run(args.analysis_name)
        print(json.dumps(result, allow_nan=False))
    except (ValueError, OSError, RuntimeError, KeyError) as error:
        print(f"HCP series models: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
