#!/usr/bin/env python3
"""Generate an offline report from all finalized F-score experiments."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _bootstrap import configure_imports
configure_imports()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, help="Fresh destination; default RUN/report_fscore")
    parser.add_argument("--title", default="Nested F-test review")
    parser.add_argument("--alpha", type=float, default=.05)
    args = parser.parse_args(argv)
    try:
        from simnibs_parcel_analysis.fscore_report import build_fscore_report
        result = build_fscore_report(args.run_dir, args.output_dir, title=args.title, alpha=args.alpha)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"F-score report: {error}", file=sys.stderr)
        return 2
    print(f"Report: {result['output_directory']}/index.html")
    print(f"F tests: {result['counts']['available']:,} available; {result['counts']['unavailable']:,} unavailable; "
          f"{result['counts']['bh_significant']:,} BH q <= {args.alpha:g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
