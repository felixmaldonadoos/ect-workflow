#!/usr/bin/env python3
"""Generate an offline HTML/CSV report from saved Spearman and/or LMM runs."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _bootstrap import configure_imports

configure_imports()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--spearman-run", type=Path, action="append",
                        help="Saved Spearman batch or analysis directory; repeat to combine runs.")
    parser.add_argument("--lmm-run", type=Path, action="append",
                        help="Saved LMM batch or analysis directory; repeat to combine runs.")
    parser.add_argument("--output-dir", type=Path, help="Fresh output directory; existing paths are never overwritten.")
    parser.add_argument("--alpha", type=float, default=.05, help="Ordinary p-value significance cutoff (default: 0.05).")
    parser.add_argument("--fdr-method", choices=("none", "bh", "by"), default="none",
                        help="Optional fixed-family adjusted p-values; ordinary p-values remain the default filter.")
    parser.add_argument("--title", default="Analysis review")
    parser.add_argument("--pdf", action="store_true",
                        help="Also generate a static report.pdf (requires matplotlib).")
    parser.add_argument("--pdf-terms", nargs="+", default=["E", "E:ef_sf"],
                        help="Regression terms included in PDF tables/matrices (default: E E:ef_sf).")
    args = parser.parse_args(argv)
    if not args.spearman_run and not args.lmm_run:
        parser.error("Supply at least one of --spearman-run or --lmm-run.")
    if args.output_dir is None:
        root = (args.spearman_run or args.lmm_run)[0].expanduser().resolve()
        # Batch outputs live under <analysis-root>/<analysis-type>/<batch>.
        base = root.parent.parent if root.name.startswith(("spearman_", "lmm_")) else root.parent
        stamp = datetime.now(ZoneInfo("America/Chicago")).strftime("%Y%m%d_%H%M%S_%f")
        args.output_dir = base / "reports" / f"report_{stamp}"
    try:
        from simnibs_parcel_analysis.analysis_report import build_report
        # Keep the original single-path API for existing callers and integrations.
        spearman_runs = args.spearman_run
        lmm_runs = args.lmm_run
        if spearman_runs and len(spearman_runs) == 1:
            spearman_runs = spearman_runs[0]
        if lmm_runs and len(lmm_runs) == 1:
            lmm_runs = lmm_runs[0]
        manifest = build_report(spearman_runs, lmm_runs, args.output_dir,
                                alpha=args.alpha, fdr_method=args.fdr_method, title=args.title,
                                pdf=args.pdf, pdf_terms=args.pdf_terms)
    except (OSError, ValueError, KeyError, TypeError, ImportError) as error:
        print(f"Analysis report: {error}", file=sys.stderr)
        return 2
    print(f"Report: {manifest['output_directory']}/index.html")
    if args.pdf:
        print(f"PDF: {manifest['output_directory']}/report.pdf ({manifest['pdf']['pages']} pages)")
    print(f"Rows: {manifest['counts']['spearman_rows']:,} Spearman; "
          f"{manifest['counts']['lmm_fit_rows']:,} regression fits; "
          f"{manifest['counts']['lmm_coefficient_rows']:,} coefficients")
    for warning in manifest["warnings"]:
        print(f"Note: {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
