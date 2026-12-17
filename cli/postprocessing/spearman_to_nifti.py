#!/usr/bin/env python3
"""Export saved Spearman coefficients as atlas-labeled NIfTI visualization maps."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _bootstrap import configure_imports

configure_imports()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--run-dir", type=Path, required=True,
        help="Saved Spearman batch with input_masters.tsv, masters.tsv, and optional expanded analyses.tsv.",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Validate all inputs, label mappings, and output names without writing files.",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Allow replacement of matching exported NIfTIs and the export manifest.",
    )
    args = parser.parse_args(argv)
    try:
        from simnibs_parcel_analysis.spearman_nifti import export_spearman_niftis

        manifest = export_spearman_niftis(
            args.run_dir, dry_run=args.dry_run, overwrite=args.overwrite,
        )
    except (OSError, ValueError, KeyError, ImportError, RuntimeError) as error:
        print(f"Spearman NIfTI export: {error}", file=sys.stderr, flush=True)
        return 2
    action = "Planned" if args.dry_run else "Exported"
    print(f"{action} {manifest['n_outputs']} NIfTI volumes: {manifest['output_directory']}", flush=True)
    print(
        "Native atlas templates: HCP uses MNI152NLin2009cAsym; "
        "Yeo uses FSL MNI152. Use the corresponding viewing background.",
        flush=True,
    )
    if args.dry_run:
        print("Dry run complete: no files written.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
