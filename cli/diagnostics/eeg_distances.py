#!/usr/bin/env python3
"""Print distances from EEG-cap positions to a reference electrode."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _bootstrap import configure_imports

configure_imports()

from simnibs_parcel_analysis.eeg_positions import electrode_distances


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cap_path", type=Path, help="SimNIBS EEG-cap CSV")
    parser.add_argument("--centres", nargs="+", default=["FT7", "FT8"])
    parser.add_argument("--reference", default="Fpz")
    args = parser.parse_args(argv)
    for centre, distance in electrode_distances(
        args.cap_path, args.centres, args.reference
    ).items():
        print(f"{centre} -> {args.reference}: {distance:.6f} mm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
