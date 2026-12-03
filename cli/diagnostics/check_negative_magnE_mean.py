#!/usr/bin/env python3
"""Report negative scalar element fields in a SimNIBS HDF5 mesh."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _bootstrap import configure_imports

configure_imports()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hdf5_file", type=Path)
    parser.add_argument("--mesh-key", default="mesh_roi")
    parser.add_argument("--field-name", default="magnE_mean")
    args = parser.parse_args(argv)
    from simnibs_parcel_analysis.field_qc import negative_field_summary
    from simnibs_parcel_analysis.mesh_io import load_hdf5_mesh

    summary, groups = negative_field_summary(load_hdf5_mesh(args.hdf5_file, mesh_key=args.mesh_key), args.field_name)
    print(f"All elements: min={summary['minimum']:.8g}, negative={summary['n_negative']}")
    if "brain_minimum" in summary:
        print(f"Brain tetrahedra: min={summary['brain_minimum']:.8g}, negative={summary['brain_n_negative']}")
    print(groups.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
