#!/usr/bin/env python3
"""Save an HDF5 mesh_roi, including its fields, as an adjacent same-basename .msh."""

import argparse
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hdf5_file", type=Path, help="Input SimNIBS gPC HDF5 file")
    source = parser.parse_args().hdf5_file
    if source.suffix.lower() not in {".hdf5", ".h5"}:
        parser.error("input must be an .hdf5 or .h5 file")
    if not source.is_file():
        parser.error(f"file not found: {source}")

    output = source.with_suffix(".msh")
    try:
        from simnibs import Msh

        Msh.read_hdf5(str(source), "mesh_roi").write(str(output))
    except (ImportError, OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(output)

if __name__ == "__main__":
    main()
