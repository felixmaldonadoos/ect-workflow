"""Read SimNIBS EEG-cap coordinates and measure electrode distances."""

from __future__ import annotations

import csv
from math import dist, isfinite
from pathlib import Path
from typing import Iterable


def read_eeg_positions(
    cap_path: str | Path, labels: Iterable[str]
) -> dict[str, tuple[float, float, float]]:
    """Read requested labels from a SimNIBS CSV (type, x, y, z, label)."""
    wanted = set(labels)
    positions = {}
    with Path(cap_path).open(newline="") as stream:
        for row in csv.reader(stream):
            label = row[-1].strip() if row else ""
            if len(row) >= 5 and label in wanted:
                point = tuple(float(value) for value in row[1:4])
                if not all(isfinite(value) for value in point):
                    raise ValueError(f"Nonfinite EEG coordinates for {label}")
                positions[label] = point
    missing = wanted - positions.keys()
    if missing:
        raise ValueError(f"Missing EEG positions: {sorted(missing)}")
    return positions


def electrode_distances(
    cap_path: str | Path,
    centres: Iterable[str] = ("FT7", "FT8"),
    reference: str = "Fpz",
) -> dict[str, float]:
    """Return Euclidean distances from each centre to a reference in cap units."""
    centres = tuple(centres)
    positions = read_eeg_positions(cap_path, (*centres, reference))
    return {
        centre: dist(positions[centre], positions[reference]) for centre in centres
    }
