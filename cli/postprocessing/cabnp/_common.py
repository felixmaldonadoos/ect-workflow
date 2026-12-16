"""Small IO helpers shared by the CAB-NP commands."""

from __future__ import annotations

from datetime import datetime
from hashlib import sha256
import csv
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd


TEXT_COLUMNS = (
    "results_root", "asf", "dataset_root", "model_type_dir", "subject_dir",
    "electrode_configuration", "threshold", "sim_result", "step", "step_result",
    "full_file_path", "m2m_dir", "simulation_id", "simulation_run_path",
    "simulation_step_path", "person_id", "modeled_subjid", "subjid_base",
    "normalization_column",
)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), [])
    if not header or len(header) != len(set(header)) or any(not name or name != name.strip() for name in header):
        raise ValueError(f"CSV needs unique nonempty unpadded headers: {path}")
    return pd.read_csv(path, dtype={key: str for key in TEXT_COLUMNS},
                       keep_default_na=False, na_values=["", "NaN", "nan"], float_precision="round_trip")


def digest(path):
    value = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def write_csv(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as stream:
        frame.to_csv(stream, index=False, na_rep="NaN")


def _safe(value):
    if isinstance(value, dict):
        return {str(key): _safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return _safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(_safe(value), stream, indent=2, allow_nan=False)
        stream.write("\n")


def fresh_dir(results_root, output_dir=None):
    if output_dir is not None:
        destination = Path(output_dir).expanduser().resolve()
        destination.mkdir(parents=True, exist_ok=False)
        return destination
    base = Path(results_root).expanduser().resolve()
    stamp = datetime.now(ZoneInfo("America/Chicago")).strftime("%Y%m%d_%H%M%S")
    for number in range(10000):
        destination = base / (f"cabnp_{stamp}" + (f"_{number}" if number else ""))
        try:
            destination.mkdir(parents=True, exist_ok=False)
            return destination
        except FileExistsError:
            continue
    raise FileExistsError(f"Cannot reserve a fresh CAB-NP run under {base}")


def source(path):
    path = Path(path).expanduser().resolve(strict=True)
    return {"path": str(path), "sha256": digest(path)}
