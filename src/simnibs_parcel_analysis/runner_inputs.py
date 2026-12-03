"""Reusable clinical-course and HDF5 inventory inputs for parcel analyses.

The strict pooled helpers validate modeled scan identifiers. Explicit legacy
variants retain the older runners' row ordering, filtering, and ID semantics.
No dataset locations, atlas exclusions, or run settings are defined here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import pandas as pd

from .clinical import load_hdf5_query
from .identifiers import add_subject_id_columns, infer_subject_id

def hdf5_paths_from_table(df: pd.DataFrame, column: str = "full_file_path") -> list[str]:
    """Select HDF5 paths without sorting or rejecting empty/duplicate rows."""
    if column not in df.columns:
        raise KeyError(f"DataFrame does not contain column {column!r}")

    return df.loc[df[column].str.endswith(".hdf5", na=False), column].tolist()


def get_hdf5_paths(
    df: pd.DataFrame,
    column: str = "full_file_path",
) -> list[str]:
    """Return a sorted, unique list of HDF5 paths."""
    paths = hdf5_paths_from_table(df, column)

    if not paths:
        raise ValueError(
            f"No HDF5 paths were found in column {column!r}"
        )

    duplicate_paths = (
        pd.Index(paths)[
            pd.Index(paths).duplicated()
        ].unique().tolist()
    )

    if duplicate_paths:
        raise ValueError(
            f"Duplicate HDF5 paths were found: {duplicate_paths}"
        )

    return sorted(paths)


def add_base_subjid(df: pd.DataFrame, source_col: str = "subjid", *, validate_identifiers: bool = True) -> pd.DataFrame:
    """Add the person-level base subject ID."""
    df = df.copy()

    if source_col not in df.columns:
        raise KeyError(f"Required subject-ID column {source_col!r} is missing")

    df[source_col] = df[source_col].astype("string").str.strip()

    if df[source_col].isna().any():
        bad_rows = df.index[df[source_col].isna()].tolist()
        raise ValueError(
            f"Missing subject IDs in column {source_col!r} at rows: {bad_rows}"
        )

    if df[source_col].eq("").any():
        bad_rows = df.index[df[source_col].eq("")].tolist()
        raise ValueError(
            f"Empty subject IDs in column {source_col!r} at rows: {bad_rows}"
        )

    if validate_identifiers:
        return add_subject_id_columns(df, source_col=source_col)
    df["subjid_base"] = df[source_col].str.replace(r"-\d{3}$", "", regex=True)
    return df


def add_base_subjid_legacy(df: pd.DataFrame, source_col: str = "subjid") -> pd.DataFrame:
    """Retain the original terminal scan-suffix substitution without ID parsing."""
    return add_base_subjid(df, source_col, validate_identifiers=False)


def load_cogscores_batch(filename: str | Path, *, validate_identifiers: bool = True) -> pd.DataFrame:
    """Load clinical treatment courses with complete CGI values."""
    path = Path(filename)

    if not path.is_file():
        raise FileNotFoundError(f"Cognitive-score file does not exist: {path}")

    df = pd.read_excel(path)
    cleaned_columns = df.columns.astype(str).str.strip()

    if cleaned_columns.duplicated().any():
        duplicates = cleaned_columns[cleaned_columns.duplicated()].tolist()
        raise ValueError(
            f"Cleaning whitespace creates duplicate columns: {duplicates}"
        )

    df.columns = cleaned_columns

    required_columns = [
        "subjid",
        "cgi_start",
        "cgi_end",
        "date_start",
        "date_end (acute)",
        "mrn",
    ]
    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise KeyError(
            f"Cognitive-score table is missing required columns: {missing_columns}"
        )

    complete_mask = df[["cgi_start", "cgi_end"]].notna().all(axis=1)
    excluded_rows = df.index[~complete_mask].tolist()

    if excluded_rows:
        print(
            f"Dropping {len(excluded_rows)} treatment-course rows "
            f"without complete CGI values: {excluded_rows}"
        )

    df = df.loc[complete_mask].copy()

    if df.empty:
        raise ValueError("No treatment courses have both CGI start and CGI end")

    df[["cgi_start", "cgi_end"]] = df[["cgi_start", "cgi_end"]].apply(
        pd.to_numeric,
        errors="raise",
    )

    df["subjid_org"] = df["subjid"].copy()
    df = add_base_subjid(df, source_col="subjid", validate_identifiers=validate_identifiers)

    return df.drop(columns=["mrn"]).reset_index(drop=True)


def load_cogscores_batch_legacy(filename: str | Path) -> pd.DataFrame:
    """Load complete CGI courses using the older permissive subject-ID rule."""
    return load_cogscores_batch(filename, validate_identifiers=False)


def load_cogscores_batch_original(fn: str) -> pd.DataFrame:
    """Keep the earliest runner's per-column missing-value filter and indexes."""
    path = Path(fn)

    if not path.is_file():
        raise FileNotFoundError(f"Cognitive-score file does not exist: {path}")

    df = pd.read_excel(path)

    cleaned_columns = df.columns.str.strip()

    if cleaned_columns.duplicated().any():
        duplicates = cleaned_columns[cleaned_columns.duplicated()].tolist()
        raise ValueError(f"Cleaning whitespace creates duplicate columns: {duplicates}")

    df.columns = cleaned_columns

    required_cols = ["subjid", "cgi_start", "cgi_end", "date_start", "date_end (acute)", "mrn"]
    missing_cols = [col for col in required_cols if col not in df.columns]

    if missing_cols:
        raise KeyError(f"Cognitive-score table is missing required columns: {missing_cols}")

    for column in ("cgi_start", "cgi_end"):
        if df[column].isna().any():
            idx_bad_rows = df.index[df[column].isna()].tolist()
            print(f"Dropping {len(idx_bad_rows)} rows due to missing values in '{column}': {idx_bad_rows}")
            df = df.drop(index=idx_bad_rows).copy()

    df["subjid_org"] = df["subjid"].copy()
    df = add_base_subjid_legacy(df, source_col="subjid")
    df = df.drop(columns=["mrn"])

    return df


def load_hdf5_inventory(
    filename: str | Path,
    subjects_dirs: Mapping[str, Path],
    model_type_dir: str,
    step: str,) -> pd.DataFrame:
    """Load candidate HDF5s; course-mode selection resolves placements afterward."""
    path = Path(filename)

    if not path.is_file():
        raise FileNotFoundError(f"Query-result file does not exist: {path}")

    query = load_hdf5_query(path, model_type=model_type_dir, simulation_type=step)
    required_columns = {
        "dataset_root",
        "model_type_dir",
        "subject_dir",
        "step",
        "full_file_path",
    }
    missing_columns = sorted(required_columns.difference(query.columns))

    if missing_columns:
        raise KeyError(
            f"Query table is missing required columns: {missing_columns}"
        )

    selected = query.loc[
        query["dataset_root"].isin(subjects_dirs)
        & query["model_type_dir"].eq(model_type_dir)
        & query["step"].eq(step)
        & query["full_file_path"].str.endswith(".hdf5", na=False)
    ].copy()

    if selected.empty:
        raise ValueError(
            "No HDF5 rows matched the configured dataset roots, "
            f"model_type_dir={model_type_dir!r}, and step={step!r}"
        )

    selected_roots = set(selected["dataset_root"].unique())
    missing_roots = sorted(set(subjects_dirs).difference(selected_roots))

    if missing_roots:
        raise ValueError(
            f"No matching HDF5 rows were found for dataset roots: {missing_roots}"
        )

    validation_columns = [
        "dataset_root",
        "subject_dir",
        "full_file_path",
    ]
    missing_value_mask = selected[validation_columns].isna()

    if missing_value_mask.any(axis=None):
        bad_rows = selected.index[missing_value_mask.any(axis=1)].tolist()
        raise ValueError(
            f"Selected query rows contain missing identifiers at rows: {bad_rows}"
        )

    duplicate_path_mask = selected["full_file_path"].duplicated(keep=False)

    if duplicate_path_mask.any():
        duplicate_paths = sorted(
            selected.loc[duplicate_path_mask, "full_file_path"].unique()
        )
        raise ValueError(f"Duplicate HDF5 paths were found: {duplicate_paths}")

    selected["inferred_subjid"] = selected["full_file_path"].map(
        infer_subject_id
    )
    subject_mismatch_mask = selected["subject_dir"].ne(
        selected["inferred_subjid"]
    )

    if subject_mismatch_mask.any():
        mismatches = selected.loc[
            subject_mismatch_mask,
            ["dataset_root", "subject_dir", "inferred_subjid", "full_file_path"],
        ]
        raise ValueError(
            "The query subject_dir does not match the subject ID inferred "
            f"from full_file_path:\n{mismatches.to_string(index=False)}"
        )

    return selected.sort_values(
        ["dataset_root", "subject_dir", "full_file_path"]
    ).reset_index(drop=True)


def exclude_subject_results(
    inventory: pd.DataFrame,
    subjids: list[str],
    subject_col: str = "inferred_subjid") -> pd.DataFrame:
    """Exclude result rows belonging to specified modeled subjects."""
    if subject_col not in inventory.columns:
        raise KeyError(f"Inventory is missing column {subject_col!r}")

    missing_subjids = sorted(set(subjids).difference(inventory[subject_col]))

    if missing_subjids:
        print(f"Configured exclusions already absent from this inventory: {missing_subjids}")

    excluded_mask = inventory[subject_col].isin(subjids)
    filtered = inventory.loc[~excluded_mask].copy()

    if filtered.empty:
        raise ValueError("No result files remain after subject exclusions")

    print(f"Excluded {excluded_mask.sum()} result files for: {sorted(subjids)}")

    return filtered.reset_index(drop=True)
