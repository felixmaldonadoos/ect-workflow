"""Configured legacy parcel-PCA run; import reusable helpers from the package."""

from __future__ import annotations

import sys
from pathlib import Path

_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(_REPOSITORY_ROOT / "src"), str(_REPOSITORY_ROOT / "cli")]

import pandas as pd

from simnibs_parcel_analysis.global_e import run_all_atlases_global_p95_weighted
from simnibs_parcel_analysis.runner_inputs import (
    add_base_subjid_legacy as add_base_subjid,
    get_hdf5_paths,
    load_cogscores_batch_legacy as load_cogscores_batch,
)


SUBJECTS_DIR = Path(
    "/projects/p32903/Alex2/datasets/"
    "STU00225089/subjectsdir"
)

OUTPUT_DIR = Path(
    "/projects/p32903/Alex2/results/"
    "STU00225089/stats/"
    "atlas_pca_global_p95_weighted/"
    "skin_single/adaptive"
)

SUBJECT_MAP = {
    # Add entries only when automatic matching is ambiguous.
    # "subj-cat-001-002": "subj-cat-001-001",
}


def main() -> None:
    """Execute this runner's configured data selection and atlas analysis."""
    df_cog = load_cogscores_batch(
        "/projects/p32903/Alex2/datasets/STU00225089/"
        ".clincal_notes/cgi_batch_agg_2_clean.xlsx"
    )

    query_path = Path(
        "/projects/p32903/Alex2/tests/sql-table/query_result.csv"
    )

    if not query_path.is_file():
        raise FileNotFoundError(
            f"Query-result file does not exist: {query_path}"
        )

    query = pd.read_csv(query_path)

    required_query_columns = {
        "dataset_root",
        "model_type_dir",
        "step",
        "full_file_path",
    }

    missing_query_columns = sorted(
        required_query_columns.difference(query.columns)
    )

    if missing_query_columns:
        raise KeyError(
            f"Query table is missing required columns: "
            f"{missing_query_columns}"
        )

    query = query.loc[
        (query["dataset_root"] == "STU00225089")
        & (query["model_type_dir"] == "skin_single")
    ].copy()

    query_adaptive = query.loc[
        query["step"] == "step_2"
    ].copy()

    hdf5_paths_adaptive = get_hdf5_paths(
        query_adaptive
    )

    print(
        f"Adaptive HDF5 files: "
        f"{len(hdf5_paths_adaptive)}"
    )

    if not SUBJECTS_DIR.is_dir():
        raise NotADirectoryError(
            f"SUBJECTS_DIR does not exist: {SUBJECTS_DIR}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = run_all_atlases_global_p95_weighted(
        hdf5_paths_adaptive,
        df_cog,
        SUBJECTS_DIR,
        OUTPUT_DIR,
        subject_map=SUBJECT_MAP,
        include_surface_hcp=True,
        run_unweighted_sensitivity=True,
        global_percentile=95,
        brain_tags=(1, 2),
        field_name="magnE_mean",
        mesh_key="mesh_roi",
        freesurfer_lut='/projects/p32903/Alex2/ecstim/resources/FreeSurferColorLUT.txt'
    )

    dk = results["volume_aparc_weighted"]

    print("\nGlobal brain P95 E:")

    print(dk.global_p95_e)

    print("\nGlobal-P95-weighted PCA input:")

    print(dk.pca.global_p95_weighted_parcels)

    print("\nComponents by explained-variance threshold:")

    print(dk.components_by_threshold)

    print("\nOutcome correlations:")

    print(dk.correlations)

    person_counts = (
        dk.outcomes
        .groupby("subjid_base", as_index=False)
        .agg(
            n_scans=("subjid", "nunique"),
            n_treatment_courses=("treatment_course_id", "nunique"),
            n_scan_course_observations=("observation_id", "size"),
            scan_ids=("subjid", lambda values: sorted(set(values))),
            treatment_course_ids=(
                "treatment_course_id",
                lambda values: sorted(set(values)),
            ),
        )
        .sort_values(
            ["n_scan_course_observations", "subjid_base"],
            ascending=[False, True],
        )
    )

    print(person_counts.to_string(index=False))

    print(f"People: {dk.outcomes['subjid_base'].nunique()}")

    print(f"Scans: {dk.outcomes['subjid'].nunique()}")

    print(f"Treatment courses: {dk.outcomes['treatment_course_id'].nunique()}")

    print(f"Scan-course observations: {len(dk.outcomes)}")


if __name__ == "__main__":
    main()
