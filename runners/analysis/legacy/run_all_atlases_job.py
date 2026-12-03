"""Configured legacy parcel-PCA run; import reusable helpers from the package."""

from __future__ import annotations

import sys
from pathlib import Path

_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(_REPOSITORY_ROOT / "src"), str(_REPOSITORY_ROOT / "cli")]

import pandas as pd

from simnibs_parcel_analysis.atlas_workflow import run_all_atlases
from simnibs_parcel_analysis.runner_inputs import (
    add_base_subjid_legacy as add_base_subjid,
    hdf5_paths_from_table as get_hdf5_paths,
    load_cogscores_batch_original as load_cogscores_batch,
)


SUBJECTS_DIR = Path("/projects/p32903/Alex2/datasets/STU00225089/subjectsdir")

OUTPUT_DIR = Path("/projects/p32903/Alex2/results/legacy/atlas_pca")

SUBJECT_MAP = {
    # "subj-cat-001-002": "subj-cat-001-001",
}


def main() -> None:
    """Execute this runner's configured data selection and atlas analysis."""
    df_cog = load_cogscores_batch(
        "/projects/p32903/Alex2/datasets/STU00225089/.clincal_notes/cgi_batch_agg_2_clean.xlsx"
    )

    query = pd.read_csv('/projects/p32903/Alex2/tests/sql-table/query_result.csv')

    query           = query[query.dataset_root == 'STU00225089']

    query           = query[query.model_type_dir == 'skin_single']

    query_static    = query[query.step == 'step_0']

    query_adaptive  = query[query.step == 'step_2']

    hdf5_paths_static   = get_hdf5_paths(query_static)

    hdf5_paths_adaptive = get_hdf5_paths(query_adaptive)

    results = run_all_atlases(
        hdf5_files=hdf5_paths_static,
        cognitive=df_cog,
        subjects_dir=SUBJECTS_DIR,
        output_dir=OUTPUT_DIR,
        subject_map=SUBJECT_MAP,
        include_surface_hcp=True,
        run_unweighted_sensitivity=True,
        change_direction="end_minus_start",
        freesurfer_lut='/projects/p32903/Alex2/ecstim/resources/FreeSurferColorLUT.txt'
    )

    dk = results["volume_aparc_weighted"]

    print("PC counts:")

    print(dk.components_by_threshold)

    print("\nGlobal E correlations:")

    print(
        dk.correlations.loc[
            ["global_mean_E_unweighted", "global_mean_E_weighted"]
        ]
    )

    print("\nAll global and PC correlations:")

    print(dk.correlations)

    print("\nPCA explained variance:")

    print(dk.pca.variance)

    print("\nPC loadings:")

    print(dk.pca.loadings)


if __name__ == "__main__":
    main()
