"""Run one pooled global-P95-weighted analysis across both data sources."""

from __future__ import annotations

import sys
from pathlib import Path

_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(_REPOSITORY_ROOT / "src"), str(_REPOSITORY_ROOT / "cli")]


from simnibs_parcel_analysis.global_e import run_all_atlases_global_p95_weighted
from simnibs_parcel_analysis.clinical import load_ect_sessions, select_modal_course_hdf5
from simnibs_parcel_analysis.pca import DEMEAN_REFERENCES
from simnibs_parcel_analysis.runner_inputs import (
    add_base_subjid, exclude_subject_results, load_cogscores_batch, load_hdf5_inventory,
)
import argparse

MODEL_TYPES = ("skin_single", "skin_double")
ANALYSIS_STEP_BY_MODE = {
    "static": "step_0",
    "adaptive": "step_2",
}

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run pooled atlas PCA analysis.")
    parser.add_argument("--model-type", choices=MODEL_TYPES, required=True)
    parser.add_argument("--analysis-mode", choices=tuple(ANALYSIS_STEP_BY_MODE), required=True)
    parser.add_argument("--demean-by", nargs="+", choices=DEMEAN_REFERENCES, default=(),
                        help="Add these demeaning analyses alongside the existing weighted/unweighted results.")
    parser.add_argument("--query-path", type=Path, default=QUERY_PATH)
    parser.add_argument("--cognitive-scores", type=Path, default=COGNITIVE_SCORES_PATH)
    parser.add_argument("--stimulus-sheet", default="stimulus")
    parser.add_argument("--subject-scan-map", type=Path, help="JSON mapping base patient IDs to preferred modeled scans.")
    parser.add_argument("--placement-alias", action="append", default=[], metavar="CLINICAL=SIMULATED",
                        help="Explicit HDF5 placement alias, e.g. BT=BL; BL and BT are distinct by default.")
    parser.add_argument("--selection-only", action="store_true", help="Export course/HDF5 selections without loading meshes or fitting PCA.")
    return parser.parse_args()

QUERY_PATH = Path(
    "/projects/p32903/Alex2/ect-results-tools/query_result.csv"
)

OUTPUT_ROOT = Path(
    "/projects/p32903/Alex2/results/STU00225089/stats/"
    "atlas_pca_global_p95_weighted"
)

COGNITIVE_SCORES_PATH = Path(
    "/projects/p32903/Alex2/datasets/STU00225089/"
    ".clincal_notes/cgi_batch_agg_2_clean.xlsx"
)

FREESURFER_LUT = Path(
    "/projects/p32903/Alex2/ecstim/resources/FreeSurferColorLUT.txt"
)

# These are FreeSurfer SUBJECTS_DIR roots. The query table's "subject_dir"
# column is a modeled-subject folder name and is not used as either root.
SUBJECTS_DIR_BY_DATASET = {
    "STU00225089": Path(
        "/projects/p32903/Alex2/datasets/STU00225089/subjectsdir"
    ),
    "STU00225089_synthsr": Path(
        "/projects/p32903/Alex2/datasets/STU00225089/synthsr/subjectsdir"
    ),
}

MIN_VOLUME_ELEMENTS_PER_ROI = 9

SUBJECT_MAP = {
    # Add entries only when automatic matching is ambiguous.
    # "subj-cat-001-002": "subj-cat-001-001",
}

# Exclusions are atlas-specific and are applied uniformly to every modeled scan.
EXCLUDE_VOLUME_ROIS_BY_ATLAS = {
    "a2009s": ("ctx_lh_Medial_wall", "ctx_rh_Medial_wall", "ctx_lh_G_cingul-Post-ventral", "ctx_rh_G_cingul-Post-ventral", 
               "ctx_rh_S_collat_transv_post", "ctx_lh_S_collat_transv_post"),
}

EXCLUDED_SUBJIDS = ("subj-cat-002-003","subj-cat-028-002")

def resolve_analysis_config(model_type: str, analysis_mode: str) -> tuple[str, Path, Path]:
    if model_type not in MODEL_TYPES:
        raise ValueError(f"Unsupported model type: {model_type!r}")

    if analysis_mode not in ANALYSIS_STEP_BY_MODE:
        raise ValueError(f"Unsupported analysis mode: {analysis_mode!r}")

    analysis_step = ANALYSIS_STEP_BY_MODE[analysis_mode]
    output_dir = OUTPUT_ROOT / model_type / analysis_mode

    return analysis_step, QUERY_PATH, output_dir


def validate_analysis_paths(output_dir: Path) -> None:
    """Validate shared resources and create the analysis output directory."""
    for dataset_root, subjects_dir in SUBJECTS_DIR_BY_DATASET.items():
        if not subjects_dir.is_dir():
            raise NotADirectoryError(f"SUBJECTS_DIR does not exist for {dataset_root}: {subjects_dir}")

    if not FREESURFER_LUT.is_file():
        raise FileNotFoundError(f"FreeSurfer lookup table does not exist: {FREESURFER_LUT}")

    output_dir.mkdir(parents=True, exist_ok=True)


def main() -> None:
    """Load both sources and run one pooled analysis."""
    args = parse_args()
    analysis_step, query_path, output_dir = resolve_analysis_config(args.model_type, args.analysis_mode)
    query_path = args.query_path

    print(f"Model type: {args.model_type}")
    print(f"Analysis mode: {args.analysis_mode}")
    print(f"Simulation results step: {analysis_step}")
    print(f"Query table: {query_path}")
    print(f"Output directory: {output_dir}")

    df_cog = load_cogscores_batch(args.cognitive_scores)
    inventory = load_hdf5_inventory(
        query_path,
        SUBJECTS_DIR_BY_DATASET,
        args.model_type,
        analysis_step,
    )
    inventory = exclude_subject_results(inventory, list(EXCLUDED_SUBJIDS))
    aliases = {}
    for value in args.placement_alias:
        parts = value.split("=")
        if len(parts) != 2 or parts[0].strip().upper() in aliases:
            raise ValueError(f"Invalid or duplicate --placement-alias: {value!r}; use CLINICAL=SIMULATED")
        aliases[parts[0].strip().upper()] = parts[1].strip().upper()
    sessions = load_ect_sessions(args.cognitive_scores, args.stimulus_sheet, allow_missing_placement=True, acute_only=True)
    candidate_count = len(inventory)
    inventory, course_mapping = select_modal_course_hdf5(
        sessions, inventory, df_cog, model_type=args.model_type, simulation_type=args.analysis_mode,
        subject_scan_map=args.subject_scan_map, electrode_placement_map=aliases)
    missing_files = [path for path in inventory["full_file_path"] if not Path(path).is_file()]
    if missing_files:
        raise FileNotFoundError(f"Selected HDF5 files do not exist: {missing_files}")
    selection_dir = output_dir / "selection_preview" if args.selection_only else output_dir
    selection_dir.mkdir(parents=True, exist_ok=True)
    inventory.to_csv(selection_dir / "selected_hdf5_inventory.csv", index=False)
    course_mapping.to_csv(selection_dir / "course_hdf5_mapping.csv", index=False)
    print(f"Selected {len(inventory)} unique HDF5s from {candidate_count} candidates for {len(course_mapping)} stimulus courses")
    print(course_mapping[["subjid_base", "series_num", "electrode_placement", "simulated_placement",
                          "n_modal_sessions", "n_known_placements", "modeled_subjid"]].to_string(index=False))
    if args.selection_only:
        print(f"Selection tables saved in {selection_dir}")
        return
    validate_analysis_paths(output_dir)

    for dataset_root in SUBJECTS_DIR_BY_DATASET:
        count = inventory["dataset_root"].eq(dataset_root).sum()
        print(f"{dataset_root} {args.analysis_mode} HDF5 files: {count}")

    hdf5_paths = inventory["full_file_path"].tolist()
    subjects_dir_by_hdf5 = {
        row.full_file_path: SUBJECTS_DIR_BY_DATASET[row.dataset_root]
        for row in inventory.itertuples(index=False)
    }

    print(f"Total {args.analysis_mode} HDF5 files: {len(hdf5_paths)}")

    results = run_all_atlases_global_p95_weighted(
        hdf5_paths,
        df_cog,
        output_dir,
        subjects_dir_by_hdf5=subjects_dir_by_hdf5,
        subject_map=SUBJECT_MAP,
        include_surface_hcp=True,
        run_unweighted_sensitivity=True,
        global_percentile=95,
        brain_tags=(1, 2),
        field_name="magnE_mean",
        mesh_key="mesh_roi",
        min_volume_elements_per_roi=MIN_VOLUME_ELEMENTS_PER_ROI,
        freesurfer_lut=FREESURFER_LUT,
        exclude_volume_rois_by_atlas=EXCLUDE_VOLUME_ROIS_BY_ATLAS,
        demean_references=args.demean_by,
        simulation_ids=inventory["simulation_id"].tolist(),
        course_hdf5_map=course_mapping,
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
        dk.outcomes.groupby("subjid_base", as_index=False)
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
    print(
        f"Treatment courses: "
        f"{dk.outcomes['treatment_course_id'].nunique()}"
    )
    print(f"Scan-course observations: {len(dk.outcomes)}")


if __name__ == "__main__":
    main()
    
