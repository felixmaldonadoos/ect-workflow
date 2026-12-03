"""Usage outline; replace the paths and supply hdf5_paths_adaptive/df_cog."""

from pathlib import Path
from simnibs_parcel_analysis.global_e import run_all_atlases_global_p95_weighted

# Example usage:
#
# OUTPUT_DIR = Path("/path/to/output/atlas_pca_global_p95_weighted")
# SUBJECTS_DIR_BY_HDF5 = {
#     hdf5_file: Path("/path/to/corresponding/freesurfer/subjectsdir")
#     for hdf5_file in hdf5_paths_adaptive
# }
#
# SUBJECT_MAP = {
#     # Add entries only when automatic FreeSurfer matching is ambiguous.
#     # "subj-cat-001-002": "subj-cat-001-001",
# }
# EXCLUDE_VOLUME_ROIS_BY_ATLAS = {
#     "a2009s": ("ctx_lh_Medial_wall", "ctx_rh_Medial_wall"),
# }
#
# results = run_all_atlases_global_p95_weighted(
#     hdf5_paths_adaptive,
#     df_cog,
#     OUTPUT_DIR,
#     subjects_dir_by_hdf5=SUBJECTS_DIR_BY_HDF5,
#     subject_map=SUBJECT_MAP,
#     exclude_volume_rois_by_atlas=EXCLUDE_VOLUME_ROIS_BY_ATLAS,
#     include_surface_hcp=True,
#     run_unweighted_sensitivity=True,
#     global_percentile=95,
#     brain_tags=(1, 2),
#     field_name="magnE_mean",
#     mesh_key="mesh_roi",
# )
#
# dk = results["volume_aparc_weighted"]
#
# print(dk.global_p95_e)
# print(dk.pca.global_p95_weighted_parcels)
# print(dk.components_by_threshold)
# print(dk.correlations)
