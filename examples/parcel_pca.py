"""Usage outline; replace the paths and supply hdf5_paths_adaptive/df_cog."""

from pathlib import Path
from simnibs_parcel_analysis.atlas_workflow import run_all_atlases

# Example usage:
#
# SUBJECTS_DIR = Path("/path/to/freesurfer/subjectsdir")
# OUTPUT_DIR = Path("/path/to/output/atlas_pca")
#
# # Usually this can remain empty. Add an entry only when a base person has
# # multiple recon-all directories and the automatic match would be ambiguous.
# SUBJECT_MAP = {
#     # "subj-cat-001-002": "subj-cat-001-001",
# }
#
# results = run_all_atlases(
#     hdf5_paths_adaptive,
#     df_cog,
#     SUBJECTS_DIR,
#     OUTPUT_DIR,
#     subject_map=SUBJECT_MAP,
#     include_surface_hcp=True,
#     run_unweighted_sensitivity=True,
# )
#
# dk = results["volume_aparc_weighted"]
# print(dk.components_by_threshold)
# print(dk.correlations.loc[["global_mean_E_unweighted", "global_mean_E_weighted"]])
