"""Anatomical-atlas ROI and PCA analysis for SimNIBS gPC results.

Public helpers load their implementation modules on first access. Numerical
submodules can therefore be used without loading atlas, PCA, or plotting
dependencies. The package-level correlation helper retains its PCA API;
the shared Spearman engine lives in ``simnibs_parcel_analysis.correlations``.
"""

from importlib import import_module as _import_module


_EXPORT_GROUPS = {
    ".atlas_surface": (
        "SURFACE_ATLASES", "atlas_masks_to_labels", "build_surface_roi_summary",
    ),
    ".atlas_volume": (
        "DEFAULT_SUBCORTICAL_STRUCTURES", "VOLUME_ATLAS_FILES",
        "build_volume_roi_summary", "read_freesurfer_lut", "resolve_freesurfer_lut",
        "sample_volume_labels", "select_volume_roi_labels",
    ),
    ".clinical": (
        "attach_subject_info", "collapse_person_rows", "compute_cgi_change",
        "compute_ef_scaling_factor", "load_cognitive_scores", "load_ect_sessions",
        "modal_placements_by_course", "select_modal_course_hdf5", "load_stimulus",
        "load_subject_info", "prepare_scan_course_outcomes", "prepare_scan_outcomes",
        "validate_treatment_courses", "summarize_treatment_courses",
    ),
    ".identifiers": (
        "add_subject_id_columns", "base_subject_id", "build_scan_table",
        "resolve_freesurfer_subjects", "subject_id_from_path", "infer_subject_id",
    ),
    ".mesh_io": (
        "build_hdf5_inventory", "discover_hdf5_files", "fsaverage_surface_path",
        "inspect_hdf5_mesh", "load_hdf5_mesh", "load_surface_mesh",
    ),
    ".pca": (
        "DEMEAN_REFERENCES", "DemeanReference", "DemeanedParcelPCA", "ParcelPCA",
        "components_for_variance", "correlate_predictors", "expand_predictors_to_courses",
        "fit_parcel_pca", "fit_demeaned_parcel_pca", "global_and_pc_predictors",
        "plot_correlation_bars", "plot_global_outcome", "plot_pca_variance",
        "plot_subject_parcel_heatmap", "plot_top_loadings",
    ),
    ".pipeline": ("AnalysisResult", "run_pca_outcome_analysis"),
    ".summary": (
        "P95Method", "ParcelSummary", "global_metrics_from_parcels", "weighted_percentile",
    ),
}
_EXPORT_MODULES = {
    name: module for module, names in _EXPORT_GROUPS.items() for name in names
}
_PUBLIC_MODULES = {
    module.removeprefix("."): module for module in _EXPORT_GROUPS
}
_PUBLIC_MODULES.update({
    "utils": ".utils",
    "prepare_session_file_table": ".utils.prepare_session_file_table",
})


def __getattr__(name: str):
    if name in _EXPORT_MODULES:
        value = getattr(_import_module(_EXPORT_MODULES[name], __name__), name)
    elif name in _PUBLIC_MODULES:
        value = _import_module(_PUBLIC_MODULES[name], __name__)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_EXPORT_MODULES) | set(_PUBLIC_MODULES))

__all__ = [
    "DEMEAN_REFERENCES",
    "DemeanReference",
    "DemeanedParcelPCA",
    "fit_demeaned_parcel_pca",
    "AnalysisResult",
    "DEFAULT_SUBCORTICAL_STRUCTURES",
    "P95Method",
    "ParcelPCA",
    "ParcelSummary",
    "SURFACE_ATLASES",
    "VOLUME_ATLAS_FILES",
    "add_subject_id_columns",
    "atlas_masks_to_labels",
    "attach_subject_info",
    "base_subject_id",
    "build_hdf5_inventory",
    "build_scan_table",
    "build_surface_roi_summary",
    "build_volume_roi_summary",
    "collapse_person_rows",
    "components_for_variance",
    "compute_cgi_change",
    "compute_ef_scaling_factor",
    "correlate_predictors",
    "discover_hdf5_files",
    "fit_parcel_pca",
    "expand_predictors_to_courses",
    "fsaverage_surface_path",
    "global_and_pc_predictors",
    "global_metrics_from_parcels",
    "inspect_hdf5_mesh",
    "load_cognitive_scores",
    "load_ect_sessions",
    "modal_placements_by_course",
    "select_modal_course_hdf5",
    "load_hdf5_mesh",
    "load_stimulus",
    "load_subject_info",
    "load_surface_mesh",
    "plot_correlation_bars",
    "plot_global_outcome",
    "plot_pca_variance",
    "plot_subject_parcel_heatmap",
    "plot_top_loadings",
    "prepare_scan_outcomes",
    "prepare_scan_course_outcomes",
    "read_freesurfer_lut",
    "resolve_freesurfer_lut",
    "resolve_freesurfer_subjects",
    "run_pca_outcome_analysis",
    "sample_volume_labels",
    "select_volume_roi_labels",
    "subject_id_from_path",
    "weighted_percentile",
    "validate_treatment_courses",
    "prepare_session_file_table",
    "summarize_treatment_courses"
]
