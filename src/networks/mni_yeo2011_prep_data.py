"""Build regional E-field tables and attach clinical treatment-series metadata."""

import csv
import hashlib
from pathlib import Path
import tempfile
import textwrap

from ._results import validate_output_path


import pandas as pd
import re
import numpy as np
from nilearn import image, masking, plotting
from nilearn.maskers import NiftiMasker
from scipy.stats import (
    mode,
)

from simnibs_parcel_analysis.utils.loader import (
    load_query_results,
    load_course_data,
    load_stimulation_data,
    prepare_session_data,
)
from simnibs_parcel_analysis.utils.prepare_session_file_table import (
    MissingMappingError,
)

DEBUG_CUT_COORDS = (0.0, -20.0, 20.0)


def _save_roi_debug_png(*, source_path, input_img, sampled_img,
                        aligned_labels_img, output_path, selected_voxels):
    """Render raw input and actual ROI samples; never modify extraction data."""
    import matplotlib.pyplot as plt

    center = np.linalg.solve(input_img.affine, [*DEBUG_CUT_COORDS, 1.0])[:3]
    if not np.isfinite(center).all() or np.any(center < 0) or np.any(center > np.asarray(input_img.shape) - 1):
        raise ValueError(f"Debug cuts {DEBUG_CUT_COORDS} mm are outside the input field of view.")

    data = input_img.get_fdata()
    vmin, vmax = min(0.0, float(data.min())), max(0.0, float(data.max()))
    if vmin == vmax:
        vmax = vmin + 1.0
    labels_data = np.asarray(aligned_labels_img.dataobj)
    figure = plt.figure(figsize=(12, 7), facecolor='white')
    displays = []
    temporary_path = None
    try:
        for img, bounds in [(input_img, [0.02, 0.55, 0.96, 0.33]),
                            (sampled_img, [0.02, 0.11, 0.96, 0.33])]:
            displays.append(plotting.plot_img(
                img, figure=figure, axes=figure.add_axes(bounds),
                display_mode='ortho', cut_coords=DEBUG_CUT_COORDS,
                bg_img=None, black_bg=True, threshold=0, cmap='viridis',
                colorbar=True, vmin=vmin, vmax=vmax,
                resampling_interpolation='nearest', draw_cross=False,
            ))
        # Binary masks keep contours categorical, including on oblique grids.
        for label_id in np.unique(labels_data):
            if label_id == 0:
                continue
            region_img = image.new_img_like(
                aligned_labels_img, (labels_data == label_id).astype(np.uint8),
                copy_header=False,
            )
            for display in displays:
                display.add_contours(region_img, levels=[0.5], colors='white',
                                     linewidths=0.4, resampling_interpolation='nearest')

        figure.text(0.02, 0.96, 'GM/WM input (raw field)', fontsize=12)
        figure.text(0.02, 0.50,
                    f'ROI sampled field (raw): atlas != 0 and field != 0; {selected_voxels:,} selected voxels',
                    fontsize=11)
        figure.text(0.02, 0.025, textwrap.fill(str(source_path), width=145), fontsize=7)
        # Only publish a PNG after a complete save; interrupted files stay out
        # of the completed-image manifest.
        with tempfile.NamedTemporaryFile(dir=output_path.parent, prefix='.', suffix='.png', delete=False) as temporary:
            temporary_path = Path(temporary.name)
        figure.savefig(temporary_path, dpi=150)
        temporary_path.replace(output_path)
    finally:
        try:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
        finally:
            try:
                for display in displays:
                    display.close()
            finally:
                plt.close(figure)


def _write_roi_debug_snapshot(*, source_path, input_img, aligned_labels_img,
                              debug_dir, seen_sources, masker=None,
                              field_values=None, supported=None):
    source = Path(source_path).resolve()
    if source in seen_sources:
        return
    stem = source.name[:-7] if source.name.endswith('.nii.gz') else source.stem
    stem = re.sub(r'[^A-Za-z0-9_.-]', '_', stem)[:80]
    path_hash = hashlib.sha256(str(source).encode()).hexdigest()[:12]
    output_path = validate_output_path(debug_dir / f'{stem}__{path_hash}.png')
    manifest_path = validate_output_path(debug_dir / 'manifest.csv')
    try:
        debug_dir.mkdir(parents=True, exist_ok=True)
        if masker is None:
            sampled_img = image.new_img_like(input_img, np.zeros(input_img.shape), copy_header=True)
            selected_voxels = 0
        else:
            # Inverse-transform the very same vector/order used for statistics.
            sampled_img = masker.inverse_transform(np.where(supported, field_values, 0.0))
            selected_voxels = int(np.count_nonzero(supported))
        _save_roi_debug_png(
            source_path=source, input_img=input_img, sampled_img=sampled_img,
            aligned_labels_img=aligned_labels_img, output_path=output_path,
            selected_voxels=selected_voxels,
        )
        with manifest_path.open('a' if seen_sources else 'w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['source_nifti', 'png_path', 'selected_voxels'])
            if not seen_sources:
                writer.writeheader()
            writer.writerow({'source_nifti': str(source), 'png_path': str(output_path),
                             'selected_voxels': selected_voxels})
    except Exception as error:
        raise RuntimeError(f'ROI debug export failed for {source} -> {output_path}: {error}') from error
    seen_sources.add(source)
    print(f'Saved ROI debug PNG: {output_path}', flush=True)


def load_scalar_img(niimg):
    """Load a 3D image, accepting a singleton fourth dimension."""
    img = image.load_img(niimg)

    if len(img.shape) == 4 and img.shape[-1] == 1:
        img = img.slicer[..., 0]

    if len(img.shape) != 3:
        raise ValueError(f"Expected 3D or (X,Y,Z,1); got {img.shape}")

    return img


def load_label_atlas(atlas_path, lut_path):
    """Return the atlas and a Series mapping label IDs to ROI names."""
    atlas = load_scalar_img(atlas_path)
    ids = np.unique(image.get_data(atlas))

    if not np.isfinite(ids).all() or not np.equal(ids, np.rint(ids)).all():
        raise ValueError("The atlas must contain finite integer labels.")

    ids = ids[ids != 0].astype(int)

    lut = pd.read_csv(
        lut_path,
        sep=r"\s+",
        comment="#",
        header=None,
        usecols=[0, 1],
        names=["id", "name"],
    ).set_index("id")["name"]

    if not lut.index.is_unique:
        raise ValueError("Duplicate IDs in the LUT.")

    names = lut.reindex(ids)

    if names.empty or names.isna().any() or not names.is_unique:
        raise ValueError("Every atlas ROI needs a unique name in the LUT.")

    return atlas, names


def extract_region_stats(df,
    atlas_path,
    lut_path,
    path_column="full_file_path",
    *,
    mode_decimals=None,
    debug_dir=None,
    roi_methods=None,
    trim_percent=5,
    percentile=95,):
    """Return {statistic: DataFrame}, preserving df's index and row order.

    Column names use one underscore between statistic and ROI:
    E_mean_7Networks_LH_Vis.

    Inputs must contain GM/WM-only fields with zero encoding background.
    Each image is sampled at the intersection of atlas ROIs and field != 0.
    Non-finite E-fields raise an error before foreground selection.
    n_voxels counts selected field voxels; n_voxels_atlas counts all aligned
    atlas voxels; coverage_fraction is selected / atlas count. Empty supported
    regions retain count 0 and NaN field statistics. Coverage is 0 for present
    atlas regions without support and NaN for regions absent from the grid.
    mode_decimals affects only the mode calculation.
    debug_dir enables per-source raw-input/sampled-field PNGs and a manifest.
    Debug rendering failures abort extraction; statistics are unchanged.
    roi_methods optionally adds configurable trimmed means and percentiles in
    the same sampling pass. Omission preserves the historical result keys.
    """
    debug_dir = validate_output_path(debug_dir) if debug_dir is not None else None
    atlas, names = load_label_atlas(atlas_path, lut_path)
    debug_sources = set()

    statistics = (
        "mean", "mode", "median", "min", "max",
        "95th_percentile", "99th_percentile", "n_voxels",
        "n_voxels_atlas", "coverage_fraction",
    )
    extra_specs = []
    if roi_methods is not None:
        from simnibs_parcel_analysis.roi_statistics import (
            compute_roi_statistic, resolve_roi_statistics,
        )
        extra_specs = [spec for spec in resolve_roi_statistics(
            roi_methods, trim_percent=trim_percent, percentile=percentile,
        ) if spec["method"] != "mean"]
        statistics += tuple(spec["roi_statistic"] for spec in extra_specs)

    shape = (len(df), len(names))
    arrays = {s: np.full(shape, np.nan) for s in statistics}
    for count in ("n_voxels", "n_voxels_atlas"):
        arrays[count] = np.zeros(shape, dtype=np.int64)

    cached_grid, masker = None, None

    for row, path in enumerate(df[path_column]):
        img = load_scalar_img(path)

        if not np.isfinite(img.get_fdata()).all():
            raise ValueError(f"Non-finite E-field values: {path}")

        grid = (img.shape, tuple(img.affine.ravel()))

        if grid != cached_grid:
            # Align categorical labels to the E-field grid.
            labels = image.resample_to_img(
                atlas,
                img,
                interpolation="nearest",
                force_resample=True,
                copy_header=True,
            )

            roi_mask = image.math_img("labels != 0", labels=labels)
            cached_grid, masker = grid, None

            if image.get_data(roi_mask).any():
                masker = NiftiMasker(
                    mask_img=roi_mask,
                    dtype=np.float64,
                    standardize=None,
                    detrend=False,
                    smoothing_fwhm=None,
                    reports=False,
                ).fit()

                # Same voxel ordering as masker.transform().
                ids = masking.apply_mask(
                    labels, masker.mask_img_
                ).astype(int)
                atlas_counts = pd.Series(ids).value_counts().reindex(
                    names.index, fill_value=0,
                )

        if masker is None:
            if debug_dir is not None:
                _write_roi_debug_snapshot(
                    source_path=path, input_img=img, aligned_labels_img=labels,
                    debug_dir=debug_dir, seen_sources=debug_sources,
                )
            continue

        arrays["n_voxels_atlas"][row] = atlas_counts.to_numpy()
        arrays["coverage_fraction"][row] = np.where(atlas_counts > 0, 0.0, np.nan)

        # Only the atlas/masker is cached by grid. GM/WM support is per image.
        field_values = np.asarray(masker.transform(img)).ravel()
        supported = field_values != 0
        if debug_dir is not None:
            _write_roi_debug_snapshot(
                source_path=path, input_img=img, aligned_labels_img=labels,
                debug_dir=debug_dir, seen_sources=debug_sources, masker=masker,
                field_values=field_values, supported=supported,
            )
        if not supported.any():
            continue
        values = pd.Series(field_values[supported])
        supported_ids = ids[supported]
        grouped = values.groupby(supported_ids)

        summary = grouped.agg(
            mean="mean",
            median="median",
            min="min",
            max="max",
            n_voxels="size",
        )

        quantiles = grouped.quantile(
            [0.95, 0.99], interpolation="linear"
        ).unstack()

        summary["95th_percentile"] = quantiles[0.95]
        summary["99th_percentile"] = quantiles[0.99]

        mode_values = (
            values if mode_decimals is None
            else values.round(mode_decimals)
        )

        summary["mode"] = mode_values.groupby(supported_ids).agg(
            lambda v: float(mode(v, axis=None, keepdims=False).mode)
        )

        for spec in extra_specs:
            summary[spec["roi_statistic"]] = grouped.agg(
                lambda samples: compute_roi_statistic(
                    samples.to_numpy(), method=spec["method"],
                    trim_percent=trim_percent, percentile=percentile,
                )
            )

        summary = summary.reindex(names.index)
        summary["n_voxels"] = (
            summary["n_voxels"].fillna(0).astype(np.int64)
        )
        summary["n_voxels_atlas"] = atlas_counts
        summary["coverage_fraction"] = summary["n_voxels"].div(
            atlas_counts.replace(0, np.nan)
        )

        for stat in statistics:
            arrays[stat][row] = summary[stat].to_numpy()

    return {
        stat: pd.DataFrame(
            arrays[stat],
            index=df.index.copy(),
            columns=[f"E_{stat}_{name}" for name in names],
        )
        for stat in statistics
    }
    

def merge_series_data(df_cgi: pd.DataFrame, df_stim_collapsed: pd.DataFrame,) -> pd.DataFrame:
    keys = ["person_id", "series_num"]
    problems = []

    try:
        for name, table in [
            ("df_stim_collapsed", df_stim_collapsed),
            ("df_cgi", df_cgi),
        ]:
            missing_columns = set(keys) - set(table.columns)
            if missing_columns:
                raise KeyError(
                    f"{name} is missing columns: {sorted(missing_columns)}"
                )

            missing_keys = table.loc[table[keys].isna().any(axis=1)]
            if not missing_keys.empty:
                problems.append(f"{name} contains missing merge-key values")
                print(f"\n{name}: rows with missing merge keys:")
                print(missing_keys.to_string(index=True))

            duplicates = table.loc[table.duplicated(keys, keep=False)]
            if not duplicates.empty:
                problems.append(f"{name} contains duplicate series keys")
                print(f"\n{name}: rows with duplicate merge keys:")
                print(duplicates.to_string(index=True))

        stim_keys = pd.MultiIndex.from_frame(df_stim_collapsed[keys])
        cgi_keys = pd.MultiIndex.from_frame(df_cgi[keys])

        stim_only = df_stim_collapsed.loc[~stim_keys.isin(cgi_keys)]
        cgi_only = df_cgi.loc[~cgi_keys.isin(stim_keys)]

        if not stim_only.empty:
            problems.append(
                f"{len(stim_only)} stimulation rows have no matching CGI series"
            )
            print("\nStimulation rows without matching CGI series:")
            print(stim_only.to_string(index=True))

        if not cgi_only.empty:
            problems.append(
                f"{len(cgi_only)} CGI rows have no matching stimulation series"
            )
            print("\nCGI rows without matching stimulation series:")
            print(cgi_only.to_string(index=True))

        if problems:
            raise pd.errors.MergeError(
                "Perfect series alignment required: " + "; ".join(problems)
            )

        shared_metadata = [
            col for col in ["age", "sex", "dob"]
            if col in df_stim_collapsed.columns and col in df_cgi.columns
        ]

        return df_stim_collapsed.drop(columns=shared_metadata).merge(
            df_cgi,
            on=keys,
            how="left",
            sort=False,
            validate="one_to_one",
            suffixes=("_stim", "_cgi"),
        )

    except (KeyError, ValueError) as error:
        # pandas MergeError is also a ValueError.
        print(
            f"\nMerge failed: {error}\n"
            f"Stimulation rows: {len(df_stim_collapsed)}; "
            f"CGI rows: {len(df_cgi)}"
        )
        raise


def load_series_data(
    subjects_exclude: list,
    fn_query,
    fn_cgi,
    query_filters: dict,
    fn_field: str,
    *,
    subject_scan_map=None,
    session_num=2,) -> pd.DataFrame:
    # Load and filter the simulation inventory.
    df_query = load_query_results(fn_query)

    for column, value in query_filters.items():
        df_query = df_query.loc[df_query[column].eq(value)]

    df_query = df_query.loc[
        ~df_query["subject_dir"].isin(subjects_exclude)
    ].copy()

    if df_query.empty:
        raise ValueError(
            f"No query rows remain after filtering: {query_filters}"
        )

    # Load and filter the per-series outcomes.
    df_cgi = load_course_data(fn_cgi)
    df_cgi = df_cgi.loc[
        ~df_cgi["subjid"].isin(subjects_exclude)
    ].copy()

    # Select the representative session from each series.
    df_stim = load_stimulation_data(fn_cgi)
    df_stim = df_stim.loc[
        ~df_stim["subjid"].isin(subjects_exclude)
        & df_stim["person_id"].isin(df_cgi["person_id"])
        & df_stim["session_num"].eq(session_num)
    ].copy()

    if df_stim.empty:
        raise ValueError(
            f"No stimulation rows remain for session_num={session_num}."
        )

    # Temporary indices make fallback assignment independent of original indices.
    sessions = df_stim.reset_index(drop=True)

    mapping_options = dict(
        df_query=df_query,
        df_cgi=df_cgi,
        filename=fn_field,
        subject_scan_map=subject_scan_map,
    )

    # prepare_session_data also computes ef_sf.
    try:
        df_stim_mapped = prepare_session_data(
            df_stim=sessions,
            **mapping_options,
        )

    except MissingMappingError as error:
        placements = (
            error.unmatched["electrode_placement"]
            .str.strip()
            .str.upper()
        )

        if not placements.isin(["BT", "BL"]).all():
            raise

        fallback_sessions = sessions.copy()
        fallback_sessions.loc[
            error.unmatched.index, "electrode_placement"
        ] = placements.replace({"BT": "BL", "BL": "BT"})

        # Unresolved or ambiguous mappings still raise.
        df_stim_mapped = prepare_session_data(
            df_stim=fallback_sessions,
            **mapping_options,
        )

    # Restore the original clinical labels and indices.
    df_stim_mapped["electrode_placement"] = sessions.loc[
        df_stim_mapped.index, "electrode_placement"
    ]
    df_stim_mapped.index = df_stim.index.take(df_stim_mapped.index)

    # Uses the strict alignment checks and diagnostics defined earlier.
    return merge_series_data(
        df_cgi=df_cgi,
        df_stim_collapsed=df_stim_mapped,
    )


def get_available_steps(df_query: pd.DataFrame, query_filters: dict, fn_field: str, subj_exclude: list | None = None) -> list:
    """Find available steps after field, configuration, and subject filtering."""
    excluded = [] if subj_exclude is None else subj_exclude
    selected = df_query

    for column, value in query_filters.items():
        selected = selected.loc[selected[column].eq(value)]

    selected = selected.loc[
        ~selected["subject_dir"].isin(excluded)
    ]

    selected = selected.loc[
        selected["full_file_path"].map(
            lambda path: Path(path).name == fn_field
        )
    ]

    available = selected["step"].unique().tolist()

    if any(not isinstance(step, str) or not re.fullmatch(r"step_\d+", step) for step in available):
        raise ValueError(
            f"Invalid step labels in matching query rows: {available}"
        )

    # Numeric ordering: step_0, step_2, step_9, step_10.
    return sorted(
        available,
        key=lambda step: (int(step.split("_", 1)[1]), step),
    )


def load_series_tables(fn_query, fn_cgi, subject_scan_map, field_name: str = "magnE_mean", steps: list | None = None, subj_exclude: list | None = None) -> dict:
    """Load requested steps, or discover available steps separately per model."""
    excluded = [] if subj_exclude is None else subj_exclude

    if steps is not None:
        if not isinstance(steps, list) or not steps:
            raise ValueError(
                "steps must be None or a nonempty list of step labels."
            )

        if any(not isinstance(step, str) or not re.fullmatch(r"step_\d+", step) for step in steps):
            raise ValueError(
                "Use step labels such as 'step_0' and 'step_9'."
            )

        if len(steps) != len(set(steps)):
            raise ValueError("steps contains duplicate labels.")

    fn_field = f"tdcs_uq_gpc_MNI_{field_name}.nii.gz"
    df_query = load_query_results(fn_query)

    common_filters = {
        "threshold": 95,
        "step_result": "mni_volumes",
        "asf": "asf_5",
    }

    # Validate the requested configurations before loading clinical data.
    configurations = []

    for model_type in ("skin_single", "skin_double"):
        filters = {
            **common_filters,
            "model_type_dir": model_type,
        }

        available = get_available_steps(
            df_query,
            filters,
            fn_field,
            subj_exclude=excluded,
        )

        if steps is None:
            selected_steps = available
        else:
            missing = set(steps) - set(available)

            if missing:
                raise ValueError(
                    f"{model_type}: requested steps have no matching field files: "
                    f"{sorted(missing)}. Available steps: {available}"
                )

            selected_steps = steps

        print(f"{model_type}: selected steps = {selected_steps}")

        configurations.extend(
            (model_type, step, filters)
            for step in selected_steps
        )

    if not configurations:
        raise ValueError(
            "No matching model/step configurations remain after filtering."
        )

    tables = {}

    for model_type, step, filters in configurations:
        table = load_series_data(
            subjects_exclude=excluded,
            fn_query=fn_query,
            fn_cgi=fn_cgi,
            query_filters={**filters, "step": step},
            fn_field=fn_field,
            subject_scan_map=subject_scan_map,
            session_num=2,
        )

        tables[(model_type, step)] = table.assign(
            model_type=model_type,
            step=step,
            field_name=field_name,
        )

    return tables


def build_roi_metadata(atlas_path, lut_path) -> pd.DataFrame:
    """Get ROI names and their hemisphere/network labels."""
    _, names = load_label_atlas(atlas_path, lut_path)

    metadata = pd.DataFrame({"roi_name": names.to_numpy()})
    metadata[["hemi", "network"]] = metadata["roi_name"].str.extract(
        r"^7Networks_(LH|RH)_([^_]+)(?:_.+)?$"
    )

    if metadata[["hemi", "network"]].isna().any().any():
        raise ValueError("Unrecognized ROI names in the atlas LUT.")

    return metadata


def extract_unique_field_stats(series_tables: dict, atlas_path, lut_path, *, debug_dir=None) -> tuple:
    """Extract statistics once per unique file across all configurations."""
    if not series_tables:
        raise ValueError("No series tables supplied.")

    unique_fields = (
        pd.concat(
            [table[["full_file_path"]] for table in series_tables.values()],
            ignore_index=True,
        )
        .drop_duplicates()
        .reset_index(drop=True)
    )

    if unique_fields.empty:
        raise ValueError("No simulation files to extract.")

    roi_stats = extract_region_stats(
        unique_fields,
        atlas_path=atlas_path,
        lut_path=lut_path,
        path_column="full_file_path",
        mode_decimals=None,
        debug_dir=debug_dir,
    )

    return unique_fields, roi_stats


def roi_statistics_to_rows(unique_fields: pd.DataFrame, roi_stats: dict, roi_metadata: pd.DataFrame) -> pd.DataFrame:
    """Convert metric-specific ROI columns to file/ROI rows."""
    metrics = {
        "mean": "mean",
        "mode": "mode",
        "median": "median",
        "min": "min",
        "max": "max",
        "95th_percentile": "p95",
        "99th_percentile": "p99",
        "n_voxels": "n_voxels",
        "n_voxels_atlas": "n_voxels_atlas",
        "coverage_fraction": "coverage_fraction",
    }

    rows = unique_fields.merge(
        roi_metadata[["roi_name"]],
        how="cross",
    )

    for source_metric, output_metric in metrics.items():
        table = roi_stats[source_metric]
        expected = [
            f"E_{source_metric}_{roi}"
            for roi in roi_metadata["roi_name"]
        ]

        if not table.index.equals(unique_fields.index):
            raise ValueError(
                f"Unexpected row alignment for {source_metric}."
            )

        if table.columns.has_duplicates or set(table.columns) != set(expected):
            raise ValueError(
                f"Unexpected ROI columns for {source_metric}."
            )

        rows[output_metric] = table[expected].to_numpy().ravel()

    rows["roi_sampling_domain"] = "atlas_intersect_gmwm_nonzero"
    rows["roi_sampling_rule"] = "atlas label != 0 and field != 0"
    return rows


def merge_series_with_rois(series_tables: dict, field_rows: pd.DataFrame, roi_metadata: pd.DataFrame) -> pd.DataFrame:
    """Attach ROI statistics to every series, preserving clinical metadata."""
    if not series_tables:
        raise ValueError("No series tables supplied.")

    metric_columns = set(field_rows.columns) - {"full_file_path", "roi_name"}
    reserved = set(roi_metadata.columns) | metric_columns | {"_roi_join"}
    tables = []

    for configuration, series in series_tables.items():
        overlap = reserved.intersection(series.columns)

        if overlap:
            raise ValueError(
                f"{configuration}: clinical columns conflict with ROI output: "
                f"{sorted(overlap)}"
            )

        expanded = series.merge(roi_metadata, how="cross")

        table = expanded.merge(
            field_rows,
            on=["full_file_path", "roi_name"],
            how="left",
            sort=False,
            validate="many_to_one",
            indicator="_roi_join",
        )

        if table["_roi_join"].ne("both").any():
            raise ValueError(
                f"Missing ROI-statistic matches for {configuration}."
            )

        tables.append(table.drop(columns="_roi_join"))

    master = pd.concat(tables, ignore_index=True)

    keys = [
        "person_id", "series_num", "model_type",
        "step", "field_name", "roi_name",
    ]

    if master.duplicated(keys).any():
        raise ValueError(
            "Duplicate series/configuration/field/ROI rows."
        )

    first = [
        "person_id", "series_num", "model_type", "step", "field_name",
        "roi_name", "hemi", "network",
        "n_voxels", "n_voxels_atlas", "coverage_fraction",
        "mean", "mode", "median", "min", "max", "p95", "p99",
        "cgi_start", "cgi_end", "cgi_change",
    ]

    return master[
        first + [col for col in master.columns if col not in first]
    ]


def build_series_roi_master(fn_query, fn_cgi, atlas_path, lut_path, subject_scan_map, field_name: str = "magnE_mean", steps: list | None = None, subj_exclude: list | None = None, *, debug_dir=None) -> pd.DataFrame:
    """Coordinate loading, extraction, reshaping, and joining."""
    series_tables = load_series_tables(
        fn_query=fn_query,
        fn_cgi=fn_cgi,
        subject_scan_map=subject_scan_map,
        field_name=field_name,
        steps=steps,
        subj_exclude=subj_exclude,
    )

    roi_metadata = build_roi_metadata(atlas_path, lut_path)

    unique_fields, roi_stats = extract_unique_field_stats(
        series_tables, atlas_path, lut_path, debug_dir=debug_dir,
    )

    field_rows = roi_statistics_to_rows(
        unique_fields, roi_stats, roi_metadata
    )

    return merge_series_with_rois(
        series_tables, field_rows, roi_metadata
    )


def parse_roi_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Preserve the original atlas name and parse its component labels."""
    if df.columns.has_duplicates:
        raise ValueError("Dataframe contains duplicate column names.")

    if "roi_name" in df.columns and "roi_org" in df.columns:
        raise ValueError("Both roi_name and roi_org exist; resolve before parsing.")

    result = df.rename(columns={"roi_name": "roi_org"}).copy()

    if "roi_org" not in result.columns:
        raise KeyError("Expected a roi_name or roi_org column.")

    parsed = result["roi_org"].str.extract(
        r"^7Networks_(?P<hemi>LH|RH)_(?P<network>[^_]+)(?:_(?P<roi>.+))?$"
    )

    invalid = parsed[["hemi", "network"]].isna().any(axis=1)
    if invalid.any():
        names = result.loc[invalid, "roi_org"].unique().tolist()
        raise ValueError(f"Unrecognized ROI names: {names}")

    # Verify existing labels rather than silently replacing conflicting values.
    for column in ("hemi", "network"):
        if column in result.columns:
            conflict = (
                result[column].notna()
                & result[column].ne(parsed[column])
            )
            if conflict.any():
                raise ValueError(
                    f"Existing {column} values conflict with roi_org."
                )

        result[column] = parsed[column]

    result["roi"] = parsed["roi"].fillna(parsed["network"])

    # Place the short label immediately after the original name.
    columns = [column for column in result.columns if column != "roi"]
    columns.insert(columns.index("roi_org") + 1, "roi")

    return result[columns]


def save_roi_master(
    master: pd.DataFrame, filename: str | Path, *, analysis_name: str | None = None,
) -> Path:
    """Save an already-built master dataframe."""
    output_path = validate_output_path(filename, analysis_name)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    master.to_csv(output_path, index=False)

    print(
        f"Saved {len(master)} rows and "
        f"{len(master.columns)} columns to {output_path}"
    )

    return output_path
