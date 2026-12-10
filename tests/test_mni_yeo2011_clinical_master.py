"""Yeo volume extraction and HCP-compatible wide clinical master contracts."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from simnibs_parcel_analysis.hcp_clinical import build_clinical_tables
from simnibs_parcel_analysis.hcp_correlations import _prepare_master
from simnibs_parcel_analysis.hcp_labels import annotate_hcp_regions, load_hcp_region_labels
from simnibs_parcel_analysis.yeo_clinical import (
    extract_yeo_qoi, extract_yeo_qoi_statistics, save_yeo_clinical_tables,
)
from series_models.hcp_adapter import adapt_hcp_master
from test_hcp_clinical_table import course, simulation, stimulation


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "cli/postprocessing/mni_yeo2011/prep_clinical_table.py"
NAMES = ("7Networks_LH_Vis", "7Networks_RH_Cont_PFCl", "7Networks_LH_Default_PFCl")
ROIS = ("lh.Vis", "rh.Cont_PFCl", "lh.Default_PFCl")


@pytest.fixture
def atlas(tmp_path):
    values = np.zeros((4, 2, 2), dtype=np.int16)
    for plane in range(3):
        values[plane] = plane + 1
    path = tmp_path / "atlas.nii.gz"
    lut = tmp_path / "atlas.txt"
    nib.save(nib.Nifti1Image(values, np.eye(4)), path)
    lut.write_text("0 NONE 0 0 0 0\n" + "".join(
        f"{index} {name} 1 2 3 0\n" for index, name in enumerate(NAMES, start=1)
    ))
    return path, lut


def field_row(tmp_path, subject="subj-cat-901-001", *, values=None, **overrides):
    row = simulation(subject, **overrides)
    for column in ("lh.V1", "rh.V1", "brain_mean", "full_file_path"):
        row.pop(column)
    row["step_result"] = "mni_volumes"
    path = tmp_path.joinpath(*[str(row[key]) for key in (
        "asf", "dataset_root", "model_type_dir", "subject_dir",
        "electrode_configuration", "threshold", "sim_result", "step",
    )], "tdcs_uq_gpc_MNI_magnE_mean.nii.gz")
    path.parent.mkdir(parents=True, exist_ok=True)
    if values is None:
        values = np.arange(1, 17, dtype=float).reshape((4, 2, 2))
    nib.save(nib.Nifti1Image(np.asarray(values, dtype=float).reshape((4, 2, 2)), np.eye(4)), path)
    row["full_file_path"] = str(path)
    return row


def extracted(tmp_path, atlas, rows=None):
    return extract_yeo_qoi(
        pd.DataFrame([field_row(tmp_path)] if rows is None else rows), *atlas,
    )


def test_roi_means_use_nonzero_support_and_brain_mean_uses_whole_volume(tmp_path, atlas):
    # ROI supports are unequal; the atlas excludes the last plane but the brain mean does not.
    values = [0, 2, 8, 0, 4, 0, 0, 0, 0, 0, 0, 0, 100, 0, 0, 0]
    source = field_row(tmp_path, values=values)
    query = pd.DataFrame([source])
    original = query.copy(deep=True)
    qoi, labels = extract_yeo_qoi(query, *atlas)

    assert len(qoi) == 1
    assert qoi["lh.Vis"].iloc[0] == 5
    assert qoi["rh.Cont_PFCl"].iloc[0] == 4
    assert np.isnan(qoi["lh.Default_PFCl"].iloc[0])
    assert qoi["brain_mean"].iloc[0] == pytest.approx(28.5)
    assert qoi["full_file_path"].tolist() == [source["full_file_path"]]
    assert qoi["atlas"].tolist() == ["mni_yeo2011"]
    assert qoi["roi_level"].tolist() == ["parcel"]
    pd.testing.assert_frame_equal(query, original)

    assert set(labels["roi_org"]) == set(ROIS)
    assert set(labels["x"]) == {f"magnE_mean_{roi}" for roi in ROIS}
    names = labels.set_index("roi_org")
    assert names.loc["rh.Cont_PFCl", "roi"] == "Cont_PFCl"
    assert names.loc["lh.Default_PFCl", "roi"] == "Default_PFCl"
    assert names.loc["rh.Cont_PFCl", "network"] == "Cont"
    assert names.loc["lh.Default_PFCl", "network"] == "Default"
    assert set(labels["roi_name"]) == set(NAMES)
    assert set(labels["regionLongName"]) == set(NAMES)
    assert labels["atlas"].eq("mni_yeo2011").all()


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_nonfinite_values_anywhere_in_input_are_rejected(tmp_path, atlas, bad_value):
    values = np.ones((4, 2, 2))
    values[3, 0, 0] = bad_value  # Outside the atlas still must be validated.
    with pytest.raises(ValueError, match="finite"):
        extracted(tmp_path, atlas, [field_row(tmp_path, values=values)])


def test_all_zero_input_is_rejected(tmp_path, atlas):
    with pytest.raises(ValueError, match="zero|support|nonzero|positive"):
        extracted(tmp_path, atlas, [field_row(tmp_path, values=np.zeros((4, 2, 2)))])


def test_all_configurations_retained_and_explicit_filters_select_inputs(tmp_path, atlas):
    rows = [field_row(tmp_path),
            field_row(tmp_path, "subj-cat-902-001", asf="asf_10", threshold=80,
                      model_type_dir="skin_double", step="step_9")]
    # Irrelevant artifacts must not be opened, even if their paths are unavailable.
    rows.extend([dict(rows[0], full_file_path="/absent/tdcs_uq_gpc_MNI_magnJ.nii.gz"),
                 dict(rows[0], step_result="subject_volumes",
                      full_file_path="/absent/tdcs_uq_gpc_MNI_magnE_mean.nii.gz")])
    query = pd.DataFrame(rows)
    qoi, _ = extract_yeo_qoi(query, *atlas)
    assert len(qoi) == 2
    assert set(qoi["asf"]) == {"asf_5", "asf_10"}
    assert set(pd.to_numeric(qoi["threshold"])) == {80, 95}
    selected, _ = extract_yeo_qoi(query, *atlas, steps=["step_9"])
    assert selected["subject_dir"].tolist() == ["subj-cat-902-001"]
    selected, _ = extract_yeo_qoi(query, *atlas, exclude_subjects=["subj-cat-902-001"])
    assert selected["subject_dir"].tolist() == ["subj-cat-901-001"]


def test_duplicate_paths_collapse_exact_rows_and_reject_conflicting_metadata(tmp_path, atlas):
    row = field_row(tmp_path)
    qoi, _ = extracted(tmp_path, atlas, [row, row.copy()])
    assert len(qoi) == 1
    with pytest.raises(ValueError, match="[Cc]onflict|[Dd]uplicate"):
        extracted(tmp_path, atlas, [row, dict(row, threshold=80)])


def test_inventory_cannot_supply_generated_roi_statistic(tmp_path, atlas):
    row = field_row(tmp_path)
    row["roi_statistic"] = "percentile_5"
    with pytest.raises(ValueError, match="conflict.*roi_statistic"):
        extracted(tmp_path, atlas, [row])


@pytest.mark.parametrize("method,parameter_column,parameter", [
    ("trimmean", "trim_percent", 12.5), ("percentile", "percentile", 97.5),
])
def test_saving_roundtripped_qoi_recovers_nonmean_summary_metadata(
    tmp_path, atlas, method, parameter_column, parameter,
):
    import json

    tables, labels = extract_yeo_qoi_statistics(
        pd.DataFrame([field_row(tmp_path)]), *atlas, roi_methods=[method],
        **{parameter_column: parameter},
    )
    identifier, source = next(iter(tables.items()))
    qoi_path = tmp_path / "roundtripped.csv"
    source.to_csv(qoi_path, index=False)
    qoi = pd.read_csv(qoi_path)
    assert not qoi.attrs
    courses = pd.DataFrame([course()])
    clinical_tables = build_clinical_tables(
        courses, pd.DataFrame([stimulation()]), qoi, file_type="nifti",
    )
    output = tmp_path / "saved_clinical"
    output.mkdir()
    save_yeo_clinical_tables(
        clinical_tables, qoi, labels, courses, output, field_name="magnE_mean",
        provenance={"normalization_method": "none", "normalization_column": ""},
    )
    metadata = json.loads((output / "manifest.json").read_text())["roi_summary"]
    assert metadata["roi_statistic"] == identifier
    assert metadata["method"] == method
    assert metadata[parameter_column] == parameter
    assert metadata["quantile_interpolation"] == "linear"


def test_nifti_matching_fallback_missing_rows_and_course_scaling(tmp_path, atlas):
    rows = [field_row(tmp_path),
            field_row(tmp_path, "subj-cat-902-001", placement="BT"),
            field_row(tmp_path, "subj-cat-903-001", step="step_9"),
            field_row(tmp_path, "subj-cat-904-001", step="step_9")]
    qoi, _ = extracted(tmp_path, atlas, rows)
    courses = pd.DataFrame([course(f"subj-cat-{number}") for number in range(901, 905)])
    sessions = pd.DataFrame([
        stimulation(), stimulation("subj-cat-902", percent_charge=100),
        stimulation("subj-cat-903"), stimulation("subj-cat-904", session_num=1),
    ])
    tables = build_clinical_tables(
        courses, sessions, qoi, file_type="nifti",
        normalization_column="magnE_mean_brain_mean",
    )
    table = next(table for table in tables.values() if table["step"].iloc[0] == "step_0")
    indexed = table.set_index("person_id")
    assert indexed["simulation_match_status"].to_dict() == {
        "subj-cat-901": "matched", "subj-cat-902": "matched_bl_bt_fallback",
        "subj-cat-903": "missing_simulation", "subj-cat-904": "missing_session2",
    }
    for number, dose in ((901, 500), (902, 1000)):
        row = indexed.loc[f"subj-cat-{number}"]
        assert row["file_type"] == "nifti"
        assert row["magnE_mean_lh.Vis"] == pytest.approx(2.5 / 8.5)
        assert row["magnE_mean_scaled_lh.Vis"] == pytest.approx(2.5 / 8.5 * dose)
    assert indexed.loc["subj-cat-902", "electrode_placement"] == "BL"
    assert indexed.loc["subj-cat-902", "simulation_electrode_placement"] == "BT"
    assert indexed.loc[["subj-cat-903", "subj-cat-904"],
                       ["magnE_mean_lh.Vis", "magnE_mean_scaled_lh.Vis"]].isna().all(axis=None)


def test_wide_master_and_labels_are_readable_by_existing_statistics(tmp_path, atlas):
    qoi, labels = extracted(tmp_path, atlas)
    tables = build_clinical_tables(pd.DataFrame([course()]), pd.DataFrame([stimulation()]),
                                   qoi, file_type="nifti")
    master = pd.concat(tables.values(), ignore_index=True)
    selected, features = _prepare_master(master, "magnE_mean", "cgi_change", "both")
    assert set(features["raw"]) == set(features["scaled"]) == set(ROIS)
    assert len(selected) == 1
    adapted = adapt_hcp_master(master)
    assert set(adapted.features) == set(ROIS)
    assert len(adapted.configurations) == 1
    lookup_path = tmp_path / "region_labels.csv"
    labels.to_csv(lookup_path, index=False)
    lookup = load_hcp_region_labels(lookup_path)
    annotated = annotate_hcp_regions(labels[["x", "roi_org", "roi", "hemi", "roi_level"]], lookup)
    assert set(annotated["roi_name"]) == set(NAMES)


def test_python_cli_writes_fresh_wide_run_and_preserves_existing_output(tmp_path, atlas):
    rows = [field_row(tmp_path)]
    query_path = tmp_path / "query.csv"
    pd.DataFrame(rows).to_csv(query_path, index=False)
    workbook_path = tmp_path / "clinical.xlsx"
    with pd.ExcelWriter(workbook_path, engine="openpyxl") as workbook:
        pd.DataFrame([course(), course("subj-cat-999")]).drop(
            columns=["person_id", "cgi_change"],
        ).to_excel(workbook, sheet_name="Sheet1", index=False)
        pd.DataFrame([stimulation(), stimulation("subj-cat-999")]).drop(
            columns="person_id",
        ).to_excel(workbook, sheet_name="stimulus", index=False)
    destination = tmp_path / "clinical_run"
    command = [
        sys.executable, "-B", str(RUNNER), "--query-path", str(query_path),
        "--clinical-path", str(workbook_path), "--atlas-path", str(atlas[0]),
        "--lut-path", str(atlas[1]), "--results-root", str(tmp_path / "results"),
        "--output-dir", str(destination),
    ]
    environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "MPLBACKEND": "Agg",
                   "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    completed = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=60)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    master_path = destination / "magnE_mean_clinical_master.csv"
    contents = master_path.read_bytes()
    master = pd.read_csv(master_path)
    assert len(master) == 1
    assert set(adapt_hcp_master(master).features) == set(ROIS)
    for filename in ("roi_labels.csv", "region_labels.csv", "match_summary.csv",
                     "unassigned_clinical_series.csv"):
        assert (destination / filename).is_file()
    unassigned = pd.read_csv(destination / "unassigned_clinical_series.csv")
    assert unassigned["person_id"].tolist() == ["subj-cat-999"]
    # A second run cannot replace a prior scientific result.
    rerun = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=60)
    assert rerun.returncode != 0
    assert master_path.read_bytes() == contents


def test_all_roi_summaries_share_sampling_and_keep_global_mean(tmp_path, atlas):
    from networks import mni_yeo2011_prep_data as prep

    values = [1, 2, 4, 100, 5, 6, 7, 8, 0, 0, 9, 0, 1000, 0, 0, 0]
    source = field_row(tmp_path, values=values)
    query = pd.DataFrame([source])
    with patch.object(prep, "extract_region_stats", wraps=prep.extract_region_stats) as sampler:
        with patch.object(prep, "load_scalar_img", wraps=prep.load_scalar_img) as loader:
            tables, labels = extract_yeo_qoi_statistics(
                query, *atlas, roi_methods=["mean", "trimmean", "percentile"],
                trim_percent=25, percentile=95,
            )
    assert sampler.call_count == 1
    field_loads = [call for call in loader.call_args_list
                   if Path(call.args[0]) == Path(source["full_file_path"])]
    # The existing sampler plus the unchanged global-mean pass, independent of method count.
    assert len(field_loads) == 2
    assert list(tables) == ["mean", "trimmean_25", "percentile_95"]
    assert tables["mean"]["lh.Vis"].iloc[0] == pytest.approx(26.75)
    assert tables["trimmean_25"]["lh.Vis"].iloc[0] == pytest.approx(3)
    assert tables["percentile_95"]["lh.Vis"].iloc[0] == pytest.approx(85.6)
    for identifier, table in tables.items():
        assert table["brain_mean"].iloc[0] == pytest.approx(114.2)
        assert table["roi_statistic"].eq(identifier).all()
        assert table["lh.Default_PFCl"].iloc[0] == 9
        assert set(table.filter(regex=r"^(lh|rh)\.").columns) == set(ROIS)
        assert len(tables.diagnostics[identifier]) == len(labels)
    diagnostic = next(row for row in tables.diagnostics["trimmean_25"] if row["roi_org"] == "lh.Vis")
    assert diagnostic["n_voxels"] == 4
    assert diagnostic["n_voxels_retained"] == 2


@pytest.mark.parametrize("percentile,expected", [(0, 1), (100, 4)])
def test_percentile_endpoints_and_nonmean_only_api(tmp_path, atlas, percentile, expected):
    tables, _ = extract_yeo_qoi_statistics(
        pd.DataFrame([field_row(tmp_path)]), *atlas,
        roi_methods=["percentile"], percentile=percentile,
    )
    assert list(tables) == [f"percentile_{percentile}"]
    assert tables[f"percentile_{percentile}"]["lh.Vis"].iloc[0] == expected


def test_empty_roi_support_stays_missing_for_all_requested_methods(tmp_path, atlas):
    # A nonzero field outside the cortical atlas keeps the global mean valid.
    source = field_row(tmp_path, values=[0] * 12 + [100, 0, 0, 0])
    tables, _ = extract_yeo_qoi_statistics(
        pd.DataFrame([source]), *atlas, roi_methods=["mean", "trimmean", "percentile"],
    )
    for identifier, table in tables.items():
        assert table[list(ROIS)].isna().all(axis=None)
        assert table["brain_mean"].iloc[0] == 100
        assert all(row["n_voxels_retained"] == 0
                   and row["missing_reason"] == "empty_nonzero_gmwm_support"
                   for row in tables.diagnostics[identifier])


def test_multimethod_cli_writes_compatible_masters_with_normalization_and_scaling(tmp_path, atlas):
    query_path = tmp_path / "query.csv"
    pd.DataFrame([field_row(tmp_path)]).to_csv(query_path, index=False)
    workbook_path = tmp_path / "clinical.xlsx"
    with pd.ExcelWriter(workbook_path, engine="openpyxl") as workbook:
        pd.DataFrame([course()]).drop(columns=["person_id", "cgi_change"]).to_excel(
            workbook, sheet_name="Sheet1", index=False,
        )
        pd.DataFrame([stimulation()]).drop(columns="person_id").to_excel(
            workbook, sheet_name="stimulus", index=False,
        )
    destination = tmp_path / "clinical"
    command = [sys.executable, "-B", str(RUNNER), "--query-path", str(query_path),
               "--clinical-path", str(workbook_path), "--atlas-path", str(atlas[0]),
               "--lut-path", str(atlas[1]), "--results-root", str(tmp_path / "results"),
               "--output-dir", str(destination), "--roi-methods", "mean", "trimmean", "percentile",
               "--trim-percent", "25", "--normalization-column", "magnE_mean_brain_mean"]
    environment = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MPLBACKEND": "Agg"}
    completed = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=60)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    import json
    for identifier, raw_value in [("mean", 2.5), ("trimmean_25", 2.5), ("percentile_95", 3.85)]:
        output = destination if identifier == "mean" else destination / "statistics" / identifier
        master_path = output / "magnE_mean_clinical_master.csv"
        master = pd.read_csv(master_path)
        assert master["roi_statistic"].eq(identifier).all()
        assert master["magnE_mean_lh.Vis"].iloc[0] == pytest.approx(raw_value / 8.5)
        assert master["magnE_mean_scaled_lh.Vis"].iloc[0] == pytest.approx(raw_value / 8.5 * 500)
        assert master["magnE_mean_brain_mean"].iloc[0] == 8.5
        assert set(adapt_hcp_master(master).features) == set(ROIS)
        manifest = json.loads((output / "manifest.json").read_text())
        assert manifest["status"] == "complete"
        assert manifest["roi_statistic"] == identifier
        assert manifest["roi_summary"]["quantile_interpolation"] == "linear"
        assert pd.read_csv(output / "roi_summary_diagnostics.csv")["roi_statistic"].eq(identifier).all()
        assert pd.read_csv(output / "match_summary.csv")["roi_statistic"].eq(identifier).all()
        for filename in ("roi_labels.csv", "region_labels.csv", "unassigned_clinical_series.csv"):
            assert (output / filename).is_file()
    contents = {p.relative_to(destination): p.read_bytes() for p in destination.rglob("*") if p.is_file()}
    repeated = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=60)
    assert repeated.returncode != 0
    assert contents == {p.relative_to(destination): p.read_bytes() for p in destination.rglob("*") if p.is_file()}
