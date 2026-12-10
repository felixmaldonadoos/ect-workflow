"""Scientific alignment and staged-run integrity for cached HCP course models."""

from argparse import Namespace
from hashlib import sha256
from itertools import product
import json
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from series_models import hcp_workflow
from series_models.hcp_adapter import adapt_hcp_master, feature_frame, load_hcp_inputs
from simnibs_parcel_analysis.hcp_labels import (
    DEFAULT_REGION_LABELS_PATH, REGION_ALIASES, load_hcp_region_labels,
)


def clinical_master(*, all_configurations=True):
    rng = np.random.default_rng(9384)
    n = 24
    baseline = rng.uniform(4, 7, n)
    factor = rng.uniform(100, 1000, n)
    left = rng.uniform(30, 130, n)
    right = rng.uniform(60, 200, n)
    age = rng.uniform(20, 70, n)
    sex = np.tile(["F", "M"], n // 2)
    change = (
        0.25 * baseline + 0.0003 * factor + 0.008 * left - 0.000005 * left * factor
        + 0.005 * age + np.where(sex == "M", 0.6, -0.6) + rng.normal(0, 0.3, n)
    )
    base = pd.DataFrame({
        "person_id": [f"person_{index // 2:03d}" for index in range(n)],
        "series_num": np.arange(n) % 2 + 1,
        "dataset_root": ["original"] * (n // 2) + ["synthsr"] * (n // 2),
        "cgi_start": baseline, "cgi_end": baseline - change, "cgi_change": change,
        "age": age, "sex": sex, "ef_sf": factor,
        "full_file_path": [f"/recorded/mesh_{index // 2}.msh" for index in range(n)],
        "simulation_match_status": "matched", "field_name": "magnE_mean",
        "magnE_mean_lh.V1": left, "magnE_mean_rh.V1": right,
        # Deliberately unrelated scaled values catch accidental double scaling.
        "magnE_mean_scaled_lh.V1": -100000, "magnE_mean_scaled_rh.V1": -200000,
        "magnE_mean_lh.???": "excluded nonnumeric", "magnE_mean_rh.???": np.inf,
    })
    configurations = list(product(["skin_single", "skin_double"], ["step_0", "step_9"], [80, 90, 95]))
    if not all_configurations:
        configurations = configurations[:1]
    frames = []
    for index, (model, step, threshold) in enumerate(configurations):
        frame = base.assign(asf="asf_5", model_type_dir=model, step=step, threshold=threshold)
        # Every configuration changes E while the clinical/null cohort stays fixed.
        frame["magnE_mean_lh.V1"] += index * np.linspace(0.3, 2.1, n)
        frame["magnE_mean_rh.V1"] += index * np.linspace(2.3, 0.7, n)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True).sample(frac=1, random_state=420).reset_index(drop=True)


def install_inputs(tmp_path, monkeypatch, *, both=False, prepare_only=False, small=False):
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "results"))
    master = clinical_master(all_configurations=not small)
    master_path = tmp_path / "magnE_mean_clinical_master.csv"
    master.to_csv(master_path, index=False)
    pd.DataFrame({"dataset_root": ["original", "synthsr"], "total_series": [12, 12]}).to_csv(
        tmp_path / "match_summary.csv", index=False,
    )
    pd.DataFrame(columns=["person_id", "series_num", "dataset_assignment_reason"]).to_csv(
        tmp_path / "unassigned_clinical_series.csv", index=False,
    )
    # Source files remain hashed. Keep tests independent of concurrent source edits.
    monkeypatch.setattr(hcp_workflow, "_code_files", lambda: {})
    args = Namespace(
        master_path=master_path,
        field_name="magnE_mean", all_datasets=True, features=None,
        sex_effect="both" if both else "fixed", analysis_name="hcp_test",
        prepare_only=prepare_only, dry_run=False, command="prepare",
    )
    return args, master


def test_precomputed_master_loader_preserves_rows_without_clinical_or_mesh_joins(tmp_path, monkeypatch):
    from simnibs_parcel_analysis import hcp_clinical

    args, original = install_inputs(tmp_path, monkeypatch, small=True)
    excel_reader = Mock(side_effect=AssertionError("No workbook may be read"))
    clinical_join = Mock(side_effect=AssertionError("No clinical joins may be rebuilt"))
    monkeypatch.setattr(pd, "read_excel", excel_reader)
    monkeypatch.setattr(hcp_clinical, "build_clinical_tables", clinical_join)
    prepared = load_hcp_inputs(args.master_path, all_datasets=True)
    assert len(prepared.master) == len(original)
    assert len(prepared.configurations) == 1
    assert prepared.configurations[0].cohort.person_id.nunique() == 12
    actual = prepared.master.sort_values(["person_id", "series_num"])
    expected = original.sort_values(["person_id", "series_num"])
    for column in ("cgi_start", "cgi_end", "cgi_change", "ef_sf", "magnE_mean_lh.V1", "magnE_mean_rh.V1"):
        np.testing.assert_allclose(actual[column], expected[column], rtol=1e-14, atol=1e-14)
    assert actual.full_file_path.tolist() == expected.full_file_path.tolist()
    excel_reader.assert_not_called()
    clinical_join.assert_not_called()


def test_adapter_pools_only_datasets_and_preserves_raw_course_alignment():
    master = clinical_master()
    prepared = adapt_hcp_master(master, all_datasets=True)
    assert prepared.master["roi_statistic"].eq("mean").all()
    assert prepared.features == {"lh.V1": "magnE_mean_lh.V1", "rh.V1": "magnE_mean_rh.V1"}
    assert len(prepared.configurations) == 12
    assert len({item.cohort_sha256 for item in prepared.configurations}) == 1
    identities = set()
    for config in prepared.configurations:
        assert config.identity["roi_statistic"] == "mean"
        assert config.provenance["roi_statistic"] == "mean"
        assert config.identity["dataset_root"] == "all_datasets"
        assert len(config.frame) == 24
        assert config.frame.person_id.nunique() == 12
        assert set(config.frame.dataset_root) == {"original", "synthsr"}
        assert config.provenance["source_dataset_counts"] == {
            "original": {"n_series": 12, "n_people": 6},
            "synthsr": {"n_series": 12, "n_people": 6},
        }
        identities.add(tuple(config.identity[key] for key in ("model_type_dir", "step", "threshold")))
        for label, column in prepared.features.items():
            data = feature_frame(config.frame, label, column)
            np.testing.assert_array_equal(data.E, config.frame[column])
            np.testing.assert_array_equal(data.E_x_ef_sf, config.frame[column] * config.frame.ef_sf)
            np.testing.assert_allclose(data.cgi_change, data.cgi_start - data.cgi_end, rtol=0, atol=1e-12)
            np.testing.assert_array_equal(data.full_file_path, config.frame.full_file_path)
            assert not any(name.startswith("magnE_mean_") for name in data)
    assert identities == set(product(["skin_single", "skin_double"], ["step_0", "step_9"], [80, 90, 95]))


def test_adapter_selects_all_360_hcp_parcels_and_excludes_unknown_placeholders():
    master = clinical_master(all_configurations=False)
    master = master.drop(columns=[
        column for column in master
        if column.startswith(("magnE_mean_lh.", "magnE_mean_rh.",
                              "magnE_mean_scaled_lh.", "magnE_mean_scaled_rh."))
        and not column.endswith(".???")
    ]).assign(roi_level="parcel")
    labels = load_hcp_region_labels(DEFAULT_REGION_LABELS_PATH)
    original_codes = {canonical: original for original, canonical in REGION_ALIASES.items()}
    roi_ids = [f"{'lh' if side == 'L' else 'rh'}.{original_codes.get(code, code)}"
               for code, side in labels.labels]
    features = {roi: f"magnE_mean_{roi}" for roi in roi_ids}
    values = pd.DataFrame({column: np.linspace(1, 2, len(master)) + number
                           for number, column in enumerate(features.values())}, index=master.index)
    master = pd.concat([master, values], axis=1)

    prepared = adapt_hcp_master(master, all_datasets=True)

    assert len(prepared.features) == 360
    assert sum(roi.startswith("lh.") for roi in prepared.features) == 180
    assert sum(roi.startswith("rh.") for roi in prepared.features) == 180
    assert prepared.features == features
    assert {"lh.V1", "rh.V1", "lh.7PL", "rh.7PL"}.issubset(prepared.features)
    assert not {"lh.???", "rh.???"}.intersection(prepared.features)
    assert not any("cortex_" in roi for roi in prepared.features)
    assert len(prepared.configurations) == 1


def test_normalized_master_keeps_brain_metadata_and_scales_each_feature_once():
    master = clinical_master(all_configurations=False)
    master["magnE_mean_brain_mean"] = np.linspace(40, 80, len(master))
    master["normalization_method"] = "divide"
    master["normalization_column"] = "magnE_mean_brain_mean"
    for parcel in ("lh.V1", "rh.V1"):
        column = f"magnE_mean_{parcel}"
        master[column] = master[column] / master["magnE_mean_brain_mean"]
    original = master.copy(deep=True)

    prepared = adapt_hcp_master(master, all_datasets=True)

    assert prepared.features == {"lh.V1": "magnE_mean_lh.V1", "rh.V1": "magnE_mean_rh.V1"}
    assert len(prepared.configurations) == 1
    config = prepared.configurations[0]
    for label, column in prepared.features.items():
        data = feature_frame(config.frame, label, column)
        np.testing.assert_array_equal(data.E, config.frame[column])
        np.testing.assert_array_equal(data.E_x_ef_sf, config.frame[column] * config.frame.ef_sf)
        np.testing.assert_array_equal(data.magnE_mean_brain_mean, config.frame.magnE_mean_brain_mean)
        assert data.normalization_method.eq("divide").all()
        assert data.normalization_column.eq("magnE_mean_brain_mean").all()
        assert not any(name.startswith(("magnE_mean_lh.", "magnE_mean_rh.",
                                        "magnE_mean_scaled_lh.", "magnE_mean_scaled_rh."))
                       for name in data)
    pd.testing.assert_frame_equal(master, original)


def test_adapter_rejects_ambiguous_courses_inconsistent_covariates_and_missing_values():
    master = clinical_master()
    with pytest.raises(ValueError, match="Duplicate treatment series"):
        adapt_hcp_master(pd.concat([master, master.iloc[[0]]]), all_datasets=True)
    for column in ("cgi_start", "ef_sf", "age"):
        invalid = master.copy()
        invalid.loc[0, column] = np.nan
        with pytest.raises(ValueError, match="nonfinite"):
            adapt_hcp_master(invalid, all_datasets=True)
    invalid = master.copy()
    invalid.loc[0, "cgi_change"] *= -1
    with pytest.raises(ValueError, match="Inconsistent.*outcomes|cgi_change must equal"):
        adapt_hcp_master(invalid, all_datasets=True)
    invalid = master.copy()
    invalid.loc[0, ["cgi_start", "cgi_end"]] += 1
    with pytest.raises(ValueError, match="Conflicting repeated series.*cgi_start"):
        adapt_hcp_master(invalid, all_datasets=True)
    invalid = master.copy()
    invalid.loc[0, "ef_sf"] += 1
    with pytest.raises(ValueError, match="Conflicting repeated series.*ef_sf"):
        adapt_hcp_master(invalid, all_datasets=True)
    invalid = master.copy()
    invalid.loc[0, "magnE_mean_lh.V1"] = -1
    with pytest.raises(ValueError, match="finite and nonnegative"):
        adapt_hcp_master(invalid, all_datasets=True)
    with pytest.raises(ValueError, match="absent"):
        adapt_hcp_master(master, all_datasets=True, features=["lh.???"])


def test_prepare_only_both_modes_plans_exact_counts_and_never_fits(tmp_path, monkeypatch):
    args, _ = install_inputs(tmp_path, monkeypatch, both=True, prepare_only=True)
    null_fitter, feature_fitter = Mock(), Mock()
    monkeypatch.setattr(hcp_workflow, "fit_null", null_fitter)
    monkeypatch.setattr(hcp_workflow, "fit_feature", feature_fitter)
    preview = hcp_workflow.preview_plan(args)
    root = hcp_workflow.run_root(args.analysis_name)
    assert not root.exists()
    assert preview["planned_feature_fits"] == 12 * 2 * 2
    assert preview["planned_null_fits"] == 2
    manifest = hcp_workflow.prepare_run(args)
    assert len(manifest["tasks"]) == 24
    assert len({task["cohort_id"] for task in manifest["tasks"]}) == 1
    assert manifest["design_failures"] == 0
    statuses = pd.read_csv(root / "design_status.csv")
    assert len(statuses) == 48
    assert statuses.status.eq("prepared").all()
    assert set(statuses.sex_effect_choice) == {"fixed", "random"}
    assert manifest["patient_random_effect"] is False
    assert manifest["courses_assumed_independent"] is True
    for config in manifest["configurations"]:
        assert sha256((root / config["path"]).read_bytes()).hexdigest() == config["sha256"]
    assert manifest["inputs"]["master_path"]["sha256"] == sha256(args.master_path.read_bytes()).hexdigest()
    null_fitter.assert_not_called()
    feature_fitter.assert_not_called()
    with pytest.raises(FileExistsError, match="fresh"):
        hcp_workflow.prepare_run(args)
    with pytest.raises(ValueError, match="Preparation-only"):
        hcp_workflow.fit_task(args.analysis_name, 0)


def test_fixed_sex_stages_share_one_null_and_keep_every_configuration(tmp_path, monkeypatch):
    from series_models import hcp_aic

    args, master = install_inputs(tmp_path, monkeypatch)
    master.assign(roi_statistic="trimmean_5").to_csv(args.master_path, index=False)
    # Plot rendering is covered by the dedicated AIC tests; keep this focused on inference.
    monkeypatch.setattr(hcp_aic, "save_hcp_aic_plots", lambda *args, **kwargs: [])
    manifest = hcp_workflow.prepare_run(args)
    root = hcp_workflow.run_root(args.analysis_name)
    assert manifest["planned_null_fits"] == 1
    assert manifest["roi_statistic"] == "trimmean_5"
    assert all(entry["roi_statistic"] == "trimmean_5" for entry in manifest["configurations"])
    with pytest.raises(FileNotFoundError):
        hcp_workflow.finalize_run(args.analysis_name)
    assert not (root / "aic").exists()
    for task in manifest["tasks"]:
        receipt = hcp_workflow.fit_task(args.analysis_name, task["task_id"])
        assert receipt["attempted"] == receipt["valid_wald"] == 2
    with pytest.raises(FileExistsError):
        hcp_workflow.fit_task(args.analysis_name, 0)
    summary = hcp_workflow.finalize_run(args.analysis_name)
    assert summary["attempted_feature_fits"] == 24
    assert summary["roi_statistic"] == "trimmean_5"
    assert summary["null_fits"] == 1
    assert summary["n_configurations"] == 12
    assert summary["sex_effects"]["fixed"]["valid_wald"] == 24
    results = pd.read_csv(root / "fit_status.csv")
    assert len(results) == 24
    assert results.n_observations.eq(24).all()
    assert results.n_people.eq(12).all()
    assert results.patient_random_effect.eq(False).all()
    assert results.dataset_root.eq("all_datasets").all()
    assert results.roi_statistic.eq("trimmean_5").all()
    assert pd.read_csv(root / "coefficients.csv").roi_statistic.eq("trimmean_5").all()
    assert pd.read_csv(root / "null_results.csv").roi_statistic.eq("trimmean_5").all()
    assert results.groupby("configuration_id").feature_id.nunique().eq(2).all()
    assert results.source_dataset_roots.map(json.loads).map(set).map(lambda item: item == {"original", "synthsr"}).all()
    aic = pd.read_csv(root / "aic/comparisons.csv")
    assert len(aic) == 12 * (2 + 1)
    assert aic.roi_statistic.eq("trimmean_5").all()
    assert aic.is_null.sum() == 12
    assert aic.loc[aic.is_null, "log_likelihood"].nunique() == 1
    assert aic.loc[aic.is_null, "aic"].nunique() == 1
    assert aic.aic_eligible.all()
    for _, group in aic.groupby(["model_type_dir", "step", "threshold"]):
        assert len(group) == 3
        np.testing.assert_allclose(group.aic_weight.sum(), 1)
        null_aic = group.loc[group.is_null, "aic"].iloc[0]
        np.testing.assert_allclose(group.delta_aic_vs_null, group.aic - null_aic)
    with pytest.raises(FileExistsError, match="already finalized"):
        hcp_workflow.finalize_run(args.analysis_name)


@pytest.mark.parametrize("changed", ["source", "configuration"])
def test_fits_reject_changed_prepared_inputs_before_creating_results(tmp_path, monkeypatch, changed):
    args, _ = install_inputs(tmp_path, monkeypatch, small=True)
    manifest = hcp_workflow.prepare_run(args)
    root = hcp_workflow.run_root(args.analysis_name)
    if changed == "source":
        args.master_path.write_text("changed clinical master source\n")
    else:
        path = root / manifest["configurations"][0]["path"]
        data = pd.read_csv(path)
        data.loc[0, "magnE_mean_lh.V1"] += 1
        data.to_csv(path, index=False)
    with pytest.raises(ValueError, match="changed"):
        hcp_workflow.fit_task(args.analysis_name, 0)
    assert not (root / "fits").exists()


def test_finalization_rejects_modified_fit_artifacts(tmp_path, monkeypatch):
    args, _ = install_inputs(tmp_path, monkeypatch, small=True)
    hcp_workflow.prepare_run(args)
    hcp_workflow.fit_task(args.analysis_name, 0)
    root = hcp_workflow.run_root(args.analysis_name)
    path = next((root / "fits").rglob("fit_status.csv"))
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="Fit artifacts changed"):
        hcp_workflow.finalize_run(args.analysis_name)
    assert not (root / "summary.json").exists()


def test_changed_null_likelihood_is_rejected_before_fit_or_finalization(tmp_path, monkeypatch):
    args, _ = install_inputs(tmp_path, monkeypatch, small=True)
    manifest = hcp_workflow.prepare_run(args)
    root = hcp_workflow.run_root(args.analysis_name)
    path = next((root / "null").rglob("status.json"))
    assert str(path.relative_to(root)) in manifest["null_artifacts_sha256"]
    status = json.loads(path.read_text())
    # Internally consistent likelihood/AIC edits must still fail the artifact check.
    status["log_likelihood"] -= 0.5
    status["aic"] += 1
    status["bic"] += 1
    path.write_text(json.dumps(status))
    with pytest.raises(ValueError, match="Prepared null-model artifact changed"):
        hcp_workflow.fit_task(args.analysis_name, 0)
    with pytest.raises(ValueError, match="Prepared null-model artifact changed"):
        hcp_workflow.finalize_run(args.analysis_name)
    assert not (root / "fits").exists()
    assert not (root / "summary.json").exists()


def test_lmm_rejects_mixed_statistics_before_duplicate_course_validation(tmp_path, monkeypatch):
    args, master = install_inputs(tmp_path, monkeypatch, small=True)
    combined = pd.concat([
        master.assign(roi_statistic="mean"),
        master.assign(roi_statistic="trimmean_5"),
    ], ignore_index=True)
    combined.to_csv(args.master_path, index=False)
    with pytest.raises(ValueError, match="roi_statistic.*mixed|mixed.*ROI statistics"):
        hcp_workflow.prepare_run(args)
    assert not hcp_workflow.run_root(args.analysis_name).exists()
