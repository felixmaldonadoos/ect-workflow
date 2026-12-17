"""Scientific alignment and staged-run integrity for cached HCP course models."""

from argparse import Namespace
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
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


def test_global_field_normalization_preserves_alignment_source_values_and_cohort_identity():
    master = clinical_master()
    master["magnE_mean_brain_mean"] = np.linspace(20, 100, len(master))
    original = master.copy(deep=True)
    raw = adapt_hcp_master(master, all_datasets=True)
    normalized = adapt_hcp_master(
        master, all_datasets=True, global_field_normalization="normalized", features=["lh.V1"],
    )
    assert normalized.master.normed_global_field.eq(True).all()
    assert normalized.master.normalization_method.eq("divide").all()
    assert normalized.master.normalization_column.eq("magnE_mean_brain_mean").all()
    assert normalized.master.source_normalization_method.eq("none").all()
    np.testing.assert_array_equal(normalized.master["magnE_mean_rh.V1"], master["magnE_mean_rh.V1"])
    np.testing.assert_array_equal(normalized.master["magnE_mean_scaled_lh.V1"], master["magnE_mean_scaled_lh.V1"])
    for before, after in zip(raw.configurations, normalized.configurations):
        assert before.cohort_sha256 == after.cohort_sha256
        assert bool(after.identity["normed_global_field"]) is True
        assert after.identity["normalization_column"] == "magnE_mean_brain_mean"
        expected = before.frame["magnE_mean_lh.V1"] / before.frame.magnE_mean_brain_mean
        data = feature_frame(after.frame, "lh.V1", "magnE_mean_lh.V1")
        np.testing.assert_allclose(data.E, expected)
        np.testing.assert_allclose(data.E_x_ef_sf, expected * before.frame.ef_sf)
        np.testing.assert_array_equal(data.full_file_path, before.frame.full_file_path)
    pd.testing.assert_frame_equal(master, original)


def test_explicit_normalization_reuses_matching_pre_normalized_master_and_rejects_raw():
    master = clinical_master(all_configurations=False)
    master["magnE_mean_brain_mean"] = np.linspace(20, 100, len(master))
    master["normalization_method"] = "divide"
    master["normalization_column"] = "magnE_mean_brain_mean"
    for column in ("magnE_mean_lh.V1", "magnE_mean_rh.V1"):
        master[column] /= master.magnE_mean_brain_mean
    prepared = adapt_hcp_master(master, all_datasets=True, global_field_normalization="normalized")
    for column in prepared.features.values():
        np.testing.assert_array_equal(prepared.master[column], master[column])
    with pytest.raises(ValueError, match="raw|normalized"):
        adapt_hcp_master(master, all_datasets=True, global_field_normalization="raw")


def test_mixed_source_normalization_is_rejected_before_duplicate_course_checks():
    master = clinical_master(all_configurations=False)
    master["normalization_method"] = "none"
    duplicate = master.iloc[[0]].assign(normalization_method="divide", normalization_column="magnE_mean_brain_mean")
    with pytest.raises(ValueError, match="consistent source normalization"):
        adapt_hcp_master(pd.concat([master, duplicate], ignore_index=True), all_datasets=True)


@pytest.mark.parametrize("link", ["identity", "log"])
def test_normalization_is_frozen_once_and_exported_for_both_model_backends(tmp_path, monkeypatch, link):
    from series_models import hcp_adapter, hcp_aic

    # Log-backend numerics have dedicated tests. Its preparation verifies the
    # same frozen predictor path without repeating adaptive-quadrature fits.
    args, master = install_inputs(tmp_path, monkeypatch, both=True, small=True, prepare_only=link == "log")
    master["magnE_mean_brain_mean"] = np.linspace(40, 80, len(master))
    master.to_csv(args.master_path, index=False)
    source_contents = args.master_path.read_bytes()
    args.global_field_normalization = "normalized"
    args.link_function = link
    monkeypatch.setattr(hcp_aic, "save_hcp_aic_plots", lambda *args, **kwargs: [])
    manifest = hcp_workflow.prepare_run(args)
    assert manifest["normed_global_field"] is True
    assert manifest["global_field_normalization"] == "normalized"
    root = hcp_workflow.run_root(args.analysis_name)
    for entry in manifest["configurations"]:
        frozen = hcp_workflow._read_config(root, entry, manifest["cohort_options"])
        source = master.sort_values(["person_id", "series_num"]).reset_index(drop=True)
        np.testing.assert_allclose(frozen["magnE_mean_lh.V1"], source["magnE_mean_lh.V1"] / source.magnE_mean_brain_mean)
    if args.prepare_only:
        designs = pd.read_csv(root / "design_status.csv")
        assert set(designs.sex_effect_choice) == {"fixed", "random"}
        assert designs.normed_global_field.eq(True).all()
        assert args.master_path.read_bytes() == source_contents
        return
    monkeypatch.setattr(hcp_adapter, "normalize_global_field", Mock(side_effect=AssertionError("Normalization must happen only during preparation")))
    for task in manifest["tasks"]:
        hcp_workflow.fit_task(args.analysis_name, task["task_id"])
    summary = hcp_workflow.finalize_run(args.analysis_name)
    assert summary["normed_global_field"] is True
    for filename in ("design_status.csv", "fit_status.csv", "coefficients.csv", "null_results.csv", "aic/comparisons.csv"):
        table = pd.read_csv(root / filename)
        assert table.normed_global_field.eq(True).all(), filename
        assert table.normalization_column.eq("magnE_mean_brain_mean").all(), filename
    assert args.master_path.read_bytes() == source_contents


def test_changed_normalization_policy_is_rejected_before_fitting(tmp_path, monkeypatch):
    args, master = install_inputs(tmp_path, monkeypatch, small=True)
    master["magnE_mean_brain_mean"] = np.linspace(40, 80, len(master))
    master.to_csv(args.master_path, index=False)
    args.global_field_normalization = "normalized"
    hcp_workflow.prepare_run(args)
    root = hcp_workflow.run_root(args.analysis_name)
    manifest = json.loads((root / "run.json").read_text())
    manifest["global_field_normalization"] = "raw"
    (root / "run.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="normalization"):
        hcp_workflow.fit_task(args.analysis_name, 0)
    assert not (root / "fits").exists()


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


def test_links_share_data_identity_but_have_distinct_frozen_models(tmp_path, monkeypatch):
    args, _ = install_inputs(tmp_path, monkeypatch, both=True, prepare_only=True, small=True)
    identity = hcp_workflow.preview_plan(args)
    args.analysis_name = "hcp_test_log"
    args.link_function = "log"
    args.atlas = "hcp_parcel"
    logarithmic = hcp_workflow.prepare_run(args)
    assert identity["inputs"] == logarithmic["inputs"]
    assert identity["cohort_options"] == logarithmic["cohort_options"]
    assert [c["cohort_sha256"] for c in identity["configurations"]] == [
        c["cohort_sha256"] for c in logarithmic["configurations"]]
    assert logarithmic["link_function"] == "log"
    assert logarithmic["atlas"] == "hcp_parcel"
    for mode in ("fixed", "random"):
        assert logarithmic["models"][mode]["full"]["model_id"] != identity["models"][mode]["full"]["model_id"]
        assert logarithmic["fit_settings"][mode]["link_function"] == "log"
        assert logarithmic["fit_settings"][mode]["optimizer"] == "lbfgsb"
        for key in hcp_workflow.MODEL_FIELDS:
            assert logarithmic["fit_settings"][mode][key] == logarithmic["models"][mode]["full"][key]
        restored = hcp_workflow._settings(mode, manifest=logarithmic)
        assert restored.link_function == "log" and restored.optimizer == "lbfgsb"
        assert logarithmic["models"][mode]["full"]["fixed_formula"] == identity["models"][mode]["full"]["fixed_formula"]
    assert all(task["link_function"] == "log" for task in logarithmic["tasks"])
    for path in hcp_workflow.run_root(args.analysis_name).glob("null/*/*/status.json"):
        status = json.loads(path.read_text())
        assert status["link_function"] == "log"
        assert status["coefficient_scale"] == "log_mean_cgi_change"
        assert status["atlas"] == "hcp_parcel"


def test_frozen_settings_validate_descriptors_and_accept_legacy_identity():
    from dataclasses import asdict
    from series_models.fitting import FitSettings

    legacy = {"fit_settings": {"fixed": asdict(FitSettings(sex_effect="fixed"))}}
    assert hcp_workflow._settings("fixed", manifest=legacy).link_function == "identity"
    saved = hcp_workflow._saved_settings("fixed", hcp_workflow._formula_options(Namespace()),
                                         {"link_function": "log"})
    manifest = {"link_function": "log", "fit_settings": {"fixed": saved}}
    assert hcp_workflow._settings("fixed", manifest=manifest).optimizer == "lbfgsb"
    saved["distribution_family"] = "gamma"
    with pytest.raises(ValueError, match="Frozen fit settings.*distribution_family"):
        hcp_workflow._settings("fixed", manifest=manifest)


def test_unknown_link_fails_before_creating_outputs(tmp_path, monkeypatch):
    args, _ = install_inputs(tmp_path, monkeypatch, small=True)
    args.link_function = "logit"
    with pytest.raises(ValueError, match="link_function"):
        hcp_workflow.prepare_run(args)
    assert not hcp_workflow.run_root(args.analysis_name).exists()


def test_null_warm_start_embeds_terms_without_requiring_wald_inference():
    from series_models.model_spec import get_model_spec

    data = clinical_master(all_configurations=False).assign(E=np.linspace(10, 30, 24))
    options = hcp_workflow._formula_options(Namespace())
    model_options = {"link_function": "log"}
    spec = get_model_spec("random", null=True, model_variant="baseline_dose", data=data, **options, **model_options)
    estimates = list(np.linspace(.1, .4, len(spec["fixed_terms"])))
    status = {"status": "failed", "converged": True, "likelihood_valid": True,
              "fixed_terms": json.dumps(spec["fixed_terms"]), "point_coefficients": json.dumps(estimates),
              "residual_variance": .2, "sex_variance": 0.0}
    initial = hcp_workflow._null_initial(status, data, "random", options, model_options)
    mapping = dict(zip(initial["fixed_terms"], initial["beta"]))
    assert all(mapping[term] == value for term, value in zip(spec["fixed_terms"], estimates))
    assert mapping["E"] == mapping["E:ef_sf"] == 0
    assert initial["sex_variance"] == 0.0


def test_small_log_run_exports_consistent_model_metadata(tmp_path, monkeypatch):
    args, _ = install_inputs(tmp_path, monkeypatch, small=True)
    args.link_function = "log"
    args.atlas = "hcp_parcel"
    args.features = ["lh.V1"]
    manifest = hcp_workflow.prepare_run(args)
    root = hcp_workflow.run_root(args.analysis_name)
    receipt = hcp_workflow.fit_task(args.analysis_name, 0)
    summary = hcp_workflow.finalize_run(args.analysis_name)
    assert receipt["link_function"] == summary["link_function"] == "log"
    assert summary["sex_effects"]["fixed"]["coefficient_scale"] == "log_mean_cgi_change"
    tables = [pd.read_csv(root / path, dtype={"backend_version": str}) for path in (
        "fit_status.csv", "coefficients.csv", "null_results.csv", "aic/comparisons.csv")]
    for table in tables:
        assert table.link_function.eq("log").all()
        assert table.distribution_family.eq("gaussian").all()
        assert table.backend_version.eq("2").all()
    assert tables[0].converged.all()
    assert tables[3].aic_eligible.all()
    assert tables[0].atlas.eq("hcp_parcel").all()
    assert manifest["fit_settings"]["fixed"]["link_function"] == "log"


def test_all_failed_features_keep_headered_coefficients_and_report_visibility(tmp_path, monkeypatch):
    from simnibs_parcel_analysis.analysis_report import build_report

    args, master = install_inputs(tmp_path, monkeypatch, small=True)
    args.atlas = "hcp_parcel"
    # Both E columns duplicate the intercept, so every feature design fails.
    master[["magnE_mean_lh.V1", "magnE_mean_rh.V1"]] = 1.0
    master.to_csv(args.master_path, index=False)
    hcp_workflow.prepare_run(args)
    root = hcp_workflow.run_root(args.analysis_name)
    receipt = hcp_workflow.fit_task(args.analysis_name, 0)
    summary = hcp_workflow.finalize_run(args.analysis_name)
    assert receipt["failed_wald"] == summary["sex_effects"]["fixed"]["failed_wald"] == 2
    for path in [*root.glob("fits/*/*/coefficients.csv"), root / "coefficients.csv"]:
        coefficients = pd.read_csv(path)
        assert coefficients.empty
        assert {"term", "estimate", "configuration_id", "sex_effect_choice", "feature_id", "model_id",
                *hcp_workflow.MODEL_FIELDS}.issubset(coefficients.columns)
    report = build_report(None, root, tmp_path / "failed_report")
    assert report["counts"]["lmm_fit_rows"] == 2
    assert report["counts"]["lmm_coefficient_rows"] == 0
    assert any("lack valid coefficient inference" in warning for warning in report["warnings"])
    assert (tmp_path / "failed_report/index.html").is_file()


@pytest.mark.parametrize("conflict", ["full", "null"])
def test_random_sex_conflict_aborts_preparation_even_when_fixed_mode_is_valid(tmp_path, monkeypatch, conflict):
    from series_models.model_spec import RandomSexDesignConflict

    args, _ = install_inputs(tmp_path, monkeypatch, both=True, small=True)
    args.fixed_formula = "cgi_change ~ E + age + C(sex)"
    args.fixed_null_formula = "cgi_change ~ age + C(sex)"
    args.random_formula = "cgi_change ~ E + age" + (" + C(sex)" if conflict == "full" else "")
    args.random_null_formula = "cgi_change ~ age" + (" + C(sex)" if conflict == "null" else "")
    with pytest.raises(RandomSexDesignConflict, match="fully spanned"):
        hcp_workflow.prepare_run(args)
    assert not hcp_workflow.run_root(args.analysis_name).exists()


def test_per_sex_formulas_share_union_cohort_through_null_fit_aic_and_finalization(tmp_path, monkeypatch):
    args, master = install_inputs(tmp_path, monkeypatch, both=True, small=True)
    rng = np.random.default_rng(427)
    master["site"] = ["north", "north", "south", "south"] * 6
    master["pulse_width_ms"] = rng.uniform(.2, 1., len(master))
    master.to_csv(args.master_path, index=False)
    original = args.master_path.read_bytes()
    args.features = ["lh.V1"]
    args.fixed_formula = "cgi_change ~ cgi_start + E + age + C(sex) + C(site)"
    args.fixed_null_formula = "cgi_change ~ cgi_start + age + C(sex) + C(site)"
    args.random_formula = "cgi_change ~ E + age + ef_sf + pulse_width_ms"
    args.random_null_formula = "cgi_change ~ age + ef_sf + pulse_width_ms"
    manifest = hcp_workflow.prepare_run(args)
    root = hcp_workflow.run_root(args.analysis_name)
    assert manifest["cohort_options"]["include_baseline"] is True
    assert set(manifest["cohort_options"]["extra_columns"]) == {"site", "pulse_width_ms"}
    assert manifest["formula_options_by_sex"]["fixed"]["include_baseline"] is True
    assert manifest["formula_options_by_sex"]["random"]["include_baseline"] is False
    expected_hash = manifest["configurations"][0]["cohort_sha256"]
    for mode in ("fixed", "random"):
        null_input = pd.read_csv(next((root / "null" / mode).glob("*/model_input.csv")))
        assert {"cgi_start", "site", "pulse_width_ms"}.issubset(null_input.columns)
    for task in manifest["tasks"]:
        hcp_workflow.fit_task(args.analysis_name, task["task_id"])
    hcp_workflow.finalize_run(args.analysis_name)
    statuses = pd.read_csv(root / "fit_status.csv")
    comparisons = pd.read_csv(root / "aic/comparisons.csv")
    assert statuses.cohort_sha256.eq(expected_hash).all()
    assert comparisons.cohort_sha256.eq(expected_hash).all()
    random = statuses.loc[statuses.sex_effect_choice.eq("random")].iloc[0]
    assert "cgi_start" not in json.loads(random.fixed_terms)
    assert "site" not in json.loads(random.fixed_terms)
    assert "pulse_width_ms" in json.loads(random.fixed_terms)
    assert args.master_path.read_bytes() == original


def test_legacy_manifest_without_per_sex_options_still_loads(tmp_path, monkeypatch):
    args, _ = install_inputs(tmp_path, monkeypatch, small=True)
    hcp_workflow.prepare_run(args)
    root = hcp_workflow.run_root(args.analysis_name)
    path = root / "run.json"
    manifest = json.loads(path.read_text())
    manifest.pop("formula_options_by_sex")
    path.write_text(json.dumps(manifest))
    assert hcp_workflow._load_run(args.analysis_name)[1]["formula_options"] == manifest["formula_options"]


def test_model_comparison_is_separate_from_model_and_cohort_identity(tmp_path, monkeypatch):
    args, _ = install_inputs(tmp_path, monkeypatch, both=True, prepare_only=True, small=True)
    default = hcp_workflow.preview_plan(args)
    args.model_comparison = "auto"
    compared = hcp_workflow.prepare_run(args)
    assert default["comparison_settings"] == {"method": "none"}
    assert compared["comparison_settings"] == {"method": "auto"}
    assert default["models"] == compared["models"]
    assert default["fit_settings"] == compared["fit_settings"]
    assert default["cohort_options"] == compared["cohort_options"]
    assert default["configurations"][0]["cohort_sha256"] == compared["configurations"][0]["cohort_sha256"]
    assert not list(hcp_workflow.run_root(args.analysis_name).rglob("model_comparisons.csv"))
    legacy = dict(default)
    legacy.pop("comparison_settings")
    assert hcp_workflow._comparison_settings(manifest=legacy) == {"method": "none"}


@pytest.mark.parametrize("link", ["identity", "log"])
def test_comparison_sidecars_preserve_all_sex_and_link_models(tmp_path, monkeypatch, link):
    args, _ = install_inputs(tmp_path, monkeypatch, both=True, small=True)
    args.features = ["lh.V1"]
    args.link_function = link
    args.model_comparison = "auto"
    manifest = hcp_workflow.prepare_run(args)
    root = hcp_workflow.run_root(args.analysis_name)
    for task in manifest["tasks"]:
        receipt = hcp_workflow.fit_task(args.analysis_name, task["task_id"])
        assert receipt["comparison_rows"] == 1
        assert "model_comparisons.csv" in receipt["artifacts_sha256"]
    summary = hcp_workflow.finalize_run(args.analysis_name)
    compared = pd.read_csv(root / "model_comparisons.csv")
    statuses = pd.read_csv(root / "fit_status.csv")
    assert len(compared) == len(statuses) == 2
    assert set(compared.sex_effect_choice) == {"fixed", "random"}
    assert compared.comparison_requested_method.eq("auto").all()
    assert compared.comparison_full_model_id.eq(compared.model_id).all()
    assert compared.cohort_sha256.eq(manifest["configurations"][0]["cohort_sha256"]).all()
    assert summary["model_comparisons"]["attempted"] == 2
    assert summary["model_comparisons"]["available"] == (1 if link == "identity" else 0)
    if link == "identity":
        fixed = compared.loc[compared.sex_effect_choice.eq("fixed")].iloc[0]
        assert fixed.comparison_status == "ok" and fixed.comparison_method == "partial_f"
        assert fixed.comparison_f_df_num == 2
        assert 0 <= fixed.comparison_f_p_value <= 1
        assert fixed.comparison_cohens_f_squared == pytest.approx(
            fixed.comparison_f_statistic * fixed.comparison_f_df_num / fixed.comparison_f_df_den)
    unavailable = compared.loc[compared.sex_effect_choice.eq("random")] if link == "identity" else compared
    assert unavailable.comparison_status.eq("unavailable").all()
    assert unavailable.comparison_cohens_f_squared.isna().all()
    assert (root / "aic/comparisons.csv").is_file()


def test_nonnested_comparison_saves_both_j_directions(tmp_path, monkeypatch):
    args, _ = install_inputs(tmp_path, monkeypatch, small=True)
    args.features = ["lh.V1"]
    args.model_comparison = "auto"
    args.formula = "cgi_change ~ E + age + C(sex)"
    args.null_formula = "cgi_change ~ ef_sf + age + C(sex)"
    hcp_workflow.prepare_run(args)
    hcp_workflow.fit_task(args.analysis_name, 0)
    summary = hcp_workflow.finalize_run(args.analysis_name)
    row = pd.read_csv(hcp_workflow.run_root(args.analysis_name) / "model_comparisons.csv").iloc[0]
    assert row.comparison_status == "ok" and row.comparison_method == "davidson_mackinnon_j"
    assert row.comparison_relation == "nonnested"
    assert row.comparison_j_full_into_null_status == row.comparison_j_null_into_full_status == "ok"
    assert 0 <= row.comparison_j_full_into_null_p_value <= 1
    assert 0 <= row.comparison_j_null_into_full_p_value <= 1
    assert pd.isna(row.comparison_cohens_f_squared)
    assert summary["model_comparisons"]["method_counts"] == {"davidson_mackinnon_j": 1}


def test_failed_fits_keep_comparison_rows_and_original_fit_errors(tmp_path, monkeypatch):
    args, master = install_inputs(tmp_path, monkeypatch, small=True)
    args.model_comparison = "auto"
    master[["magnE_mean_lh.V1", "magnE_mean_rh.V1"]] = 1.
    master.to_csv(args.master_path, index=False)
    hcp_workflow.prepare_run(args)
    hcp_workflow.fit_task(args.analysis_name, 0)
    summary = hcp_workflow.finalize_run(args.analysis_name)
    root = hcp_workflow.run_root(args.analysis_name)
    statuses = pd.read_csv(root / "fit_status.csv")
    compared = pd.read_csv(root / "model_comparisons.csv")
    assert statuses.status.eq("failed").all()
    assert statuses.error.str.contains("Rank-deficient").all()
    assert len(compared) == 2
    assert compared.comparison_status.isin(["unavailable", "failed"]).all()
    assert compared.comparison_cohens_f_squared.isna().all()
    assert summary["model_comparisons"]["available"] == 0


@pytest.mark.parametrize("tamper", ["hash", "pair", "cohort"])
def test_comparison_artifact_tampering_is_rejected_before_final_outputs(tmp_path, monkeypatch, tamper):
    args, _ = install_inputs(tmp_path, monkeypatch, small=True)
    args.features = ["lh.V1"]
    args.model_comparison = "auto"
    hcp_workflow.prepare_run(args)
    hcp_workflow.fit_task(args.analysis_name, 0)
    root = hcp_workflow.run_root(args.analysis_name)
    path = next(root.glob("fits/*/*/model_comparisons.csv"))
    if tamper == "hash":
        path.write_text(path.read_text() + "\n")
        expected = "Fit artifacts changed"
    else:
        table = pd.read_csv(path, dtype={name: str for name in hcp_workflow.MODEL_FIELDS})
        table.loc[0, "comparison_null_model_id" if tamper == "pair" else "cohort_sha256"] = "wrong_identity"
        table.to_csv(path, index=False)
        receipt_path = path.parent / "complete.json"
        receipt = json.loads(receipt_path.read_text())
        receipt["artifacts_sha256"][path.name] = sha256(path.read_bytes()).hexdigest()
        receipt_path.write_text(json.dumps(receipt))
        expected = "full/null or cohort identity mismatch"
    with pytest.raises(ValueError, match=expected):
        hcp_workflow.finalize_run(args.analysis_name)
    assert not (root / "summary.json").exists()
    assert not (root / "model_comparisons.csv").exists()


def test_frozen_comparison_module_integrity_is_checked_before_fitting(tmp_path, monkeypatch):
    args, _ = install_inputs(tmp_path, monkeypatch, small=True)
    args.model_comparison = "auto"
    source = Path(hcp_workflow.__file__).with_name("model_comparison.py").resolve()
    monkeypatch.setattr(hcp_workflow, "_code_files", lambda: {str(source): sha256(source.read_bytes()).hexdigest()})
    manifest = hcp_workflow.prepare_run(args)
    runtime = next(Path(name) for name in manifest["code_sha256"] if name.endswith("/model_comparison.py"))
    assert runtime.read_bytes() == source.read_bytes()
    runtime.write_text(runtime.read_text() + "\n# changed after preparation\n")
    with pytest.raises(ValueError, match="Analysis code changed after preparation"):
        hcp_workflow.fit_task(args.analysis_name, 0)
    assert not (hcp_workflow.run_root(args.analysis_name) / "fits").exists()


def test_changed_comparison_policy_is_rejected_without_changing_fit_identity(tmp_path, monkeypatch):
    args, _ = install_inputs(tmp_path, monkeypatch, small=True)
    args.model_comparison = "auto"
    manifest = hcp_workflow.prepare_run(args)
    root = hcp_workflow.run_root(args.analysis_name)
    manifest["comparison_settings"] = {"method": "none"}
    (root / "run.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="task comparison settings differ"):
        hcp_workflow.fit_task(args.analysis_name, 0)
    assert not (root / "fits").exists()


def test_roi_missing_policy_preserves_nan_and_keeps_clinical_validation_strict():
    master = clinical_master(all_configurations=False)
    master.loc[0, "magnE_mean_lh.V1"] = np.nan
    for features in (None, ["lh.V1"]):
        with pytest.raises(ValueError, match="raw E must be finite"):
            adapt_hcp_master(master, all_datasets=True, features=features)
        prepared = adapt_hcp_master(master, all_datasets=True, features=features, missing="per-feature")
        assert len(prepared.master) == 24
        assert prepared.master["magnE_mean_lh.V1"].isna().sum() == 1
    for invalid in (np.inf, -1.0):
        broken = master.copy()
        broken.loc[0, "magnE_mean_lh.V1"] = invalid
        with pytest.raises(ValueError, match="raw E must be finite"):
            adapt_hcp_master(broken, all_datasets=True, missing="per-feature")
    master.loc[0, "age"] = np.nan
    with pytest.raises(ValueError, match="model covariate: age"):
        adapt_hcp_master(master, all_datasets=True, missing="per-feature")


@pytest.mark.parametrize("link", ["identity", "log"])
def test_per_feature_missing_uses_matching_null_cohorts_and_retains_empty_rois(tmp_path, monkeypatch, link):
    args, master = install_inputs(tmp_path, monkeypatch, small=True)
    args.missing = "per-feature"
    args.link_function = link
    args.model_comparison = "auto"
    # Clinical outcomes and the right ROI remain unchanged. Left omits four
    # courses, one ROI is entirely absent, and another has insufficient data.
    master.loc[:3, "magnE_mean_lh.V1"] = np.nan
    master["magnE_mean_lh.empty"] = np.nan
    master["magnE_mean_rh.tiny"] = np.nan
    master.loc[:1, "magnE_mean_rh.tiny"] = [5.0, 6.0]
    master["magnE_mean_lh.constant"] = 1.0
    master.to_csv(args.master_path, index=False, na_rep="NaN")
    manifest = hcp_workflow.prepare_run(args)
    root = hcp_workflow.run_root(args.analysis_name)
    assert manifest["missing"] == "per-feature"
    assert manifest["planned_feature_fits"] == 5
    assert manifest["planned_null_fits"] == 4
    assert pd.read_csv(root / "clinical/master.csv")["magnE_mean_lh.empty"].isna().all()
    hcp_workflow.fit_task(args.analysis_name, 0)
    summary = hcp_workflow.finalize_run(args.analysis_name)
    assert summary["attempted_feature_fits"] == 5
    statuses = pd.read_csv(root / "fit_status.csv").set_index("feature_id")
    assert statuses.loc["rh.V1", "n_observations"] == 24
    assert statuses.loc["lh.V1", "n_observations"] == 20
    assert statuses.loc["lh.V1", "n_missing"] == 4
    assert statuses.loc["lh.V1", "n_dropped"] == 4
    assert statuses.loc["lh.empty", "n_observations"] == 0
    assert statuses.loc["rh.tiny", "n_observations"] == 2
    assert statuses.n_series.equals(statuses.n_observations)
    assert statuses.loc[["lh.empty", "rh.tiny", "lh.constant"], "status"].eq("failed").all()
    assert statuses.loc[["lh.empty", "rh.tiny", "lh.constant"], "aic"].isna().all()
    nulls = pd.read_csv(root / "null_results.csv").set_index("cohort_sha256")
    assert len(nulls) == 4
    for _, row in statuses.iterrows():
        assert nulls.loc[row.cohort_sha256, "n_observations"] == row.n_observations
    aic = pd.read_csv(root / "aic/comparisons.csv")
    for _, group in aic.groupby("cohort_sha256"):
        reference = group.loc[group.is_null].iloc[0]
        assert group.n_observations.eq(reference.n_observations).all()
        eligible = group.loc[group.aic_eligible]
        if not eligible.empty and group.null_aic_eligible.all():
            np.testing.assert_allclose(eligible.aic_weight.sum(), 1)
    comparisons = pd.read_csv(root / "model_comparisons.csv").set_index("feature_id")
    if link == "identity":
        assert comparisons.loc["lh.V1", "comparison_n_observations"] == 20
        assert comparisons.loc["lh.V1", "comparison_status"] == "ok"
    else:
        assert pd.isna(comparisons.loc["lh.V1", "comparison_n_observations"])
    # An unaffected ROI agrees exactly with a direct strict fit on the source.
    from series_models.fitting import fit_feature
    prepared = adapt_hcp_master(master.drop(columns=["magnE_mean_lh.V1", "magnE_mean_lh.empty",
                                                    "magnE_mean_rh.tiny", "magnE_mean_lh.constant"]),
                                all_datasets=True)
    expected, _ = fit_feature(feature_frame(prepared.configurations[0].frame, "rh.V1", "magnE_mean_rh.V1"),
                              hcp_workflow._settings("fixed", manifest=manifest))
    actual = pd.read_csv(root / "coefficients.csv")
    actual = actual.loc[actual.feature_id.eq("rh.V1")]
    np.testing.assert_allclose(actual.estimate, expected.estimate, rtol=1e-10, atol=1e-10)


def test_missing_feature_plan_tampering_is_rejected(tmp_path, monkeypatch):
    args, master = install_inputs(tmp_path, monkeypatch, small=True, prepare_only=True)
    args.missing = "per-feature"
    master.loc[0, "magnE_mean_lh.V1"] = np.nan
    master.to_csv(args.master_path, index=False)
    manifest = hcp_workflow.prepare_run(args)
    root = hcp_workflow.run_root(args.analysis_name)
    manifest["prepare_only"] = False
    manifest["feature_cohorts"]["configuration_0001"]["lh.V1"]["n_missing"] = 0
    (root / "run.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="feature cohort differs"):
        hcp_workflow.fit_task(args.analysis_name, 0)


@pytest.mark.parametrize("link", ["identity", "log"])
def test_entirely_missing_roi_run_finishes_for_both_sex_modes(tmp_path, monkeypatch, link):
    args, master = install_inputs(tmp_path, monkeypatch, small=True, both=True)
    args.missing = "per-feature"
    args.link_function = link
    args.model_comparison = "auto"
    master[["magnE_mean_lh.V1", "magnE_mean_rh.V1"]] = np.nan
    master.to_csv(args.master_path, index=False, na_rep="NaN")
    manifest = hcp_workflow.prepare_run(args)
    assert manifest["planned_null_fits"] == 2
    for task in manifest["tasks"]:
        hcp_workflow.fit_task(args.analysis_name, task["task_id"])
    summary = hcp_workflow.finalize_run(args.analysis_name)
    root = hcp_workflow.run_root(args.analysis_name)
    assert summary["attempted_feature_fits"] == 4
    assert summary["null_fits"] == 2
    status = pd.read_csv(root / "fit_status.csv")
    assert status.status.eq("failed").all()
    assert status.n_observations.eq(0).all()
    assert status.n_missing.eq(24).all()
    coefficients = pd.read_csv(root / "coefficients.csv")
    assert set(coefficients.feature_id) == {"lh.V1", "rh.V1"}
    assert coefficients.estimate.isna().all()
    assert coefficients.p_value.isna().all()
    assert "NaN" in (root / "coefficients.csv").read_text()
    aic = pd.read_csv(root / "aic/comparisons.csv")
    assert len(aic) == 6
    assert aic.aic_eligible.eq(False).all()
    assert aic.delta_aic_vs_null.isna().all()


def test_custom_formula_missing_subset_keeps_extra_covariates_and_shared_null_reuse(tmp_path, monkeypatch):
    args, master = install_inputs(tmp_path, monkeypatch, small=True)
    args.missing = "per-feature"
    args.formula = "cgi_change ~ cgi_start + ef_sf + E + E:ef_sf + age + C(sex) + C(site)"
    args.null_formula = "cgi_change ~ cgi_start + ef_sf + age + C(sex) + C(site)"
    args.model_comparison = "auto"
    master["site"] = np.where(np.arange(len(master)) % 3, "A", "B")
    master.loc[:3, ["magnE_mean_lh.V1", "magnE_mean_rh.V1"]] = np.nan
    master.to_csv(args.master_path, index=False)
    manifest = hcp_workflow.prepare_run(args)
    assert manifest["planned_null_fits"] == 1
    assert manifest["cohort_options"]["extra_columns"] == ["site"]
    hcp_workflow.fit_task(args.analysis_name, 0)
    hcp_workflow.finalize_run(args.analysis_name)
    root = hcp_workflow.run_root(args.analysis_name)
    status = pd.read_csv(root / "fit_status.csv")
    assert status.status.eq("ok").all()
    assert status.n_observations.eq(20).all()
    compared = pd.read_csv(root / "model_comparisons.csv")
    assert compared.comparison_n_observations.eq(20).all()
    assert compared.comparison_status.eq("ok").all()
    assert compared.cohort_sha256.eq(status.cohort_sha256.iloc[0]).all()


def test_changed_missing_policy_is_rejected_before_fit(tmp_path, monkeypatch):
    args, _ = install_inputs(tmp_path, monkeypatch, small=True)
    args.missing = "per-feature"
    manifest = hcp_workflow.prepare_run(args)
    root = hcp_workflow.run_root(args.analysis_name)
    manifest["missing"] = "error"
    (root / "run.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="missing settings differ"):
        hcp_workflow.fit_task(args.analysis_name, 0)
    assert not (root / "fits").exists()


def test_missing_subset_random_sex_conflict_remains_local_to_one_roi(tmp_path, monkeypatch):
    args, master = install_inputs(tmp_path, monkeypatch, small=True, both=True, prepare_only=True)
    args.missing = "per-feature"
    master["magnE_mean_lh.V1"] = np.nan
    master.loc[:11, "magnE_mean_lh.V1"] = master.loc[:11, "sex"].map({"F": 1.0, "M": 2.0})
    master.to_csv(args.master_path, index=False)
    manifest = hcp_workflow.prepare_run(args)
    assert manifest["planned_feature_fits"] == 4
    design = pd.read_csv(hcp_workflow.run_root(args.analysis_name) / "design_status.csv")
    conflict = design.loc[design.feature_id.eq("lh.V1") & design.sex_effect_choice.eq("random")].iloc[0]
    assert conflict.status == "failed"
    assert "random" in conflict.error.lower()
    assert design.loc[design.feature_id.eq("rh.V1"), "status"].eq("prepared").all()


def test_insufficient_source_courses_are_recorded_in_per_feature_mode(tmp_path, monkeypatch):
    args, master = install_inputs(tmp_path, monkeypatch, small=True)
    args.missing = "per-feature"
    tiny = pd.concat([
        master.loc[master.dataset_root.eq("original") & master.sex.eq("F")].head(1),
        master.loc[master.dataset_root.eq("synthsr") & master.sex.eq("M")].head(1),
    ]).assign(threshold=90)
    master = pd.concat([master.assign(threshold=80), tiny], ignore_index=True)
    master.to_csv(args.master_path, index=False)
    manifest = hcp_workflow.prepare_run(args)
    for task in manifest["tasks"]:
        hcp_workflow.fit_task(args.analysis_name, task["task_id"])
    summary = hcp_workflow.finalize_run(args.analysis_name)
    assert manifest["planned_feature_fits"] == summary["attempted_feature_fits"] == 4
    status = pd.read_csv(hcp_workflow.run_root(args.analysis_name) / "fit_status.csv")
    assert status.loc[status.threshold.eq(90), "status"].eq("failed").all()
    assert status.loc[status.threshold.eq(90), "n_observations"].eq(2).all()
    assert status.loc[status.threshold.eq(80), "status"].eq("ok").all()
    assert status.loc[status.threshold.eq(80), "n_observations"].eq(24).all()
