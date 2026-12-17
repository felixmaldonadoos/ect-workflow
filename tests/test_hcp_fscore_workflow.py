"""Nested ROI block tests and frozen feature-dependent reduced models."""

from argparse import Namespace
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

from series_models import hcp_workflow
from series_models.hcp_adapter import feature_frame, load_hcp_inputs


FULL = "cgi_change ~ cgi_start + E + ef_sf + E:ef_sf + age + C(sex) + C(electrode_placement)"
REDUCED = {
    "efield": "cgi_change ~ cgi_start + ef_sf + age + C(sex) + C(electrode_placement)",
    "dosage": "cgi_change ~ cgi_start + E + age + C(sex) + C(electrode_placement)",
    "electrode_placement": "cgi_change ~ cgi_start + E + ef_sf + E:ef_sf + age + C(sex)",
    "interaction": "cgi_change ~ cgi_start + E + ef_sf + age + C(sex) + C(electrode_placement)",
}


def inputs(tmp_path, monkeypatch, block="efield", *, interaction=False, missing="error"):
    rng = np.random.default_rng(97175)
    n = 35
    baseline, dose, age = rng.uniform(4, 7, n), rng.uniform(200, 7000, n), rng.uniform(20, 85, n)
    left, right = rng.uniform(30, 130, n), rng.uniform(40, 150, n)
    sex = np.resize(["Female", "Male"], n)
    placement = np.full(n, "BL", dtype=object)
    placement[[1, 7, 15, 20, 29]] = "RUL"
    change = (.25 * baseline + .00008 * dose + .01 * left - .000002 * left * dose
              + .005 * age + .2 * (sex == "Male") + .3 * (placement == "RUL")
              + rng.normal(0, .4, n))
    frame = pd.DataFrame({
        "person_id": [f"person_{i % 26:03d}" for i in range(n)],
        "series_num": [1 if i < 26 else 2 for i in range(n)],
        "dataset_root": ["original"] * 18 + ["synthsr"] * 17,
        "cgi_start": baseline, "cgi_end": baseline - change, "cgi_change": change,
        "age": age, "sex": sex, "ef_sf": dose, "electrode_placement": placement,
        "simulation_match_status": "matched", "field_name": "magnE_mean",
        "asf": "asf_5", "model_type_dir": "skin_double", "step": "step_0", "threshold": 80,
        "magnE_mean_lh.V1": left, "magnE_mean_rh.V1": right,
        "magnE_mean_brain_mean": rng.uniform(80, 160, n),
    })
    source = tmp_path / "master.csv"
    frame.to_csv(source, index=False, na_rep="NaN")
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setattr(hcp_workflow, "_code_files", lambda: {})
    args = Namespace(master_path=source, analysis_name="fscore_test", atlas="hcp_parcel",
                     field_name="magnE_mean", features=None, all_datasets=True,
                     sex_effect="fixed", link_function="identity", formula=FULL,
                     null_formula=REDUCED[block], model_comparison="partial_f",
                     comparison_block=block, comparison_age_view="standard",
                     interaction_null_formula=REDUCED["interaction"] if interaction else None,
                     missing=missing, global_field_normalization="raw",
                     prepare_only=False, dry_run=False)
    return args, frame


@pytest.mark.parametrize("block,df_num", [("efield", 2), ("dosage", 2), ("electrode_placement", 1)])
def test_nested_blocks_match_statsmodels_and_freeze_distinct_references(tmp_path, monkeypatch, block, df_num):
    args, frame = inputs(tmp_path, monkeypatch, block, interaction=block == "efield")
    fitter = Mock(wraps=hcp_workflow.fit_feature)
    monkeypatch.setattr(hcp_workflow, "fit_feature", fitter)
    manifest = hcp_workflow.prepare_run(args)
    root = hcp_workflow.run_root(args.analysis_name)
    refs = manifest["feature_null_references"]["configuration_0001"]["fixed"]
    if block != "efield":
        assert refs["lh.V1"]["primary"] != refs["rh.V1"]["primary"]
    else:
        assert refs["lh.V1"]["primary"] == refs["rh.V1"]["primary"]
        assert refs["lh.V1"]["interaction"] != refs["rh.V1"]["interaction"]
    receipt = hcp_workflow.fit_task(args.analysis_name, 0)
    assert fitter.call_count == 2  # Extra interaction reuses both full fits.
    summary = hcp_workflow.finalize_run(args.analysis_name)
    tests = pd.read_csv(root / "f_tests.csv")
    assert receipt["f_test_rows"] == summary["f_test_rows"] == manifest["planned_f_tests"] == len(tests)
    assert summary["f_test_blocks"] == manifest["f_test_blocks"]
    assert len(pd.read_csv(root / "model_comparisons.csv")) == 2
    assert len(pd.read_csv(root / "fit_status.csv")) == 2
    assert tests.comparison_status.eq("ok").all()
    assert tests.comparison_f_df_den.eq(27).all()
    assert tests.cohort_sha256.nunique() == 1
    prepared = load_hcp_inputs(args.master_path, all_datasets=True, formula=FULL,
                                null_formula=REDUCED[block], global_field_normalization="raw")
    for row in tests.itertuples():
        data = feature_frame(prepared.configurations[0].frame, row.feature_id,
                             prepared.features[row.feature_id])
        full_fit = smf.ols(FULL, data=data).fit()
        null_fit = smf.ols(REDUCED[row.comparison_block], data=data).fit()
        statistic, p_value, df = full_fit.compare_f_test(null_fit)
        np.testing.assert_allclose([row.comparison_f_statistic, row.comparison_f_p_value],
                                   [statistic, p_value], rtol=1e-8, atol=1e-10)
        assert row.comparison_f_df_num == (1 if row.comparison_block == "interaction" else df_num) == df
        np.testing.assert_allclose(row.comparison_partial_r_squared,
                                   (null_fit.ssr - full_fit.ssr) / null_fit.ssr, rtol=1e-8)
        np.testing.assert_allclose(row.comparison_cohens_f_squared,
                                   (null_fit.ssr - full_fit.ssr) / full_fit.ssr, rtol=1e-8)
    worker_tests = pd.read_csv(root / "fits/fixed/configuration_0001/f_tests.csv")
    np.testing.assert_allclose(worker_tests.comparison_cohens_f_squared, tests.comparison_cohens_f_squared)
    status = pd.read_csv(root / "fit_status.csv").set_index("feature_id")
    primary = tests.loc[tests.comparison_block.eq(block)].set_index("feature_id")
    compared = pd.read_csv(root / "model_comparisons.csv").set_index("feature_id")
    np.testing.assert_allclose(status.comparison_cohens_f_squared, primary.comparison_cohens_f_squared)
    np.testing.assert_allclose(compared.comparison_cohens_f_squared, primary.comparison_cohens_f_squared)
    coefficients = pd.read_csv(root / "coefficients.csv")
    for label, group in coefficients.groupby("feature_id"):
        assert group.null_reference_id.eq(status.loc[label, "null_reference_id"]).all()
    if block == "efield":
        for _, group in tests.groupby("feature_id"):
            assert group.comparison_full_model_id.nunique() == 1
            assert group.null_reference_id.nunique() == 2
    aic = pd.read_csv(root / "aic/comparisons.csv")
    assert aic.loc[aic.is_null].null_reference_id.nunique() == (1 if block == "efield" else 2)
    assert set(aic.null_reference_id) == set(status.null_reference_id)


@pytest.mark.parametrize("block", ["efield", "dosage", "electrode_placement"])
def test_all_references_use_full_model_observed_courses(tmp_path, monkeypatch, block):
    args, frame = inputs(tmp_path, monkeypatch, block, missing="per-feature")
    frame.loc[:4, "magnE_mean_lh.V1"] = np.nan
    frame.to_csv(args.master_path, index=False, na_rep="NaN")
    manifest = hcp_workflow.prepare_run(args)
    hcp_workflow.fit_task(args.analysis_name, 0)
    hcp_workflow.finalize_run(args.analysis_name)
    root = hcp_workflow.run_root(args.analysis_name)
    tests = pd.read_csv(root / "f_tests.csv").set_index("feature_id")
    assert tests.loc["lh.V1", "n_observations"] == 30
    assert tests.loc["lh.V1", "n_input"] == 35
    assert tests.loc["lh.V1", "n_missing"] == tests.loc["lh.V1", "n_dropped"] == 5
    assert tests.loc["rh.V1", "n_observations"] == 35
    for row in tests.itertuples():
        saved = pd.read_csv(root / "null/fixed" / row.null_reference_id / "model_input.csv")
        assert len(saved) == row.n_observations


def test_degenerate_roi_and_lost_placement_keep_na_test_rows(tmp_path, monkeypatch):
    args, frame = inputs(tmp_path, monkeypatch, "electrode_placement", missing="per-feature")
    frame["magnE_mean_lh.V1"] = np.nan
    frame["magnE_mean_rh.V1"] = 1.0
    frame["magnE_mean_lh.sparse"] = np.nan
    frame.loc[:5, "magnE_mean_lh.sparse"] = np.arange(6) + 1.0
    frame["magnE_mean_rh.oneplacement"] = frame["magnE_mean_brain_mean"]
    frame.loc[frame.electrode_placement.eq("RUL"), "magnE_mean_rh.oneplacement"] = np.nan
    frame.to_csv(args.master_path, index=False, na_rep="NaN")
    hcp_workflow.prepare_run(args)
    hcp_workflow.fit_task(args.analysis_name, 0)
    hcp_workflow.finalize_run(args.analysis_name)
    tests = pd.read_csv(hcp_workflow.run_root(args.analysis_name) / "f_tests.csv").set_index("feature_id")
    assert len(tests) == 4
    assert tests.comparison_status.ne("ok").all()
    assert tests.comparison_f_statistic.isna().all()
    assert tests.comparison_f_p_value.isna().all()
    assert tests.comparison_cohens_f_squared.isna().all()
    assert tests.loc["rh.oneplacement", "comparison_reason"] == "equivalent_model_spaces"
    for label in ("lh.V1", "rh.V1", "lh.sparse"):
        assert tests.loc[label, "full_fit_status"] == "failed"
        assert isinstance(tests.loc[label, "full_fit_error"], str)
        assert tests.loc[label, "full_fit_error"]
        assert tests.loc[label, "null_fit_status"] == "failed"
        assert isinstance(tests.loc[label, "null_fit_error"], str)
        assert tests.loc[label, "null_fit_error"]
    assert tests.loc["rh.oneplacement", "full_fit_status"] == "ok"
    assert tests.loc["rh.oneplacement", "null_fit_status"] == "ok"


def test_nonnested_f_pair_fails_before_creating_outputs(tmp_path, monkeypatch):
    args, _ = inputs(tmp_path, monkeypatch, "dosage")
    args.null_formula = "cgi_change ~ cgi_start + np.square(E) + age + C(sex) + C(electrode_placement)"
    with pytest.raises(ValueError, match="partial_f_requires_null_nested_in_full"):
        hcp_workflow.prepare_run(args)
    assert not hcp_workflow.run_root(args.analysis_name).exists()


@pytest.mark.parametrize("tamper", ["formula", "input", "mapping", "f_tests"])
def test_frozen_reference_and_f_test_integrity(tmp_path, monkeypatch, tamper):
    args, _ = inputs(tmp_path, monkeypatch, "efield", interaction=True)
    manifest = hcp_workflow.prepare_run(args)
    root = hcp_workflow.run_root(args.analysis_name)
    if tamper == "f_tests":
        hcp_workflow.fit_task(args.analysis_name, 0)
        path = next((root / "fits").rglob("f_tests.csv"))
        table = pd.read_csv(path)
        table.loc[0, "comparison_f_statistic"] += 1
        table.to_csv(path, index=False)
        with pytest.raises(ValueError, match="Fit artifacts changed"):
            hcp_workflow.finalize_run(args.analysis_name)
        return
    refs = manifest["feature_null_references"]["configuration_0001"]["fixed"]
    ref_id = refs["lh.V1"]["interaction"]
    if tamper == "formula":
        manifest["null_references"][ref_id]["null_formula"] = "cgi_change ~ age"
        (root / "run.json").write_text(json.dumps(manifest))
        match = "null-reference identity differs"
    elif tamper == "mapping":
        refs["lh.V1"]["interaction"] = refs["rh.V1"]["interaction"]
        (root / "run.json").write_text(json.dumps(manifest))
        match = "null-reference identity differs"
    else:
        path = root / "null/fixed" / ref_id / "model_input.csv"
        table = pd.read_csv(path)
        table.loc[0, "E"] += 1
        table.to_csv(path, index=False)
        match = "null-model artifact changed"
    with pytest.raises(ValueError, match=match):
        hcp_workflow.fit_task(args.analysis_name, 0)


def test_reference_normalization_changes_design_identity_not_clinical_hash(tmp_path, monkeypatch):
    args, _ = inputs(tmp_path, monkeypatch, "dosage")
    raw = hcp_workflow.preview_plan(args)
    args.global_field_normalization = "normalized"
    normalized = hcp_workflow.preview_plan(args)
    assert raw["configurations"][0]["cohort_sha256"] == normalized["configurations"][0]["cohort_sha256"]
    assert set(raw["null_references"]).isdisjoint(normalized["null_references"])


@pytest.mark.parametrize("sex,link", [("both", "identity"), ("fixed", "log")])
def test_f_mode_rejects_unsupported_model_backends(tmp_path, monkeypatch, sex, link):
    args, _ = inputs(tmp_path, monkeypatch)
    args.sex_effect, args.link_function = sex, link
    with pytest.raises(ValueError, match="partial_f requires fixed sex"):
        hcp_workflow.preview_plan(args)


def test_three_experiments_keep_identical_full_inputs_estimates_and_rss(tmp_path, monkeypatch):
    args, _ = inputs(tmp_path, monkeypatch)
    exported = []
    for block in ("efield", "dosage", "electrode_placement"):
        args.analysis_name = f"same_full_{block}"
        args.comparison_block = block
        args.null_formula = REDUCED[block]
        manifest = hcp_workflow.prepare_run(args)
        hcp_workflow.fit_task(args.analysis_name, 0)
        hcp_workflow.finalize_run(args.analysis_name)
        root = hcp_workflow.run_root(args.analysis_name)
        status = pd.read_csv(root / "fit_status.csv").sort_values("feature_id").reset_index(drop=True)
        coefficients = pd.read_csv(root / "coefficients.csv").sort_values(["feature_id", "term"]).reset_index(drop=True)
        exported.append((manifest, status, coefficients))
    first_manifest, first_status, first_coefficients = exported[0]
    for manifest, status, coefficients in exported[1:]:
        assert manifest["configurations"][0]["sha256"] == first_manifest["configurations"][0]["sha256"]
        assert status.cohort_sha256.equals(first_status.cohort_sha256)
        assert status.n_observations.equals(first_status.n_observations)
        assert status.fixed_formula.equals(first_status.fixed_formula)
        np.testing.assert_allclose(status.comparison_full_rss, first_status.comparison_full_rss, atol=1e-10)
        np.testing.assert_allclose(coefficients[["estimate", "std_error", "p_value"]],
                                   first_coefficients[["estimate", "std_error", "p_value"]], atol=1e-12)


def test_full_rank_saturated_source_keeps_unavailable_f_tests(tmp_path, monkeypatch):
    from patsy import dmatrix
    args, frame = inputs(tmp_path, monkeypatch, "efield")
    frame = frame.iloc[[0, 1, 4, 9, 18, 20, 25, 31]].copy()
    frame.to_csv(args.master_path, index=False)
    data = frame.assign(E=frame["magnE_mean_lh.V1"])
    design = dmatrix(FULL.split("~", 1)[1], data)
    assert np.linalg.matrix_rank(design) == design.shape[1] == len(frame) == 8
    hcp_workflow.prepare_run(args)
    hcp_workflow.fit_task(args.analysis_name, 0)
    hcp_workflow.finalize_run(args.analysis_name)
    tests = pd.read_csv(hcp_workflow.run_root(args.analysis_name) / "f_tests.csv")
    assert len(tests) == 2
    assert tests.n_observations.eq(8).all()
    assert tests.comparison_status.eq("unavailable").all()
    assert tests.comparison_f_statistic.isna().all()
    assert tests.comparison_f_p_value.isna().all()
    assert tests.comparison_cohens_f_squared.isna().all()


def test_generic_auto_with_e_dependent_null_uses_distinct_frozen_models(tmp_path, monkeypatch):
    args, _ = inputs(tmp_path, monkeypatch, "dosage")
    args.model_comparison = "auto"
    args.comparison_block = args.comparison_age_view = None
    manifest = hcp_workflow.prepare_run(args)
    assert len(manifest["null_references"]) == 2
    hcp_workflow.fit_task(args.analysis_name, 0)
    hcp_workflow.finalize_run(args.analysis_name)
    root = hcp_workflow.run_root(args.analysis_name)
    assert not (root / "f_tests.csv").exists()
    compared = pd.read_csv(root / "model_comparisons.csv")
    assert compared.comparison_status.eq("ok").all()
    assert compared.comparison_method.eq("partial_f").all()
    assert compared.null_reference_id.nunique() == 2
