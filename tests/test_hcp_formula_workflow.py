"""Formula experiments use the saved HCP cohort and carry their specification end to end."""

from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from series_models import hcp_aic, hcp_workflow
from series_models.model_spec import get_model_spec
from test_hcp_lmm_workflow import clinical_master


def arguments(tmp_path, monkeypatch, **overrides):
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "results"))
    path = tmp_path / "magnE_mean_clinical_master.csv"
    clinical_master(all_configurations=False).to_csv(path, index=False)
    monkeypatch.setattr(hcp_workflow, "_code_files", lambda: {})
    values = dict(command="prepare", master_path=path, field_name="magnE_mean",
                  sex_effect="fixed", all_datasets=True, features=["lh.V1", "rh.V1"],
                  analysis_name="custom_formula", prepare_only=False, dry_run=False,
                  include_baseline=True, include_ef_interaction=True,
                  age_sex_interaction=False, formula=None, null_formula=None)
    values.update(overrides)
    return Namespace(**values)


def test_explicit_formulas_alias_and_extra_covariates_survive_complete_workflow(tmp_path, monkeypatch):
    args = arguments(
        tmp_path, monkeypatch,
        formula="cgi_change ~ E + ef_sf + age*C(sex) + C(dataset_root)",
        null_formula="cgi_change ~ ef_sf + age*C(sex) + C(dataset_root)",
    )
    monkeypatch.setattr(hcp_aic, "save_hcp_aic_plots", lambda *args, **kwargs: [])
    manifest = hcp_workflow.prepare_run(args)
    root = Path(manifest["output_root"])
    assert manifest["formula_options"]["include_baseline"] is False
    assert "dataset_root" in manifest["cohort_options"]["extra_columns"]
    cohort_path = next((root / "null").rglob("model_input.csv"))
    cohort = pd.read_csv(cohort_path)
    assert "cgi_start" not in cohort
    assert set(cohort.dataset_root) == {"original", "synthsr"}
    canonical_formula = manifest["formula_options"]["formula"]
    assert manifest["models"]["fixed"]["full"]["fixed_formula"] == canonical_formula
    receipt = hcp_workflow.fit_task(args.analysis_name, 0)
    assert receipt["attempted"] == receipt["valid_wald"] == 2
    summary = hcp_workflow.finalize_run(args.analysis_name)
    assert summary["attempted_feature_fits"] == 2
    results = pd.read_csv(root / "fit_status.csv")
    assert results.fixed_formula.eq(canonical_formula).all()
    assert results.n_parameters.eq(8).all()
    coefficients = pd.read_csv(root / "coefficients.csv")
    assert any("age:C(sex)" in term for term in coefficients.term)
    assert "cgi_start" not in set(coefficients.term)
    assert "E:ef_sf" not in set(coefficients.term)
    comparisons = pd.read_csv(root / "aic/comparisons.csv")
    assert comparisons.configuration_id.notna().all()
    assert comparisons.aic_eligible.all()
    assert comparisons.loc[comparisons.is_null, "n_parameters"].eq(7).all()
    np.testing.assert_allclose(comparisons.aic_weight.sum(), 1)


def test_custom_alias_is_canonical_and_changes_model_id(tmp_path, monkeypatch):
    args = arguments(
        tmp_path, monkeypatch, prepare_only=True,
        formula="cgi_change ~ cgi_baseline + E + age + C(sex)",
        null_formula="cgi_change ~ cgi_baseline + age + C(sex)",
    )
    preview = hcp_workflow.preview_plan(args)
    assert "cgi_start" in preview["models"]["fixed"]["full"]["fixed_formula"]
    assert "cgi_baseline" not in preview["models"]["fixed"]["full"]["fixed_formula"]
    assert preview["models"]["fixed"]["full"]["model_id"] != get_model_spec(
        "fixed", model_variant="baseline_dose")["model_id"]
    assert preview["design_failures"] == 0
    assert not Path(preview["output_root"]).exists()


def test_user_formula_can_omit_age_and_scale_factor(tmp_path, monkeypatch):
    args = arguments(tmp_path, monkeypatch, prepare_only=True,
                     formula="cgi_change ~ E + C(sex)", null_formula="cgi_change ~ C(sex)")
    manifest = hcp_workflow.prepare_run(args)
    root = Path(manifest["output_root"])
    designs = pd.read_csv(root / "design_status.csv")
    assert designs.status.eq("prepared").all()
    assert designs.n_fixed_effects.eq(3).all()
    assert designs.n_parameters.eq(4).all()


@pytest.mark.parametrize("baseline,interaction,age_sex", [
    (True, True, False), (False, True, False), (True, False, True), (False, False, True),
])
def test_preset_options_reach_designs_and_recorded_settings(tmp_path, monkeypatch, baseline, interaction, age_sex):
    args = arguments(tmp_path, monkeypatch, prepare_only=True, include_baseline=baseline,
                     include_ef_interaction=interaction, age_sex_interaction=age_sex)
    manifest = hcp_workflow.prepare_run(args)
    spec = manifest["models"]["fixed"]["full"]
    assert ("cgi_start" in spec["fixed_formula"]) == baseline
    assert ("E:ef_sf" in spec["fixed_formula"]) == interaction
    assert ("age:C(sex)" in spec["fixed_formula"]) == age_sex
    settings = manifest["fit_settings"]["fixed"]
    assert settings["include_baseline"] == baseline
    assert settings["include_ef_interaction"] == interaction
    assert settings["age_sex_interaction"] == age_sex
    cohort = pd.read_csv(next((Path(manifest["output_root"]) / "null").rglob("model_input.csv")))
    assert ("cgi_start" in cohort) == baseline


def test_cli_requires_full_and_null_pair():
    import importlib.util
    path = Path(__file__).resolve().parents[1] / "cli/hcp/lmm.py"
    spec = importlib.util.spec_from_file_location("hcp_formula_cli_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    base = ["prepare", "--master-path", "existing.csv", "--analysis-name", "test"]
    with pytest.raises(SystemExit):
        module.parse_args([*base, "--formula", "cgi_change ~ E"])
    args = module.parse_args([*base, "--formula", "cgi_change ~ E", "--null-formula", "cgi_change ~ 1"])
    assert args.formula == "cgi_change ~ E"


def test_custom_feature_design_failure_is_reported_without_losing_other_models(tmp_path, monkeypatch):
    args = arguments(tmp_path, monkeypatch,
                     formula="cgi_change ~ np.log(E) + age + C(sex)",
                     null_formula="cgi_change ~ age + C(sex)")
    master = pd.read_csv(args.master_path)
    master.loc[0, "magnE_mean_lh.V1"] = 0
    master.to_csv(args.master_path, index=False)
    monkeypatch.setattr(hcp_aic, "save_hcp_aic_plots", lambda *args, **kwargs: [])
    manifest = hcp_workflow.prepare_run(args)
    assert manifest["design_failures"] == 1
    receipt = hcp_workflow.fit_task(args.analysis_name, 0)
    assert receipt["attempted"] == 2
    assert receipt["valid_wald"] == 1
    summary = hcp_workflow.finalize_run(args.analysis_name)
    assert summary["attempted_feature_fits"] == 2
    comparisons = pd.read_csv(Path(manifest["output_root"]) / "aic/comparisons.csv")
    rejected = comparisons.loc[comparisons.feature_id.eq("lh.V1")].iloc[0]
    assert not rejected.aic_eligible
    assert comparisons.loc[comparisons.feature_id.eq("rh.V1"), "aic_eligible"].all()


def test_custom_categorical_labels_roundtrip_without_missing_value_recoding(tmp_path, monkeypatch):
    args = arguments(tmp_path, monkeypatch,
                     formula="cgi_change ~ E + age + C(sex) + C(site)",
                     null_formula="cgi_change ~ age + C(sex) + C(site)")
    master = pd.read_csv(args.master_path)
    master["site"] = ["NA", "NA", "None", "None"] * (len(master) // 4)
    master.to_csv(args.master_path, index=False)
    monkeypatch.setattr(hcp_aic, "save_hcp_aic_plots", lambda *args, **kwargs: [])
    manifest = hcp_workflow.prepare_run(args)
    receipt = hcp_workflow.fit_task(args.analysis_name, 0)
    assert receipt["valid_wald"] == 2
    assert hcp_workflow.finalize_run(args.analysis_name)["attempted_feature_fits"] == 2


def test_invalid_custom_transform_stops_before_creating_a_run(tmp_path, monkeypatch):
    args = arguments(tmp_path, monkeypatch, formula="cgi_change ~ unknown_transform(E) + age",
                     null_formula="cgi_change ~ age")
    with pytest.raises(ValueError, match="no valid feature designs"):
        hcp_workflow.prepare_run(args)
    assert not hcp_workflow.run_root(args.analysis_name).exists()
