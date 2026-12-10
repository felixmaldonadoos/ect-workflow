"""Expanded baseline/dose designs retain independent course observations."""

import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from series_models.cohort import canonical_cohort, cohort_sha256, require_same_cohort
from series_models.fitting import (
    FitSettings, fit_feature, fit_null, validate_feature_design, validate_null_design,
)
from series_models.model_spec import FORMULA, NULL_FORMULA, get_model_spec


def expanded_rows():
    rng = np.random.default_rng(1824)
    size = 240
    sex = np.tile(["F", "M"], size // 2)
    baseline = rng.uniform(3, 7, size)
    dose = rng.uniform(0.5, 3, size)
    exposure = rng.uniform(0.5, 2.5, size)
    age = rng.uniform(20, 80, size)
    outcome = (
        -1 + 0.4 * baseline + 0.3 * dose + 1.2 * exposure - 0.5 * exposure * dose
        + 0.02 * age + np.where(sex == "M", 1.5, -1.5) + rng.normal(0, 0.2, size)
    )
    return pd.DataFrame({
        "person_id": [f"person_{index // 2}" for index in range(size)],
        "series_num": np.arange(size) % 2 + 1,
        "cgi_start": baseline, "ef_sf": dose, "E": exposure,
        "age": age, "sex": sex, "cgi_change": outcome,
    })


@pytest.mark.parametrize("sex_effect", ["random", "fixed"])
def test_expanded_full_and_null_are_nested_with_correct_parameter_counts(sex_effect):
    full = get_model_spec(sex_effect, sex_levels=["M", "F"], model_variant="baseline_dose")
    null = get_model_spec(sex_effect, sex_levels=["M", "F"], null=True, model_variant="baseline_dose")
    assert full["fixed_formula"] == (
        "cgi_change ~ 1 + cgi_start + ef_sf + E + E:ef_sf + age"
        + (" + C(sex)" if sex_effect == "fixed" else "")
    )
    assert null["fixed_formula"] == (
        "cgi_change ~ 1 + cgi_start + ef_sf + age"
        + (" + C(sex)" if sex_effect == "fixed" else "")
    )
    assert set(full["fixed_terms"]) - set(null["fixed_terms"]) == {"E", "E:ef_sf"}
    assert (full["n_parameters"], null["n_parameters"]) == (8, 6)
    assert not full["patient_random_effect"]
    assert full["model_id"] != get_model_spec(sex_effect)["model_id"]
    assert full["model_id"] != null["model_id"]


@pytest.mark.parametrize("feature", [True, False])
def test_expanded_fixed_sex_matches_direct_ols_ml_uncertainty(feature):
    import statsmodels.formula.api as smf

    rows = expanded_rows()
    spec = get_model_spec("fixed", sex_levels=["F", "M"], null=not feature, model_variant="baseline_dose")
    direct = smf.ols(spec["fixed_formula"], data=rows, missing="raise").fit()
    fitter = fit_feature if feature else fit_null
    coefficients, status = fitter(rows, FitSettings(sex_effect="fixed", model_variant="baseline_dose"))
    assert status["status"] == "ok", status
    assert status["model_variant"] == "baseline_dose"
    assert coefficients.term.tolist() == spec["fixed_terms"]
    np.testing.assert_allclose(coefficients.estimate, direct.params, rtol=1e-10, atol=1e-10)
    variance = direct.ssr / len(rows)
    np.testing.assert_allclose(
        coefficients.std_error, np.sqrt(np.diag(direct.normalized_cov_params) * variance),
        rtol=1e-10, atol=1e-10,
    )
    np.testing.assert_allclose(status["log_likelihood"], direct.llf, rtol=1e-12)
    np.testing.assert_allclose(status["aic"], -2 * direct.llf + 2 * spec["n_parameters"])
    assert status["n_parameters"] == spec["n_parameters"]


@pytest.mark.parametrize("feature", [True, False])
def test_expanded_random_sex_matches_direct_mixedlm_without_person_effect(feature):
    import statsmodels.formula.api as smf

    rows = expanded_rows()
    spec = get_model_spec("random", null=not feature, model_variant="baseline_dose")
    direct_model = smf.mixedlm(
        spec["fixed_formula"], data=rows, groups=np.ones(len(rows)), re_formula="0",
        vc_formula={"sex": "0 + C(sex)"}, missing="raise",
    )
    direct = direct_model.fit(reml=False, method="powell", maxiter=2000, disp=False)
    fitter = fit_feature if feature else fit_null
    with patch("statsmodels.formula.api.mixedlm", wraps=smf.mixedlm) as factory:
        coefficients, status = fitter(rows, FitSettings(model_variant="baseline_dose"))
    assert status["status"] == "ok", status
    assert status["design_rank"] == spec["n_fixed_effects"]
    assert status["n_parameters"] == spec["n_parameters"]
    assert coefficients.term.tolist() == spec["fixed_terms"]
    np.testing.assert_allclose(coefficients.estimate, direct.fe_params, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(status["log_likelihood"], direct.llf, rtol=1e-12)
    np.testing.assert_allclose(status["sex_variance"], direct.vcomp[0], rtol=1e-10)
    assert factory.call_args.kwargs["re_formula"] == "0"
    np.testing.assert_array_equal(factory.call_args.kwargs["groups"], np.ones(len(rows)))
    assert factory.call_args.kwargs["vc_formula"] == {"sex": "0 + C(sex)"}


@pytest.mark.parametrize("validator", [validate_feature_design, validate_null_design])
def test_expanded_design_requires_finite_baseline_and_factor_and_full_rank(validator):
    rows = expanded_rows()
    for column in ("cgi_start", "ef_sf"):
        with pytest.raises(ValueError, match=f"Missing model column: {column}"):
            validator(rows.drop(columns=column), model_variant="baseline_dose")
        for invalid in (np.nan, np.inf, True):
            with pytest.raises(ValueError, match="finite numeric|Boolean"):
                validator(rows.assign(**{column: invalid}), model_variant="baseline_dose")
        with pytest.raises(ValueError, match="Rank-deficient"):
            validator(rows.assign(**{column: 1}), model_variant="baseline_dose")
    with pytest.raises(ValueError, match="Rank-deficient"):
        validator(rows.assign(cgi_start=rows.age), model_variant="baseline_dose")


def test_expanded_null_never_uses_exposure_and_failed_design_does_not_fit():
    rows = expanded_rows().drop(columns="E")
    diagnostics = validate_null_design(rows, model_variant="baseline_dose")
    assert json.loads(diagnostics["fixed_terms"]) == ["Intercept", "cgi_start", "ef_sf", "age"]
    with patch("statsmodels.formula.api.mixedlm") as factory:
        coefficients, status = fit_feature(rows, FitSettings(model_variant="baseline_dose"))
    factory.assert_not_called()
    assert coefficients.empty
    assert status["status"] == "failed"
    assert "Missing model column: E" in status["error"]


def test_expanded_cohort_preserves_and_hashes_both_additional_null_covariates():
    rows = expanded_rows()
    repeated = pd.concat([rows, rows]).sample(frac=1, random_state=12)
    cohort = canonical_cohort(repeated, model_variant="baseline_dose")
    assert len(cohort) == len(rows)
    assert cohort.columns.tolist() == [
        "person_id", "series_num", "cgi_change", "age", "sex", "cgi_start", "ef_sf",
    ]
    assert cohort_sha256(rows, model_variant="baseline_dose") == cohort_sha256(repeated, model_variant="baseline_dose")
    require_same_cohort(rows, repeated, model_variant="baseline_dose")
    for column in ("cgi_start", "ef_sf"):
        changed = rows.copy()
        changed.loc[0, column] += 1
        assert cohort_sha256(rows, model_variant="baseline_dose") != cohort_sha256(changed, model_variant="baseline_dose")
        with pytest.raises(ValueError, match=f"saved {column} differs"):
            require_same_cohort(rows, changed, model_variant="baseline_dose")
        with pytest.raises(ValueError, match=f"Conflicting repeated series.*{column}"):
            canonical_cohort(pd.concat([rows, changed.iloc[[0]]]), model_variant="baseline_dose")
        with pytest.raises(ValueError, match="missing columns"):
            canonical_cohort(rows.drop(columns=column), model_variant="baseline_dose")
        # Legacy nulls continue to ignore variables outside their specification.
        assert cohort_sha256(rows) == cohort_sha256(changed)


def test_legacy_spec_and_settings_remain_defaults_and_variant_names_are_validated():
    assert get_model_spec()["fixed_formula"] == FORMULA
    assert get_model_spec(null=True)["fixed_formula"] == NULL_FORMULA
    assert FitSettings().model_variant == "legacy"
    assert canonical_cohort(expanded_rows()).columns.tolist() == [
        "person_id", "series_num", "cgi_change", "age", "sex",
    ]
    for invalid in (None, True, "expanded"):
        with pytest.raises(ValueError, match="model_variant"):
            get_model_spec(model_variant=invalid)
        with pytest.raises(ValueError, match="model_variant"):
            FitSettings(model_variant=invalid)
        with pytest.raises(ValueError, match="model_variant"):
            canonical_cohort(expanded_rows(), model_variant=invalid)
