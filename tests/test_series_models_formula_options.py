"""Formula controls, exact custom designs, and matching cohort identities."""

from dataclasses import asdict
from io import StringIO
from itertools import product
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from patsy import dmatrices

from series_models.cohort import canonical_cohort, cohort_sha256, require_same_cohort
from series_models.fitting import FitSettings, fit_feature, fit_null, validate_feature_design, validate_null_design
from series_models.model_spec import (
    RandomSexDesignConflict, get_model_spec, resolve_formula_options,
    resolve_formula_options_by_sex, formula_columns,
)
from series_models.run_layout import run_configuration


def rows():
    rng = np.random.default_rng(6882)
    n = 120
    result = pd.DataFrame({
        "person_id": [f"person_{index // 2:03d}" for index in range(n)],
        "series_num": np.arange(n) % 2 + 1,
        "sex": ["F", "M", "F", "M"] * (n // 4),
        "dataset_root": ["original", "original", "synthsr", "synthsr"] * (n // 4),
        "age": rng.uniform(20, 75, n), "cgi_start": rng.uniform(3, 7, n),
        "ef_sf": rng.uniform(200, 7000, n), "E": rng.uniform(20, 100, n),
        "pulse_width_ms": rng.uniform(0.25, 1, n),
    })
    result["E_x_ef_sf"] = result.E * result.ef_sf
    result["cgi_change"] = (
        0.3 * result.cgi_start + 0.0001 * result.ef_sf + 0.02 * result.E
        - 0.000002 * result.E * result.ef_sf + 0.01 * result.age
        + 0.2 * result.sex.eq("M") + 0.01 * result.age * result.sex.eq("M")
        + 0.4 * result.dataset_root.eq("synthsr") + rng.normal(0, 0.2, n)
    )
    return result


COMBINATIONS = list(product([False, True], repeat=3))


@pytest.mark.parametrize("baseline,interaction,age_sex", COMBINATIONS)
def test_all_preset_combinations_match_patsy_and_direct_ols(baseline, interaction, age_sex):
    frame = rows()
    options = dict(include_baseline=baseline, include_ef_interaction=interaction, age_sex_interaction=age_sex)
    settings = FitSettings(sex_effect="fixed", model_variant="baseline_dose", **options)
    for null, fitter, validator in [(False, fit_feature, validate_feature_design), (True, fit_null, validate_null_design)]:
        spec = get_model_spec("fixed", model_variant="baseline_dose", sex_levels=["F", "M"], null=null, **options)
        observed, design = dmatrices(spec["fixed_formula"], frame, return_type="dataframe")
        assert spec["fixed_terms"] == design.columns.tolist()
        assert ("cgi_start" in spec["fixed_terms"]) == baseline
        assert ("E:ef_sf" in spec["fixed_terms"]) == (interaction and not null)
        assert "ef_sf" in spec["fixed_terms"]
        assert ("age:C(sex)[T.M]" in spec["fixed_terms"]) == age_sex
        assert spec["n_parameters"] == design.shape[1] + 1
        diagnostic = validator(frame, sex_effect="fixed", model_variant="baseline_dose", **options)
        assert diagnostic["design_rank"] == design.shape[1]
        coefficients, status = fitter(frame, settings)
        assert status["status"] == "ok", status
        expected = np.linalg.lstsq(design.to_numpy(), observed.to_numpy().ravel(), rcond=None)[0]
        np.testing.assert_allclose(coefficients.estimate, expected, atol=1e-9, rtol=1e-9)
    full = get_model_spec("fixed", model_variant="baseline_dose", sex_levels=["F", "M"], **options)
    null = get_model_spec("fixed", model_variant="baseline_dose", sex_levels=["F", "M"], null=True, **options)
    assert full["n_parameters"] - null["n_parameters"] == (2 if interaction else 1)


def test_defaults_preserve_ids_and_legacy_run_configuration():
    assert get_model_spec()["model_id"] == "continuous_age_sex_random_intercept_v1"
    assert get_model_spec(model_variant="baseline_dose")["model_id"] == "baseline_dose_continuous_age_sex_random_intercept_v1"
    all_ids = {get_model_spec("fixed", model_variant="baseline_dose", include_baseline=b,
                              include_ef_interaction=i, age_sex_interaction=a)["model_id"]
               for b, i, a in COMBINATIONS}
    assert len(all_ids) == 8
    config = run_configuration("fixed", asdict(FitSettings(sex_effect="fixed")))
    assert all(name not in config["fit_settings"] for name in (
        "model_variant", "include_baseline", "include_ef_interaction", "age_sex_interaction", "formula", "null_formula",
    ))
    assert config["feature_formula"] == "cgi_change ~ 1 + E + E:ef_sf + age + C(sex)"
    for name in ("include_baseline", "include_ef_interaction", "age_sex_interaction"):
        with pytest.raises(ValueError, match="Boolean"):
            FitSettings(**{name: "yes"})


def test_rank_validation_is_invariant_to_column_units_and_still_rejects_collinearity():
    frame = rows()
    for factor in (1e-12, 1, 1e12):
        data = frame.assign(E=frame.E * factor)
        status = validate_feature_design(data, sex_effect="fixed", model_variant="baseline_dose")
        assert status["design_rank"] == 7
    with pytest.raises(ValueError, match="Rank-deficient"):
        validate_feature_design(frame.assign(E=frame.age), sex_effect="fixed", model_variant="baseline_dose")


def test_random_age_by_sex_preset_remains_describable_but_is_rejected_for_fitting():
    frame = rows()
    settings = FitSettings(age_sex_interaction=True, model_variant="baseline_dose")
    spec = get_model_spec("random", data=frame, model_variant="baseline_dose", age_sex_interaction=True)
    assert spec["variance_components"] == {"sex": "0 + C(sex)"}
    assert "C(sex)[T.M]" in spec["fixed_terms"]
    assert "age:C(sex)[T.M]" in spec["fixed_terms"]
    with pytest.raises(RandomSexDesignConflict, match="explicit random full/null pair"):
        validate_feature_design(frame, model_variant="baseline_dose", age_sex_interaction=True)
    assert settings.age_sex_interaction


def test_sex_specific_pairs_override_shared_pair_without_rewriting_terms():
    shared = {"formula": "cgi_change ~ E + age + C(sex)", "null_formula": "cgi_change ~ age + C(sex)"}
    args = SimpleNamespace(sex_effect="both", **shared,
                           random_formula="cgi_change ~ E + age:C(sex)",
                           random_null_formula="cgi_change ~ age:C(sex)")
    resolved = resolve_formula_options_by_sex(args)
    assert resolved["fixed"] == resolve_formula_options(**shared)
    assert resolved["random"] == resolve_formula_options(formula=args.random_formula, null_formula=args.random_null_formula)
    assert "C(sex)" in resolved["fixed"]["formula"]
    assert "age:C(sex)" in resolved["random"]["formula"]
    assert resolve_formula_options_by_sex(SimpleNamespace(sex_effect="both")) == {
        mode: resolve_formula_options() for mode in ("fixed", "random")}


@pytest.mark.parametrize("attributes", [
    {"sex_effect": "both", "fixed_formula": "cgi_change ~ E"},
    {"sex_effect": "both", "random_null_formula": "cgi_change ~ age"},
    {"sex_effect": "fixed", "random_formula": "cgi_change ~ E", "random_null_formula": "cgi_change ~ 1"},
    {"sex_effect": "random", "fixed_formula": "cgi_change ~ E", "fixed_null_formula": "cgi_change ~ 1"},
    {"sex_effect": "both", "formula": "cgi_change ~ E"},
])
def test_incomplete_or_unselected_sex_overrides_fail(attributes):
    with pytest.raises(ValueError):
        resolve_formula_options_by_sex(SimpleNamespace(**attributes))


@pytest.mark.parametrize("rhs", ["age + C(sex)", "age + sex", "age + C(sex, Sum)",
                                  "0 + age + C(sex)", "age*C(sex)", "age + I(sex == 'M')"])
@pytest.mark.parametrize("link", ["identity", "log"])
def test_fixed_sex_intercept_span_is_rejected_for_random_models(rhs, link):
    frame = rows()
    options = {"formula": f"cgi_change ~ E + {rhs}", "null_formula": f"cgi_change ~ {rhs}"}
    for feature, validator in ((True, validate_feature_design), (False, validate_null_design)):
        with pytest.raises(RandomSexDesignConflict, match="fully spanned"):
            validator(frame, sex_effect="random", link_function=link, **options)
        assert validator(frame, sex_effect="fixed", link_function=link, **options)["design_rank"] > 0


def test_random_group_specific_slopes_and_common_intercept_are_allowed_in_any_units():
    options = {"formula": "cgi_change ~ E + age:C(sex)", "null_formula": "cgi_change ~ age:C(sex)"}
    for scale in (1e-12, 1., 1e12):
        frame = rows().assign(age=rows().age * scale)
        assert validate_feature_design(frame, sex_effect="random", **options)["n_fixed_effects"] == 4
        assert validate_null_design(frame, sex_effect="random", **options)["n_fixed_effects"] == 3


def test_custom_alias_transforms_and_categorical_covariates_have_exact_designs():
    frame = rows()
    full = "cgi_change ~ cgi_baseline + ef_sf + np.log(E) + age*C(sex) + C(dataset_root) + pulse_width_ms"
    null = "cgi_change ~ cgi_start + ef_sf + age*C(sex) + C(dataset_root) + pulse_width_ms"
    options = resolve_formula_options(formula=full, null_formula=null)
    spec = get_model_spec("fixed", model_variant="baseline_dose", data=frame, **options)
    assert "cgi_baseline" not in spec["fixed_formula"]
    assert spec["include_baseline"]
    assert spec["age_sex_interaction"]
    assert set(spec["cohort_extra_columns"]) == {"dataset_root", "pulse_width_ms"}
    assert "np" not in spec["required_columns"]
    assert spec["null_nested_in_full"]
    expected = dmatrices(spec["fixed_formula"], frame, return_type="dataframe")[1]
    assert spec["fixed_terms"] == expected.columns.tolist()
    assert get_model_spec("fixed", formula=full, null_formula=null)["fixed_terms"] is None
    coefficients, status = fit_feature(frame, FitSettings(sex_effect="fixed", model_variant="baseline_dose", **options))
    assert status["status"] == "ok", status
    estimates = np.linalg.lstsq(expected.to_numpy(), frame.cgi_change, rcond=None)[0]
    np.testing.assert_allclose(coefficients.estimate, estimates, atol=1e-9, rtol=1e-9)
    null_frame = canonical_cohort(frame, model_variant="baseline_dose", extra_columns=spec["cohort_extra_columns"])
    null_spec = get_model_spec("fixed", null=True, data=null_frame, model_variant="baseline_dose", **options)
    assert null_spec["fixed_terms"] is not None
    assert null_spec["null_nested_in_full"] is None
    null_coefficients, null_status = fit_null(null_frame, FitSettings(sex_effect="fixed", model_variant="baseline_dose", **options))
    assert null_status["status"] == "ok", null_status
    assert null_coefficients.term.tolist() == null_spec["fixed_terms"]


def test_custom_formula_is_exact_and_can_omit_age_sex_and_scale_factor():
    frame = rows()[["cgi_change", "E", "pulse_width_ms"]]
    options = resolve_formula_options(formula="cgi_change ~ E + pulse_width_ms", null_formula="cgi_change ~ pulse_width_ms")
    assert options["include_baseline"] is False
    spec = get_model_spec("fixed", data=frame, **options)
    assert spec["fixed_terms"] == ["Intercept", "E", "pulse_width_ms"]
    assert spec["required_columns"] == ["pulse_width_ms"]
    assert spec["age_effect"] == "absent"
    assert spec["sex_reference"] is None
    assert validate_feature_design(frame, sex_effect="fixed", **options)["n_parameters"] == 4
    coefficients, status = fit_feature(frame, FitSettings(sex_effect="fixed", **options))
    assert status["status"] == "ok", status
    assert coefficients.term.tolist() == spec["fixed_terms"]


def test_nonnested_custom_pairs_are_identified_without_being_rejected():
    frame = rows()
    spec = get_model_spec("fixed", data=frame, formula="cgi_change ~ E", null_formula="cgi_change ~ cgi_start")
    assert spec["null_nested_in_full"] is False
    assert validate_feature_design(frame, sex_effect="fixed", formula=spec["full_formula"], null_formula=spec["null_formula"])["null_nested_in_full"] is False


@pytest.mark.parametrize("full,null,match", [
    ("cgi_change ~ E", None, "both"),
    ("cgi_end ~ E", "cgi_change ~ 1", "outcome"),
    ("cgi_change ~ E + C(person_id)", "cgi_change ~ 1", "identifiers"),
    ("cgi_change ~ E + (1 | sex)", "cgi_change ~ 1", "R-style"),
])
def test_invalid_custom_specifications_fail_before_fitting(full, null, match):
    with pytest.raises(ValueError, match=match):
        FitSettings(sex_effect="fixed", formula=full, null_formula=null)


def test_reduced_formula_can_retain_roi_field_predictors():
    frame = rows()
    settings = FitSettings(sex_effect="fixed", formula="cgi_change ~ E + E_x_ef_sf + age",
                           null_formula="cgi_change ~ E + age")
    coefficients, status = fit_null(frame, settings)
    assert status["status"] == "ok"
    assert set(coefficients.term) == {"Intercept", "E", "age"}


def test_quoted_baseline_alias_and_formula_ids_are_stable():
    first = get_model_spec("fixed", formula="cgi_change ~ E + cgi_baseline", null_formula="cgi_change ~ cgi_baseline")
    second = get_model_spec("fixed", formula="cgi_change~ E+cgi_start", null_formula="cgi_change~cgi_start")
    assert first["model_id"] == second["model_id"]
    assert formula_columns("cgi_change ~ Q('cgi_baseline') + C(dataset_root) + np.log(E)") == ["cgi_start", "dataset_root", "E"]
    quoted = get_model_spec("fixed", formula="cgi_change ~ E + Q('cgi_baseline')", null_formula="cgi_change ~ Q('cgi_baseline')", data=rows())
    assert "Q('cgi_start')" in quoted["fixed_terms"]


def test_extra_cohort_covariates_hash_roundtrip_and_baseline_omission():
    frame = rows()
    extras = ["dataset_root", "pulse_width_ms"]
    cohort = canonical_cohort(frame, model_variant="baseline_dose", include_baseline=False, extra_columns=extras)
    assert "cgi_start" not in cohort
    reloaded = pd.read_csv(StringIO(cohort.to_csv(index=False)), float_precision="round_trip", keep_default_na=False)
    kwargs = dict(model_variant="baseline_dose", include_baseline=False, extra_columns=extras)
    require_same_cohort(cohort, reloaded, **kwargs)
    assert cohort_sha256(cohort, **kwargs) == cohort_sha256(reloaded, **kwargs)
    changed_baseline = frame.assign(cgi_start=frame.cgi_start + 100)
    assert cohort_sha256(frame, **kwargs) == cohort_sha256(changed_baseline, **kwargs)
    for column, value in [("dataset_root", "changed"), ("pulse_width_ms", 10)]:
        changed = cohort.copy()
        changed.loc[0, column] = value
        with pytest.raises(ValueError, match=column):
            require_same_cohort(cohort, changed, **kwargs)
        assert cohort_sha256(cohort, **kwargs) != cohort_sha256(changed, **kwargs)


def test_random_custom_exact_fixed_formula_does_not_add_sex_coefficients():
    frame = rows()
    spec = get_model_spec("random", data=frame, formula="cgi_change ~ E + ef_sf", null_formula="cgi_change ~ ef_sf")
    assert spec["fixed_terms"] == ["Intercept", "E", "ef_sf"]
    assert spec["n_parameters"] == 5
    assert spec["variance_components"] == {"sex": "0 + C(sex)"}
    explicit = get_model_spec("random", data=frame, formula="cgi_change ~ E + age*C(sex)", null_formula="cgi_change ~ age*C(sex)")
    assert explicit["age_sex_interaction"]
    assert "age:C(sex)[T.M]" in explicit["fixed_terms"]
