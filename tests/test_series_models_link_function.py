"""Model identity and workflow adapters for Gaussian mean links."""

import json

import numpy as np
import pandas as pd
import pytest

from series_models.fitting import FitSettings, fit_feature, fit_null, validate_feature_design
from series_models.model_spec import get_model_spec, model_descriptor


def rows():
    rng = np.random.default_rng(2810)
    size = 80
    field = rng.uniform(0.1, 2.0, size)
    sex = np.tile(["F", "M"], size // 2)
    change = np.exp(.3 + .2 * field + .15 * (sex == "M")) + rng.normal(0, .3, size)
    change[:3] = [0, 0, -.25]
    return pd.DataFrame({"person_id": [f"p{i}" for i in range(size)], "series_num": 1,
                         "E": field, "age": rng.uniform(20, 70, size), "sex": sex,
                         "cgi_start": 5, "ef_sf": rng.uniform(.5, 2, size), "cgi_change": change})


def settings(**kwargs):
    return FitSettings(sex_effect="fixed", formula="cgi_change ~ E + C(sex)",
                       null_formula="cgi_change ~ C(sex)", **kwargs)


@pytest.mark.parametrize("sex", ["fixed", "random"])
@pytest.mark.parametrize("custom", [False, True])
def test_identity_ids_formulas_and_data_hashes_do_not_change(sex, custom):
    options = dict(formula="cgi_change ~ E + age", null_formula="cgi_change ~ age") if custom else {}
    old = get_model_spec(sex, data=rows(), **options)
    identity = get_model_spec(sex, data=rows(), link_function="identity", **options)
    logarithmic = get_model_spec(sex, data=rows(), link_function="log", **options)
    assert old == identity
    assert logarithmic["fixed_formula"] == identity["fixed_formula"]
    assert logarithmic["fixed_terms"] == identity["fixed_terms"]
    assert logarithmic["n_parameters"] == identity["n_parameters"]
    assert logarithmic["model_id"] != identity["model_id"]
    assert logarithmic["model_id"] != get_model_spec(sex, null=True, link_function="log", **options)["model_id"]
    assert logarithmic["fit_backend"] == "scipy_gaussian_log_ml"
    assert logarithmic["distribution_family"] == "gaussian"
    assert not logarithmic["patient_random_effect"]
    assert logarithmic["cohort_extra_columns"] == identity["cohort_extra_columns"]


@pytest.mark.parametrize("invalid", [None, True, "gamma", "LOG", "logit"])
def test_unsupported_links_rejected_before_fitting(invalid):
    with pytest.raises(ValueError, match="link_function"):
        get_model_spec(link_function=invalid)
    with pytest.raises(ValueError, match="link_function"):
        FitSettings(link_function=invalid)


def test_log_reml_is_rejected_and_legacy_defaults_retained():
    from dataclasses import asdict
    from series_models.run_layout import run_configuration

    assert FitSettings().link_function == "identity"
    assert FitSettings().optimizer == "powell"
    assert FitSettings(link_function="log").optimizer == "lbfgsb"
    with pytest.raises(ValueError, match="REML"):
        FitSettings(link_function="log", reml=True)
    assert model_descriptor("random", "log")["estimation_convention"] == "marginal_ml_adaptive_quadrature"
    legacy = asdict(FitSettings())
    legacy.pop("link_function")
    assert run_configuration("random", legacy) == run_configuration("random", asdict(FitSettings()))


def test_fixed_identity_explicit_and_omitted_are_numerically_identical():
    frame = rows()
    default_coefs, default_status = fit_feature(frame, settings())
    coefs, status = fit_feature(frame, settings(link_function="identity"))
    pd.testing.assert_frame_equal(coefs, default_coefs)
    assert status == default_status


def test_fixed_log_adapter_retains_rows_and_matches_independent_least_squares():
    from scipy.optimize import least_squares
    from series_models.model_spec import formula_design

    frame = rows()
    before = frame.copy(deep=True)
    spec = get_model_spec("fixed", formula=settings().formula, null_formula=settings().null_formula,
                          data=frame, link_function="log")
    design = formula_design(spec["fixed_formula"], frame).to_numpy(float)
    reference = least_squares(lambda beta: np.exp(design @ beta) - frame.cgi_change.to_numpy(),
                              np.zeros(design.shape[1]), xtol=1e-13, gtol=1e-13, ftol=1e-13)
    coefficients, status = fit_feature(frame, settings(link_function="log"))
    assert status["status"] == "ok", status
    assert status["likelihood_valid"] and status["inference_valid"]
    np.testing.assert_allclose(coefficients.estimate, reference.x, atol=2e-5, rtol=2e-5)
    variance = np.mean(reference.fun ** 2)
    expected_ll = -.5 * len(frame) * (np.log(2 * np.pi * variance) + 1)
    assert status["log_likelihood"] == pytest.approx(expected_ll, abs=1e-6)
    assert status["residual_variance"] == pytest.approx(variance, rel=1e-5)
    assert status["aic"] == pytest.approx(-2 * expected_ll + 2 * spec["n_parameters"], abs=2e-6)
    assert status["n_observations"] == len(frame)
    assert status["coefficient_scale"] == "log_mean_cgi_change"
    assert coefficients.inference_method.eq("asymptotic_normal_wald_observed_information").all()
    assert len(json.loads(status["point_coefficients"])) == len(coefficients)
    pd.testing.assert_frame_equal(frame, before)


def test_bound_warnings_do_not_reject_a_valid_fit_and_null_needs_no_field():
    frame = rows().assign(cgi_start=1)
    coefs, status = fit_feature(frame, settings(link_function="log"))
    assert status["status"] == "ok", status
    assert status["prediction_outside_bounds_count"] == len(frame)
    assert "PredictionBoundsWarning" in status["warnings"]
    null_coefs, null_status = fit_null(frame.drop(columns="E"), settings(link_function="log"))
    assert null_status["status"] == "ok", null_status
    assert "E" not in null_coefs.term.tolist()


def test_log_design_validation_does_not_change_the_design():
    frame = rows()
    expected = validate_feature_design(frame)
    actual = validate_feature_design(frame, link_function="log")
    assert expected == actual
