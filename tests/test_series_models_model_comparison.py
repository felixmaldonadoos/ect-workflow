"""Classical pair comparisons agree with independent statsmodels references."""

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from statsmodels.stats.diagnostic import compare_j

from series_models.model_comparison import COMPARISON_FIELDS, compare_model_pair


def observations(size=80, seed=401):
    rng = np.random.default_rng(seed)
    x, z, w = rng.normal(size=(3, size))
    return pd.DataFrame({"x": x, "z": z, "w": w,
                         "cgi_change": 0.6 + 0.7 * x - 0.4 * z + 0.3 * w + rng.normal(0, 0.8, size)})


def saved_status(fit, formula, model_id):
    return {"model_id": model_id, "converged": True, "status": "ok", "fit_backend": "ols",
            "sex_effect_choice": "fixed", "link_function": "identity", "distribution_family": "gaussian",
            "estimation_convention": "gaussian_ml", "coefficient_scale": "cgi_change",
            "fit_method": "ML", "reml": False, "fixed_formula": formula,
            "n_observations": int(fit.nobs), "n_fixed_effects": int(np.linalg.matrix_rank(fit.model.exog)),
            "design_rank": int(np.linalg.matrix_rank(fit.model.exog)),
            "residual_variance": fit.ssr / fit.nobs, "cohort_sha256": "same_saved_cohort"}


def pair(frame, full_formula, null_formula):
    full = smf.ols(full_formula, frame, missing="raise").fit()
    null = smf.ols(null_formula, frame, missing="raise").fit()
    kwargs = {"full_status": saved_status(full, full_formula, "full_model"),
              "null_status": saved_status(null, null_formula, "null_model"),
              "full_formula": full_formula, "null_formula": null_formula,
              "sex_effect": "fixed", "link_function": "identity"}
    return kwargs, full, null


def assert_schema(record):
    assert set(record) == set(COMPARISON_FIELDS)
    assert all(key.startswith("comparison_") for key in record)
    assert record["comparison_requested_method"] == "auto"
    assert record["comparison_full_model_id"] == "full_model"
    assert record["comparison_null_model_id"] == "null_model"
    if record["comparison_status"] == "ok" and record["comparison_method"] == "partial_f":
        assert np.isfinite(record["comparison_cohens_f_squared"])
    else:
        assert np.isnan(record["comparison_cohens_f_squared"])


def test_nested_partial_f_matches_independent_ols_comparison_and_unbiased_denominator():
    frame = observations()
    kwargs, full, null = pair(frame, "cgi_change ~ x + z", "cgi_change ~ x")
    result = compare_model_pair(frame, **kwargs)
    reference_f, reference_p, reference_df = full.compare_f_test(null)
    assert_schema(result)
    assert result["comparison_status"] == "ok"
    assert result["comparison_method"] == "partial_f"
    assert result["comparison_relation"] == "null_nested_in_full"
    assert result["comparison_f_statistic"] == pytest.approx(reference_f, rel=1e-10)
    assert result["comparison_f_p_value"] == pytest.approx(reference_p, rel=1e-10)
    assert result["comparison_f_df_num"] == reference_df
    assert result["comparison_f_df_den"] == full.df_resid
    ml_z_squared = full.params["z"] ** 2 / (full.normalized_cov_params.loc["z", "z"] * full.ssr / full.nobs)
    assert result["comparison_f_statistic"] == pytest.approx(ml_z_squared * full.df_resid / full.nobs)
    assert result["comparison_j_full_into_null_statistic"] is None


def test_nonnested_j_matches_both_reference_directions_and_augmented_df():
    frame = observations()
    kwargs, full, null = pair(frame, "cgi_change ~ x + z", "cgi_change ~ x + w")
    result = compare_model_pair(frame, **kwargs)
    assert_schema(result)
    assert result["comparison_status"] == "ok" and not result["comparison_partial"]
    assert result["comparison_method"] == "davidson_mackinnon_j"
    assert result["comparison_relation"] == "nonnested"
    for direction, alternative, base in (("full_into_null", full, null), ("null_into_full", null, full)):
        statistic, p_value = compare_j(alternative, base)
        prefix = "comparison_j_" + direction
        assert result[prefix + "_status"] == "ok"
        assert result[prefix + "_statistic"] == pytest.approx(statistic, rel=1e-10, abs=1e-10)
        assert result[prefix + "_p_value"] == pytest.approx(p_value, rel=1e-10, abs=1e-12)
        assert result[prefix + "_df_den"] == base.df_resid - 1
    assert result["comparison_f_statistic"] is None


@pytest.mark.parametrize("formulas", [("cgi_change ~ x + z", "cgi_change ~ x"),
                                      ("cgi_change ~ x + z", "cgi_change ~ x + w")])
def test_comparison_is_invariant_to_predictor_units(formulas):
    frame = observations()
    kwargs, _, _ = pair(frame, *formulas)
    reference = compare_model_pair(frame, **kwargs)
    changed = frame.assign(x=frame.x * 1e12, z=frame.z * 1e-9, w=frame.w * 1e6)
    result = compare_model_pair(changed, **kwargs)
    assert result["comparison_status"] == "ok", result
    for field in ("comparison_f_statistic", "comparison_f_p_value",
                  "comparison_j_full_into_null_statistic", "comparison_j_full_into_null_p_value",
                  "comparison_j_null_into_full_statistic", "comparison_j_null_into_full_p_value"):
        if reference[field] is not None:
            assert result[field] == pytest.approx(reference[field], rel=1e-9, abs=1e-10)


@pytest.mark.parametrize("full_formula,null_formula,relation", [
    ("cgi_change ~ x", "cgi_change ~ x + z", "full_nested_in_null"),
    ("cgi_change ~ x + z", "cgi_change ~ z + x", "equivalent"),
])
def test_reverse_nested_and_equivalent_pairs_do_not_become_fake_j_tests(full_formula, null_formula, relation):
    frame = observations()
    kwargs, _, _ = pair(frame, full_formula, null_formula)
    result = compare_model_pair(frame, **kwargs)
    assert_schema(result)
    assert result["comparison_status"] == "unavailable"
    assert result["comparison_relation"] == relation
    assert result["comparison_method"] == "none"
    assert result["comparison_f_statistic"] is None
    assert result["comparison_j_full_into_null_statistic"] is None


def test_equivalent_design_spaces_are_detected_without_matching_term_names():
    frame = observations().assign(renamed=lambda df: 7 * df.x)
    kwargs, _, _ = pair(frame, "cgi_change ~ x", "cgi_change ~ renamed")
    result = compare_model_pair(frame, **kwargs)
    assert result["comparison_relation"] == "equivalent"
    assert result["comparison_status"] == "unavailable"


def test_near_machine_rank_ambiguity_is_explicitly_unavailable():
    rng = np.random.default_rng(442)
    frame = pd.DataFrame({"x": 1 + 2.712e-14 * rng.normal(size=60), "cgi_change": rng.normal(size=60)})
    kwargs, _, _ = pair(frame, "cgi_change ~ x", "cgi_change ~ 1")
    result = compare_model_pair(frame, **kwargs)
    assert result["comparison_status"] == "unavailable"
    assert result["comparison_reason"] == "unstable_design_relation"
    assert result["comparison_relation"] == "undetermined"
    assert result["comparison_f_statistic"] is None


def test_one_unidentified_j_direction_preserves_the_other():
    rng = np.random.default_rng(72)
    raw = np.c_[np.ones(40), rng.normal(size=(40, 4))]
    orthogonal, _ = np.linalg.qr(raw)
    frame = pd.DataFrame({"x": orthogonal[:, 1], "z": orthogonal[:, 2], "w": orthogonal[:, 3],
                          "cgi_change": 1 + orthogonal[:, 1] + 0.8 * orthogonal[:, 2] + 0.4 * orthogonal[:, 4]})
    kwargs, _, _ = pair(frame, "cgi_change ~ x + z", "cgi_change ~ x + w")
    result = compare_model_pair(frame, **kwargs)
    assert result["comparison_relation"] == "nonnested"
    assert result["comparison_status"] == "ok" and result["comparison_partial"]
    assert result["comparison_j_full_into_null_status"] == "ok"
    assert result["comparison_j_null_into_full_status"] == "unavailable"
    assert result["comparison_j_null_into_full_reason"] == "alternative_prediction_in_base_span"
    assert result["comparison_j_null_into_full_statistic"] is None


def test_augmented_zero_residual_df_does_not_destroy_valid_opposite_direction():
    rng = np.random.default_rng(511)
    frame = pd.DataFrame(rng.normal(size=(5, 5)), columns=["x", "z", "w", "v", "cgi_change"])
    kwargs, _, _ = pair(frame, "cgi_change ~ x + z + w", "cgi_change ~ v")
    result = compare_model_pair(frame, **kwargs)
    assert result["comparison_relation"] == "nonnested"
    assert result["comparison_status"] == "ok" and result["comparison_partial"]
    assert result["comparison_j_full_into_null_status"] == "ok"
    assert result["comparison_j_null_into_full_status"] == "unavailable"
    assert result["comparison_j_null_into_full_df_den"] == 0
    assert "degrees_of_freedom" in result["comparison_j_null_into_full_reason"]


@pytest.mark.parametrize("sex_effect,link_function", [("fixed", "log"), ("random", "identity"), ("random", "log")])
def test_non_ols_models_have_explicit_unavailable_records_without_surrogate_fit(sex_effect, link_function):
    kwargs = {"full_status": {"model_id": "full_model", "converged": False},
              "null_status": {"model_id": "null_model", "converged": False},
              "full_formula": "cgi_change ~ absent_full", "null_formula": "cgi_change ~ absent_null",
              "sex_effect": sex_effect, "link_function": link_function}
    result = compare_model_pair(pd.DataFrame(), **kwargs)
    assert_schema(result)
    assert result["comparison_status"] == "unavailable"
    assert result["comparison_reason"] == "unsupported_non_ols_model"
    assert result["comparison_method"] == "none"
    assert result["comparison_full_rss"] is None


def test_valid_likelihood_is_not_blocked_by_coefficient_wald_failure():
    frame = observations()
    kwargs, full, null = pair(frame, "cgi_change ~ x + z", "cgi_change ~ x")
    for status in (kwargs["full_status"], kwargs["null_status"]):
        status.update(status="failed", inference_valid=False, error="Coefficient covariance unavailable")
    result = compare_model_pair(frame, **kwargs)
    assert result["comparison_status"] == "ok"
    assert result["comparison_f_p_value"] == pytest.approx(full.compare_f_test(null)[1])


@pytest.mark.parametrize("field,value", [("residual_variance", -1), ("converged", False), ("likelihood_valid", False)])
def test_ineligible_saved_fit_is_unavailable(field, value):
    frame = observations()
    kwargs, _, _ = pair(frame, "cgi_change ~ x + z", "cgi_change ~ x")
    kwargs["full_status"][field] = value
    result = compare_model_pair(frame, **kwargs)
    assert result["comparison_status"] == "unavailable"
    assert result["comparison_f_statistic"] is None


@pytest.mark.parametrize("field,value", [("estimation_convention", "gaussian_reml"),
                                        ("coefficient_scale", "log_mean_cgi_change"),
                                        ("cohort_sha256", "different_cohort"),
                                        ("n_observations", 99), ("residual_variance", 99)])
def test_inconsistent_pair_metadata_is_failed(field, value):
    frame = observations()
    kwargs, _, _ = pair(frame, "cgi_change ~ x + z", "cgi_change ~ x")
    kwargs["null_status"][field] = value
    result = compare_model_pair(frame, **kwargs)
    assert result["comparison_status"] == "failed"
    assert result["comparison_reason"]
    assert result["comparison_f_statistic"] is None


@pytest.mark.parametrize("change", ["missing_outcome", "missing_predictor", "nonfinite_outcome", "nonfinite_predictor", "boolean_outcome"])
def test_invalid_comparison_data_fails_without_dropping_rows(change):
    frame = observations()
    kwargs, _, _ = pair(frame, "cgi_change ~ x + z", "cgi_change ~ x")
    if change == "missing_outcome":
        frame = frame.drop(columns="cgi_change")
    elif change == "missing_predictor":
        frame = frame.drop(columns="z")
    elif change == "nonfinite_outcome":
        frame.loc[0, "cgi_change"] = np.nan
    elif change == "nonfinite_predictor":
        frame.loc[0, "z"] = np.inf
    else:
        frame["cgi_change"] = True
    result = compare_model_pair(frame, **kwargs)
    assert_schema(result)
    assert result["comparison_status"] == "failed"
    assert result["comparison_f_statistic"] is None


def test_perfect_prediction_does_not_create_a_fake_zero_p_value():
    frame = observations().assign(cgi_change=lambda df: 2 + 3 * df.x)
    kwargs, _, _ = pair(frame, "cgi_change ~ x + z", "cgi_change ~ x")
    result = compare_model_pair(frame, **kwargs)
    assert result["comparison_status"] == "unavailable"
    assert result["comparison_f_statistic"] is None


def test_disabled_comparison_is_complete_and_does_no_design_work():
    kwargs = {"full_status": {"model_id": "full_model"}, "null_status": {"model_id": "null_model"},
              "full_formula": "cgi_change ~ absent", "null_formula": "cgi_change ~ absent_other",
              "sex_effect": "fixed", "link_function": "identity", "method": "none"}
    result = compare_model_pair(pd.DataFrame(), **kwargs)
    assert set(result) == set(COMPARISON_FIELDS)
    assert result["comparison_requested_method"] == "none"
    assert result["comparison_reason"] == "disabled"
    assert result["comparison_f_statistic"] is None


def test_comparison_does_not_mutate_statuses_or_observations():
    frame = observations()
    original = frame.copy(deep=True)
    kwargs, _, _ = pair(frame, "cgi_change ~ x + z", "cgi_change ~ x + w")
    saved = deepcopy(kwargs)
    compare_model_pair(frame, **kwargs)
    pd.testing.assert_frame_equal(frame, original)
    assert kwargs == saved


def test_strict_partial_f_and_partial_r_squared_match_independent_reference():
    frame = observations()
    kwargs, full, null = pair(frame, "cgi_change ~ x + z + w", "cgi_change ~ x")
    result = compare_model_pair(frame, **kwargs, method="partial_f")
    reference_f, reference_p, reference_df = full.compare_f_test(null)
    assert result["comparison_requested_method"] == "partial_f"
    assert result["comparison_status"] == "ok"
    assert result["comparison_method"] == "partial_f"
    assert result["comparison_f_statistic"] == pytest.approx(reference_f, rel=1e-10)
    assert result["comparison_f_p_value"] == pytest.approx(reference_p, rel=1e-10)
    assert result["comparison_f_df_num"] == reference_df
    assert result["comparison_f_df_den"] == full.df_resid
    partial = (null.ssr - full.ssr) / null.ssr
    assert result["comparison_partial_r_squared"] == pytest.approx(partial, rel=1e-10)
    assert result["comparison_partial_r_squared"] == pytest.approx(
        reference_df * reference_f / (reference_df * reference_f + full.df_resid))


@pytest.mark.parametrize("method", ["auto", "partial_f"])
def test_cohens_f_squared_matches_independent_ols_r_squared_and_f(method):
    frame = observations()
    kwargs, full, null = pair(frame, "cgi_change ~ x + z + w", "cgi_change ~ x")
    result = compare_model_pair(frame, **kwargs, method=method)
    f_squared = result["comparison_cohens_f_squared"]
    assert result["comparison_status"] == "ok"
    assert f_squared == pytest.approx((full.rsquared - null.rsquared) / (1 - full.rsquared), rel=1e-10)
    assert f_squared == pytest.approx((null.ssr - full.ssr) / full.ssr, rel=1e-10)
    assert f_squared == pytest.approx(result["comparison_f_statistic"] *
        result["comparison_f_df_num"] / result["comparison_f_df_den"], rel=1e-10)


def test_cohens_f_squared_uses_rss_when_partial_r_squared_rounds_to_one():
    frame = observations()
    frame["cgi_change"] = 2 + 3 * frame.x + np.random.default_rng(12).normal(0, 1e-10, len(frame))
    kwargs, _, _ = pair(frame, "cgi_change ~ x + z", "cgi_change ~ z")
    result = compare_model_pair(frame, **kwargs, method="partial_f")
    assert result["comparison_status"] == "ok"
    assert result["comparison_partial_r_squared"] == 1.0
    assert np.isfinite(result["comparison_cohens_f_squared"])
    assert result["comparison_cohens_f_squared"] > 1e15


def test_valid_zero_cohens_f_squared_is_preserved():
    frame = pd.DataFrame({"x": [-1]*4 + [1]*4, "z": [-1,-1,1,1]*2,
                          "cgi_change": [-1,1]*4})
    kwargs, _, _ = pair(frame, "cgi_change ~ x + z", "cgi_change ~ x")
    result = compare_model_pair(frame, **kwargs, method="partial_f")
    assert result["comparison_status"] == "ok"
    assert result["comparison_f_statistic"] == 0
    assert result["comparison_cohens_f_squared"] == 0


@pytest.mark.parametrize("formulas", [
    ("cgi_change ~ x + z", "cgi_change ~ x + w"),
    ("cgi_change ~ x", "cgi_change ~ x + z"),
])
def test_strict_partial_f_rejects_non_nested_references_without_j_fallback(formulas):
    kwargs, _, _ = pair(observations(), *formulas)
    result = compare_model_pair(observations(), **kwargs, method="partial_f")
    assert result["comparison_status"] == "failed"
    assert result["comparison_reason"] == "partial_f_requires_null_nested_in_full"
    assert result["comparison_method"] == "partial_f"
    assert result["comparison_f_statistic"] is None
    assert result["comparison_partial_r_squared"] is None
    assert np.isnan(result["comparison_cohens_f_squared"])
    assert result["comparison_j_full_into_null_statistic"] is None
    assert result["comparison_j_null_into_full_statistic"] is None


def test_strict_partial_f_keeps_zero_placement_degrees_of_freedom_unavailable():
    frame = observations().assign(placement="BL")
    kwargs, _, _ = pair(frame, "cgi_change ~ x + z + C(placement)", "cgi_change ~ x + z")
    result = compare_model_pair(frame, **kwargs, method="partial_f")
    assert result["comparison_status"] == "unavailable"
    assert result["comparison_reason"] == "equivalent_model_spaces"
    assert result["comparison_f_p_value"] is None
    assert np.isnan(result["comparison_cohens_f_squared"])


def test_strict_partial_f_does_not_publish_a_rank_deficient_test():
    frame = observations().assign(duplicate=lambda data: 2 * data.x)
    kwargs, _, _ = pair(frame, "cgi_change ~ x + duplicate + z", "cgi_change ~ x")
    result = compare_model_pair(frame, **kwargs, method="partial_f")
    assert result["comparison_status"] == "unavailable"
    assert result["comparison_reason"] == "rank_deficient_full_design"
    assert result["comparison_f_p_value"] is None
    assert np.isnan(result["comparison_cohens_f_squared"])


def test_strict_partial_f_retains_empty_complete_case_cohort_as_unavailable():
    frame = observations()
    kwargs, _, _ = pair(frame, "cgi_change ~ x + z", "cgi_change ~ x")
    result = compare_model_pair(frame.iloc[:0], **kwargs, method="partial_f")
    assert result["comparison_status"] == "unavailable"
    assert result["comparison_reason"] == "no_complete_case_observations"
    assert result["comparison_n_observations"] == 0
    assert result["comparison_f_p_value"] is None
    assert result["comparison_partial_r_squared"] is None
    assert np.isnan(result["comparison_cohens_f_squared"])


@pytest.mark.parametrize("link,sex", [("log", "fixed"), ("identity", "random")])
def test_strict_partial_f_keeps_unsupported_models_explicitly_unavailable(link, sex):
    kwargs, _, _ = pair(observations(), "cgi_change ~ x + z", "cgi_change ~ x")
    kwargs.update(link_function=link, sex_effect=sex)
    result = compare_model_pair(observations(), **kwargs, method="partial_f")
    assert result["comparison_status"] == "unavailable"
    assert result["comparison_reason"] == "unsupported_non_ols_model"
    assert result["comparison_f_p_value"] is None
    assert np.isnan(result["comparison_cohens_f_squared"])
