"""Independent numerical checks for Gaussian/log marginal maximum likelihood."""

import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import least_squares, minimize
from scipy.optimize._numdiff import approx_derivative

from series_models.gaussian_log import (
    NumericalError, _evaluate, _marginal_group, _posterior_modes,
    _select_validated_candidate, fit_gaussian_log,
)


def fixed_rows():
    rng = np.random.default_rng(942)
    x = np.linspace(-1, 1, 32)
    design = np.c_[np.ones(len(x)), x, x * x]
    outcome = np.exp(design @ np.array([0.4, 0.35, -0.1])) + rng.normal(0, 0.6, len(x))
    outcome[0], outcome[1] = -0.25, 0.0
    return design, outcome


def multicovariate_rows():
    rng = np.random.default_rng(419)
    size = 36
    field = rng.uniform(0.1, 2, size)
    age = rng.uniform(20, 70, size)
    factor = rng.uniform(0.5, 2.5, size)
    baseline = rng.integers(4, 8, size)
    sex = np.tile([0, 1], size // 2)
    y = np.exp(0.1 + 0.25 * field + 0.002 * age + 0.04 * factor + np.where(sex, 0.3, -0.3))
    y += rng.normal(0, 0.15, size)
    y[:2] = [0, -0.1]
    return np.c_[np.ones(size), sex, baseline, factor, field, age], y, sex


def scalar_group_likelihood(beta, log_sigma, variance, X, y, *, shift=0.0, split=None):
    """Direct scalar integration, independent of production derivatives/modes."""
    eta = X @ beta
    sigma2 = math.exp(2 * log_sigma)
    constant = -len(y) * (0.5 * math.log(2 * math.pi) + log_sigma)

    def integrand(b):
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            mu = np.exp(eta + b)
            residual = y - mu
            value = constant - (residual @ residual) / (2 * sigma2)
            value -= b * b / (2 * variance) + 0.5 * math.log(2 * math.pi * variance)
            return float(np.exp(value + shift))

    intervals = [(-np.inf, np.inf)] if split is None else [(-np.inf, split), (split, np.inf)]
    mass = sum(quad(integrand, low, high, epsabs=1e-12, epsrel=1e-10, limit=500)[0]
               for low, high in intervals)
    return math.log(mass) - shift


def test_fixed_fit_matches_independent_nonlinear_ml_and_observed_covariance():
    X, y = fixed_rows()
    reference = least_squares(lambda beta: np.exp(X @ beta) - y,
                              np.array([0.0, 0.0, 0.0]),
                              xtol=1e-14, ftol=1e-14, gtol=1e-13, max_nfev=1000)
    variance = float(reference.fun @ reference.fun / len(y))
    likelihood = -len(y) / 2 * (math.log(2 * math.pi * variance) + 1)
    fitted = fit_gaussian_log(X, y)
    assert fitted["converged"] and fitted["likelihood_valid"] and fitted["inference_valid"], fitted
    assert fitted["settings"]["optimizer"] == "lbfgsb"
    np.testing.assert_allclose(fitted["beta"], reference.x, rtol=1e-6, atol=1e-7)
    assert fitted["residual_variance"] == pytest.approx(variance, rel=1e-10)
    assert fitted["log_likelihood"] == pytest.approx(likelihood, abs=1e-10)
    theta = np.r_[fitted["beta"], math.log(math.sqrt(variance))]
    information = -approx_derivative(lambda values: _evaluate(values, X, y).score, theta, method="3-point")
    np.testing.assert_allclose(fitted["covariance"], np.linalg.inv(information)[:3, :3], rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(fitted["fitted_mean"], np.exp(X @ fitted["beta"]))
    assert fitted["diagnostics"]["n_parameters"] == 4


def test_multicovariate_fixed_ml_reaches_strict_score_tolerance():
    X, y, _ = multicovariate_rows()
    fitted = fit_gaussian_log(X, y)
    assert fitted["converged"] and fitted["likelihood_valid"] and fitted["inference_valid"], fitted
    assert fitted["diagnostics"]["projected_score"] <= 1e-6


def test_group_marginal_likelihood_score_and_hessian_match_independent_calculations():
    X = np.c_[np.ones(8), np.linspace(-1, 1, 8)]
    y = np.array([0, -0.2, 1, 2, 2, 3, 3, 4.0])
    theta = np.array([0.4, 0.2, 0.1, 0.4])
    fit = _marginal_group(theta[:2], theta[2], theta[3], X, y, hessian=True, tight=True)
    reference = scalar_group_likelihood(theta[:2], theta[2], theta[3], X, y)
    assert fit.log_likelihood == pytest.approx(reference, abs=1e-8)
    gradient = approx_derivative(
        lambda values: scalar_group_likelihood(values[:2], values[2], values[3], X, y),
        theta, method="3-point",
    ).ravel()
    hessian = approx_derivative(
        lambda values: _marginal_group(values[:2], values[2], values[3], X, y, tight=True).score,
        theta, method="3-point",
    )
    np.testing.assert_allclose(fit.score, gradient, rtol=1e-6, atol=2e-7)
    np.testing.assert_allclose(fit.hessian, hessian, rtol=1e-6, atol=3e-6)


def test_global_integration_retains_both_widely_separated_posterior_modes():
    X, y = np.ones((1, 1)), np.array([10.0])
    beta, log_sigma, variance = np.array([-10.0]), 0.0, 1.5
    _, _, modes, minima, _ = _posterior_modes(X @ beta, y, log_sigma, variance)
    assert len(modes) == 2 and len(minima) == 1
    assert modes[0][0] + 10 < 0.01  # Coordinate t = eta + b, so this mode has b near zero.
    assert modes[1][0] + 10 > 10
    fit = _marginal_group(beta, log_sigma, variance, X, y, hessian=True, predictions=True, tight=True)
    reference = scalar_group_likelihood(beta, log_sigma, variance, X, y, shift=50, split=6)
    assert fit.n_modes == 2
    assert fit.log_likelihood == pytest.approx(reference, abs=1e-8)
    assert np.isfinite(fit.hessian).all()
    assert 0 < fit.fitted_mean[0] < 10


def test_heat_identity_gives_finite_one_sided_variance_derivative_at_zero():
    X = np.c_[np.ones(8), np.linspace(-1, 1, 8)]
    y = np.array([0, 1, 1, 2, 2, 3, 3, 4.0])
    base = _marginal_group(np.array([0.4, 0.2]), 0.1, 0, X, y, hessian=True)
    step = 1e-7
    near = _marginal_group(np.array([0.4, 0.2]), 0.1, step, X, y, tight=True)
    assert np.isfinite(base.score).all() and np.isfinite(base.hessian).all()
    assert (near.log_likelihood - base.log_likelihood) / step == pytest.approx(base.score[-1], abs=5e-5)


def test_random_boundary_has_valid_ml_but_no_wald_and_no_fixed_sex_substitution():
    y = np.tile([0.0, 1.0, 2.0, 3.0], 2)
    X = np.ones((len(y), 1))
    fitted = fit_gaussian_log(X, y, groups=np.repeat(["F", "M"], 4), maxiter=200)
    assert fitted["converged"] and fitted["likelihood_valid"], fitted
    assert fitted["sex_variance"] <= 1e-8
    assert fitted["beta"].shape == (1,)
    assert fitted["beta"][0] == pytest.approx(math.log(1.5), abs=1e-7)
    assert fitted["residual_variance"] == pytest.approx(1.25, abs=1e-8)
    assert not fitted["inference_valid"] and fitted["covariance"] is None
    assert fitted["diagnostics"]["n_parameters"] == 3
    assert fitted["diagnostics"]["sex_variance_boundary"]
    assert any("boundary" in warning for warning in fitted["warnings"])
    assert fitted["backend_version"] == "2"
    assert fitted["diagnostics"]["validated_convergence"]
    assert fitted["diagnostics"]["boundary_candidate_selected"]
    assert fitted["diagnostics"]["boundary_kkt_valid"]
    assert fitted["diagnostics"]["boundary_variance_score"] <= 1e-6


def test_random_exact_boundary_polishes_its_own_regular_design_at_same_tolerance():
    # This low-level numerical fixture deliberately spans group intercepts.
    # Workflow preflight separately rejects that scientific specification.
    X, y, groups = multicovariate_rows()
    reference = fit_gaussian_log(X, y)
    fitted = fit_gaussian_log(X, y, groups=groups)
    assert fitted["converged"] and fitted["likelihood_valid"], fitted
    assert fitted["sex_variance"] == 0.0
    assert not fitted["inference_valid"] and fitted["covariance"] is None
    np.testing.assert_allclose(fitted["beta"], reference["beta"], rtol=1e-6, atol=1e-7)
    assert fitted["log_likelihood"] == pytest.approx(reference["log_likelihood"], abs=1e-8)
    assert fitted["diagnostics"]["projected_score"] <= 1e-6
    assert fitted["diagnostics"]["optimizer_polish_attempts"] >= 1
    assert fitted["diagnostics"]["optimizer_polish_total_iterations"] >= 1
    assert fitted["diagnostics"]["n_parameters"] == X.shape[1] + 2
    assert fitted["diagnostics"]["boundary_kkt_valid"]


def test_likelihood_boundary_tie_does_not_clamp_genuinely_better_small_variance():
    def candidate(variance, likelihood):
        return {"sex_variance": variance, "log_likelihood": likelihood,
                "diagnostics": {"boundary_kkt_valid": True if variance == 0 else None}}

    boundary = candidate(0.0, -10.0)
    interior = candidate(0.1, -10.0 + 5e-9)
    assert _select_validated_candidate([interior, boundary]) is boundary
    assert boundary["diagnostics"]["likelihood_tie_tolerance"] == 1e-8
    tiny_better = candidate(5e-9, -10.0 + 2e-8)
    assert _select_validated_candidate([tiny_better, boundary]) is tiny_better
    assert tiny_better["sex_variance"] == 5e-9


def test_random_fit_matches_scalar_integrated_ml_and_prediction_conventions():
    rng = np.random.default_rng(320)
    groups = np.repeat(["a", "b", "c"], 5)
    X = np.ones((15, 1))
    y = np.exp(np.repeat([-0.3, 0.4, 0.9], 5)) + rng.normal(0, 0.15, 15)
    fitted = fit_gaussian_log(X, y, groups=groups, maxiter=300)
    assert fitted["converged"] and fitted["likelihood_valid"] and fitted["inference_valid"], fitted
    assert fitted["sex_variance"] > 1e-8
    assert not fitted["diagnostics"]["boundary_candidate_selected"]
    theta = np.r_[fitted["beta"], 0.5 * math.log(fitted["residual_variance"]), fitted["sex_variance"]]

    def objective(values):
        if values[-1] <= 0:
            return np.inf
        return -sum(scalar_group_likelihood(values[:1], values[1], values[2], X[groups == level], y[groups == level], shift=10)
                    for level in ("a", "b", "c"))

    reference = minimize(objective, theta + np.array([0.02, 0.02, 0.01]), method="Nelder-Mead",
                         options={"maxiter": 150, "xatol": 1e-7, "fatol": 1e-8})
    assert reference.success
    assert fitted["log_likelihood"] == pytest.approx(-reference.fun, abs=1e-6)
    np.testing.assert_allclose(theta, reference.x, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(fitted["marginal_mean"], np.exp(X @ fitted["beta"] + fitted["sex_variance"] / 2))
    np.testing.assert_allclose(fitted["conditional_zero_mean"], np.exp(X @ fitted["beta"]))
    assert fitted["diagnostics"]["fitted_mean_basis"] == "posterior_mean_given_observed_group"
    assert fitted["fitted_mean"][groups == "a"].mean() < fitted["fitted_mean"][groups == "c"].mean()


def test_internal_scaling_preserves_supplied_coefficient_and_covariance_units():
    X, y = fixed_rows()
    reference = fit_gaussian_log(X, y)
    units = np.array([1.0, 1e9, 1e-6])
    changed = fit_gaussian_log(X * units, y)
    assert changed["inference_valid"], changed
    np.testing.assert_allclose(changed["beta"] * units, reference["beta"], rtol=2e-6, atol=1e-7)
    np.testing.assert_allclose(changed["covariance"] * np.outer(units, units), reference["covariance"], rtol=2e-6, atol=1e-8)
    assert changed["log_likelihood"] == pytest.approx(reference["log_likelihood"], abs=1e-10)


@pytest.mark.parametrize("changes", [np.zeros(8), -np.arange(1.0, 9.0)])
def test_nonexistent_finite_intercept_mle_is_reported_without_shifting_outcome(changes):
    result = fit_gaussian_log(np.ones((8, 1)), changes)
    assert not result["converged"] and not result["likelihood_valid"]
    assert result["beta"] is None
    assert "No finite Gaussian/log ML solution" in result["errors"][0]


def test_perfect_fit_and_overflow_are_explicit_numerical_failures():
    result = fit_gaussian_log(np.ones((8, 1)), np.full(8, 2.0))
    assert not result["likelihood_valid"]
    assert "positive-residual-variance" in result["errors"][0]
    with pytest.raises(NumericalError, match="Nonfinite conditional"):
        _evaluate(np.array([1000.0, 0.0]), np.ones((8, 1)), np.ones(8))


@pytest.mark.parametrize("intercept", [True, False])
def test_escaping_negative_stratum_does_not_produce_valid_likelihood_or_wald(intercept):
    stratum = np.repeat([0.0, 1.0], 4)
    X = np.c_[np.ones(8), stratum] if intercept else np.c_[1 - stratum, stratum]
    y = np.array([-1, -2, -1, -2, 1, 2, 1, 2.0])
    result = fit_gaussian_log(X, y)
    assert not result["likelihood_valid"] and not result["inference_valid"]
    assert result["covariance"] is None
    assert result["settings"]["information_tolerance"] == 1e-10
    assert any("escaping" in text or "nonidentifiable" in text for text in result["warnings"])


@pytest.mark.parametrize("kind", ["nonfinite", "rank", "groups", "single_group", "initial", "iterations"])
def test_invalid_inputs_fail_before_fitting(kind):
    X, y = fixed_rows()
    options = {}
    if kind == "nonfinite":
        y[0] = np.nan
    elif kind == "rank":
        X[:, 2] = X[:, 1]
    elif kind == "groups":
        options["groups"] = ["F"] * (len(y) - 1) + [None]
    elif kind == "single_group":
        options["groups"] = ["F"] * len(y)
    elif kind == "initial":
        options["initial"] = {"beta": [0, np.inf, 0]}
    else:
        options["maxiter"] = 0
    with pytest.raises(ValueError):
        fit_gaussian_log(X, y, **options)


def test_supplied_initial_beta_variances_and_parameter_units_are_accepted():
    X, y = fixed_rows()
    result = fit_gaussian_log(X, y, initial={"beta": [0.4, 0.2, 0], "residual_variance": 0.5,
                                             "sex_variance": None})
    assert result["likelihood_valid"] and result["inference_valid"], result


def test_iteration_limit_does_not_become_successful_inference():
    X, y = fixed_rows()
    result = fit_gaussian_log(X, y, maxiter=1)
    assert not result["converged"]
    assert not result["likelihood_valid"]
    assert not result["inference_valid"]
    assert result["covariance"] is None


def test_random_iteration_limit_is_not_rescued_by_unvalidated_boundary_candidate():
    X, y = fixed_rows()
    result = fit_gaussian_log(X, y, groups=np.tile(["F", "M"], len(y) // 2), maxiter=1)
    assert not result["converged"] and not result["likelihood_valid"]
    assert not result["diagnostics"]["validated_convergence"]
    assert not result["inference_valid"] and result["covariance"] is None
