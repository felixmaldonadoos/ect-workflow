"""Gaussian log-mean regression and one-factor random-intercept ML fits.

The response is never transformed.  Random intercepts are integrated out using
deterministic, globally mode-split adaptive quadrature.  The variance derivative
uses the Gaussian heat identity, including its right limit at variance zero.
All fitted coefficients and covariance matrices are returned in supplied units.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.integrate import quad_vec
from scipy.optimize import brentq, least_squares, minimize
from scipy.special import logsumexp


BACKEND = "scipy_gaussian_log_ml"
BACKEND_VERSION = "2"
_LOG_SQRT_2PI = 0.5 * np.log(2 * np.pi)
_SCORE_TOLERANCE = 1e-6
_INFORMATION_TOLERANCE = 1e-10
_LIKELIHOOD_TIE_TOLERANCE = 1e-8
_QUAD_OPTIONS = {"epsabs": 1e-10, "epsrel": 1e-8}
_TIGHT_QUAD_OPTIONS = {"epsabs": 1e-12, "epsrel": 1e-10}


class NumericalError(RuntimeError):
    """An attempted parameter vector cannot be evaluated reliably."""


@dataclass
class _Evaluation:
    log_likelihood: float
    score: np.ndarray
    hessian: np.ndarray | None = None
    fitted_mean: np.ndarray | None = None
    mode_mean: np.ndarray | None = None
    n_modes: int = 0
    quadrature_error: float = 0.0


def _positive_definite(matrix, *, information=False):
    matrix = np.asarray(matrix, dtype=float)
    if not np.isfinite(matrix).all() or not np.allclose(matrix, matrix.T, rtol=1e-8, atol=1e-12):
        raise NumericalError("Observed information is nonfinite or nonsymmetric")
    diagonal = np.diag(matrix)
    if np.any(diagonal <= 0):
        raise NumericalError("Observed information has a nonpositive diagonal")
    scales = np.sqrt(diagonal)
    normalized = matrix / np.outer(scales, scales)
    normalized = (normalized + normalized.T) / 2
    minimum = float(np.linalg.eigvalsh(normalized).min())
    if minimum <= 0:
        raise NumericalError("Observed information is not positive definite")
    if information and (
        minimum <= _INFORMATION_TOLERANCE
        or float(diagonal.min()) <= _INFORMATION_TOLERANCE
        or float(np.linalg.eigvalsh((matrix + matrix.T) / 2).min()) <= _INFORMATION_TOLERANCE
    ):
        raise NumericalError("Numerically nonidentifiable Gaussian/log fit or escaping log-mean coefficients")
    np.linalg.cholesky(normalized)
    return minimum


def _conditional(eta, X, y, log_sigma, *, hessian=False, variance_score=False):
    """Conditional log density, score, and density-ratio second derivatives."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        sigma = np.exp(log_sigma)
        ys = y / sigma
        ms = np.exp(eta - log_sigma)
        residual = ys - ms
        rss = float(residual @ residual)
        likelihood = -len(y) * (_LOG_SQRT_2PI + log_sigma) - 0.5 * rss
    if not np.isfinite(likelihood):
        raise NumericalError("Nonfinite conditional Gaussian likelihood")
    product = ys * ms
    square = ms * ms
    first = product - square
    second = product - 2 * square
    score_a = np.r_[X.T @ first, -len(y) + rss]
    l1, l2 = float(first.sum()), float(second.sum())
    k2 = l2 + l1 * l1
    score = np.r_[score_a, k2 / 2] if variance_score else score_a
    if not np.isfinite(score).all():
        raise NumericalError("Nonfinite conditional Gaussian score")
    if not hessian:
        return float(likelihood), score, None
    aa = np.empty((len(score_a), len(score_a)))
    aa[:-1, :-1] = X.T @ (second[:, None] * X)
    aa[:-1, -1] = aa[-1, :-1] = -2 * score_a[:-1]
    aa[-1, -1] = -2 * rss
    if not variance_score:
        # These are density-ratio derivatives, not log-density derivatives.
        return float(likelihood), score, aa + np.outer(score_a, score_a)
    l3 = float((product - 4 * square).sum())
    l4 = float((product - 8 * square).sum())
    score_b = np.r_[X.T @ second, -2 * l1]
    score_bb = np.r_[X.T @ (product - 4 * square), -2 * l2]
    moment = np.empty((len(score), len(score)))
    moment[:-1, :-1] = aa + np.outer(score_a, score_a)
    moment[:-1, -1] = moment[-1, :-1] = (
        score_bb + 2 * score_b * l1 + score_a * k2
    ) / 2
    moment[-1, -1] = (l4 + 4 * l3 * l1 + 3 * l2 * l2 + 6 * l2 * l1 * l1 + l1**4) / 4
    if not np.isfinite(moment).all():
        raise NumericalError("Nonfinite conditional Gaussian information moments")
    return float(likelihood), score, moment


def _posterior_modes(eta, y, log_sigma, variance):
    """Find every posterior mode and antimode using analytic curvature roots.

    The amplitude coordinate t = max(eta) + b keeps the sufficient statistics
    finite even if individual trial linear predictors have large magnitudes.
    The derivative has at most three roots; its monotone intervals are known
    from a quadratic equation in exp(t - log_sigma).
    """
    pivot = float(np.max(eta))
    relative = np.exp(eta - pivot)
    ys = y * np.exp(-log_sigma)
    a = float(ys @ relative)
    b = float(relative @ relative)
    if not np.isfinite(a) or not np.isfinite(b) or b <= 0:
        raise NumericalError("Invalid posterior sufficient statistics")

    def derivative(t):
        z = t - log_sigma
        prior = (t - pivot) / variance
        # Multiplying by exp(-2*z) for z >= 0 preserves roots and signs.
        if z >= 0:
            return a * np.exp(-z) - b - prior * np.exp(-2 * z)
        return a * np.exp(z) - b * np.exp(2 * z) - prior

    def height_curvature(t):
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            amplitude = np.exp(t - log_sigma)
            means = relative * amplitude
            residual = ys - means
            prior = (t - pivot) / np.sqrt(variance)
            height = -len(y) * (_LOG_SQRT_2PI + log_sigma) - 0.5 * (
                float(residual @ residual) + prior * prior
            )
            curvature = a * amplitude - 2 * b * amplitude * amplitude - 1 / variance
        return float(height), float(curvature)

    critical = []
    discriminant = a * a - 8 * b / variance
    if not np.isfinite(discriminant):
        raise NumericalError("Nonfinite posterior-curvature discriminant")
    if a > 0 and discriminant > 0:
        root = math.sqrt(discriminant)
        # Rationalize the small root to avoid subtracting similar quantities.
        critical = [log_sigma + math.log(2 / (variance * (a + root))),
                    log_sigma + math.log((a + root) / (4 * b))]
    step = max(1.0, math.sqrt(variance))
    if a > 0:
        rss_optimum = log_sigma + math.log(a / b)
        low, high = min(pivot, rss_optimum) - step, max(pivot, rss_optimum) + step
    else:
        low, high = pivot - step, pivot + step
    for _ in range(64):
        if derivative(low) > 0:
            break
        step *= 2
        low -= step
    else:
        raise NumericalError("Could not bracket the lower posterior tail")
    for _ in range(64):
        if derivative(high) < 0:
            break
        step *= 2
        high += step
    else:
        raise NumericalError("Could not bracket the upper posterior tail")
    cuts = sorted({low, high, *(point for point in critical if low < point < high)})
    maxima, minima = [], []
    for left, right in zip(cuts[:-1], cuts[1:]):
        fl, fr = derivative(left), derivative(right)
        if not np.isfinite(fl) or not np.isfinite(fr):
            raise NumericalError("Nonfinite posterior root bracket")
        if fl == 0:
            candidate = left
        elif fr == 0:
            candidate = right
        elif np.signbit(fl) == np.signbit(fr):
            continue
        else:
            candidate = brentq(derivative, left, right, xtol=1e-12, rtol=1e-14)
        height, curvature = height_curvature(candidate)
        if not np.isfinite(height) or not np.isfinite(curvature):
            raise NumericalError("Nonfinite posterior stationary point")
        if fl == 0 or fr == 0:
            # A stationary point exactly at a curvature root can merely touch
            # zero without changing sign. It is then neither a mode nor a
            # basin boundary. Classify both sides instead of inventing a mode.
            delta = 1e-5 * min(1.0, math.sqrt(variance))
            if len(critical) == 2:
                delta = min(delta, (critical[1] - critical[0]) / 4)
            before, after = derivative(candidate - delta), derivative(candidate + delta)
            if np.signbit(before) == np.signbit(after):
                continue
            maximum = before > 0 and after < 0
        else:
            maximum = fl > 0 and fr < 0
        target = maxima if maximum else minima
        if not target or abs(candidate - target[-1][0]) > 1e-9:
            target.append((float(candidate), height, curvature))
    if not maxima or len(maxima) != len(minima) + 1:
        raise NumericalError("Could not resolve all posterior modes")
    return pivot, relative, maxima, [point[0] for point in minima], height_curvature


def _marginal_group(beta, log_sigma, variance, X, y, *, hessian=False, predictions=False, tight=False):
    """Numerically integrated group likelihood and analytic derivative moments."""
    eta = X @ beta
    if not np.isfinite(eta).all() or not np.isfinite(log_sigma) or variance < 0 or not np.isfinite(variance):
        raise NumericalError("Nonfinite log-mean parameters")
    if variance == 0:
        ll, score, moment = _conditional(eta, X, y, log_sigma, hessian=hessian, variance_score=True)
        means = np.exp(eta) if predictions else None
        info = moment - np.outer(score, score) if hessian else None
        return _Evaluation(ll, score, info, means, means, n_modes=1)
    pivot, relative, modes, minima, height_curvature = _posterior_modes(eta, y, log_sigma, variance)
    q = len(beta) + 2
    dimension = 1 + q + (q * q if hessian else 0) + (len(y) if predictions else 0)
    bounds = [-np.inf, *minima, np.inf]
    log_masses, averages, relative_errors = [], [], []
    quad_options = _TIGHT_QUAD_OPTIONS if tight else _QUAD_OPTIONS
    for index, (mode, height, curvature) in enumerate(modes):
        scale = min(math.sqrt(variance), 1 / math.sqrt(-curvature)) if curvature < 0 else math.sqrt(variance)

        def integrand(z):
            t = mode + scale * z
            current_height, _ = height_curvature(t)
            with np.errstate(under="ignore"):
                weight = np.exp(current_height - height)
            # Test density before forming polynomial derivative moments.  This
            # is ordinary floating-point underflow, not a clipped predictor.
            if weight == 0:
                return np.zeros(dimension)
            if not np.isfinite(weight) or current_height - height > 1e-5:
                raise NumericalError("Invalid posterior integration center")
            node_eta = (eta - pivot) + t
            _, score, moment = _conditional(node_eta, X, y, log_sigma,
                                             hessian=hessian, variance_score=True)
            pieces = [np.ones(1), score]
            if hessian:
                pieces.append(moment.ravel())
            if predictions:
                means = np.exp(node_eta)
                if not np.isfinite(means).all():
                    raise NumericalError("Nonfinite posterior inverse-link prediction")
                pieces.append(means)
            value = weight * np.concatenate(pieces)
            if not np.isfinite(value).all():
                raise NumericalError("Nonfinite posterior derivative integral")
            return value

        total, error = np.zeros(dimension), 0.0
        for left, right in (((bounds[index] - mode) / scale, 0.0),
                            (0.0, (bounds[index + 1] - mode) / scale)):
            value, estimate, status = quad_vec(
                integrand, left, right, quadrature="gk21", workers=1, norm="max",
                limit=1000, full_output=True, **quad_options,
            )
            if not status.success or not np.isfinite(value).all() or not np.isfinite(estimate):
                raise NumericalError("Adaptive posterior quadrature did not converge")
            total += value
            error += float(estimate)
        mass = float(total[0])
        if mass <= 0 or not np.isfinite(mass):
            raise NumericalError("Invalid integrated posterior mass")
        log_masses.append(height + math.log(scale) + math.log(mass))
        averages.append(total[1:] / mass)
        relative_errors.append(error / mass)
    normalizer = float(logsumexp(log_masses))
    probabilities = np.exp(np.asarray(log_masses) - normalizer)
    average = np.sum(probabilities[:, None] * np.asarray(averages), axis=0)
    score = average[:q]
    offset = q
    info = None
    if hessian:
        info = average[offset:offset + q * q].reshape(q, q) - np.outer(score, score)
        offset += q * q
        info = (info + info.T) / 2
    best_mode = modes[int(np.argmax([point[1] for point in modes]))][0]
    mode_mean = np.exp((eta - pivot) + best_mode) if predictions else None
    return _Evaluation(
        normalizer - _LOG_SQRT_2PI - 0.5 * math.log(variance), score, info,
        average[offset:] if predictions else None, mode_mean, len(modes),
        float(probabilities @ relative_errors),
    )


def _evaluate(theta, X, y, indices=None, *, hessian=False, predictions=False, tight=False):
    beta, log_sigma = theta[:X.shape[1]], theta[X.shape[1]]
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        residual_variance = np.exp(2 * log_sigma)
    if not np.isfinite(residual_variance) or residual_variance <= 0:
        raise NumericalError("Residual variance is not finite and positive")
    if indices is None:
        eta = X @ beta
        ll, score, moment = _conditional(eta, X, y, log_sigma, hessian=hessian)
        means = np.exp(eta) if predictions else None
        info = moment - np.outer(score, score) if hessian else None
        return _Evaluation(ll, score, info, means, means)
    variance = float(theta[-1])
    score = np.zeros(len(theta))
    total_hessian = np.zeros((len(theta), len(theta))) if hessian else None
    fitted = np.empty(len(y)) if predictions else None
    mode_mean = np.empty(len(y)) if predictions else None
    likelihood, error, n_modes = 0.0, 0.0, 0
    for selected in indices:
        part = _marginal_group(beta, log_sigma, variance, X[selected], y[selected],
                               hessian=hessian, predictions=predictions, tight=tight)
        likelihood += part.log_likelihood
        score += part.score
        error += part.quadrature_error
        n_modes += part.n_modes
        if hessian:
            total_hessian += part.hessian
        if predictions:
            fitted[selected], mode_mean[selected] = part.fitted_mean, part.mode_mean
    if not np.isfinite(likelihood) or not np.isfinite(score).all():
        raise NumericalError("Nonfinite marginal likelihood or score")
    return _Evaluation(float(likelihood), score, total_hessian, fitted, mode_mean, n_modes, error)


def _projected_score(theta, score, random):
    projected = np.asarray(score).copy()
    if random and theta[-1] == 0 and projected[-1] < 0:
        projected[-1] = 0  # Maximization: negative score cannot leave v >= 0.
    return float(np.max(np.abs(projected)))


def _polish_fixed(theta, X, y, *, max_steps=8):
    """Resolve an ML objective plateau using its observed Newton direction.

    At an otherwise accurate nonlinear least-squares solution the likelihood
    gain can be below floating-point resolution before the score reaches its
    prescribed tolerance.  Exact observed-information steps address that
    numerical issue without relaxing the convergence requirement.
    """
    theta = np.asarray(theta, dtype=float).copy()
    for iteration in range(max_steps + 1):
        current = _evaluate(theta, X, y, hessian=True)
        information = -current.hessian
        _positive_definite(information, information=True)
        norm = _projected_score(theta, current.score, False)
        if norm <= _SCORE_TOLERANCE or iteration == max_steps:
            return theta, current, iteration
        scales = np.sqrt(np.diag(information))
        direction = np.linalg.solve(information / np.outer(scales, scales), current.score / scales) / scales
        gain = float(current.score @ direction)
        if not np.isfinite(direction).all() or gain <= 0:
            return theta, current, iteration
        rounding = 16 * np.finfo(float).eps * max(1.0, abs(current.log_likelihood))
        for exponent in range(21):
            fraction = 0.5**exponent
            candidate = theta + fraction * direction
            try:
                evaluated = _evaluate(candidate, X, y)
            except NumericalError:
                continue
            if (evaluated.log_likelihood >= current.log_likelihood + 1e-4 * fraction * gain - rounding
                    and _projected_score(candidate, evaluated.score, False) < norm):
                theta = candidate
                break
        else:
            return theta, current, iteration
    raise AssertionError("Unreachable fixed Newton-polish state")


def _likelihood_tie_tolerance(likelihood):
    return max(_LIKELIHOOD_TIE_TOLERANCE,
               64 * np.finfo(float).eps * max(1.0, abs(float(likelihood))))


def _select_validated_candidate(candidates):
    """Rank final validated likelihoods, resolving numerical boundary ties."""
    best = max(candidates, key=lambda item: item["log_likelihood"])
    tolerance = _likelihood_tie_tolerance(best["log_likelihood"])
    boundaries = [item for item in candidates
                  if item["diagnostics"].get("boundary_kkt_valid") is True
                  and item.get("sex_variance") == 0
                  and best["log_likelihood"] - item["log_likelihood"] <= tolerance]
    selected = max(boundaries, key=lambda item: item["log_likelihood"]) if boundaries else best
    selected["diagnostics"]["likelihood_tie_tolerance"] = tolerance
    return selected


def _initial_settings(initial, p):
    if initial is None:
        return []
    items = [initial] if isinstance(initial, dict) else list(initial)
    normalized = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("initial must be a settings dict or sequence of settings dicts")
        beta = np.asarray(item.get("beta"), dtype=float)
        try:
            supplied_variance = item.get("residual_variance")
            variance = float(supplied_variance) if supplied_variance is not None else float(item.get("sigma", 1.0)) ** 2
            sex_variance = float(item.get("sex_variance") or 0.0)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("initial variances must be numeric") from error
        if beta.shape != (p,) or not np.isfinite(beta).all():
            raise ValueError("initial beta must contain one finite value per design column")
        if not np.isfinite(variance) or variance <= 0 or not np.isfinite(sex_variance) or sex_variance < 0:
            raise ValueError("initial variances must be finite, with positive residual variance")
        normalized.append((beta, float(variance), float(sex_variance)))
    return normalized


def _fixed_starts(X, y, seeds, maxiter):
    """Nonlinear least-squares starts; no individual response is logged."""
    mean = float(np.mean(y))
    positive_mean = mean if mean > 0 else 1.0
    constant = np.linalg.lstsq(X, np.full(len(y), math.log(positive_mean)), rcond=None)[0]
    linearized = constant + np.linalg.lstsq(X, (y - positive_mean) / positive_mean, rcond=None)[0]
    starts = [beta for beta, _, _ in seeds] + [constant, linearized]
    attempts = []

    def residual(beta):
        with np.errstate(over="ignore", invalid="ignore"):
            return np.exp(X @ beta) - y

    def jacobian(beta):
        with np.errstate(over="ignore", invalid="ignore"):
            return np.exp(X @ beta)[:, None] * X

    for start in starts:
        if any(np.array_equal(start, old["start"]) for old in attempts):
            continue
        try:
            result = least_squares(residual, start, jac=jacobian, max_nfev=maxiter,
                                   ftol=1e-12, xtol=1e-12, gtol=1e-10)
            rss = float(result.fun @ result.fun)
            floor = (100 * np.finfo(float).eps * max(1.0, float(np.linalg.norm(y)))) ** 2
            if not np.isfinite(rss) or rss <= floor:
                continue
            theta = np.r_[result.x, 0.5 * math.log(rss / len(y))]
            evaluated = _evaluate(theta, X, y)
            attempts.append({"start": start, "theta": theta, "nll": -evaluated.log_likelihood,
                             "success": bool(result.success), "message": str(result.message),
                             "score": _projected_score(theta, evaluated.score, False),
                             "iterations": int(result.nfev)})
        except (NumericalError, ValueError, FloatingPointError, np.linalg.LinAlgError):
            continue
    return sorted(attempts, key=lambda item: item["nll"])


def fit_gaussian_log(X, y, groups=None, maxiter=2000, boundary_tolerance=1e-8, initial=None):
    """Fit a Gaussian/log model using ML and observed-information Wald inference.

    ``groups`` selects independent random-intercept levels (sex in the workflow).
    ``initial`` accepts a dict, or sequence of dicts, containing ``beta`` in
    supplied units and optional ``residual_variance`` and ``sex_variance``.
    Validation failures raise ValueError. Numerical fits return explicit flags
    and errors instead of changing the model or dropping observations.
    """
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    if X.ndim != 2 or y.ndim != 1 or len(y) != len(X) or X.shape[1] == 0:
        raise ValueError("X must be a nonempty matrix aligned to a one-dimensional response")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("Design and response must be finite; rows are never dropped")
    n, p = X.shape
    if n <= p:
        raise ValueError("Gaussian/log ML needs more observations than fixed design columns")
    if isinstance(maxiter, bool) or not isinstance(maxiter, int) or maxiter < 1:
        raise ValueError("maxiter must be a positive integer")
    if not np.isfinite(boundary_tolerance) or boundary_tolerance < 0:
        raise ValueError("boundary_tolerance must be finite and nonnegative")
    largest = np.max(np.abs(X), axis=0)
    if np.any(largest == 0):
        raise ValueError("Rank-deficient Gaussian/log design")
    scales = largest * np.sqrt(np.mean((X / largest) ** 2, axis=0))
    design = X / scales
    if np.linalg.matrix_rank(design) != p:
        raise ValueError("Rank-deficient Gaussian/log design")
    random = groups is not None
    indices, levels = None, []
    if random:
        raw_groups = np.asarray(groups, dtype=object)
        if raw_groups.ndim != 1 or len(raw_groups) != n:
            raise ValueError("Random-intercept groups must align with every response")
        labels = [str(value) for value in raw_groups]
        if any(value is None or text != text.strip() or text.lower() in {"", "nan", "none", "<na>"}
               for value, text in zip(raw_groups, labels)):
            raise ValueError("Random-intercept groups require complete categories")
        levels = sorted(set(labels))
        if len(levels) < 2:
            raise ValueError("The random intercept requires at least two observed levels")
        labels = np.asarray(labels)
        indices = [np.flatnonzero(labels == level) for level in levels]
    initial_values = _initial_settings(initial, p)
    seeds = [(beta * scales, residual, sex) for beta, residual, sex in initial_values]
    result = {
        "beta": None, "covariance": None, "log_likelihood": None,
        "residual_variance": None, "sex_variance": None if not random else 0.0,
        "converged": False, "likelihood_valid": False, "inference_valid": False,
        "warnings": [], "errors": [], "diagnostics": {
            "optimizer_success": False, "validated_convergence": False,
            "optimizer_polish_attempts": 0, "optimizer_polish_iterations": 0,
            "optimizer_polish_total_iterations": 0, "boundary_candidate_selected": False,
            "boundary_variance_score": None, "boundary_kkt_valid": None,
        }, "fitted_mean": None,
        "marginal_mean": None, "conditional_zero_mean": None, "conditional_mode_mean": None,
        "fit_backend": BACKEND, "backend_version": BACKEND_VERSION,
        "settings": {
            "optimizer": "lbfgsb",
            "optimizer_polish": "boundary_regular_observed_information_newton" if random else "observed_information_newton",
            "optimizer_polish_maxiter": min(8, maxiter),
            "maxiter": maxiter, "boundary_tolerance": boundary_tolerance,
            "quadrature": "globally_mode_split_adaptive_gk21" if random else "none",
            "quadrature_epsabs": _QUAD_OPTIONS["epsabs"], "quadrature_epsrel": _QUAD_OPTIONS["epsrel"],
            "quadrature_final_epsabs": _TIGHT_QUAD_OPTIONS["epsabs"],
            "quadrature_final_epsrel": _TIGHT_QUAD_OPTIONS["epsrel"],
            "quadrature_limit": 1000, "quadrature_workers": 1,
            "information_tolerance": _INFORMATION_TOLERANCE,
            "likelihood_tie_absolute_tolerance": _LIKELIHOOD_TIE_TOLERANCE,
            "likelihood_tie_epsilon_multiplier": 64,
            "inference_method": "asymptotic_normal_wald_observed_information",
            "fit_method": "ML", "likelihood_approximation": "adaptive_quadrature" if random else "none",
        },
    }
    # If a constant is in the design span and every outcome is nonpositive,
    # decreasing that constant strictly improves RSS; no finite log-mean MLE
    # exists. Negative observations mixed with positive ones remain supported.
    constant_fit = design @ np.linalg.lstsq(design, np.ones(n), rcond=None)[0]
    if np.all(y <= 0) and np.allclose(constant_fit, 1, rtol=0, atol=1e-10):
        result["errors"].append("No finite Gaussian/log ML solution: all responses are nonpositive with an intercept")
        return result
    fixed_attempts = _fixed_starts(design, y, seeds, maxiter)
    if not fixed_attempts:
        result["errors"].append("No finite positive-residual-variance nonlinear Gaussian/log fit was found")
        return result
    invalid_trials = 0

    def objective(theta):
        nonlocal invalid_trials
        try:
            evaluated = _evaluate(theta, design, y, indices)
            return -evaluated.log_likelihood, -evaluated.score
        except (NumericalError, FloatingPointError, ValueError, OverflowError):
            invalid_trials += 1
            return np.inf, np.zeros(len(theta))

    attempts = []
    polish_attempts, polish_total_iterations = 0, 0
    boundary_polish_errors = []
    if random:
        # The zero-variance model has exactly this random model's X, not the
        # separate fixed-sex formula. Solve its regular directions explicitly
        # so an objective-value plateau cannot masquerade as failed ML.
        for fixed in fixed_attempts:
            polish_attempts += 1
            try:
                regular_theta, regular, steps = _polish_fixed(
                    fixed["theta"], design, y, max_steps=min(8, maxiter),
                )
                polish_total_iterations += steps
                theta = np.r_[regular_theta, 0.0]
                evaluated = _evaluate(theta, design, y, indices, tight=True)
                regular_score = _projected_score(regular_theta, regular.score, False)
                attempts.append({
                    "start": np.r_[fixed["theta"], 0.0], "theta": theta,
                    "nll": -evaluated.log_likelihood, "score": _projected_score(theta, evaluated.score, True),
                    "algorithm_converged": regular_score <= _SCORE_TOLERANCE,
                    "optimizer_success": fixed["success"], "message": fixed["message"],
                    "iterations": fixed["iterations"], "optimizer_method": "nonlinear_least_squares",
                    "polish_iterations": steps, "polish_converged": regular_score <= _SCORE_TOLERANCE,
                    "polish_message": ("Exact-zero-variance regular Newton polish converged"
                                       if regular_score <= _SCORE_TOLERANCE else "Regular Newton polish reached its iteration limit"),
                    "kind": "boundary",
                })
            except (NumericalError, FloatingPointError, ValueError, OverflowError, np.linalg.LinAlgError) as error:
                boundary_polish_errors.append(str(error))
    starts = [item["theta"] for item in fixed_attempts]
    bounds = [(None, None)] * (p + 1)
    if random:
        regular_candidates = [item for item in attempts if item["polish_converged"]]
        best_fixed = (min(regular_candidates, key=lambda item: item["nll"])["theta"][:-1]
                      if regular_candidates else fixed_attempts[0]["theta"])
        starts = [np.r_[beta, 0.5 * math.log(residual), sex] for beta, residual, sex in seeds]
        starts += [np.r_[best_fixed, variance] for variance in (0.0, 0.1, 1.0)]
        bounds += [(0.0, None)]
    optimizer_starts = []
    for start in starts:
        if any(np.array_equal(start, old) for old in optimizer_starts):
            continue
        optimizer_starts.append(start)
        try:
            optimum = minimize(objective, start, method="L-BFGS-B", jac=True, bounds=bounds,
                               options={"maxiter": maxiter, "ftol": 1e-12, "gtol": _SCORE_TOLERANCE,
                                        "maxls": 40, "maxcor": 20})
            evaluated = _evaluate(optimum.x, design, y, indices)
            score = _projected_score(optimum.x, evaluated.score, random)
            if optimum.success and score > _SCORE_TOLERANCE:
                refined = minimize(objective, optimum.x, method="L-BFGS-B", jac=True, bounds=bounds,
                                   options={"maxiter": min(maxiter, 200), "ftol": 1e-15,
                                            "gtol": _SCORE_TOLERANCE / 2, "maxls": 40, "maxcor": 20})
                reevaluated = _evaluate(refined.x, design, y, indices)
                if reevaluated.log_likelihood >= evaluated.log_likelihood - 1e-10:
                    optimum, evaluated = refined, reevaluated
                    score = _projected_score(optimum.x, evaluated.score, random)
            raw_success, raw_message, raw_iterations = bool(optimum.success), str(optimum.message), int(optimum.nit)
            polished_converged, steps, polish_message = False, 0, ""
            # Joint optimization may also arrive at an exact boundary point;
            # polish only its regular directions, then recheck the full KKT
            # score. Positive variances are never rounded to zero here.
            polish_boundary = random and optimum.x[-1] == 0
            if (not random or polish_boundary) and (score > _SCORE_TOLERANCE or not raw_success):
                polish_attempts += 1
                regular_theta = optimum.x[:-1] if random else optimum.x
                try:
                    polished_theta, polished, steps = _polish_fixed(
                        regular_theta, design, y, max_steps=min(8, maxiter),
                    )
                    polish_total_iterations += steps
                    candidate_theta = np.r_[polished_theta, 0.0] if random else polished_theta
                    candidate = _evaluate(candidate_theta, design, y, indices)
                    candidate_score = _projected_score(candidate_theta, candidate.score, random)
                    if (candidate.log_likelihood >= evaluated.log_likelihood - 1e-10
                            and (candidate_score < score or candidate_score <= _SCORE_TOLERANCE)):
                        optimum.x, evaluated, score = candidate_theta, candidate, candidate_score
                        polished_converged = _projected_score(polished_theta, polished.score, False) <= _SCORE_TOLERANCE
                    polish_message = ("Observed-information regular Newton polish converged" if polished_converged
                                      else "Regular Newton polish did not meet convergence tolerances")
                except (NumericalError, FloatingPointError, ValueError, OverflowError, np.linalg.LinAlgError) as error:
                    polish_message = f"Regular Newton polish unavailable: {error}"
            attempts.append({"start": start, "theta": optimum.x, "nll": -evaluated.log_likelihood,
                             "algorithm_converged": raw_success or polished_converged,
                             "optimizer_success": raw_success, "message": raw_message, "score": score,
                             "iterations": raw_iterations, "optimizer_method": "lbfgsb",
                             "polish_iterations": steps, "polish_converged": polished_converged,
                             "polish_message": polish_message, "kind": "joint" if random else "regular"})
        except (NumericalError, FloatingPointError, ValueError, OverflowError, np.linalg.LinAlgError):
            continue
    result["diagnostics"]["invalid_optimizer_trials"] = invalid_trials
    result["diagnostics"].update(optimizer_polish_attempts=polish_attempts,
                                  optimizer_polish_total_iterations=polish_total_iterations,
                                  boundary_polish_failures=len(boundary_polish_errors))
    if not attempts:
        result["errors"].append("All Gaussian/log optimization attempts failed")
        return result
    accepted = [item for item in attempts if item["algorithm_converged"] and item["score"] <= _SCORE_TOLERANCE]
    candidates = sorted(accepted or attempts, key=lambda item: item["nll"])
    validated, partial, rejections = [], [], []
    for best in candidates:
        theta = best["theta"]
        current = {**result, "errors": list(result["errors"]), "warnings": list(result["warnings"]),
                   "diagnostics": dict(result["diagnostics"])}
        current["diagnostics"].update(
            projected_score=best["score"], optimization_attempts=len(attempts),
            optimizer_iterations=best["iterations"], optimizer_message=best["message"],
            optimizer_method=best["optimizer_method"], optimizer_success=best["optimizer_success"],
            optimizer_polish_iterations=best["polish_iterations"],
            optimizer_polish_message=best["polish_message"], selected_candidate_kind=best["kind"],
            design_scales=scales.tolist(), n_parameters=p + (2 if random else 1),
            n_fixed_effects=p, n_group_levels=len(levels), group_levels=levels,
        )
        try:
            coarse = _evaluate(theta, design, y, indices)
            final = _evaluate(theta, design, y, indices, hessian=True, predictions=True, tight=True)
            likelihood_change = abs(final.log_likelihood - coarse.log_likelihood)
            score_change = float(np.max(np.abs(final.score - coarse.score)))
            final_score = _projected_score(theta, final.score, random)
            if likelihood_change > 1e-6 or score_change > 1e-5:
                raise NumericalError("Final likelihood/score failed the tighter quadrature recheck")
            candidate_converged = bool(best["algorithm_converged"] and final_score <= _SCORE_TOLERANCE)
            if accepted and not candidate_converged:
                raise NumericalError("Final projected score exceeds the convergence tolerance")
            residual_variance = float(np.exp(2 * theta[p]))
            sex_variance = float(theta[-1]) if random else None
            boundary = bool(random and sex_variance <= boundary_tolerance)
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                zero_mean = np.exp(design @ theta[:p])
                marginal_mean = np.exp(design @ theta[:p] + (sex_variance / 2 if random else 0))
            predictions = [zero_mean, marginal_mean, final.fitted_mean, final.mode_mean]
            if any(value is None or not np.isfinite(value).all() or np.any(value <= 0) for value in predictions):
                raise NumericalError("Inverse-link predictions must be finite and strictly positive")
            exact_boundary = bool(random and sex_variance == 0)
            variance_score = float(final.score[-1]) if exact_boundary else None
            kkt_valid = bool(variance_score <= _SCORE_TOLERANCE) if exact_boundary else None
            if exact_boundary and not kkt_valid and accepted:
                raise NumericalError("Exact-zero-variance candidate violates its one-sided KKT score")
            current.update(beta=theta[:p] / scales, log_likelihood=final.log_likelihood,
                          residual_variance=residual_variance, sex_variance=sex_variance,
                          converged=candidate_converged, likelihood_valid=False, fitted_mean=final.fitted_mean,
                          marginal_mean=marginal_mean, conditional_zero_mean=zero_mean,
                          conditional_mode_mean=final.mode_mean)
            current["diagnostics"].update(
                projected_score=final_score, quadrature_log_likelihood_change=likelihood_change,
                quadrature_score_change=score_change, quadrature_relative_error=final.quadrature_error,
                posterior_modes=final.n_modes,
                fitted_mean_basis="posterior_mean_given_observed_group" if random else "fixed_effect_mean",
                marginal_mean_basis="population_mean_integrated_over_random_intercept" if random else "fixed_effect_mean",
                prediction_min=float(final.fitted_mean.min()), prediction_max=float(final.fitted_mean.max()),
                sex_variance_boundary=boundary, boundary_candidate_selected=exact_boundary,
                boundary_variance_score=variance_score, boundary_kkt_valid=kkt_valid,
            )
            information = -final.hessian
            # A boundary optimum still needs a genuine maximum in the regular
            # coefficient/residual-scale directions before its AIC is usable.
            regular_information = information[:-1, :-1] if boundary else information
            minimum = _positive_definite(regular_information, information=True)
            current["likelihood_valid"] = candidate_converged
            current["diagnostics"].update(observed_information_min_scaled_eigenvalue=minimum,
                                            validated_convergence=candidate_converged)
            if boundary:
                current["warnings"].append("Sex variance is on the boundary; coefficient Wald inference is unavailable")
            elif candidate_converged:
                try:
                    covariance = np.linalg.inv(information)[:p, :p] / np.outer(scales, scales)
                    _positive_definite(covariance)
                    current.update(covariance=covariance, inference_valid=True)
                except (NumericalError, np.linalg.LinAlgError) as error:
                    current["errors"].append(f"Coefficient covariance unavailable: {error}")
            if current["likelihood_valid"]:
                validated.append(current)
            else:
                partial.append(current)
        except (NumericalError, FloatingPointError, ValueError, OverflowError, np.linalg.LinAlgError) as error:
            current["warnings"].append(f"Gaussian/log candidate rejected: {error}")
            rejections.append(current)
    if validated:
        return _select_validated_candidate(validated)
    if partial:
        result = max(partial, key=lambda item: item["log_likelihood"])
    elif rejections:
        result = rejections[0]
    if not accepted:
        result["errors"].append("Gaussian/log optimizer did not meet convergence and projected-score tolerances")
    result["likelihood_valid"] = False
    result["diagnostics"]["validated_convergence"] = False
    if not partial:
        result["errors"].append("No Gaussian/log candidate passed final likelihood and maximum checks")
    return result
