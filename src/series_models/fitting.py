"""One-feature series models with continuous age and random or fixed sex.

This module consumes prepared rows only.  It deliberately does not import the
legacy SimNIBS package or reconstruct any clinical or imaging data.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import warnings

import numpy as np
import pandas as pd

from .model_spec import (
    FIXED_TERMS, FORMULA, MODEL_ID, NULL_FIXED_TERMS, NULL_FORMULA,
    NULL_MODEL_ID, RANDOM_EFFECTS, formula_design, get_model_spec,
    model_descriptor, RandomSexDesignConflict,
)


COEFFICIENT_COLUMNS = [
    "term", "estimate", "std_error", "wald_z", "p_value", "ci_low", "ci_high",
    "inference_method",
]


@dataclass(frozen=True)
class FitSettings:
    """Numerical settings that callers must include in saved provenance."""

    reml: bool = False
    optimizer: str = "powell"
    maxiter: int = 2000
    boundary_tolerance: float = 1e-8
    sex_effect: str = "random"
    model_variant: str = "legacy"
    include_baseline: bool = True
    include_ef_interaction: bool = True
    age_sex_interaction: bool = False
    formula: str | None = None
    null_formula: str | None = None
    link_function: str = "identity"

    def __post_init__(self):
        if not isinstance(self.reml, bool):
            raise ValueError("reml must be Boolean")
        if not isinstance(self.sex_effect, str) or self.sex_effect not in {"random", "fixed"}:
            raise ValueError("sex_effect must be 'random' or 'fixed'")
        get_model_spec(self.sex_effect, **_formula_settings(self))
        if self.link_function == "log" and self.reml:
            raise ValueError("REML is unsupported for Gaussian/log models; use ML")
        if self.sex_effect == "fixed" and self.reml:
            raise ValueError("REML is unsupported for fixed-sex OLS; use ML (omit --reml)")
        if self.link_function == "log":
            # Resolve the historical default to this backend's actual method,
            # so frozen settings never claim a Powell fit for Gaussian/log.
            if self.optimizer == "powell":
                object.__setattr__(self, "optimizer", "lbfgsb")
            elif self.optimizer != "lbfgsb":
                raise ValueError("Gaussian/log models require the lbfgsb optimizer")
        elif self.optimizer not in {"powell", "lbfgs", "bfgs", "cg", "nm"}:
            raise ValueError("Unsupported MixedLM optimizer")
        if isinstance(self.maxiter, bool) or not isinstance(self.maxiter, int) or self.maxiter < 1:
            raise ValueError("maxiter must be a positive integer")
        if not np.isfinite(self.boundary_tolerance) or self.boundary_tolerance < 0:
            raise ValueError("boundary_tolerance must be finite and nonnegative")


def _formula_settings(settings: FitSettings) -> dict:
    return {name: getattr(settings, name) for name in (
        "model_variant", "include_baseline", "include_ef_interaction", "age_sex_interaction", "formula", "null_formula", "link_function",
    )}


def _numeric(frame: pd.DataFrame, column: str) -> np.ndarray:
    if column not in frame:
        raise ValueError(f"Missing model column: {column}")
    if frame[column].map(lambda value: isinstance(value, (bool, np.bool_))).any():
        raise ValueError(f"Boolean values are invalid in {column}")
    try:
        values = pd.to_numeric(frame[column], errors="raise").to_numpy(dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{column} must contain finite numeric values") from error
    if not np.isfinite(values).all():
        raise ValueError(f"{column} must contain finite numeric values")
    return values


def _group_sizes(values: pd.Series) -> str:
    counts = values.value_counts(dropna=False, sort=False)
    return json.dumps({str(level): int(count) for level, count in counts.items()}, sort_keys=True)


def sample_counts(frame: pd.DataFrame) -> dict:
    """Describe all supplied series, including a design that later fails."""
    diagnostic = {
        "n_observations": int(len(frame)),
        "n_people": int(frame["person_id"].nunique()) if "person_id" in frame else None,
        "n_age_values": int(frame["age"].nunique()) if "age" in frame else None,
        "n_sex_levels": int(frame["sex"].nunique()) if "sex" in frame else None,
        "age_value_counts": _group_sizes(frame["age"]) if "age" in frame else "{}",
        "sex_group_sizes": _group_sizes(frame["sex"]) if "sex" in frame else "{}",
    }
    return diagnostic


def _validate_sex_random_span(design, sex, formula, *, preset_age_sex_interaction=False):
    """Reject complete random-intercept containment, allowing a common mean."""
    values = np.asarray(design, dtype=float)
    maximum = np.max(np.abs(values), axis=0)
    unit = values / np.where(maximum > 0, maximum, 1.0)
    rms = np.sqrt(np.mean(unit ** 2, axis=0))
    scaled = unit / np.where(rms > 0, rms, 1.0)
    orthogonal, _ = np.linalg.qr(scaled, mode="reduced")
    labels = pd.Series(sex).astype(str)
    random_design = np.column_stack([(labels == level).to_numpy(dtype=float)
                                     for level in sorted(labels.unique())])
    random_rms = np.sqrt(np.mean(random_design ** 2, axis=0))
    random_scaled = random_design / random_rms
    residual = random_scaled - orthogonal @ (orthogonal.T @ random_scaled)
    relative = np.linalg.norm(residual, axis=0) / np.linalg.norm(random_scaled, axis=0)
    if float(np.max(relative)) <= 1e-10:
        guidance = (" The random age_sex_interaction preset includes fixed sex intercepts; "
                    "supply an explicit random full/null pair for sex-specific slopes."
                    if preset_age_sex_interaction else "")
        raise RandomSexDesignConflict(
            "Sex random-intercept design is fully spanned by the fixed-effect design "
            f"{formula!r}; omit fixed sex-level intercepts from the random full/null pair "
            "or choose sex_effect='fixed'." + guidance
        )


def _validate_design(
    frame: pd.DataFrame, *, feature: bool, sex_effect: str = "random", model_variant: str = "legacy",
    include_baseline: bool = True, include_ef_interaction: bool = True, age_sex_interaction: bool = False,
    formula: str | None = None, null_formula: str | None = None, link_function: str = "identity",
) -> dict:
    """Validate a complete continuous-age design with the requested sex effect."""
    options = dict(model_variant=model_variant, include_baseline=include_baseline,
                   include_ef_interaction=include_ef_interaction, age_sex_interaction=age_sex_interaction,
                   formula=formula, null_formula=null_formula, link_function=link_function)
    spec = get_model_spec(sex_effect, null=not feature, **options)
    if spec["custom_formula"]:
        _numeric(frame, "cgi_change")
        levels = None
        if sex_effect == "random":
            if "sex" not in frame:
                raise ValueError("Missing model column: sex")
            sex = frame.sex.astype("string")
            if sex.isna().any() or sex.str.strip().eq("").any() or not sex.eq(sex.str.strip()).all():
                raise ValueError("sex must contain complete unpadded categories")
            levels = sorted(sex.unique().tolist())
            if len(levels) < 2:
                raise ValueError("The sex random intercept requires at least two observed levels")
        spec = get_model_spec(sex_effect, null=not feature, sex_levels=levels, data=frame, **options)
        design = formula_design(spec["fixed_formula"], frame).to_numpy(float)
        fixed_terms = spec["fixed_terms"]
        if len(frame) <= len(fixed_terms):
            raise ValueError(f"More than {len(fixed_terms)} observations are required for {len(fixed_terms)} fixed coefficients")
        scales = np.max(np.abs(design), axis=0)
        rank = int(np.linalg.matrix_rank(design / np.where(scales > 0, scales, 1))) if len(fixed_terms) else 0
        if rank != len(fixed_terms):
            raise ValueError(f"Rank-deficient fixed-effect design {spec['fixed_formula']}: rank={rank}")
        if sex_effect == "random":
            _validate_sex_random_span(design, frame.sex, spec["fixed_formula"])
        return {
            **sample_counts(frame), "design_rank": rank, "fixed_terms": json.dumps(fixed_terms),
            "n_outer_groups": spec["n_outer_groups"], "n_group_random_intercepts": 0,
            "random_effects": json.dumps(spec["variance_components"], sort_keys=True),
            "sex_levels": json.dumps(spec["sex_levels"]), "sex_reference": spec["sex_reference"],
            "n_fixed_effects": spec["n_fixed_effects"], "n_parameters": spec["n_parameters"],
            "model_variant": model_variant,
            **{name: spec[name] for name in ("include_baseline", "include_ef_interaction", "age_sex_interaction")},
            "full_formula": spec["full_formula"], "null_formula": spec["null_formula"],
            "null_nested_in_full": spec["null_nested_in_full"],
        }
    columns = ["cgi_change", *spec["numeric_columns"]]
    values = {column: _numeric(frame, column) for column in columns}
    if (values["age"] < 0).any():
        raise ValueError("age must be nonnegative")
    if "sex" not in frame:
        raise ValueError("Missing model column: sex")
    sex = frame["sex"].astype("string")
    stripped = sex.str.strip()
    if sex.isna().any() or stripped.str.lower().isin(["", "nan", "none", "null", "<na>"]).any():
        raise ValueError("sex must contain complete nonempty categories")
    if not sex.eq(stripped).all():
        raise ValueError("sex categories must not contain surrounding whitespace")
    levels = sorted(sex.unique().tolist())
    if len(levels) < 2:
        label = "random intercept" if sex_effect == "random" else "fixed effect"
        raise ValueError(f"The sex {label} requires at least two observed levels")
    spec = get_model_spec(sex_effect, null=not feature, sex_levels=levels, **options)
    fixed_terms = spec["fixed_terms"]
    with np.errstate(over="ignore", invalid="ignore"):
        numeric_design = [
            np.prod([values[column] for column in term.split(":")], axis=0)
            for term in spec["numeric_terms"]
        ]
    design = np.column_stack([np.ones(len(frame)), *numeric_design])
    design_label = "[1, " + ", ".join(term.replace(":", "*") for term in spec["numeric_terms"]) + "]"
    if sex_effect == "fixed" or age_sex_interaction:
        contrasts = [(sex == level).to_numpy(dtype=float) for level in levels[1:]]
        design = np.column_stack([design[:, 0], *contrasts, design[:, 1:]])
        design_label = f"treatment-coded sex ({levels[0]!r} reference) plus {design_label}"
    if age_sex_interaction:
        from patsy import dmatrix

        data = pd.DataFrame(values, index=frame.index)
        data["sex"] = pd.Categorical(sex.astype(str), categories=levels, ordered=True)
        exact_design = dmatrix(spec["fixed_formula"].split("~", 1)[1], data, NA_action="raise", return_type="dataframe")
        if exact_design.columns.tolist() != fixed_terms:
            raise RuntimeError("Constructed age-by-sex design differs from the requested fixed terms")
        design = exact_design.to_numpy(float)
        design_label = spec["fixed_formula"].split("~", 1)[1].strip()
    if not np.isfinite(design).all():
        raise ValueError(f"Nonfinite fixed-effect design {design_label}")
    if len(frame) <= len(fixed_terms):
        legacy_default = sex_effect == "random" and model_variant == "legacy" and include_ef_interaction
        number = ("four" if feature else "two") if legacy_default else str(len(fixed_terms))
        raise ValueError(f"More than {number} observations are required for {number} fixed coefficients")
    scales = np.max(np.abs(design), axis=0)
    rank = int(np.linalg.matrix_rank(design / np.where(scales > 0, scales, 1)))
    if rank != len(fixed_terms):
        raise ValueError(f"Rank-deficient fixed-effect design {design_label}: rank={rank}")
    if sex_effect == "random":
        _validate_sex_random_span(design, sex, spec["fixed_formula"],
                                  preset_age_sex_interaction=age_sex_interaction)
    diagnostic = sample_counts(frame)
    # These are descriptive counts of a continuous covariate, not random groups.
    ages = pd.Series(values["age"])
    diagnostic.update(n_age_values=int(ages.nunique()), age_value_counts=_group_sizes(ages))
    diagnostic.update(
        design_rank=rank,
        fixed_terms=json.dumps(fixed_terms),
        n_outer_groups=spec["n_outer_groups"],
        n_group_random_intercepts=0,
        random_effects=json.dumps(spec["variance_components"], sort_keys=True),
        sex_levels=json.dumps(levels),
        sex_reference=spec["sex_reference"],
        n_fixed_effects=spec["n_fixed_effects"],
        n_parameters=spec["n_parameters"],
        model_variant=model_variant,
        **{name: spec[name] for name in ("include_baseline", "include_ef_interaction", "age_sex_interaction")},
        full_formula=spec["full_formula"], null_formula=spec["null_formula"],
        null_nested_in_full=spec["null_nested_in_full"],
    )
    return diagnostic


def validate_feature_design(
    frame: pd.DataFrame, *, sex_effect: str = "random", model_variant: str = "legacy",
    include_baseline: bool = True, include_ef_interaction: bool = True, age_sex_interaction: bool = False,
    formula: str | None = None, null_formula: str | None = None, link_function: str = "identity",
) -> dict:
    """Validate one feature/configuration without omitting or imputing rows.

    The source adapter is responsible for observation and feature identity checks.
    """
    return _validate_design(frame, feature=True, sex_effect=sex_effect, model_variant=model_variant,
                            include_baseline=include_baseline, include_ef_interaction=include_ef_interaction,
                            age_sex_interaction=age_sex_interaction, formula=formula, null_formula=null_formula,
                            link_function=link_function)


def validate_null_design(
    frame: pd.DataFrame, *, sex_effect: str = "random", model_variant: str = "legacy",
    include_baseline: bool = True, include_ef_interaction: bool = True, age_sex_interaction: bool = False,
    formula: str | None = None, null_formula: str | None = None, link_function: str = "identity",
) -> dict:
    """Validate the selected null model without constructing an E term."""
    return _validate_design(frame, feature=False, sex_effect=sex_effect, model_variant=model_variant,
                            include_baseline=include_baseline, include_ef_interaction=include_ef_interaction,
                            age_sex_interaction=age_sex_interaction, formula=formula, null_formula=null_formula,
                            link_function=link_function)


def _positive_definite(matrix: np.ndarray, label: str) -> float:
    """Check definiteness after diagonal scaling; supplied units stay unchanged."""
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not np.isfinite(matrix).all():
        raise RuntimeError(f"Invalid {label}: nonfinite or nonsquare matrix")
    if not np.allclose(matrix, matrix.T, rtol=1e-8, atol=1e-12):
        raise RuntimeError(f"Invalid {label}: nonsymmetric matrix")
    diagonal = np.diag(matrix)
    if (diagonal <= 0).any():
        raise RuntimeError(f"Invalid {label}: nonpositive diagonal")
    scales = np.sqrt(diagonal)
    normalized = matrix / np.outer(scales, scales)
    normalized = (normalized + normalized.T) / 2
    minimum = float(np.linalg.eigvalsh(normalized).min())
    if minimum <= 0:
        raise RuntimeError(f"Invalid {label}: matrix is not positive definite")
    np.linalg.cholesky(normalized)
    return minimum


def _result_diagnostics(model, result, status: dict, settings: FitSettings) -> None:
    status["converged"] = bool(result.converged)
    for output, attribute in (("log_likelihood", "llf"), ("aic", "aic"), ("bic", "bic")):
        value = float(getattr(result, attribute))
        status[output] = value if np.isfinite(value) else None
    status["residual_variance"] = float(result.scale)
    if len(model.exog_vc.names) != len(result.vcomp):
        raise RuntimeError("Variance-component result length does not match the requested model")
    component_values = dict(zip(model.exog_vc.names, result.vcomp))
    if set(component_values) != set(RANDOM_EFFECTS):
        raise RuntimeError("Fitted variance components differ from the requested sex random intercept")
    for name, value in component_values.items():
        variance = float(value)
        status[f"{name}_variance"] = variance
        status[f"{name}_variance_boundary"] = bool(np.isfinite(variance) and 0 <= variance <= settings.boundary_tolerance)
    status["any_variance_boundary"] = any(status[f"{name}_variance_boundary"] for name in RANDOM_EFFECTS)


def _fit_fixed_model(
    frame: pd.DataFrame, settings: FitSettings, *, feature: bool,
) -> tuple[pd.DataFrame, dict]:
    """Fit Gaussian OLS with treatment-coded sex and ML residual variance.

    OLS has no random effects and requires no iterative optimizer. Normal Wald
    inference uses the ML covariance RSS/n * (X'X)^-1, preserving this workflow's
    inference convention. AIC/BIC count residual variance as a parameter.
    """
    if settings.reml:
        raise ValueError("REML is unsupported for fixed-sex OLS; use ML")
    spec = get_model_spec("fixed", null=not feature, **_formula_settings(settings))
    status = {
        **sample_counts(frame), **asdict(settings),
        **model_descriptor(settings.sex_effect, settings.link_function),
        "model_id": spec["model_id"], "formula": spec["fixed_formula"],
        "fixed_formula": spec["fixed_formula"],
        "sex_effect": spec["sex_effect"], "sex_effect_choice": "fixed",
        "age_effect": spec["age_effect"], "fit_backend": "ols",
        "fit_algorithm": "analytic_ols", "fit_method": "ML",
        "n_fixed_effects": None, "n_parameters": None,
        "inference_method": "asymptotic_normal_wald", "status": "failed",
        "converged": False, "warnings": "", "error": "", "error_type": "",
        "log_likelihood": None, "aic": None, "bic": None,
        "sex_variance": None, "residual_variance": None,
        "sex_variance_boundary": None, "any_variance_boundary": None,
        "random_effects_covariance_singular": None,
        "fixed_covariance_min_scaled_eigenvalue": None,
        "information_min_scaled_eigenvalue": None,
    }
    coefficients = pd.DataFrame(columns=COEFFICIENT_COLUMNS)
    captured = []
    try:
        validator = validate_feature_design if feature else validate_null_design
        status.update(validator(frame, sex_effect="fixed", **_formula_settings(settings)))
        levels = json.loads(status["sex_levels"])
        spec = get_model_spec("fixed", null=not feature, sex_levels=levels, data=frame, **_formula_settings(settings))
        data = frame.copy()
        numeric_columns = ["cgi_change", *spec["numeric_columns"]]
        for column in numeric_columns:
            data[column] = _numeric(frame, column)
        # Explicit categories guarantee the saved reference independently of
        # source row order or a preexisting pandas Categorical ordering.
        if not spec["custom_formula"]:
            data["sex"] = pd.Categorical(data["sex"].astype(str), categories=levels, ordered=True)
        import statsmodels.formula.api as smf
        from scipy.stats import norm

        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            model = smf.ols(spec["fixed_formula"], data=data, missing="raise")
            fixed_terms = list(model.exog_names)
            if fixed_terms != spec["fixed_terms"] or len(model.endog) != len(data):
                raise RuntimeError("Constructed OLS model differs from the requested fixed-sex design")
            X, y = np.asarray(model.exog, dtype=float), np.asarray(model.endog, dtype=float)
            scales = np.max(np.abs(X), axis=0)
            scaled_X = X / scales
            left, singular_values, right = np.linalg.svd(scaled_X, full_matrices=False)
            tolerance = max(scaled_X.shape) * np.finfo(float).eps * singular_values.max() if singular_values.size else 0
            rank = int(np.count_nonzero(singular_values > tolerance))
            if rank != len(fixed_terms):
                raise RuntimeError("Rank-deficient scaled fixed-sex OLS design")
            estimates = (right.T @ ((left.T @ y) / singular_values)) / scales
            if not np.isfinite(estimates).all():
                raise RuntimeError("Nonfinite fixed-sex OLS point coefficients")
            residual = y - X @ estimates
            rss = float(residual @ residual)
            variance = rss / len(data)
            if not np.isfinite(variance) or variance <= 0:
                raise RuntimeError("Invalid OLS residual variance: expected finite positive ML estimate")
            likelihood = float(-0.5 * len(data) * (np.log(2 * np.pi) + np.log(variance) + 1))
            parameters = spec["n_parameters"]
            if not np.isfinite(likelihood):
                raise RuntimeError("Nonfinite OLS log likelihood")
            status.update(
                converged=True, n_fixed_effects=len(fixed_terms), n_parameters=parameters,
                design_rank=rank, fixed_terms=json.dumps(fixed_terms),
                log_likelihood=likelihood, aic=-2 * likelihood + 2 * parameters,
                bic=-2 * likelihood + np.log(len(data)) * parameters,
                residual_variance=variance,
            )
            if not fixed_terms:
                status["status"] = "ok"
                return coefficients, status
            # SVD avoids squaring the design's condition number through X'X.
            scaled_inverse = (right.T / singular_values) @ (right / singular_values[:, None])
            covariance = variance * scaled_inverse / np.outer(scales, scales)
            status["fixed_covariance_min_scaled_eigenvalue"] = _positive_definite(covariance, "fixed-effect covariance")
            standard_errors = np.sqrt(np.diag(covariance))
            z = estimates / standard_errors
            critical = float(norm.ppf(0.975))
            values = {
                "estimate": estimates, "std_error": standard_errors, "wald_z": z,
                "p_value": 2 * norm.sf(np.abs(z)),
                "ci_low": estimates - critical * standard_errors,
                "ci_high": estimates + critical * standard_errors,
            }
            if not np.isfinite(np.column_stack(list(values.values()))).all():
                raise RuntimeError("Nonfinite OLS coefficients or Wald inference")
            coefficients = pd.DataFrame({"term": fixed_terms, **values})
            coefficients["inference_method"] = "asymptotic_normal_wald"
            status["status"] = "ok"
    except Exception as error:
        status["error"] = str(error)
        status["error_type"] = type(error).__name__
    finally:
        status["warnings"] = " | ".join(
            f"{warning.category.__name__}: {warning.message}" for warning in captured
        )
    return coefficients, status


def _fit_log_model(frame: pd.DataFrame, settings: FitSettings, *, feature: bool, initial=None):
    """Adapt the numerical Gaussian/log solver to the saved workflow contract."""
    spec = get_model_spec(settings.sex_effect, null=not feature, **_formula_settings(settings))
    descriptor = model_descriptor(settings.sex_effect, settings.link_function)
    status = {
        **sample_counts(frame), **asdict(settings), **descriptor,
        "model_id": spec["model_id"], "formula": spec["fixed_formula"],
        "fixed_formula": spec["fixed_formula"], "full_formula": spec["full_formula"],
        "null_formula": spec["null_formula"], "sex_effect": spec["sex_effect"],
        "sex_effect_choice": settings.sex_effect, "age_effect": spec["age_effect"],
        "fit_algorithm": "l_bfgs_b", "fit_method": "ML", "reml": False,
        "inference_method": "asymptotic_normal_wald_observed_information",
        "n_fixed_effects": spec["n_fixed_effects"], "n_parameters": spec["n_parameters"],
        "status": "failed", "converged": False, "likelihood_valid": False,
        "inference_valid": False, "warnings": "", "error": "", "error_type": "",
        "log_likelihood": None, "aic": None, "bic": None,
        "sex_variance": None, "residual_variance": None,
        "sex_variance_boundary": None, "any_variance_boundary": None,
        "random_effects_covariance_singular": None,
        "fixed_covariance_min_scaled_eigenvalue": None,
        "information_min_scaled_eigenvalue": None,
    }
    coefficients = pd.DataFrame(columns=COEFFICIENT_COLUMNS)
    messages = []
    try:
        from .gaussian_log import fit_gaussian_log
        from scipy.stats import norm

        validator = validate_feature_design if feature else validate_null_design
        status.update(validator(frame, sex_effect=settings.sex_effect, **_formula_settings(settings)))
        levels = json.loads(status["sex_levels"])
        data = frame.copy()
        if "sex" in data:
            data["sex"] = pd.Categorical(data["sex"].astype(str), categories=levels, ordered=True)
        spec = get_model_spec(settings.sex_effect, null=not feature, sex_levels=levels,
                              data=data, **_formula_settings(settings))
        design = formula_design(spec["fixed_formula"], data)
        terms = design.columns.tolist()
        if terms != spec["fixed_terms"]:
            raise RuntimeError("Constructed log-link design differs from the requested fixed terms")
        status.update(fixed_terms=json.dumps(terms), n_fixed_effects=len(terms),
                      n_parameters=spec["n_parameters"])
        if initial is not None:
            initial = dict(initial)
            if initial.get("sex_variance") is None:
                initial["sex_variance"] = 0.0
            if "fixed_terms" in initial:
                names = initial.pop("fixed_terms")
                if isinstance(names, str):
                    names = json.loads(names)
                beta = initial.get("beta")
                if isinstance(beta, str):
                    beta = json.loads(beta)
                if beta is not None:
                    if len(names) != len(beta) or len(set(names)) != len(names):
                        raise ValueError("Initial coefficients require unique matching fixed terms")
                    mapping = dict(zip(names, beta))
                    initial["beta"] = np.asarray([mapping.get(term, 0.0) for term in terms], dtype=float)
        result = fit_gaussian_log(
            design.to_numpy(float), _numeric(data, "cgi_change"),
            groups=data.sex.astype(str).to_numpy() if settings.sex_effect == "random" else None,
            maxiter=settings.maxiter, boundary_tolerance=settings.boundary_tolerance, initial=initial,
        )
        status.update(result.get("diagnostics", {}))
        status["information_min_scaled_eigenvalue"] = result.get("diagnostics", {}).get(
            "observed_information_min_scaled_eigenvalue")
        for key in ("converged", "likelihood_valid", "inference_valid", "log_likelihood",
                    "residual_variance", "sex_variance"):
            status[key] = result.get(key)
        status["numerical_settings"] = json.dumps(result.get("settings", {}), sort_keys=True)
        messages.extend(result.get("warnings", []))
        errors = result.get("errors", [])
        if errors:
            status.update(error=" | ".join(str(error) for error in errors), error_type="NumericalFitError")
        beta = result.get("beta")
        if beta is not None and np.isfinite(beta).all():
            status["point_coefficients"] = json.dumps(np.asarray(beta, dtype=float).tolist())
        variance = result.get("sex_variance")
        boundary = (bool(variance <= settings.boundary_tolerance)
                    if settings.sex_effect == "random" and variance is not None else None)
        status.update(sex_variance_boundary=boundary, any_variance_boundary=boundary,
                      random_effects_covariance_singular=boundary)
        likelihood = status.get("log_likelihood")
        if status["likelihood_valid"] and likelihood is not None and np.isfinite(likelihood):
            parameters = spec["n_parameters"]
            status.update(aic=-2 * likelihood + 2 * parameters,
                          bic=-2 * likelihood + np.log(len(data)) * parameters)
        fitted = result.get("fitted_mean")
        status["prediction_mean_basis"] = ("posterior_average_sex_effect"
                                             if settings.sex_effect == "random" else "conditional_mean")
        status["prediction_bounds_available"] = False
        if fitted is not None:
            fitted = np.asarray(fitted, dtype=float)
            if fitted.shape != (len(data),) or not np.isfinite(fitted).all() or (fitted <= 0).any():
                status.update(likelihood_valid=False, aic=None, bic=None)
                raise RuntimeError("Nonfinite or nonpositive inverse-link predictions")
            residual = _numeric(data, "cgi_change") - fitted
            status.update(fitted_mean_min=float(fitted.min()), fitted_mean_max=float(fitted.max()),
                          residual_mean=float(residual.mean()), residual_rmse=float(np.sqrt(np.mean(residual ** 2))),
                          residual_min=float(residual.min()), residual_max=float(residual.max()))
            if "cgi_start" in data:
                baseline = _numeric(data, "cgi_start")
                below = fitted < baseline - 7
                above = fitted > baseline - 1
                count = int(np.count_nonzero(below | above))
                status.update(prediction_bounds_available=True,
                              prediction_below_bound_count=int(below.sum()),
                              prediction_above_bound_count=int(above.sum()),
                              prediction_outside_bounds_count=count)
                if count:
                    messages.append(f"PredictionBoundsWarning: {count} fitted means outside baseline-specific CGI bounds")
        if status["inference_valid"]:
            covariance = np.asarray(result["covariance"], dtype=float)
            status["fixed_covariance_min_scaled_eigenvalue"] = _positive_definite(covariance, "fixed-effect covariance")
            errors = np.sqrt(np.diag(covariance))
            z = np.asarray(beta) / errors
            limit = norm.ppf(.975)
            coefficients = pd.DataFrame({
                "term": terms, "estimate": beta, "std_error": errors, "wald_z": z,
                "p_value": 2 * norm.sf(np.abs(z)), "ci_low": beta - limit * errors,
                "ci_high": beta + limit * errors, "inference_method": status["inference_method"],
            })
            if not np.isfinite(coefficients.select_dtypes(include="number").to_numpy()).all():
                raise RuntimeError("Nonfinite fixed coefficients or Wald inference")
            status["status"] = "ok"
        elif not status["error"]:
            status.update(error="Coefficient inference unavailable; see numerical diagnostics", error_type="InferenceUnavailable")
    except Exception as error:
        coefficients = pd.DataFrame(columns=COEFFICIENT_COLUMNS)
        status.update(inference_valid=False, error=str(error), error_type=type(error).__name__)
    if settings.sex_effect == "random" and 0 < (status.get("n_sex_levels") or 0) < 5:
        messages.append(f"FewLevelsWarning: sex random intercept has only {status['n_sex_levels']} levels")
    status["warnings"] = " | ".join(str(message) for message in messages)
    return coefficients, status


def _fit_model(
    frame: pd.DataFrame, settings: FitSettings | None, *, feature: bool, initial=None,
) -> tuple[pd.DataFrame, dict]:
    """Fit feature and null models with identical diagnostics and safeguards."""
    settings = FitSettings() if settings is None else settings
    if settings.link_function == "log":
        return _fit_log_model(frame, settings, feature=feature, initial=initial)
    if settings.sex_effect == "fixed":
        return _fit_fixed_model(frame, settings, feature=feature)
    spec = get_model_spec(settings.sex_effect, null=not feature, reml=settings.reml, **_formula_settings(settings))
    formula = spec["fixed_formula"]
    fixed_terms = spec["fixed_terms"]
    model_id = spec["model_id"]
    status = {
        **sample_counts(frame), **asdict(settings), "formula": formula,
        **model_descriptor(settings.sex_effect, settings.link_function, reml=settings.reml),
        "fixed_formula": formula, "model_id": model_id,
        "sex_effect_choice": "random", "fit_backend": "mixedlm", "fit_algorithm": "mixedlm_optimizer",
        "n_fixed_effects": spec["n_fixed_effects"],
        # MixedLM profiles residual scale out of its parameter vector; AIC/BIC
        # count it along with fixed coefficients and sex variance.
        "n_parameters": spec["n_parameters"],
        "age_effect": spec["age_effect"], "sex_effect": "categorical_random_intercept",
        "fit_method": "REML" if settings.reml else "ML",
        "inference_method": "asymptotic_normal_wald", "status": "failed",
        "converged": False, "warnings": "", "error": "", "error_type": "",
        "log_likelihood": None, "aic": None, "bic": None,
        "sex_variance": None, "residual_variance": None,
        "sex_variance_boundary": None,
        "any_variance_boundary": None, "random_effects_covariance_singular": None,
        "fixed_covariance_min_scaled_eigenvalue": None,
        "information_min_scaled_eigenvalue": None,
    }
    coefficients = pd.DataFrame(columns=COEFFICIENT_COLUMNS)
    captured = []
    try:
        validator = validate_feature_design if feature else validate_null_design
        status.update(validator(frame, **_formula_settings(settings)))
        fixed_terms = json.loads(status["fixed_terms"])
        data = frame.copy()
        numeric_columns = ["cgi_change", *spec["numeric_columns"]]
        for column in numeric_columns:
            data[column] = _numeric(frame, column)
        if not spec["custom_formula"]:
            data["sex"] = data["sex"].astype(str)
        import statsmodels.formula.api as smf

        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            model = smf.mixedlm(
                formula, data=data, groups=np.ones(len(data)), re_formula="0",
                vc_formula=RANDOM_EFFECTS, missing="raise",
            )
            if model.exog_names != fixed_terms or model.k_re != 0 or len(model.group_labels) != 1:
                raise RuntimeError("Constructed model differs from the exact requested fixed/random design")
            result = model.fit(
                reml=settings.reml, method=settings.optimizer, maxiter=settings.maxiter, disp=False,
            )
            _result_diagnostics(model, result, status, settings)
            if hasattr(result, "nobs") and result.nobs != len(data):
                raise RuntimeError("Fitted observation count differs from the complete supplied series")
            if not status["converged"]:
                raise RuntimeError("Mixed model did not converge")
            for name in RANDOM_EFFECTS:
                value = status[f"{name}_variance"]
                if not np.isfinite(value) or value < 0:
                    raise RuntimeError(f"Invalid {name} variance: expected finite nonnegative estimate")
            if not np.isfinite(status["residual_variance"]) or status["residual_variance"] <= 0:
                raise RuntimeError("Invalid residual variance: expected finite positive estimate")
            if status["log_likelihood"] is None:
                raise RuntimeError("Nonfinite fitted log likelihood")
            if not settings.reml and (status["aic"] is None or status["bic"] is None):
                raise RuntimeError("Nonfinite ML AIC/BIC")
            covariance = result.cov_params().loc[fixed_terms, fixed_terms].to_numpy()
            status["fixed_covariance_min_scaled_eigenvalue"] = _positive_definite(covariance, "fixed-effect covariance")
            hessian, singular = model.hessian(result.params_object)
            # MixedLM.hessian's second return value describes the random-effects
            # covariance/pseudoinverse, not the definiteness of the Hessian.
            status["random_effects_covariance_singular"] = bool(singular)
            status["information_min_scaled_eigenvalue"] = _positive_definite(-hessian, "observed-information Hessian")
            intervals = result.conf_int().loc[fixed_terms]
            estimates = result.fe_params.loc[fixed_terms].to_numpy(dtype=float)
            standard_errors = np.sqrt(np.diag(covariance))
            values = {
                "estimate": estimates,
                "std_error": standard_errors,
                "wald_z": estimates / standard_errors,
                "p_value": result.pvalues.loc[fixed_terms].to_numpy(dtype=float),
                "ci_low": intervals.iloc[:, 0].to_numpy(dtype=float),
                "ci_high": intervals.iloc[:, 1].to_numpy(dtype=float),
            }
            if not np.isfinite(np.column_stack(list(values.values()))).all():
                raise RuntimeError("Nonfinite fixed coefficients or Wald inference")
            if ((values["p_value"] < 0) | (values["p_value"] > 1)).any():
                raise RuntimeError("Invalid Wald p-values")
            coefficients = pd.DataFrame({"term": fixed_terms, **values})
            coefficients["inference_method"] = "asymptotic_normal_wald"
            status["status"] = "ok"
    except Exception as error:
        # Import failures and numerical optimizer/covariance errors remain visible
        # per feature; system-exiting exceptions are intentionally not caught.
        status["error"] = str(error)
        status["error_type"] = type(error).__name__
    finally:
        messages = [f"{warning.category.__name__}: {warning.message}" for warning in captured]
        if status.get("n_sex_levels", 0) is not None and 0 < status["n_sex_levels"] < 5:
            messages.append(f"FewLevelsWarning: sex random intercept has only {status['n_sex_levels']} levels")
        status["warnings"] = " | ".join(messages)
    return coefficients, status


def fit_feature(frame: pd.DataFrame, settings: FitSettings | None = None, *, initial=None) -> tuple[pd.DataFrame, dict]:
    """Return valid Wald coefficients or an empty table and explicit failure.

    Numerical failures are local to this feature; callers can continue all other
    planned fits and export a complete status report. Boundary estimates and
    optimizer warnings are retained, while covariance/Hessian validity is
    checked directly before coefficients are published.
    """
    coefficients, status = _fit_model(frame, settings, feature=True, initial=initial)
    if not coefficients.empty:
        coefficients = coefficients.assign(**{
            key: status[key] for key in model_descriptor(status["sex_effect_choice"], status["link_function"])
        })
    return coefficients, status


def fit_null(frame: pd.DataFrame, settings: FitSettings | None = None) -> tuple[pd.DataFrame, dict]:
    """Fit the age/sex null using the selected random or fixed sex effect.

    No E or interaction term is constructed. Likelihood, variances, and AIC/BIC
    remain available in diagnostics even if later Wald checks reject inference.
    """
    coefficients, status = _fit_model(frame, settings, feature=False)
    if not coefficients.empty:
        coefficients = coefficients.assign(**{
            key: status[key] for key in model_descriptor(status["sex_effect_choice"], status["link_function"])
        })
    return coefficients, status
