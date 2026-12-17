"""Shared, dependency-free definitions for the supported series models."""

from __future__ import annotations

import hashlib
import ast
import io
import json
import tokenize


MODEL_ID = "continuous_age_sex_random_intercept_v1"
FORMULA = "cgi_change ~ 1 + E + E:ef_sf + age"
RANDOM_EFFECTS = {"sex": "0 + C(sex)"}
FIXED_TERMS = ["Intercept", "E", "E:ef_sf", "age"]
NULL_MODEL_ID = "continuous_age_sex_random_intercept_null_v1"
NULL_FORMULA = "cgi_change ~ 1 + age"
NULL_FIXED_TERMS = ["Intercept", "age"]
SEX_FIXED_MODEL_ID = "continuous_age_sex_fixed_v1"
SEX_FIXED_NULL_MODEL_ID = "continuous_age_sex_fixed_null_v1"
SEX_FIXED_FORMULA = FORMULA + " + C(sex)"
SEX_FIXED_NULL_FORMULA = NULL_FORMULA + " + C(sex)"


_DEFAULT_OPTIONS = {"include_baseline": True, "include_ef_interaction": True, "age_sex_interaction": False}
_FEATURE_COLUMNS = {"E", "E_x_ef_sf"}
_IDENTITY_COLUMNS = {"person_id", "subjid", "subjid_base", "subjid_cgi", "subjid_stim", "modeled_subjid"}


class RandomSexDesignConflict(ValueError):
    """Fixed sex-level intercepts exhaust the requested sex random intercept."""


def model_descriptor(sex_effect, link_function="identity", *, reml=False):
    """Resolve fitted-model metadata without changing formula or cohort identity."""
    if not isinstance(sex_effect, str) or sex_effect not in {"fixed", "random"}:
        raise ValueError("sex_effect must be 'random' or 'fixed'")
    if not isinstance(link_function, str) or link_function not in {"identity", "log"}:
        raise ValueError("link_function must be 'identity' or 'log'")
    if not isinstance(reml, bool):
        raise ValueError("reml must be Boolean")
    logarithmic = link_function == "log"
    if logarithmic and reml:
        raise ValueError("REML is unsupported for Gaussian/log models; use ML")
    return {
        "link_function": link_function, "distribution_family": "gaussian",
        "fit_backend": "scipy_gaussian_log_ml" if logarithmic else ("mixedlm" if sex_effect == "random" else "ols"),
        "backend_version": "2" if logarithmic else "legacy",
        "estimation_convention": ("gaussian_reml" if reml else
                                  "marginal_ml_adaptive_quadrature" if logarithmic and sex_effect == "random" else "gaussian_ml"),
        "coefficient_scale": "log_mean_cgi_change" if logarithmic else "cgi_change",
    }


def _factor_columns(code):
    """Extract data references without mistaking transform names for columns."""
    columns = []

    class References(ast.NodeVisitor):
        def visit_Name(self, node):
            if node.id not in {"np", "numpy"}:
                columns.append(node.id)

        def visit_Call(self, node):
            name = node.func.id if isinstance(node.func, ast.Name) else None
            if name == "Q":
                if not node.args or not isinstance(node.args[0], ast.Constant) or not isinstance(node.args[0].value, str):
                    raise ValueError("Q() requires a literal column name")
                columns.append("cgi_start" if node.args[0].value == "cgi_baseline" else node.args[0].value)
            elif name == "C":
                if node.args:
                    self.visit(node.args[0])
            else:
                for argument in node.args:
                    self.visit(argument)
                for argument in node.keywords:
                    self.visit(argument.value)

    try:
        References().visit(ast.parse(code, mode="eval"))
    except SyntaxError as error:
        raise ValueError(f"Invalid formula factor: {code}") from error
    return list(dict.fromkeys(columns))


def _normalize_formula(value):
    from patsy import EvalFactor, ModelDesc, Term

    if not isinstance(value, str) or not value.strip():
        raise ValueError("formula and null_formula must be nonempty strings")
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(value).readline))
        if any(item.type == tokenize.OP and item.string == "|" for item in tokens):
            raise ValueError("Use --sex-effect for random grouping; R-style | terms are unsupported")
        source = tokenize.untokenize([
            (item.type, "cgi_start" if item.type == tokenize.NAME and item.string == "cgi_baseline" else item.string)
            for item in tokens
        ])
        description = ModelDesc.from_formula(source)
        if (len(description.lhs_termlist) != 1 or len(description.lhs_termlist[0].factors) != 1
                or description.lhs_termlist[0].factors[0].code != "cgi_change"):
            raise ValueError("Custom formulas must use cgi_change as the outcome")

        class Alias(ast.NodeTransformer):
            def visit_Call(self, node):
                node = self.generic_visit(node)
                if (isinstance(node.func, ast.Name) and node.func.id == "Q" and node.args
                        and isinstance(node.args[0], ast.Constant) and node.args[0].value == "cgi_baseline"):
                    node.args[0] = ast.Constant(value="cgi_start")
                return node

        rhs = [Term([EvalFactor(ast.unparse(Alias().visit(ast.parse(factor.code, mode="eval")).body))
                     for factor in term.factors]) for term in description.rhs_termlist]
        canonical = ModelDesc(description.lhs_termlist, rhs).describe()
        columns = formula_columns(canonical)
        if forbidden := _IDENTITY_COLUMNS.intersection(columns):
            raise ValueError(f"Patient identifiers cannot be model effects: {sorted(forbidden)}")
        return canonical
    except ValueError:
        raise
    except Exception as error:
        raise ValueError(f"Invalid custom formula: {error}") from error


def formula_columns(formula):
    """Return raw RHS column references from a Patsy formula in stable order."""
    from patsy import ModelDesc

    try:
        description = ModelDesc.from_formula(formula)
        return list(dict.fromkeys(column for term in description.rhs_termlist
                                  for factor in term.factors for column in _factor_columns(factor.code)))
    except ValueError:
        raise
    except Exception as error:
        raise ValueError(f"Invalid custom formula: {error}") from error


def resolve_formula_options(*, include_baseline=True, include_ef_interaction=True,
                            age_sex_interaction=False, formula=None, null_formula=None):
    """Normalize user formulas or validate the preset switches."""
    options = dict(include_baseline=include_baseline, include_ef_interaction=include_ef_interaction,
                   age_sex_interaction=age_sex_interaction)
    for name, value in options.items():
        if not isinstance(value, bool):
            raise ValueError(f"{name} must be Boolean")
    if (formula is None) != (null_formula is None):
        raise ValueError("Custom models require both formula and null_formula")
    if formula is not None:
        formula, null_formula = _normalize_formula(formula), _normalize_formula(null_formula)
        # A reduced model may retain ROI-specific field predictors. The staged
        # workflow fingerprints those reference designs separately from the
        # clinical cohort, so they cannot share an unrelated ROI's null fit.
        from patsy import ModelDesc

        term_columns = [set(column for factor in term.factors for column in _factor_columns(factor.code))
                        for term in ModelDesc.from_formula(formula).rhs_termlist]
        options.update(
            include_baseline="cgi_start" in set(formula_columns(formula) + formula_columns(null_formula)),
            include_ef_interaction=any({"E", "ef_sf"}.issubset(columns) or "E_x_ef_sf" in columns for columns in term_columns),
            age_sex_interaction=any({"age", "sex"}.issubset(columns) for columns in term_columns),
            formula=formula, null_formula=null_formula,
        )
    return options


def resolve_formula_options_by_sex(args):
    """Resolve complete mode overrides, then the shared pair, then presets.

    Missing argparse attributes retain the historical shared/preset behavior.
    Formula normalization preserves the requested model terms; it never removes
    a fixed sex effect from a user-supplied random-model formula.
    """
    selected = getattr(args, "sex_effect", "both")
    if selected not in ("fixed", "random", "both"):
        raise ValueError("sex_effect must be fixed, random, or both")
    modes = ("fixed", "random") if selected == "both" else (selected,)
    defaults = {name: getattr(args, name, value) for name, value in _DEFAULT_OPTIONS.items()}
    shared = {name: getattr(args, name, None) for name in ("formula", "null_formula")}
    # Validate shared pairedness even when both modes have explicit overrides.
    resolve_formula_options(**defaults, **shared)
    resolved = {}
    for mode in ("fixed", "random"):
        pair = {name: getattr(args, f"{mode}_{name}", None) for name in ("formula", "null_formula")}
        if (pair["formula"] is None) != (pair["null_formula"] is None):
            raise ValueError(f"{mode} custom models require both {mode}_formula and {mode}_null_formula")
        if mode not in modes:
            if pair["formula"] is not None:
                raise ValueError(f"{mode} formula overrides require selecting sex_effect={mode} or both")
            continue
        resolved[mode] = resolve_formula_options(**defaults, **(pair if pair["formula"] is not None else shared))
    return resolved


def formula_design(formula, data):
    """Build the complete finite Patsy design; missing rows are never dropped."""
    import numpy as np
    import pandas as pd
    from patsy import EvalEnvironment, dmatrix

    columns = formula_columns(formula)
    if missing := set(columns) - set(data):
        raise ValueError(f"Missing formula columns: {sorted(missing)}")
    for column in columns:
        if pd.api.types.is_numeric_dtype(data[column]) and not pd.api.types.is_bool_dtype(data[column]):
            values = data[column].to_numpy()
            if np.iscomplexobj(values) or not np.isfinite(values.astype(float)).all():
                raise ValueError(f"Formula column {column!r} must contain finite real values")
    try:
        environment = EvalEnvironment.capture(0).with_outer_namespace({"np": np, "numpy": np})
        matrix = dmatrix(formula.split("~", 1)[1], data, return_type="dataframe",
                         NA_action="raise", eval_env=environment)
    except Exception as error:
        raise ValueError(f"Invalid formula design: {error}") from error
    if len(matrix) != len(data) or not np.isfinite(matrix.to_numpy(float)).all():
        raise ValueError("Formula design must be finite and retain every input row")
    return matrix


def _custom_designs(formula, null_formula, data):
    import numpy as np

    full, null = formula_design(formula, data), formula_design(null_formula, data)
    full_values, null_values = full.to_numpy(float), null.to_numpy(float)

    def scale(values):
        if not values.shape[1]:
            return values
        scales = np.max(np.abs(values), axis=0)
        return values / np.where(scales > 0, scales, 1)

    full_scaled, null_scaled = scale(full_values), scale(null_values)
    full_rank = np.linalg.matrix_rank(full_scaled) if full_scaled.shape[1] else 0
    combined = np.column_stack([full_scaled, null_scaled])
    nested = not combined.shape[1] or np.linalg.matrix_rank(combined) <= full_rank
    return full, null, bool(nested)


def get_model_spec(
    sex_effect="random", *, null=False, sex_levels=None, model_variant="legacy",
    include_baseline=True, include_ef_interaction=True, age_sex_interaction=False,
    formula=None, null_formula=None, data=None, link_function="identity", reml=False,
) -> dict:
    """Resolve exact full/null fixed designs and the separately selected sex backend.

    Preset defaults retain their historical IDs. Custom formula counts require
    data because Patsy expands categorical effects from the observed levels.
    """
    if not isinstance(sex_effect, str) or sex_effect not in {"random", "fixed"}:
        raise ValueError("sex_effect must be 'random' or 'fixed'")
    descriptor = model_descriptor(sex_effect, link_function, reml=reml)
    if not isinstance(null, bool):
        raise ValueError("null must be Boolean")
    if not isinstance(model_variant, str) or model_variant not in {"legacy", "baseline_dose"}:
        raise ValueError("model_variant must be 'legacy' or 'baseline_dose'")
    options = resolve_formula_options(include_baseline=include_baseline, include_ef_interaction=include_ef_interaction,
                                      age_sex_interaction=age_sex_interaction, formula=formula, null_formula=null_formula)
    custom = formula is not None
    levels = None
    if sex_levels is None and data is not None and "sex" in data:
        sex_levels = sorted(data["sex"].dropna().astype(str).unique().tolist())
    if sex_levels is not None:
        if isinstance(sex_levels, (str, bytes)):
            raise ValueError("sex_levels must be a sequence of complete category strings")
        levels = list(sex_levels)
        if any(not isinstance(level, str) or not level or level != level.strip()
               or level.lower() in {"nan", "none", "null", "<na>"} for level in levels):
            raise ValueError("sex_levels must contain complete unpadded category strings")
        minimum = 1 if custom and sex_effect == "fixed" else 2
        if len(set(levels)) != len(levels) or len(levels) < minimum:
            raise ValueError(f"sex_levels must contain at least {minimum} distinct observed categories")
        levels = sorted(levels)
    random = sex_effect == "random"
    nested = None if custom else True
    if custom:
        full_formula, saved_null_formula = options["formula"], options["null_formula"]
        selected_formula = saved_null_formula if null else full_formula
        fingerprint = hashlib.sha256(json.dumps(
            {"formula": full_formula, "null_formula": saved_null_formula, "sex_effect": sex_effect},
            sort_keys=True, separators=(",", ":"),
        ).encode()).hexdigest()[:16]
        model_id = f"custom_{sex_effect}_{fingerprint}_{'null' if null else 'full'}_v1"
        terms = None
        if data is not None:
            if null and not set(formula_columns(full_formula)).issubset(data.columns):
                terms = list(formula_design(saved_null_formula, data).columns)
            else:
                full_design, null_design, nested = _custom_designs(full_formula, saved_null_formula, data)
                terms = list((null_design if null else full_design).columns)
        numeric_terms = []
        numeric_columns = []
        full_columns = formula_columns(full_formula)
        null_columns = formula_columns(saved_null_formula)
        required = list(dict.fromkeys(column for column in [*full_columns, *null_columns, *( ["sex"] if random else [])]
                                      if column not in {*_FEATURE_COLUMNS, "cgi_change"}))
    else:
        def numeric(null_model):
            result = ["age"] if null_model else ["E", *(["E:ef_sf"] if options["include_ef_interaction"] else []), "age"]
            return [*(["cgi_start"] if options["include_baseline"] else []), "ef_sf", *result] if model_variant == "baseline_dose" else result

        def fixed_formula(null_model):
            result = "cgi_change ~ 1 + " + " + ".join(numeric(null_model))
            if not random or options["age_sex_interaction"]:
                result += " + C(sex)"
                if options["age_sex_interaction"]:
                    result += " + age:C(sex)"
            return result

        full_formula, saved_null_formula = fixed_formula(False), fixed_formula(True)
        selected_formula = saved_null_formula if null else full_formula
        numeric_terms = numeric(null)
        numeric_columns = list(dict.fromkeys(column for term in numeric_terms for column in term.split(":")))
        if random and not options["age_sex_interaction"]:
            model_id = NULL_MODEL_ID if null else MODEL_ID
            terms = ["Intercept", *numeric_terms]
        else:
            model_id = (NULL_MODEL_ID if null else MODEL_ID) if random else (SEX_FIXED_NULL_MODEL_ID if null else SEX_FIXED_MODEL_ID)
            terms = None if levels is None else [
                "Intercept", *[f"C(sex)[T.{level}]" for level in levels[1:]], *numeric_terms,
                *([f"age:C(sex)[T.{level}]" for level in levels[1:]] if options["age_sex_interaction"] else []),
            ]
        if model_variant == "baseline_dose":
            model_id = f"baseline_dose_{model_id}"
        if options != _DEFAULT_OPTIONS:
            fingerprint = hashlib.sha256(json.dumps(options, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]
            model_id += f"__formula_{fingerprint}"
        required = [*(["cgi_start"] if model_variant == "baseline_dose" and options["include_baseline"] else []),
                    *(["ef_sf"] if model_variant == "baseline_dose" or options["include_ef_interaction"] else []), "age", "sex"]
    # Leave the historical identity hash inputs and IDs untouched. A log model
    # includes the numerical convention as well as its full/null formulas.
    if link_function != "identity":
        fingerprint = hashlib.sha256(json.dumps(
            {"full_formula": full_formula, "null_formula": saved_null_formula,
             "sex_effect": sex_effect, **descriptor}, sort_keys=True, separators=(",", ":"),
        ).encode()).hexdigest()[:16]
        model_id = f"gaussian_log_{sex_effect}_{fingerprint}_{'null' if null else 'full'}_v1"
    p = len(terms) if terms is not None else None
    return {
        **descriptor,
        "model_variant": model_variant, **options, "formula_options": dict(options),
        "custom_formula": custom, "model_id": model_id, "fixed_formula": selected_formula,
        "full_formula": full_formula, "null_formula": saved_null_formula,
        "null_nested_in_full": nested,
        "fixed_terms": terms, "numeric_terms": numeric_terms, "numeric_columns": numeric_columns,
        "required_columns": required,
        "cohort_extra_columns": [column for column in required if column not in {"age", "sex", "ef_sf", "cgi_start"}],
        "variance_components": dict(RANDOM_EFFECTS) if random else {},
        "age_effect": "continuous_fixed" if not custom or "age" in formula_columns(selected_formula) else "absent",
        "sex_effect": "categorical_random_intercept" if random else "categorical_fixed",
        "sex_effect_choice": sex_effect, "sex_levels": levels,
        "sex_reference": levels[0] if levels and (not random or options["age_sex_interaction"])
                         and (not custom or "sex" in formula_columns(selected_formula)) else None,
        "n_fixed_effects": p, "n_parameters": p + (2 if random else 1) if p is not None else None,
        "outer_group": "constant" if random else None,
        "n_outer_groups": 1 if random else 0, "group_random_intercept": False,
        "n_group_random_intercepts": 0, "patient_random_effect": False,
        "observation_unit": "treatment series", "centering": "none", "standardization": "none",
    }
