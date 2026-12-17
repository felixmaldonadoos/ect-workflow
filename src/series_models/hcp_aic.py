"""Compare HCP ROI models with their baseline-and-dose adjusted shared null.

Likelihood eligibility is separate from coefficient inference: converged ML
fits can retain provisional AIC when their Wald covariance is unavailable.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .aic import _boolean, _eligibility, _number
from .cohort import canonical_cohort, cohort_sha256, require_same_cohort
from .model_spec import get_model_spec, model_descriptor, resolve_formula_options


CONFIGURATION_COLUMNS = [
    "asf", "dataset_root", "model_type_dir", "step", "threshold", "field_name",
]
MODEL_VARIANT = "baseline_dose"
FORMULA_OPTIONS = ("include_baseline", "include_ef_interaction", "age_sex_interaction")
MODEL_FIELDS = ("link_function", "distribution_family", "fit_backend", "estimation_convention",
                "coefficient_scale", "backend_version")
REFERENCE_CONTEXT_COLUMNS = [
    *CONFIGURATION_COLUMNS, "configuration_id", "cohort_id", "cohort_sha256",
    "null_reference_id",
    "dataset_mode", "source_dataset_roots", "source_dataset_counts", "n_series",
    "master_file", "source_master_path", "source_master_sha256",
]


def _model_spec(sex_effect, *, null, levels, options, link_function="identity", supplied=None, data=None, require_counts=True):
    """Resolve Patsy counts from data, or verify a supplied compiled specification."""
    expected = get_model_spec(sex_effect, null=null, sex_levels=levels, model_variant=MODEL_VARIANT,
                              data=data, link_function=link_function, **options)
    spec = expected if supplied is None else dict(supplied)
    if supplied is not None:
        for name in ("model_id", "fixed_formula", "model_variant", "sex_effect_choice", "sex_effect",
                     "fit_backend", *FORMULA_OPTIONS):
            if spec.get(name) != expected[name]:
                raise ValueError(f"Supplied HCP AIC model specification differs in {name}")
        for name in MODEL_FIELDS:
            if name in spec or link_function != "identity":
                if str(spec.get(name)) != str(expected[name]):
                    raise ValueError(f"Supplied HCP AIC model specification differs in {name}")
        if levels is not None and spec.get("sex_levels") not in (None, levels):
            raise ValueError("Supplied HCP AIC model sex_levels differ from the shared cohort")
        if expected["fixed_terms"] is not None and spec.get("fixed_terms") != expected["fixed_terms"]:
            raise ValueError("Supplied HCP AIC fixed terms differ from the requested model specification")
        # Old compiled identity specifications predate the additive descriptor.
        spec = {**{name: expected[name] for name in MODEL_FIELDS}, **spec}
    if require_counts:
        terms = spec.get("fixed_terms")
        if (not isinstance(terms, list) or not terms or len(set(terms)) != len(terms)
                or any(not isinstance(term, str) or not term for term in terms)):
            raise ValueError("Custom HCP AIC formulas require feature_data or a compiled model specification")
        fixed_count = len(terms)
        parameter_count = fixed_count + (2 if sex_effect == "random" else 1)
        if _number(spec.get("n_fixed_effects")) != fixed_count or _number(spec.get("n_parameters")) != parameter_count:
            raise ValueError("Supplied HCP AIC parameter counts differ from its fixed terms and variance components")
    return spec


def _models_nested(full_spec: dict, null_spec: dict) -> bool:
    nested = _boolean(full_spec.get("null_nested_in_full"))
    if nested is not None:
        return nested
    # Compiled matrix spans take precedence. Exact Patsy terms are a
    # conservative fallback for supplied specifications without design data.
    return set(null_spec["fixed_terms"]).issubset(full_spec["fixed_terms"])


def _check_status(row: pd.Series, spec: dict, cohort: pd.DataFrame, digest: str) -> None:
    """Reject mixed specifications/cohorts before computing relative support."""
    for name in ("model_id", "fixed_formula", "sex_effect_choice", "sex_effect",
                 "fit_backend", "model_variant"):
        # Combining fixed/random status tables introduces absent optional
        # metadata as NaN (random fits export formula, fixed fits also export
        # fixed_formula). Validate supplied values without rejecting that join.
        if name in row and pd.notna(row[name]) and row[name] != spec[name]:
            raise ValueError(f"HCP AIC {name} differs from the requested model specification")
    for name in FORMULA_OPTIONS:
        if name in row and pd.notna(row[name]) and _boolean(row[name]) != spec[name]:
            raise ValueError(f"HCP AIC {name} differs from the requested model specification")
    for name in MODEL_FIELDS:
        if name in row and pd.notna(row[name]):
            if str(row[name]) != str(spec[name]):
                raise ValueError(f"HCP AIC {name} differs from the requested model specification")
        elif spec["link_function"] != "identity":
            raise ValueError(f"HCP AIC log model is missing {name}")
    if "formula" in row and pd.notna(row["formula"]) and row["formula"] != spec["fixed_formula"]:
        raise ValueError("HCP AIC formula differs from the requested model specification")
    for name in ("fixed_terms", "sex_levels"):
        if name in row and row[name] is not None:
            supplied = row[name]
            if isinstance(supplied, str):
                if not supplied:
                    continue  # A design failure can precede these diagnostics.
                try:
                    supplied = json.loads(supplied)
                except ValueError as error:
                    raise ValueError(f"HCP AIC has invalid {name} metadata") from error
            elif not isinstance(supplied, list) and pd.isna(supplied):
                continue
            if supplied != spec[name]:
                raise ValueError(f"HCP AIC {name} differs from the requested model specification")
    expected_counts = {
        "n_observations": len(cohort), "n_people": cohort.person_id.nunique(),
        "n_sex_levels": cohort.sex.nunique(), "n_age_values": cohort.age.nunique(),
    }
    for name, expected in expected_counts.items():
        if name in row and _number(row[name]) != expected:
            raise ValueError(f"HCP AIC {name} differs from the shared clinical cohort")
    if "n_observations" not in row:
        raise ValueError("HCP AIC status is missing n_observations")
    if "cohort_sha256" in row:
        supplied = row["cohort_sha256"]
        if not isinstance(supplied, str) or supplied != digest:
            raise ValueError("HCP AIC cohort_sha256 differs from the shared clinical cohort")


def _assess(row: pd.Series, spec: dict, cohort: pd.DataFrame, *, null: bool,
            null_likelihood: float | None) -> tuple[list[str], list[str]]:
    row = row.copy()
    if pd.isna(row.get("warnings")):
        row["warnings"] = ""
    reasons, caveats = _eligibility(
        row, null=null, null_likelihood=null_likelihood,
        likelihood_tolerance=1e-6, information_tolerance=1e-6,
        n_observations=len(cohort), spec=spec,
    )
    if _boolean(row.get("reml")) is not False or row.get("fit_method") != "ML":
        reasons.append("ml_required")
    if spec.get("link_function", "identity") == "log" and _boolean(row.get("likelihood_valid")) is not True:
        reasons.append("likelihood_invalid")
    return reasons, caveats


def _check_reference_identity(feature_status, null_status):
    reference_id = null_status.get("null_reference_id")
    reference_present = isinstance(reference_id, str) and bool(reference_id.strip())
    reference_supplied = reference_id is not None and not pd.isna(reference_id) and str(reference_id).strip() != ""
    feature_ids = (feature_status["null_reference_id"] if "null_reference_id" in feature_status
                   else pd.Series(dtype=object))
    feature_present = feature_ids.notna() & feature_ids.astype(str).str.strip().ne("")
    if reference_supplied or feature_present.any():
        if (not reference_present or len(feature_ids) != len(feature_status)
                or not feature_ids.eq(reference_id).all()):
            raise ValueError("HCP AIC feature and null_reference_id differ")


def unavailable_hcp_comparisons(feature_status, null_status, *, sex_effect, reason,
                                cohort_digest, n_observations, **model_options):
    """Keep unfit ROI cohorts visible without inventing likelihood comparisons."""
    _check_reference_identity(feature_status, null_status)
    descriptor = model_descriptor(sex_effect, **model_options)
    records = []
    for _, row in feature_status.iterrows():
        if (row.get("cohort_sha256") != cohort_digest
                or int(row["n_observations"]) != n_observations):
            raise ValueError("Unavailable HCP AIC status differs from its feature cohort")
        record = row.to_dict()
        record.update(**descriptor, is_null=False, models_nested=None,
                      aic_eligible=False, ineligible_reasons=json.dumps([reason]), caveats="[]",
                      aic_provisional=False, null_aic_eligible=False,
                      null_ineligible_reasons=json.dumps([reason]), aic_comparison_available=False,
                      delta_aic_vs_null=np.nan, delta_aic=np.nan, aic_weight=np.nan,
                      aic_rank_within_configuration=np.nan)
        records.append(record)
    reference = dict(null_status)
    first = feature_status.iloc[0]
    reference.update({name: first[name] for name in REFERENCE_CONTEXT_COLUMNS if name in first})
    reference.update(**descriptor, feature_id="null", sex_effect_choice=sex_effect,
                     is_null=True, models_nested=None, aic_eligible=False,
                     ineligible_reasons=json.dumps([reason]), caveats="[]", aic_provisional=False,
                     null_aic_eligible=False, null_ineligible_reasons=json.dumps([reason]),
                     aic_comparison_available=False, delta_aic_vs_null=np.nan,
                     delta_aic=np.nan, aic_weight=np.nan, aic_rank_within_configuration=np.nan)
    records.append(reference)
    return pd.DataFrame(records)


def compare_hcp_models(feature_status: pd.DataFrame, null_status: dict, *,
                       sex_effect: str, cohort: pd.DataFrame,
                       include_baseline: bool = True, include_ef_interaction: bool = True,
                       age_sex_interaction: bool = False, formula=None, null_formula=None,
                       full_spec=None, null_spec=None, cohort_columns=None, feature_data=None,
                       link_function="identity", cohort_options=None, null_data=None) -> pd.DataFrame:
    """Rank ROI candidates and a null reference within each HCP configuration.

    Weights include the null reference. ``delta_aic_vs_null`` is candidate AIC
    minus null AIC, so negative values favor the candidate. Custom formulas
    resolve Patsy parameter counts using ``feature_data(feature_id)`` or a
    supplied compiled full specification. Additional raw clinical predictors
    belong in ``cohort_columns`` so alignment and hashes include their values.
    An ineligible null leaves every relative comparison unavailable while
    retaining the individual fits' eligibility and explicit reasons.
    """
    options = resolve_formula_options(include_baseline=include_baseline, include_ef_interaction=include_ef_interaction,
                                      age_sex_interaction=age_sex_interaction, formula=formula, null_formula=null_formula)
    descriptor = model_descriptor(sex_effect, link_function=link_function)
    if cohort_options is None:
        cohort_options = {"model_variant": MODEL_VARIANT, "include_baseline": options["include_baseline"],
                          "extra_columns": () if cohort_columns is None else cohort_columns}
    elif (not isinstance(cohort_options, dict)
          or set(cohort_options) != {"model_variant", "include_baseline", "extra_columns"}
          or cohort_options.get("model_variant") != MODEL_VARIANT):
        raise ValueError("cohort_options must specify the saved shared baseline_dose cohort and its covariates")
    else:
        cohort_options = dict(cohort_options)
        if cohort_columns is not None and set(cohort_columns) != set(cohort_options["extra_columns"]):
            raise ValueError("cohort_columns disagree with the saved shared cohort_options")
    shared = canonical_cohort(cohort, **cohort_options)
    if len(shared) != len(cohort):
        raise ValueError("HCP AIC cohort must contain exactly one row per treatment series")
    levels = sorted(shared.sex.astype(str).unique().tolist())
    digest = cohort_sha256(shared, **cohort_options)
    reference_data = shared if null_data is None else null_data
    require_same_cohort(shared, reference_data, **cohort_options)
    supplied_full_spec = full_spec
    full_spec = _model_spec(sex_effect, null=False, levels=levels, options=options, supplied=full_spec,
                            link_function=link_function,
                            require_counts=feature_data is None)
    null_spec = _model_spec(sex_effect, null=True, levels=levels, options=options, supplied=null_spec, data=reference_data,
                            link_function=link_function)
    if feature_data is not None and not callable(feature_data):
        raise ValueError("HCP AIC feature_data must be a callable accepting a feature ID")
    if not isinstance(feature_status, pd.DataFrame) or feature_status.empty:
        raise ValueError("HCP AIC requires nonempty feature fit statuses")
    if feature_status.columns.has_duplicates:
        raise ValueError("HCP AIC statuses contain duplicate columns")
    required = [*CONFIGURATION_COLUMNS, "feature_id"]
    if missing := set(required) - set(feature_status):
        raise ValueError(f"HCP AIC statuses are missing columns: {sorted(missing)}")
    data = feature_status.copy()
    for name in required:
        values = data[name]
        strings = values.astype(str)
        if values.isna().any() or strings.str.strip().eq("").any() or strings.ne(strings.str.strip()).any():
            raise ValueError(f"HCP AIC has missing or padded configuration/feature identity: {name}")
    if data.duplicated(required).any():
        raise ValueError("HCP AIC has duplicate feature/configuration statuses")
    if data.feature_id.eq("null").any():
        raise ValueError("HCP AIC feature_id='null' is reserved for the shared null")
    reference = pd.Series(null_status)
    _check_reference_identity(data, reference)
    _check_status(reference, null_spec, shared, digest)
    null_reasons, null_caveats = _assess(reference, null_spec, shared, null=True, null_likelihood=None)
    null_eligible = not null_reasons
    null_likelihood = _number(reference.get("log_likelihood")) if null_eligible else float("nan")
    null_aic = _number(reference.get("aic")) if null_eligible else float("nan")
    records = []

    def enriched(row: pd.Series, spec: dict, reasons: list[str], caveats: list[str], *,
                 is_null: bool, models_nested=None) -> dict:
        result = row.to_dict()
        result.update(
            **descriptor,
            is_null=is_null, n_parameters=spec["n_parameters"],
            n_fixed_effects=spec["n_fixed_effects"], sex_effect_choice=sex_effect,
            cohort_sha256=digest, **{name: spec[name] for name in FORMULA_OPTIONS},
            models_nested=models_nested,
            aic_eligible=not reasons, ineligible_reasons=json.dumps(reasons),
            caveats=json.dumps(caveats), aic_provisional=not reasons and bool(caveats),
            null_aic_eligible=null_eligible, null_ineligible_reasons=json.dumps(null_reasons),
            aic_comparison_available=null_eligible and not reasons,
            delta_aic_vs_null=np.nan, delta_aic=np.nan, aic_weight=np.nan,
            aic_rank_within_configuration=np.nan,
        )
        return result

    for _, group in data.groupby(CONFIGURATION_COLUMNS, sort=True, dropna=False):
        group_records = []
        for _, row in group.iterrows():
            spec = full_spec
            design_error = None
            if feature_data is not None:
                raw = feature_data(row["feature_id"])
                if cohort_sha256(raw, **cohort_options) != digest:
                    raise ValueError("HCP AIC feature_data differs from the shared clinical cohort")
                try:
                    spec = _model_spec(sex_effect, null=False, levels=levels, options=options,
                                       supplied=supplied_full_spec, data=raw, link_function=link_function)
                except ValueError as error:
                    if (supplied_full_spec is not None or row.get("status") != "failed"
                            or _boolean(row.get("converged")) is True):
                        raise
                    # An invalid transform may fail before Patsy determines
                    # the design's size. Keep that failed attempt exportable.
                    design_error = str(error)
            _check_status(row, spec, shared, digest)
            nested = _models_nested(spec, null_spec) if design_error is None else None
            assessed, assessment_spec = row, spec
            if design_error is not None and spec["n_parameters"] is None:
                assessed = row.copy()
                assessed[["log_likelihood", "aic", "bic"]] = float("nan")
                assessed[["n_fixed_effects", "n_parameters"]] = 0
                assessment_spec = {**spec, "n_fixed_effects": 0, "n_parameters": 0}
            reasons, caveats = _assess(assessed, assessment_spec, shared, null=False,
                                       null_likelihood=null_likelihood if nested else float("nan"))
            if design_error is not None:
                reasons.append("formula_design_unavailable")
            if not null_eligible:
                caveats.append("null_model_ineligible")
            elif null_caveats:
                caveats.append("null_model_provisional")
            record = enriched(row, spec, reasons, caveats, is_null=False, models_nested=nested)
            if design_error is not None:
                record["aic_design_error"] = design_error
            group_records.append(record)
        null_row = reference.copy()
        for name in REFERENCE_CONTEXT_COLUMNS:
            if name in group:
                values = group[name].drop_duplicates()
                if len(values) != 1:
                    raise ValueError(f"HCP AIC has conflicting configuration context: {name}")
                null_row[name] = values.iloc[0]
        null_row["feature_id"] = "null"
        group_records.append(enriched(null_row, null_spec, null_reasons, null_caveats, is_null=True))
        block = pd.DataFrame(group_records)
        if null_eligible:
            eligible = block.aic_eligible
            aic = pd.to_numeric(block.loc[eligible, "aic"], errors="raise")
            delta = aic - aic.min()
            weights = np.exp(-0.5 * delta)
            block.loc[eligible, "delta_aic_vs_null"] = aic - null_aic
            block.loc[eligible, "delta_aic"] = delta
            block.loc[eligible, "aic_weight"] = weights / weights.sum()
            block.loc[eligible, "aic_rank_within_configuration"] = aic.rank(method="min")
        records.append(block)
    return pd.concat(records, ignore_index=True).sort_values(
        [*CONFIGURATION_COLUMNS, "aic_rank_within_configuration", "feature_id"],
        kind="stable", na_position="last",
    ).reset_index(drop=True)


def save_hcp_aic_plots(comparison: pd.DataFrame, output_dir, *, sex_effect: str,
                       include_baseline: bool = True, include_ef_interaction: bool = True,
                       age_sex_interaction: bool = False, formula=None, null_formula=None,
                       full_spec=None, null_spec=None, link_function="identity") -> list[str]:
    """Save the top 20 eligible ROI-versus-null AIC differences per configuration."""
    options = resolve_formula_options(include_baseline=include_baseline, include_ef_interaction=include_ef_interaction,
                                      age_sex_interaction=age_sex_interaction, formula=formula, null_formula=null_formula)
    full_spec = _model_spec(sex_effect, null=False, levels=None, options=options, supplied=full_spec,
                            link_function=link_function, require_counts=False)
    null_spec = _model_spec(sex_effect, null=True, levels=None, options=options, supplied=null_spec,
                            link_function=link_function, require_counts=False)
    required = {*CONFIGURATION_COLUMNS, "feature_id", "is_null", "aic_eligible",
                "aic_provisional", "null_aic_eligible", "delta_aic_vs_null", "sex_effect_choice"}
    missing = required - set(comparison)
    if comparison.empty or missing:
        raise ValueError(f"Empty or invalid HCP AIC plot table; missing columns: {sorted(missing)}")
    if not comparison.sex_effect_choice.eq(sex_effect).all():
        raise ValueError("HCP AIC plots cannot mix sex-effect modes")
    for _, row in comparison.iterrows():
        spec = null_spec if row["is_null"] else full_spec
        for name in FORMULA_OPTIONS:
            if name in row and pd.notna(row[name]) and _boolean(row[name]) != spec[name]:
                raise ValueError(f"HCP AIC plot {name} differs from the requested model specification")
        for name in ("model_id", "fixed_formula", "formula", *MODEL_FIELDS):
            expected = spec["fixed_formula"] if name == "formula" else spec[name]
            if name in row and pd.notna(row[name]) and str(row[name]) != str(expected):
                raise ValueError(f"HCP AIC plot {name} differs from the requested model specification")
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    paths = []
    plot_groups = list(CONFIGURATION_COLUMNS)
    if ("cohort_sha256" in comparison
            and comparison.groupby(CONFIGURATION_COLUMNS, dropna=False).cohort_sha256.nunique().gt(1).any()):
        # Models on different observed-course subsets cannot share AIC ranks.
        plot_groups.append("cohort_sha256")
    for values, group in comparison.groupby(plot_groups, sort=True, dropna=False):
        context = " | ".join(f"{key}={value}" for key, value in zip(plot_groups, values, strict=True))
        stem = re.sub(r"[^A-Za-z0-9_.-]", "_", "__".join(map(str, values)))[:140]
        digest = hashlib.sha256(context.encode()).hexdigest()[:10]
        path = destination / f"aic_top20_sex_{sex_effect}__{stem}__{digest}.png"
        if path.exists():
            raise FileExistsError(f"HCP AIC plot already exists: {path}")
        selected = group.loc[~group.is_null & group.aic_eligible].copy()
        selected["delta_aic_vs_null"] = pd.to_numeric(selected.delta_aic_vs_null, errors="raise")
        selected = selected.loc[np.isfinite(selected.delta_aic_vs_null)].sort_values(
            ["delta_aic_vs_null", "feature_id"], kind="stable",
        ).head(20).iloc[::-1]
        figure, axis = plt.subplots(figsize=(11, max(3.5, 0.28 * len(selected) + 2.5)))
        try:
            if selected.empty:
                message = ("Null model unavailable: AIC comparisons cannot be computed"
                           if not group.null_aic_eligible.all() else "No eligible ROI models")
                axis.text(0.5, 0.5, message, ha="center", va="center", transform=axis.transAxes)
                axis.set_yticks([])
            else:
                bars = axis.barh(selected.feature_id, selected.delta_aic_vs_null,
                                 color=np.where(selected.delta_aic_vs_null.lt(0), "#3478a8", "#c98535"))
                for bar, provisional in zip(bars, selected.aic_provisional, strict=True):
                    if provisional:
                        bar.set_hatch("//")
                if selected.aic_provisional.any():
                    axis.text(0.99, 0.01, "Hatching: provisional likelihood comparison", ha="right", va="bottom",
                              transform=axis.transAxes, fontsize=8)
            axis.axvline(0, color="#333333", linewidth=0.8)
            axis.set_xlabel("AIC(ROI model) − AIC(null model); negative favors ROI")
            axis.set_title(f"HCP ROI models: top 20 AIC comparisons | sex={sex_effect} | Gaussian/{link_function}\n{context}", fontsize=9)
            axis.grid(axis="x", alpha=0.2)
            figure.tight_layout()
            figure.savefig(path, dpi=140)
        finally:
            plt.close(figure)
        paths.append(str(path))
    return paths
