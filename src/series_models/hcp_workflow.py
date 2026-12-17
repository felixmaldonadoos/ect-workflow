"""Prepare, fit, and reconcile HCP course models in independently scheduled tasks."""

from __future__ import annotations

from dataclasses import asdict, replace
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import shutil

import numpy as np
import pandas as pd

from analysis_paths import lmm_analysis_name, resolve_analysis_dir, validate_output_path
from .cohort import canonical_cohort, cohort_sha256, require_same_cohort
from .fitting import (
    COEFFICIENT_COLUMNS, FitSettings, fit_feature, fit_null,
    sample_counts, validate_feature_design, validate_null_design,
)
from .hcp_adapter import MODEL_VARIANT, NORMALIZATION_COLUMNS, feature_frame, load_hcp_inputs
from .model_spec import (
    RandomSexDesignConflict, get_model_spec, model_descriptor,
    formula_columns, formula_design, resolve_formula_options, resolve_formula_options_by_sex,
)
from simnibs_parcel_analysis.roi_statistics import resolve_roi_statistic


def _safe(value):
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return _safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(_safe(data), stream, indent=2, allow_nan=False)
        stream.write("\n")


def _csv(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as stream:
        data.to_csv(stream, index=False, na_rep="NaN")


def _sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_root(analysis_name):
    name = lmm_analysis_name(analysis_name)
    if len(name.split("/")) != 2:
        raise ValueError("Use a fresh run name without an output component")
    return resolve_analysis_dir(name)


def _source_files(args):
    files = {}
    supplied_files = {"master_path": args.master_path}
    parent = Path(args.master_path).expanduser().resolve().parent
    for name in ("match_summary.csv", "unassigned_clinical_series.csv", "roi_labels.csv"):
        if (parent / name).is_file():
            supplied_files[name] = parent / name
    for key, supplied in supplied_files.items():
        path = Path(supplied).expanduser().resolve(strict=True)
        if not path.is_file():
            raise ValueError(f"Input is not a file: {path}")
        files[key] = {"path": str(path), "sha256": _sha(path)}
    return files


def _code_files():
    root = Path(__file__).resolve().parents[2]
    paths = list((root / "src").rglob("*.py"))
    paths += [root / "cli/hcp" / name for name in (
        "lmm.py", "lmm.slurm", "prepare_lmm.slurm", "submit_lmm.sh")]
    paths += [root / "cli/_bootstrap.py", root / "pyproject.toml"]
    return {str(path): _sha(path) for path in sorted(set(paths)) if path.is_file()}


def _snapshot_runtime(root, manifest):
    """Pin queued jobs to the validated code, independent of checkout edits."""
    source = Path(__file__).resolve().parents[2]
    runtime = root / "runtime"
    shutil.copytree(source / "src", runtime / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    relatives = ["pyproject.toml", "cli/_bootstrap.py", "cli/hcp/lmm.py",
                 "cli/hcp/lmm.slurm", "cli/hcp/submit_lmm.sh"]
    if (source / "cli/hcp/prepare_lmm.slurm").is_file():
        relatives.append("cli/hcp/prepare_lmm.slurm")
    for relative in relatives:
        target = runtime / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / relative, target)
    original = manifest["code_sha256"]
    pinned = {str(runtime / Path(name).relative_to(source)): digest for name, digest in original.items()}
    for name, digest in pinned.items():
        if _sha(Path(name)) != digest:
            raise ValueError("Analysis source changed while creating the runtime snapshot")
    manifest["source_code_sha256"] = original
    manifest["code_sha256"] = pinned


def _validate_sources(manifest):
    for source in manifest["inputs"].values():
        if _sha(Path(source["path"])) != source["sha256"]:
            raise ValueError(f"Input changed after preparation: {source['path']}")
    for filename, digest in manifest["code_sha256"].items():
        if _sha(Path(filename)) != digest:
            raise ValueError(f"Analysis code changed after preparation: {filename}; choose a fresh run")
    for relative, digest in manifest.get("null_artifacts_sha256", {}).items():
        path = Path(manifest["output_root"]) / relative
        if _sha(path) != digest:
            raise ValueError(f"Prepared null-model artifact changed: {relative}")
    for relative, digest in manifest.get("input_snapshots_sha256", {}).items():
        if _sha(Path(manifest["output_root"]) / relative) != digest:
            raise ValueError(f"Prepared input snapshot changed: {relative}")


FORMULA_KEYS = ("include_baseline", "include_ef_interaction", "age_sex_interaction", "formula", "null_formula")
MODEL_FIELDS = ("link_function", "distribution_family", "fit_backend", "estimation_convention",
                "coefficient_scale", "backend_version")
COMPARISON_KEY = ("configuration_id", "sex_effect_choice", "feature_id", "model_id")


def _empty_coefficients(identity_columns=()):
    """Keep all-failed and preparation-only exports readable as CSV tables."""
    columns = [*COEFFICIENT_COLUMNS, *MODEL_FIELDS, "configuration_id", "sex_effect_choice",
               "feature_id", "model_id", "roi_name", *NORMALIZATION_COLUMNS, *identity_columns]
    return pd.DataFrame(columns=list(dict.fromkeys(columns)))


def _feature_annotations(manifest, label):
    """Use frozen display metadata without changing feature or cohort identities."""
    metadata = dict(manifest.get("feature_metadata", {}).get(label, {}))
    metadata.setdefault("roi_name", label)
    return metadata


def _formula_options(args=None, manifest=None, sex_effect=None):
    if manifest is not None:
        if sex_effect is not None and "formula_options_by_sex" in manifest:
            return _formula_options_by_sex(manifest=manifest)[sex_effect]
        supplied = manifest.get("formula_options", {})
    elif sex_effect is not None:
        return resolve_formula_options_by_sex(args)[sex_effect]
    else:
        supplied = {key: getattr(args, key) for key in FORMULA_KEYS if hasattr(args, key)}
    return resolve_formula_options(**supplied)


def _formula_options_by_sex(args=None, manifest=None):
    if manifest is None:
        return resolve_formula_options_by_sex(args)
    modes = manifest["sex_effects"]
    if "formula_options_by_sex" not in manifest:
        return {mode: _formula_options(manifest=manifest) for mode in modes}
    supplied = manifest["formula_options_by_sex"]
    if not isinstance(supplied, dict) or set(supplied) != set(modes):
        raise ValueError("Saved formula_options_by_sex must match the selected sex effects")
    return {mode: resolve_formula_options(**supplied[mode]) for mode in modes}


def _cohort_options(options):
    spec = get_model_spec("fixed", model_variant=MODEL_VARIANT, **options)
    return {"model_variant": MODEL_VARIANT, "include_baseline": options["include_baseline"],
            "extra_columns": spec.get("cohort_extra_columns", [])}


def _shared_cohort_options(options_by_sex):
    requirements = [_cohort_options(options) for options in options_by_sex.values()]
    return {"model_variant": MODEL_VARIANT,
            "include_baseline": any(item["include_baseline"] for item in requirements),
            "extra_columns": list(dict.fromkeys(column for item in requirements for column in item["extra_columns"]))}


def _model_options(args=None, manifest=None):
    """Model choices do not belong in source identities or cohort hashes."""
    link = (manifest.get("link_function", "identity") if manifest is not None
            else getattr(args, "link_function", "identity"))
    if manifest is not None and manifest.get("distribution_family", "gaussian") != "gaussian":
        raise ValueError("Saved run distribution_family must be gaussian")
    # Validate even for empty/preparation-only runs, before creating outputs.
    model_descriptor("fixed", link_function=link)
    return {"link_function": link}


def _comparison_settings(args=None, manifest=None):
    """Post-fit tests are separate from fitted-model and data identities."""
    if manifest is None:
        method = getattr(args, "model_comparison", "none")
    else:
        saved = manifest.get("comparison_settings", {"method": "none"})
        if not isinstance(saved, dict):
            raise ValueError("Saved comparison_settings must be a dictionary")
        method = saved.get("method", "none")
    if not isinstance(method, str) or method not in ("none", "auto", "partial_f"):
        raise ValueError("model_comparison must be none, auto, or partial_f")
    names = ("comparison_block", "comparison_age_view", "interaction_null_formula")
    values = ({name: saved.get(name) for name in names} if manifest is not None
              else {name: getattr(args, name, None) for name in names})
    if method != "partial_f":
        if any(value is not None for value in values.values()):
            raise ValueError("F-test block metadata requires model_comparison=partial_f")
        return {"method": method}
    if values["comparison_block"] not in ("efield", "dosage", "electrode_placement"):
        raise ValueError("partial_f requires comparison_block=efield, dosage, or electrode_placement")
    if values["comparison_age_view"] not in ("standard", "binned"):
        raise ValueError("partial_f requires comparison_age_view=standard or binned")
    if values["interaction_null_formula"] is not None:
        if values["comparison_block"] != "efield":
            raise ValueError("interaction_null_formula is supported only in the efield run")
        from .model_spec import _normalize_formula
        values["interaction_null_formula"] = _normalize_formula(values["interaction_null_formula"])
    return {"method": method, **values}


def _f_test_blocks(settings):
    if settings["method"] != "partial_f":
        return []
    return [settings["comparison_block"], *(["interaction"] if settings["interaction_null_formula"] else [])]


def _reference_options(options, settings, block="primary"):
    if block == "primary":
        return options
    if block != "interaction" or not settings.get("interaction_null_formula"):
        raise ValueError("Unknown reduced-model comparison block")
    full = get_model_spec("fixed", model_variant=MODEL_VARIANT, **options)["full_formula"]
    return resolve_formula_options(formula=full, null_formula=settings["interaction_null_formula"])


def _feature_dependent_null(options):
    formula = get_model_spec("fixed", null=True, model_variant=MODEL_VARIANT, **options)["fixed_formula"]
    return bool({"E", "E_x_ef_sf"}.intersection(formula_columns(formula)))


def _reference_input(data, cohort, options):
    formula = get_model_spec("fixed", null=True, model_variant=MODEL_VARIANT, **options)["fixed_formula"]
    predictors = [name for name in formula_columns(formula) if name in {"E", "E_x_ef_sf"}]
    result = cohort.copy()
    if predictors:
        result = result.merge(data[["person_id", "series_num", *predictors]],
                              on=["person_id", "series_num"], how="left", sort=False, validate="one_to_one")
    return result


def _null_reference(data, cohort, audit, mode, options, model_options, normalization):
    """Fingerprint actual reduced-model inputs without changing cohort identity."""
    frame = _reference_input(data, cohort, options)
    spec = get_model_spec(mode, null=True, model_variant=MODEL_VARIANT, **options, **model_options)
    columns = list(dict.fromkeys(["person_id", "series_num", "cgi_change",
                                   *formula_columns(spec["fixed_formula"]),
                                   *(["sex"] if mode == "random" else [])]))
    payload = {"version": 1, "model_id": spec["model_id"], "formula": spec["fixed_formula"],
               "sex_effect": mode, **model_options, "normalization": normalization,
               "cohort_sha256": audit["cohort_sha256"], "columns": columns,
               "observations": frame[columns].to_dict("records")}
    encoded = json.dumps(_safe(payload), sort_keys=True, allow_nan=False).encode()
    digest = hashlib.sha256(encoded).hexdigest()
    reference_id = "ref_" + digest
    record = {"null_reference_id": reference_id, "fingerprint_sha256": digest,
              "sex_effect": mode, "cohort_id": audit["cohort_id"],
              "cohort_sha256": audit["cohort_sha256"], "n_observations": len(frame),
              "formula_options": options, "null_formula": spec["fixed_formula"],
              "null_model_id": spec["model_id"], "normalization": normalization,
              "predictor_columns": columns,
              "input_text_columns": [name for name in frame if (
                  pd.api.types.is_object_dtype(frame[name]) or pd.api.types.is_string_dtype(frame[name]))],
              "input_data_sha256": hashlib.sha256(json.dumps(
                  _safe(frame.to_dict("records")), sort_keys=True, allow_nan=False).encode()).hexdigest(),
              "path": f"null/{mode}/{reference_id}"}
    return record, frame


def _validate_f_nesting(data, options):
    if data.empty:
        return
    from .model_comparison import _ols, _relation
    spec = get_model_spec("fixed", model_variant=MODEL_VARIANT, **options)
    try:
        full = formula_design(spec["full_formula"], data)
        null = formula_design(spec["null_formula"], data)
        y = data.cgi_change.to_numpy(float)
        full_fit, null_fit = _ols(full.to_numpy(float), y), _ols(null.to_numpy(float), y)
    except ValueError:
        # An individual unestimable design remains an explicit unavailable row.
        return
    if full_fit.rank != full.shape[1] or null_fit.rank != null.shape[1]:
        return
    if _relation(full_fit, null_fit) in ("nonnested", "full_nested_in_null"):
        raise ValueError("partial_f_requires_null_nested_in_full")


def _missing_policy(args=None, manifest=None):
    policy = (manifest.get("missing", "error") if manifest is not None
              else getattr(args, "missing", "error"))
    if policy not in ("error", "per-feature"):
        raise ValueError("missing must be error or per-feature")
    return policy


def _feature_sample(frame, label, column, *, missing, cohort_options):
    """Select observed E values for this one fit, preserving the source frame."""
    data = feature_frame(frame, label, column)
    observed = np.isfinite(data.E.to_numpy(float))
    if missing == "per-feature":
        data = data.loc[observed].copy()
    if len(data):
        cohort = canonical_cohort(data, **cohort_options)
        digest = cohort_sha256(cohort, **cohort_options)
    else:
        # Empty cohorts are identified without weakening canonical_cohort's
        # strict clinical validation for ordinary callers.
        cohort = canonical_cohort(frame, **cohort_options).iloc[:0].copy()
        digest = hashlib.sha256(b"[]").hexdigest()
    audit = {"cohort_id": digest[:16], "cohort_sha256": digest,
             "n_input": len(frame), "n_missing": int((~observed).sum()),
             "n_observations": len(data), "missing_policy": missing}
    return data, cohort, audit


def _sample_cohort_digest(cohort, cohort_options):
    return (cohort_sha256(cohort, **cohort_options) if len(cohort)
            else hashlib.sha256(b"[]").hexdigest())


def _missing_coefficients(frame, data, status, mode, options, model_options):
    """Keep unavailable ROI coefficient rows explicit, with no estimates."""
    terms = status.get("fixed_terms")
    if isinstance(terms, str):
        terms = json.loads(terms)
    if not terms:
        template = data if len(data) else frame
        if "E" not in template:
            template = template.assign(E=1.0, E_x_ef_sf=template.ef_sf)
        try:
            terms = get_model_spec(mode, model_variant=MODEL_VARIANT, data=template,
                                   **options, **model_options)["fixed_terms"]
        except ValueError:
            # A subset with one sex level can have no estimable treatment
            # contrast. Retain the planned original-cohort terms as missing.
            terms = get_model_spec(mode, model_variant=MODEL_VARIANT,
                                   sex_levels=sorted(frame.sex.unique()),
                                   **options, **model_options)["fixed_terms"]
    rows = pd.DataFrame({"term": terms or ["unavailable"]})
    for name in COEFFICIENT_COLUMNS:
        if name not in rows:
            rows[name] = np.nan
    rows["status"] = "unavailable"
    rows["unavailable_reason"] = status.get("error", "Coefficient inference unavailable")
    return rows


def _comparison_counts(table):
    statuses = Counter(table["comparison_status"].astype(str))
    return {"attempted": len(table), "available": statuses.get("ok", 0),
            "unavailable": statuses.get("unavailable", 0), "failed": statuses.get("failed", 0),
            "partial": int(table["comparison_partial"].astype(str).str.lower().eq("true").sum()),
            "method_counts": dict(sorted(Counter(table["comparison_method"].astype(str)).items()))}


def _descriptor(manifest, mode):
    return model_descriptor(mode, **_model_options(manifest=manifest))


def _check_descriptor(payload, expected, context):
    """Legacy identity records can omit descriptors; explicit conflicts fail."""
    for name, value in expected.items():
        if name not in payload:
            if expected["link_function"] != "identity":
                raise ValueError(f"{context} is missing model descriptor {name}")
            continue
        if payload[name] != value:
            raise ValueError(f"{context} model descriptor differs in {name}")


def _settings(sex_effect, options=None, manifest=None, model_options=None):
    if manifest is not None:
        saved = dict(manifest["fit_settings"][sex_effect])
        _check_descriptor(saved, _descriptor(manifest, sex_effect), "Frozen fit settings")
        # These are resolved provenance, not independent dataclass options.
        for name in MODEL_FIELDS:
            if name != "link_function":
                saved.pop(name, None)
        return FitSettings(**saved)
    return FitSettings(sex_effect=sex_effect, model_variant=MODEL_VARIANT,
                       **(options or {}), **(model_options or {}))


def _saved_settings(sex_effect, options, model_options):
    settings = _settings(sex_effect, options, model_options=model_options)
    return {**asdict(settings), **model_descriptor(sex_effect, **model_options)}


def build_plan(args):
    """Validate every planned design before creating output files or jobs."""
    root = run_root(args.analysis_name)
    if root.exists():
        raise FileExistsError(f"Run directory already exists; choose a fresh analysis name: {root}")
    sources = _source_files(args)
    options = _formula_options(args)
    options_by_sex = _formula_options_by_sex(args)
    model_options = _model_options(args)
    comparison_settings = _comparison_settings(args)
    missing = _missing_policy(args)
    if comparison_settings["method"] == "partial_f" and (
            list(options_by_sex) != ["fixed"] or model_options["link_function"] != "identity"):
        raise ValueError("partial_f requires fixed sex and the identity link")
    atlas = getattr(args, "atlas", None)
    if atlas is not None and (not isinstance(atlas, str)
                              or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", atlas) is None):
        raise ValueError("atlas must be a nonempty filename-safe label")
    cohort_options = _shared_cohort_options(options_by_sex)
    prepared = load_hcp_inputs(
        Path(sources["master_path"]["path"]),
        field_name=args.field_name, all_datasets=args.all_datasets, features=args.features,
        **next(iter(options_by_sex.values())), cohort_options=cohort_options, missing=missing,
        global_field_normalization=getattr(args, "global_field_normalization", "as-is"),
    )
    normalization = {name: prepared.master[name].iloc[0] for name in NORMALIZATION_COLUMNS}
    modes = list(options_by_sex)
    tasks, configurations, cohorts, design_rows = [], [], {}, []
    feature_cohorts = {}
    use_references = (comparison_settings["method"] == "partial_f"
                      or any(_feature_dependent_null(value) for value in options_by_sex.values()))
    null_references, reference_inputs, feature_references = {}, {}, {}
    for number, config in enumerate(prepared.configurations, 1):
        config_id = f"configuration_{number:04d}"
        cohort_id = config.cohort_sha256[:16]
        if missing == "error":
            if cohort_id in cohorts:
                require_same_cohort(cohorts[cohort_id], config.cohort, **cohort_options)
            cohorts[cohort_id] = config.cohort
        configurations.append({
            "configuration_id": config_id, **config.identity, **config.provenance,
            **({"atlas": atlas} if atlas else {}),
            "cohort_id": cohort_id, "cohort_sha256": config.cohort_sha256,
            "n_series": len(config.frame), "n_people": int(config.frame.person_id.nunique()),
            "path": f"configurations/{config_id}.csv",
        })
        if missing == "per-feature":
            feature_cohorts[config_id] = {}
            for label, column in prepared.features.items():
                _, subset, audit = _feature_sample(config.frame, label, column,
                                                   missing=missing, cohort_options=cohort_options)
                feature_cohorts[config_id][label] = audit
                if audit["cohort_id"] in cohorts:
                    if not subset.empty:
                        require_same_cohort(cohorts[audit["cohort_id"]], subset, **cohort_options)
                cohorts[audit["cohort_id"]] = subset
        for mode in modes:
            mode_options = options_by_sex[mode]
            descriptor = model_descriptor(mode, **model_options)
            if not use_references:
                try:
                    validate_null_design(config.cohort, sex_effect=mode, model_variant=MODEL_VARIANT,
                                         **mode_options, **model_options)
                except RandomSexDesignConflict:
                    raise
                except ValueError:
                    if missing == "error":
                        raise
            tasks.append({"task_id": len(tasks), "configuration_id": config_id,
                          "sex_effect": mode, "cohort_id": cohort_id,
                          "missing": missing,
                          "global_field_normalization": getattr(args, "global_field_normalization", "as-is"),
                          **normalization,
                          "comparison_settings": dict(comparison_settings),
                          "n_features": len(prepared.features), **descriptor})
            for label, column in prepared.features.items():
                design, subset, sample_audit = _feature_sample(config.frame, label, column,
                                                              missing=missing, cohort_options=cohort_options)
                if use_references:
                    references = {}
                    kinds = ["primary", *(["interaction"] if comparison_settings.get("interaction_null_formula") else [])]
                    for kind in kinds:
                        reduced_options = _reference_options(mode_options, comparison_settings, kind)
                        if comparison_settings["method"] == "partial_f":
                            _validate_f_nesting(design, reduced_options)
                        record, reference_input = _null_reference(
                            design, subset, sample_audit, mode, reduced_options, model_options, normalization)
                        try:
                            validate_null_design(reference_input, sex_effect=mode, model_variant=MODEL_VARIANT,
                                                 **reduced_options, **model_options)
                            record.update(design_status="prepared", design_error="")
                        except RandomSexDesignConflict:
                            if missing == "error" or not sample_audit["n_missing"]:
                                raise
                            record.update(design_status="failed", design_error="Random sex design conflict")
                        except ValueError as error:
                            record.update(design_status="failed", design_error=str(error))
                        reference_id = record["null_reference_id"]
                        if reference_id in null_references and record != null_references[reference_id]:
                            raise ValueError("Null reference fingerprint collision")
                        null_references[reference_id] = record
                        reference_inputs[reference_id] = reference_input
                        references[kind] = reference_id
                    feature_references.setdefault(config_id, {}).setdefault(mode, {})[label] = references
                try:
                    diagnostics = validate_feature_design(design, sex_effect=mode, model_variant=MODEL_VARIANT,
                                                          **mode_options, **model_options)
                    design_rows.append({**prepared.feature_metadata.get(label, {}),
                                        **normalization,
                                        "configuration_id": config_id, "sex_effect_choice": mode,
                                        "feature_id": label, "status": "prepared", **diagnostics,
                                        **(sample_audit if missing == "per-feature" else {}), **descriptor})
                except ValueError as error:
                    if (isinstance(error, RandomSexDesignConflict)
                            and (missing == "error" or not sample_audit["n_missing"])):
                        raise
                    # A degenerate individual parcel remains an explicit attempt.
                    design_rows.append({**prepared.feature_metadata.get(label, {}),
                                        **normalization,
                                        "configuration_id": config_id, "sex_effect_choice": mode,
                                        "feature_id": label, "status": "failed", "error": str(error),
                                        **(sample_audit if missing == "per-feature" else {}), **descriptor})
    if sources != _source_files(args):
        raise ValueError("Inputs changed during preparation")
    if (missing == "error" and comparison_settings["method"] != "partial_f"
            and any(item.get("formula") for item in options_by_sex.values())
            and design_rows and all(row["status"] == "failed" for row in design_rows)):
        raise ValueError("Custom formula produced no valid feature designs: " + design_rows[0]["error"])
    variants = {mode: {"full": get_model_spec(mode, model_variant=MODEL_VARIANT, **options_by_sex[mode], **model_options),
                       "null": get_model_spec(mode, null=True, model_variant=MODEL_VARIANT,
                                              **options_by_sex[mode], **model_options)} for mode in modes}
    manifest = {
        "schema_version": 1, "analysis_type": "hcp_series_models", "status": "prepared",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_name": args.analysis_name, "output_root": str(root), "inputs": sources,
        "runtime_script_dir": str(root / "runtime/cli/hcp"),
        "arguments": vars(args), "code_sha256": _code_files(),
        "python": platform.python_version(),
        "dependencies": {name: importlib.metadata.version(name) for name in (
            "numpy", "pandas", "scipy", "statsmodels", "patsy", "openpyxl", "matplotlib")},
        "model_variant": MODEL_VARIANT, "models": variants, "sex_effects": modes,
        **model_options, "distribution_family": "gaussian", "atlas": atlas,
        "roi_statistic": resolve_roi_statistic(prepared.master),
        "global_field_normalization": getattr(args, "global_field_normalization", "as-is"),
        **normalization,
        "formula_options": options, "formula_options_by_sex": options_by_sex, "cohort_options": cohort_options,
        "comparison_settings": comparison_settings,
        **({"null_reference_schema_version": 1, "null_references": null_references,
            "feature_null_references": feature_references} if use_references else {}),
        **({"comparison_block": comparison_settings["comparison_block"],
            "comparison_age_view": comparison_settings["comparison_age_view"],
            "interaction_null_formula": comparison_settings["interaction_null_formula"],
            "f_test_blocks": _f_test_blocks(comparison_settings),
            "planned_f_tests": sum(task["n_features"] for task in tasks) * len(_f_test_blocks(comparison_settings))}
           if comparison_settings["method"] == "partial_f" else {}),
        "missing": missing,
        **({"feature_cohorts": feature_cohorts, "null_cohort_ids": sorted(cohorts)}
           if missing == "per-feature" else {}),
        "fit_settings": {mode: _saved_settings(mode, options_by_sex[mode], model_options) for mode in modes},
        "observation_unit": "treatment course", "courses_assumed_independent": True,
        "source_mode": "saved_hcp_clinical_master",
        "clinical_mapping": "preserved from the supplied postprocessing master",
        "patient_random_effect": False, "person_id_role": "alignment and provenance only",
        "outcome": "cgi_start - cgi_end", "representative_session": 2,
        "ef_sf": {"name": "electric field scale factor",
                  "definition": "pulse_width_ms * percent_charge * frequency_hz"},
        "features": prepared.features, "excluded_parcels": ["lh.???", "rh.???"],
        "feature_metadata": prepared.feature_metadata,
        "region_labels": prepared.region_labels_provenance,
        "configurations": configurations, "tasks": tasks,
        "planned_feature_fits": sum(task["n_features"] for task in tasks),
        "planned_null_fits": len(null_references) if use_references else len(cohorts) * len(modes),
        "prepare_only": args.prepare_only,
        "n_unassigned_courses": len(prepared.unassigned_courses),
        "design_failures": sum(row["status"] == "failed" for row in design_rows),
    }
    return manifest, prepared, reference_inputs if use_references else cohorts, pd.DataFrame(design_rows)


def preview_plan(args):
    return _safe(build_plan(args)[0])


def prepare_run(args):
    manifest, prepared, cohorts, designs = build_plan(args)
    root = Path(manifest["output_root"])
    root.mkdir(parents=True, exist_ok=False)
    _csv(root / "clinical/master.csv", prepared.master)
    _csv(root / "clinical/unassigned_courses.csv", prepared.unassigned_courses)
    if "roi_labels.csv" in manifest["inputs"]:
        source = manifest["inputs"]["roi_labels.csv"]
        snapshot = root / "clinical/roi_labels.csv"
        shutil.copyfile(source["path"], snapshot)
        digest = _sha(snapshot)
        if digest != source["sha256"]:
            raise ValueError("ROI labels changed while creating the input snapshot")
        manifest["input_snapshots_sha256"] = {"clinical/roi_labels.csv": digest}
        manifest["region_labels"].update(snapshot_path="clinical/roi_labels.csv", snapshot_sha256=digest)
    _csv(root / "design_status.csv", designs)
    for entry, config in zip(manifest["configurations"], prepared.configurations):
        _csv(root / entry["path"], config.frame)
        entry["sha256"] = _sha(root / entry["path"])
    _json(root / "tasks.json", manifest["tasks"])
    model_options = _model_options(manifest=manifest)
    cohort_options = manifest["cohort_options"]
    manifest["null_artifacts_sha256"] = {}
    if "null_references" in manifest:
        null_tasks = [(reference_id, frame, manifest["null_references"][reference_id]["sex_effect"])
                      for reference_id, frame in cohorts.items()]
    else:
        null_tasks = [(cohort_id, cohort, mode) for cohort_id, cohort in cohorts.items()
                      for mode in manifest["sex_effects"]]
    for reference_id, cohort, mode in null_tasks:
        reference = manifest.get("null_references", {}).get(reference_id)
        options = (reference["formula_options"] if reference is not None
                   else _formula_options(manifest=manifest, sex_effect=mode))
        descriptor = _descriptor(manifest, mode)
        folder = root / "null" / mode / reference_id
        _csv(folder / "model_input.csv", cohort)
        if args.prepare_only:
            try:
                status = {"status": "prepared", **validate_null_design(
                    cohort, sex_effect=mode, model_variant=MODEL_VARIANT, **options, **model_options)}
            except ValueError as error:
                if reference is None and _missing_policy(manifest=manifest) != "per-feature":
                    raise
                status = {"status": "failed", "converged": False, "error": str(error), **sample_counts(cohort)}
            coefficients = pd.DataFrame()
        else:
            settings = _settings(mode, manifest=manifest)
            if reference is not None:
                settings = replace(settings, **options)
            coefficients, status = fit_null(cohort, settings)
        status.update(**descriptor, sex_effect_choice=mode,
                      cohort_id=reference["cohort_id"] if reference is not None else reference_id,
                      **{name: manifest[name] for name in NORMALIZATION_COLUMNS},
                      **({"atlas": manifest["atlas"]} if manifest.get("atlas") else {}),
                      roi_statistic=manifest["roi_statistic"],
                      cohort_sha256=_sample_cohort_digest(cohort, cohort_options))
        if reference is not None:
            status.update(null_reference_id=reference_id, reference_input_sha256=reference["input_data_sha256"])
        if not coefficients.empty:
            coefficients = coefficients.assign(**descriptor, **{name: manifest[name] for name in NORMALIZATION_COLUMNS})
        else:
            coefficients = _empty_coefficients(("cohort_id", "cohort_sha256", "roi_statistic", "atlas"))
        if reference is not None:
            coefficients = coefficients.assign(null_reference_id=reference_id,
                                                 cohort_id=reference["cohort_id"],
                                                 cohort_sha256=reference["cohort_sha256"])
        _json(folder / "status.json", status)
        _csv(folder / "coefficients.csv", coefficients)
        for name in ("model_input.csv", "status.json", "coefficients.csv"):
            manifest["null_artifacts_sha256"][str((folder / name).relative_to(root))] = _sha(folder / name)
    _snapshot_runtime(root, manifest)
    _validate_sources(manifest)
    _json(root / "run.json", manifest)
    return _safe(manifest)


def _load_run(analysis_name):
    root = run_root(analysis_name)
    manifest = json.loads((root / "run.json").read_text())
    if manifest.get("analysis_type") != "hcp_series_models" or manifest.get("schema_version") != 1:
        raise ValueError("Unsupported HCP run manifest")
    if manifest["prepare_only"]:
        raise ValueError("Preparation-only runs cannot be fitted or finalized; use a fresh analysis name")
    comparison_settings = _comparison_settings(manifest=manifest)
    if comparison_settings["method"] == "partial_f":
        if manifest["sex_effects"] != ["fixed"] or manifest.get("link_function", "identity") != "identity":
            raise ValueError("partial_f requires fixed sex and the identity link")
        for name in ("comparison_block", "comparison_age_view", "interaction_null_formula"):
            if manifest.get(name) != comparison_settings[name]:
                raise ValueError("Saved F-test metadata differs from the comparison settings")
        blocks = _f_test_blocks(comparison_settings)
        if (manifest.get("f_test_blocks") != blocks
                or manifest.get("planned_f_tests") != manifest["planned_feature_fits"] * len(blocks)):
            raise ValueError("Saved F-test coverage differs from the planned fits")
    if "null_references" in manifest and manifest.get("null_reference_schema_version") != 1:
        raise ValueError("Unsupported null-reference schema")
    _missing_policy(manifest=manifest)
    normalization_mode = manifest.get("global_field_normalization", "as-is")
    if normalization_mode not in ("as-is", "raw", "normalized"):
        raise ValueError("Saved global_field_normalization must be as-is, raw, or normalized")
    if normalization_mode == "normalized" and manifest.get("normed_global_field") is not True:
        raise ValueError("Saved normalized run lacks matching global-field metadata")
    if normalization_mode == "raw" and (manifest.get("normalization_method") != "none"
                                         or manifest.get("normed_global_field") is not False):
        raise ValueError("Saved raw run has incompatible normalization metadata")
    for entry in manifest["configurations"]:
        for name in NORMALIZATION_COLUMNS:
            if name in manifest and entry.get(name) != manifest[name]:
                raise ValueError("Saved configuration normalization metadata differs from the run")
    options_by_sex = _formula_options_by_sex(manifest=manifest)
    for mode in manifest["sex_effects"]:
        expected = _descriptor(manifest, mode)
        settings = _settings(mode, manifest=manifest)
        if getattr(settings, "link_function", "identity") != expected["link_function"]:
            raise ValueError("Frozen fit settings differ from the run link_function")
        options = options_by_sex[mode]
        if any(getattr(settings, key) != options.get(key) for key in FORMULA_KEYS):
            raise ValueError("Frozen fit settings differ from the per-sex formula options")
        for kind in ("full", "null"):
            saved = manifest["models"][mode][kind]
            _check_descriptor(saved, expected, "Saved model")
            resolved = get_model_spec(mode, null=kind == "null", model_variant=MODEL_VARIANT,
                                      **options, **_model_options(manifest=manifest))
            if any(saved.get(key) != resolved[key] for key in ("model_id", "fixed_formula")):
                raise ValueError("Saved model differs from the per-sex formula options")
    for task in manifest["tasks"]:
        if task.get("missing", "error") != _missing_policy(manifest=manifest):
            raise ValueError("Fit-task missing settings differ from the run")
        if task.get("global_field_normalization", "as-is") != normalization_mode:
            raise ValueError("Fit-task normalization settings differ from the run")
        for name in NORMALIZATION_COLUMNS:
            if name in manifest and task.get(name) != manifest[name]:
                raise ValueError("Fit-task normalization metadata differs from the run")
        _check_descriptor(task, _descriptor(manifest, task["sex_effect"]), "Saved task")
        if _comparison_settings(manifest={"comparison_settings": task.get("comparison_settings", {"method": "none"})}) != _comparison_settings(manifest=manifest):
            raise ValueError("Saved task comparison settings differ from the run")
    _validate_sources(manifest)
    return root, manifest


def _read_config(root, entry, cohort_options=None):
    path = validate_output_path(root / entry["path"])
    if not path.is_relative_to(root) or _sha(path) != entry["sha256"]:
        raise ValueError("Prepared configuration data changed")
    frame = pd.read_csv(path, float_precision="round_trip", keep_default_na=False, na_values=["", "NaN", "nan"])
    if cohort_sha256(frame, **(cohort_options or {"model_variant": MODEL_VARIANT})) != entry["cohort_sha256"]:
        raise ValueError("Prepared configuration cohort hash differs")
    for name in NORMALIZATION_COLUMNS:
        if name in entry:
            expected = "" if pd.isna(entry[name]) else entry[name]
            if name not in frame or not frame[name].fillna("").eq(expected).all():
                raise ValueError("Prepared configuration normalization metadata differs")
    return frame


def _read_reference_input(root, mode, reference):
    return pd.read_csv(root / "null" / mode / reference["null_reference_id"] / "model_input.csv",
                       float_precision="round_trip", keep_default_na=False, na_values=["", "NaN", "nan"],
                       dtype={name: str for name in reference.get("input_text_columns", ["person_id", "sex"])})


def _sampled_feature(root, manifest, entry, frame, label, column, mode, cohort_options,
                     reference_kind="primary"):
    missing = _missing_policy(manifest=manifest)
    data, cohort, audit = _feature_sample(frame, label, column,
                                          missing=missing, cohort_options=cohort_options)
    if missing == "per-feature":
        expected = manifest["feature_cohorts"][entry["configuration_id"]][label]
        if audit != expected:
            raise ValueError("Prepared feature cohort differs from its frozen plan")
    elif "null_references" not in manifest:
        audit = {"cohort_id": entry["cohort_id"], "cohort_sha256": entry["cohort_sha256"]}
    if "null_references" in manifest:
        reference_id = manifest["feature_null_references"][entry["configuration_id"]][mode][label][reference_kind]
        options = _reference_options(_formula_options(manifest=manifest, sex_effect=mode),
                                     _comparison_settings(manifest=manifest), reference_kind)
        expected, _ = _null_reference(
            data, cohort, audit, mode, options, _model_options(manifest=manifest),
            {name: manifest[name] for name in NORMALIZATION_COLUMNS})
        reference = manifest["null_references"][reference_id]
        if reference_id != expected["null_reference_id"] or any(
                reference.get(name) != value for name, value in expected.items()):
            raise ValueError("Prepared null-reference identity differs from its frozen design")
        audit["null_reference_id"] = reference_id
        folder = root / "null" / mode / reference_id
        saved = _read_reference_input(root, mode, reference)
        actual_input_hash = hashlib.sha256(json.dumps(
            _safe(saved.to_dict("records")), sort_keys=True, allow_nan=False).encode()).hexdigest()
        if actual_input_hash != reference["input_data_sha256"]:
            raise ValueError("Prepared null-reference input differs from its frozen design")
    else:
        folder = root / "null" / mode / audit["cohort_id"]
        saved = pd.read_csv(folder / "model_input.csv", float_precision="round_trip",
                            keep_default_na=False, na_values=["", "NaN", "nan"])
    null_status = json.loads((folder / "status.json").read_text())
    if cohort.empty:
        if not saved.empty or not set(cohort).issubset(saved):
            raise ValueError("Saved empty null and feature cohorts differ")
    else:
        require_same_cohort(saved, cohort, **cohort_options)
    if null_status["cohort_sha256"] != audit["cohort_sha256"]:
        raise ValueError("Saved null and feature cohort hashes differ")
    if "null_references" in manifest and (
            null_status.get("null_reference_id") != reference_id
            or null_status.get("model_id") != reference["null_model_id"]
            or null_status.get("reference_input_sha256") != reference["input_data_sha256"]):
        raise ValueError("Saved null metadata differs from its frozen reference")
    _check_descriptor(null_status, _descriptor(manifest, mode), "Saved null")
    if missing == "per-feature" or "null_references" in manifest:
        audit.update(n_series=len(data), n_dropped=audit["n_missing"])
    return data, cohort, null_status, audit


def _null_initial(null_status, data, mode, options, model_options):
    """Embed a matching null estimate as one log-model optimizer start."""
    if (model_options["link_function"] != "log" or not null_status.get("converged")
            or null_status.get("likelihood_valid") is not True):
        return None
    terms = null_status.get("fixed_terms")
    estimates = null_status.get("point_coefficients")
    try:
        terms = json.loads(terms) if isinstance(terms, str) else terms
        estimates = json.loads(estimates) if isinstance(estimates, str) else estimates
        if isinstance(estimates, dict):
            terms = list(estimates) if terms is None else terms
            estimates = [estimates[term] for term in terms]
        if not isinstance(terms, list) or not isinstance(estimates, list) or len(terms) != len(estimates):
            return None
        full_terms = get_model_spec(mode, model_variant=MODEL_VARIANT, data=data,
                                    **options, **model_options)["fixed_terms"]
        if not set(terms).issubset(full_terms) or not np.isfinite(np.asarray(estimates, float)).all():
            return None
        mapping = dict(zip(terms, estimates))
        return {"fixed_terms": full_terms, "beta": [mapping.get(term, 0.0) for term in full_terms],
                "residual_variance": null_status.get("residual_variance"),
                "sex_variance": null_status.get("sex_variance")}
    except (TypeError, ValueError, KeyError):
        return None


def fit_task(analysis_name, task_id):
    root, manifest = _load_run(analysis_name)
    if isinstance(task_id, bool) or task_id < 0 or task_id >= len(manifest["tasks"]):
        raise ValueError("Invalid task ID")
    task = manifest["tasks"][task_id]
    cohort_options = manifest.get("cohort_options", _cohort_options(_formula_options(manifest=manifest)))
    entry = next(item for item in manifest["configurations"] if item["configuration_id"] == task["configuration_id"])
    frame = _read_config(root, entry, cohort_options)
    folder = root / "fits" / task["sex_effect"] / task["configuration_id"]
    folder.mkdir(parents=True, exist_ok=False)
    mode = task["sex_effect"]
    descriptor = _descriptor(manifest, mode)
    options = _formula_options(manifest=manifest, sex_effect=mode)
    model_options = _model_options(manifest=manifest)
    comparison_settings = _comparison_settings(manifest=manifest)
    statuses, coefficients, comparisons, f_tests = [], [], [], []
    identity = {key: value for key, value in entry.items() if key not in {"path", "sha256"}}
    # Source datasets are retained per observation in configurations/*.csv.
    identity.update({name: json.dumps(identity[name], sort_keys=True) for name in (
        "source_dataset_roots", "source_dataset_counts")})
    for label, column in manifest["features"].items():
        data, cohort, null_status, sample_audit = _sampled_feature(
            root, manifest, entry, frame, label, column, mode, cohort_options)
        fit_identity = {**identity, **sample_audit}
        if _missing_policy(manifest=manifest) == "per-feature" or "null_references" in manifest:
            fit_identity["n_people"] = int(data.person_id.nunique())
        initial = _null_initial(null_status, data, mode, options, model_options)
        fit_kwargs = {"initial": initial} if initial is not None else {}
        fitted, status = fit_feature(data, _settings(mode, manifest=manifest), **fit_kwargs)
        _check_descriptor(status, descriptor, "Feature fit")
        annotations = _feature_annotations(manifest, label)
        status = {**annotations, **fit_identity, **status, "feature_id": label,
                  "sex_effect_choice": mode, "patient_random_effect": False, **descriptor}
        if comparison_settings["method"] != "none":
            from .model_comparison import COMPARISON_FIELDS, compare_model_pair

            full_spec, null_spec = manifest["models"][mode]["full"], manifest["models"][mode]["null"]
            metrics = compare_model_pair(
                data, full_status=status, null_status=null_status,
                full_formula=full_spec["fixed_formula"], null_formula=null_spec["fixed_formula"],
                sex_effect=mode, link_function=model_options["link_function"], method=comparison_settings["method"],
            )
            if (not isinstance(metrics, dict) or set(metrics) != set(COMPARISON_FIELDS)
                    or any(not name.startswith("comparison_") for name in metrics)
                    or set(metrics).intersection(status)):
                raise ValueError("Model comparison returned conflicting or incomplete namespaced metrics")
            status.update(metrics)
            comparisons.append({**annotations, **fit_identity, **descriptor,
                                "feature_id": label, "sex_effect_choice": mode,
                                "model_id": status["model_id"], **metrics})
            if comparison_settings["method"] == "partial_f":
                common = {**annotations, **fit_identity, **descriptor,
                          "analysis": manifest["analysis_name"], "outcome": "cgi_change",
                          "feature_id": label, "sex_effect_choice": mode,
                          "model_id": status["model_id"], "n_observations": len(data),
                          "full_fit_status": status["status"], "full_fit_error": status.get("error", ""),
                          "null_fit_status": null_status["status"], "null_fit_error": null_status.get("error", ""),
                          "comparison_age_view": comparison_settings["comparison_age_view"]}
                f_tests.append({**common, "comparison_block": comparison_settings["comparison_block"], **metrics})
                if comparison_settings["interaction_null_formula"]:
                    _, _, interaction_null, interaction_audit = _sampled_feature(
                        root, manifest, entry, frame, label, column, mode, cohort_options,
                        reference_kind="interaction")
                    interaction_options = _reference_options(options, comparison_settings, "interaction")
                    interaction_spec = get_model_spec(mode, null=True, model_variant=MODEL_VARIANT,
                                                       **interaction_options, **model_options)
                    interaction_metrics = compare_model_pair(
                        data, full_status=status, null_status=interaction_null,
                        full_formula=full_spec["fixed_formula"], null_formula=interaction_spec["fixed_formula"],
                        sex_effect=mode, link_function=model_options["link_function"], method="partial_f")
                    f_tests.append({**common, **interaction_audit,
                                    "null_fit_status": interaction_null["status"],
                                    "null_fit_error": interaction_null.get("error", ""),
                                    "comparison_block": "interaction", **interaction_metrics})
        statuses.append(status)
        if fitted.empty and _missing_policy(manifest=manifest) == "per-feature":
            fitted = _missing_coefficients(frame, data, status, mode, options, model_options)
        if not fitted.empty:
            coefficients.append(fitted.assign(**{**annotations, **fit_identity, "feature_id": label,
                                                  "sex_effect_choice": mode, "model_id": status["model_id"],
                                                  **descriptor}))
    status_table = pd.DataFrame(statuses)
    _csv(folder / "fit_status.csv", status_table)
    _csv(folder / "coefficients.csv", pd.concat(coefficients, ignore_index=True)
         if coefficients else _empty_coefficients(identity))
    artifact_names = ["fit_status.csv", "coefficients.csv"]
    if comparison_settings["method"] != "none":
        from .model_comparison import COMPARISON_FIELDS

        comparison_table = (pd.DataFrame(comparisons) if comparisons else
                            pd.DataFrame(columns=[*COMPARISON_KEY, *MODEL_FIELDS, *COMPARISON_FIELDS]))
        _csv(folder / "model_comparisons.csv", comparison_table)
        artifact_names.append("model_comparisons.csv")
    if comparison_settings["method"] == "partial_f":
        _csv(folder / "f_tests.csv", pd.DataFrame(f_tests))
        artifact_names.append("f_tests.csv")
    summary = {**task, "comparison_settings": comparison_settings,
               "attempted": len(statuses), "valid_wald": int(status_table.status.eq("ok").sum()),
               "failed_wald": int(status_table.status.eq("failed").sum()),
               "converged": int(status_table.converged.eq(True).sum()), "status": "complete",
               "artifacts_sha256": {name: _sha(folder / name) for name in artifact_names}}
    if comparison_settings["method"] != "none":
        summary.update(comparison_settings=comparison_settings, comparison_rows=len(comparisons),
                       model_comparisons=_comparison_counts(comparison_table))
    if comparison_settings["method"] == "partial_f":
        summary.update(f_test_rows=len(f_tests), f_test_blocks=manifest["f_test_blocks"])
    _json(folder / "complete.json", summary)
    return summary


def finalize_run(analysis_name):
    from .hcp_aic import compare_hcp_models, save_hcp_aic_plots, unavailable_hcp_comparisons
    root, manifest = _load_run(analysis_name)
    options = _formula_options(manifest=manifest)
    model_options = _model_options(manifest=manifest)
    comparison_settings = _comparison_settings(manifest=manifest)
    cohort_options = manifest.get("cohort_options", _cohort_options(options))
    missing = _missing_policy(manifest=manifest)
    if (root / "summary.json").exists():
        raise FileExistsError("Run already finalized")
    statuses, coefficients, receipts, comparisons, f_tests = [], [], [], [], []
    for task in manifest["tasks"]:
        config_entry = next(entry for entry in manifest["configurations"]
                            if entry["configuration_id"] == task["configuration_id"])
        _read_config(root, config_entry, cohort_options)
        folder = root / "fits" / task["sex_effect"] / task["configuration_id"]
        receipt = json.loads((folder / "complete.json").read_text())
        if receipt.get("missing", "error") != missing:
            raise ValueError("Fit-task missing settings differ from the run")
        if _comparison_settings(manifest={"comparison_settings": receipt.get("comparison_settings", {"method": "none"})}) != comparison_settings:
            raise ValueError("Fit-task comparison settings differ from the run")
        descriptor = _descriptor(manifest, task["sex_effect"])
        _check_descriptor(receipt, descriptor, "Fit-task receipt")
        if receipt["attempted"] != task["n_features"]:
            raise ValueError("Incomplete parcel-fit task")
        for name, digest in receipt["artifacts_sha256"].items():
            if _sha(folder / name) != digest:
                raise ValueError("Fit artifacts changed after completion")
        table = pd.read_csv(folder / "fit_status.csv", dtype={name: str for name in MODEL_FIELDS})
        if len(table) != task["n_features"] or set(table.feature_id) != set(manifest["features"]):
            raise ValueError("Missing or duplicated parcel results")
        if table.sex_effect_choice.ne(task["sex_effect"]).any() or table.configuration_id.ne(task["configuration_id"]).any():
            raise ValueError("Fit-task identity mismatch")
        for _, row in table.iterrows():
            _check_descriptor(row, descriptor, "Fit-task status")
            if "null_references" in manifest:
                expected_reference = manifest["feature_null_references"][task["configuration_id"]][task["sex_effect"]][row.feature_id]["primary"]
                if row.get("null_reference_id") != expected_reference:
                    raise ValueError("Fit-task primary null reference differs from its frozen plan")
        if comparison_settings["method"] != "none":
            from .model_comparison import COMPARISON_FIELDS

            if (receipt.get("comparison_settings") != comparison_settings
                    or receipt.get("comparison_rows") != task["n_features"]
                    or "model_comparisons.csv" not in receipt["artifacts_sha256"]):
                raise ValueError("Incomplete model-comparison task receipt")
            compared = pd.read_csv(folder / "model_comparisons.csv", dtype={name: str for name in MODEL_FIELDS})
            required = {*COMPARISON_KEY, *MODEL_FIELDS, *COMPARISON_FIELDS, "cohort_sha256"}
            if not required.issubset(compared.columns) or len(compared) != task["n_features"]:
                raise ValueError("Incomplete model-comparison artifact")
            if compared.duplicated(list(COMPARISON_KEY)).any():
                raise ValueError("Duplicated model-comparison identity")
            indexed = compared.set_index(list(COMPARISON_KEY))
            expected_rows = table.set_index(list(COMPARISON_KEY))
            if set(indexed.index) != set(expected_rows.index):
                raise ValueError("Model-comparison identity differs from its fit task")
            indexed = indexed.reindex(expected_rows.index)
            expected_null = manifest["models"][task["sex_effect"]]["null"]["model_id"]
            if (indexed.comparison_full_model_id.ne(expected_rows.index.get_level_values("model_id")).any()
                    or indexed.comparison_null_model_id.ne(expected_null).any()
                    or indexed.comparison_requested_method.ne(comparison_settings["method"]).any()
                    or indexed.cohort_sha256.ne(expected_rows.cohort_sha256).any()):
                raise ValueError("Model-comparison full/null or cohort identity mismatch")
            if "null_references" in manifest and (
                    "null_reference_id" not in indexed
                    or indexed.null_reference_id.ne(expected_rows.null_reference_id).any()):
                raise ValueError("Model-comparison null reference differs from its fit task")
            for _, row in compared.iterrows():
                _check_descriptor(row, descriptor, "Model-comparison artifact")
            for name in COMPARISON_FIELDS:
                if name not in expected_rows or not indexed[name].fillna("").astype(str).equals(
                        expected_rows[name].fillna("").astype(str)):
                    raise ValueError(f"Model-comparison metrics differ from fit status: {name}")
            if not compared.comparison_status.isin(["ok", "unavailable", "failed"]).all():
                raise ValueError("Invalid model-comparison status")
            comparisons.append(compared)
        if comparison_settings["method"] == "partial_f":
            from .model_comparison import COMPARISON_FIELDS
            expected_count = task["n_features"] * len(manifest["f_test_blocks"])
            if (receipt.get("f_test_rows") != expected_count
                    or receipt.get("f_test_blocks") != manifest["f_test_blocks"]
                    or "f_tests.csv" not in receipt["artifacts_sha256"]):
                raise ValueError("Incomplete F-test task receipt")
            tests = pd.read_csv(folder / "f_tests.csv", dtype={name: str for name in MODEL_FIELDS})
            required = {*COMPARISON_KEY, *COMPARISON_FIELDS, "comparison_block", "comparison_age_view",
                        "analysis", "null_reference_id", "cohort_sha256", "n_observations"}
            if len(tests) != expected_count or not required.issubset(tests):
                raise ValueError("Incomplete F-test task artifact")
            test_key = [*COMPARISON_KEY, "comparison_block"]
            if tests.duplicated(test_key).any():
                raise ValueError("Duplicated F-test contrast identity")
            expected_pairs = {(feature, block) for feature in manifest["features"] for block in manifest["f_test_blocks"]}
            if set(zip(tests.feature_id, tests.comparison_block)) != expected_pairs:
                raise ValueError("F-test contrast coverage differs from the planned features")
            indexed_status = table.set_index("feature_id")
            for _, row in tests.iterrows():
                status = indexed_status.loc[row.feature_id]
                kind = "interaction" if row.comparison_block == "interaction" else "primary"
                reference_id = manifest["feature_null_references"][task["configuration_id"]][task["sex_effect"]][row.feature_id][kind]
                reference = manifest["null_references"][reference_id]
                expected_options = _reference_options(
                    _formula_options(manifest=manifest, sex_effect=task["sex_effect"]), comparison_settings, kind)
                expected_spec = get_model_spec(task["sex_effect"], null=True, model_variant=MODEL_VARIANT,
                                               **expected_options, **model_options)
                if (row.configuration_id != task["configuration_id"] or row.sex_effect_choice != task["sex_effect"]
                        or row.comparison_age_view != comparison_settings["comparison_age_view"]
                        or row.analysis != manifest["analysis_name"] or row.model_id != status.model_id
                        or row.comparison_full_model_id != status.model_id
                        or row.comparison_null_model_id != reference["null_model_id"]
                        or row.comparison_null_formula != reference["null_formula"]
                        or row.comparison_requested_method != "partial_f"
                        or row.null_reference_id != reference_id
                        or reference_id != "ref_" + reference["fingerprint_sha256"]
                        or reference["formula_options"] != expected_options
                        or reference["null_formula"] != expected_spec["fixed_formula"]
                        or reference["null_model_id"] != expected_spec["model_id"]
                        or reference["normalization"] != {name: manifest[name] for name in NORMALIZATION_COLUMNS}
                        or reference["cohort_sha256"] != status.cohort_sha256
                        or reference["n_observations"] != status.n_observations
                        or row.cohort_sha256 != status.cohort_sha256
                        or row.n_observations != status.n_observations):
                    raise ValueError("F-test identity differs from its frozen full/reference pair")
                _check_descriptor(row, descriptor, "F-test artifact")
                if row.comparison_status not in ("ok", "unavailable", "failed"):
                    raise ValueError("Invalid F-test status")
                if kind == "primary":
                    for name in COMPARISON_FIELDS:
                        first, second = row[name], status[name]
                        if not (pd.isna(first) and pd.isna(second)) and str(first) != str(second):
                            raise ValueError("Primary F-test metrics differ from the fit status")
            f_tests.append(tests)
        statuses.append(table)
        if (folder / "coefficients.csv").stat().st_size > 1:
            fitted = pd.read_csv(folder / "coefficients.csv", dtype={name: str for name in MODEL_FIELDS})
            for _, row in fitted.iterrows():
                _check_descriptor(row, descriptor, "Fit-task coefficient")
            coefficients.append(fitted)
        receipts.append(receipt)
    all_status = pd.concat(statuses, ignore_index=True)
    if len(all_status) != manifest["planned_feature_fits"]:
        raise ValueError("Overall parcel-fit count differs from plan")
    aic_tables, null_statuses = [], []
    for mode in manifest["sex_effects"]:
        options = _formula_options(manifest=manifest, sex_effect=mode)
        reference_column = "null_reference_id" if "null_references" in manifest else "cohort_id"
        for reference_id in sorted(set(all_status.loc[all_status.sex_effect_choice.eq(mode), reference_column])):
            selected = all_status.loc[all_status.sex_effect_choice.eq(mode) & all_status[reference_column].eq(reference_id)]
            first = selected.iloc[0]
            cohort_id = first.cohort_id
            first_entry = next(item for item in manifest["configurations"]
                               if item["configuration_id"] == first.configuration_id)
            first_frame = _read_config(root, first_entry, cohort_options)
            _, cohort, null, _ = _sampled_feature(
                root, manifest, first_entry, first_frame, first.feature_id,
                manifest["features"][first.feature_id], mode, cohort_options)
            if _sample_cohort_digest(cohort, cohort_options) != null["cohort_sha256"]:
                raise ValueError("Null-model data changed after preparation")
            null_statuses.append(null)
            null_data = (_read_reference_input(root, mode, manifest["null_references"][reference_id])
                         if "null_references" in manifest else cohort)
            for config_id, config_status in selected.groupby("configuration_id", sort=True):
                entry = next(item for item in manifest["configurations"] if item["configuration_id"] == config_id)
                frame = _read_config(root, entry, cohort_options)
                def data_for_feature(label):
                    data, _, _, audit = _sampled_feature(
                        root, manifest, entry, frame, label, manifest["features"][label], mode, cohort_options)
                    if audit["cohort_id"] != cohort_id:
                        raise ValueError("Feature results use a different null cohort")
                    if "null_references" in manifest and audit["null_reference_id"] != reference_id:
                        raise ValueError("Feature results use a different reduced-model reference")
                    return data
                aic_status = config_status.drop(columns=[name for name in config_status if name.startswith("comparison_")])
                unavailable = cohort.empty
                if missing == "per-feature" and not unavailable:
                    try:
                        # Invalid tiny subsets can lack sex categories or
                        # cannot construct the null's categorical design.
                        get_model_spec(mode, null=True, model_variant=MODEL_VARIANT, data=null_data,
                                       **options, **model_options)
                    except ValueError:
                        if null.get("status") != "failed" or null.get("converged"):
                            raise
                        unavailable = True
                if missing == "per-feature" and unavailable:
                    # Verify each frozen subset before exporting unavailability.
                    for label in aic_status.feature_id:
                        data_for_feature(label)
                    aic_tables.append(unavailable_hcp_comparisons(
                        aic_status, null, sex_effect=mode, reason="insufficient_observed_roi_data",
                        cohort_digest=first.cohort_sha256, n_observations=len(cohort), **model_options))
                    continue
                aic_tables.append(compare_hcp_models(
                    aic_status, null, sex_effect=mode, cohort=cohort, **options, **model_options,
                    cohort_options=cohort_options,
                    feature_data=data_for_feature, null_data=null_data,
                ))
    aic = pd.concat(aic_tables, ignore_index=True)
    # The comparison helper's legacy null-reference schema omits this field;
    # every row belongs to the one statistic validated for this master.
    aic["roi_statistic"] = manifest.get("roi_statistic", "mean")
    for name in NORMALIZATION_COLUMNS:
        if name in manifest:
            aic[name] = manifest[name]
    if manifest.get("atlas"):
        aic["atlas"] = manifest["atlas"]
    # Reserve final output before writing so concurrent finalizers cannot collide.
    (root / "aic").mkdir(exist_ok=False)
    _csv(root / "fit_status.csv", all_status)
    _csv(root / "coefficients.csv", pd.concat(coefficients, ignore_index=True)
         if coefficients else _empty_coefficients())
    _csv(root / "null_results.csv", pd.DataFrame(null_statuses))
    _csv(root / "aic/comparisons.csv", aic)
    if comparison_settings["method"] != "none":
        all_comparisons = pd.concat(comparisons, ignore_index=True)
        if len(all_comparisons) != manifest["planned_feature_fits"]:
            raise ValueError("Overall model-comparison count differs from plan")
        _csv(root / "model_comparisons.csv", all_comparisons)
    if comparison_settings["method"] == "partial_f":
        all_f_tests = pd.concat(f_tests, ignore_index=True)
        if len(all_f_tests) != manifest["planned_f_tests"]:
            raise ValueError("Overall F-test count differs from the frozen plan")
        _csv(root / "f_tests.csv", all_f_tests)
    plots = []
    for mode in manifest["sex_effects"]:
        options = _formula_options(manifest=manifest, sex_effect=mode)
        selected = aic.loc[aic.sex_effect_choice.eq(mode)]
        plots.extend(save_hcp_aic_plots(selected, root / "aic/plots" / mode, sex_effect=mode,
                                        **options, **model_options))
    mode_counts = {}
    for mode, table in all_status.groupby("sex_effect_choice"):
        comparisons = aic.loc[aic.sex_effect_choice.eq(mode) & ~aic.is_null]
        mode_counts[mode] = {**_descriptor(manifest, mode),
                             "attempted": len(table), "valid_wald": int(table.status.eq("ok").sum()),
                             "failed_wald": int(table.status.eq("failed").sum()),
                             "converged": int(table.converged.eq(True).sum()),
                             "aic_eligible": int(comparisons.aic_eligible.sum()),
                             "aic_comparison_available": int(comparisons.aic_comparison_available.sum()),
                             "failure_reasons": table.loc[table.status.eq("failed"), "error"].value_counts().to_dict()}
    summary = {"status": "complete", "planned_feature_fits": manifest["planned_feature_fits"],
               **model_options, "distribution_family": "gaussian", "atlas": manifest.get("atlas"),
               "roi_statistic": manifest.get("roi_statistic", "mean"),
               "global_field_normalization": manifest.get("global_field_normalization", "as-is"),
               **{name: manifest[name] for name in NORMALIZATION_COLUMNS if name in manifest},
               "missing": missing,
               "attempted_feature_fits": len(all_status),
               "null_fits": len(manifest["null_references"]) if "null_references" in manifest else len(null_statuses),
               "n_configurations": len(manifest["configurations"]), "n_features": len(manifest["features"]),
               "sex_effects": mode_counts, "plots": plots, "tasks": receipts,
               "completed_at_utc": datetime.now(timezone.utc).isoformat()}
    if comparison_settings["method"] != "none":
        summary.update(comparison_settings=comparison_settings,
                       model_comparisons=_comparison_counts(all_comparisons))
    if comparison_settings["method"] == "partial_f":
        summary.update(comparison_block=comparison_settings["comparison_block"],
                       comparison_age_view=comparison_settings["comparison_age_view"],
                       f_test_blocks=manifest["f_test_blocks"], planned_f_tests=manifest["planned_f_tests"],
                       f_test_rows=len(all_f_tests), primary_null_fits=len(null_statuses),
                       artifacts_sha256={"f_tests.csv": _sha(root / "f_tests.csv")})
    _json(root / "summary.json", summary)
    return _safe(summary)
