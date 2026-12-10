"""Prepare, fit, and reconcile HCP course models in independently scheduled tasks."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil

import numpy as np
import pandas as pd

from analysis_paths import lmm_analysis_name, resolve_analysis_dir, validate_output_path
from .cohort import cohort_sha256, require_same_cohort
from .fitting import FitSettings, fit_feature, fit_null, validate_feature_design, validate_null_design
from .hcp_adapter import MODEL_VARIANT, feature_frame, load_hcp_inputs
from .model_spec import get_model_spec, resolve_formula_options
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
        data.to_csv(stream, index=False)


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
    for name in ("match_summary.csv", "unassigned_clinical_series.csv"):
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


FORMULA_KEYS = ("include_baseline", "include_ef_interaction", "age_sex_interaction", "formula", "null_formula")


def _formula_options(args=None, manifest=None):
    if manifest is not None:
        supplied = manifest.get("formula_options", {})
    else:
        supplied = {key: getattr(args, key) for key in FORMULA_KEYS if hasattr(args, key)}
    return resolve_formula_options(**supplied)


def _cohort_options(options):
    spec = get_model_spec("fixed", model_variant=MODEL_VARIANT, **options)
    return {"model_variant": MODEL_VARIANT, "include_baseline": options["include_baseline"],
            "extra_columns": spec.get("cohort_extra_columns", [])}


def _settings(sex_effect, options=None, manifest=None):
    if manifest is not None:
        return FitSettings(**manifest["fit_settings"][sex_effect])
    return FitSettings(sex_effect=sex_effect, model_variant=MODEL_VARIANT, **(options or {}))


def build_plan(args):
    """Validate every planned design before creating output files or jobs."""
    root = run_root(args.analysis_name)
    if root.exists():
        raise FileExistsError(f"Run directory already exists; choose a fresh analysis name: {root}")
    sources = _source_files(args)
    options = _formula_options(args)
    cohort_options = _cohort_options(options)
    prepared = load_hcp_inputs(
        Path(sources["master_path"]["path"]),
        field_name=args.field_name, all_datasets=args.all_datasets, features=args.features,
        **options,
    )
    modes = ["fixed", "random"] if args.sex_effect == "both" else [args.sex_effect]
    tasks, configurations, cohorts, design_rows = [], [], {}, []
    for number, config in enumerate(prepared.configurations, 1):
        config_id = f"configuration_{number:04d}"
        cohort_id = config.cohort_sha256[:16]
        if cohort_id in cohorts:
            require_same_cohort(cohorts[cohort_id], config.cohort, **cohort_options)
        cohorts[cohort_id] = config.cohort
        configurations.append({
            "configuration_id": config_id, **config.identity, **config.provenance,
            "cohort_id": cohort_id, "cohort_sha256": config.cohort_sha256,
            "n_series": len(config.frame), "n_people": int(config.frame.person_id.nunique()),
            "path": f"configurations/{config_id}.csv",
        })
        for mode in modes:
            validate_null_design(config.cohort, sex_effect=mode, model_variant=MODEL_VARIANT, **options)
            tasks.append({"task_id": len(tasks), "configuration_id": config_id,
                          "sex_effect": mode, "cohort_id": cohort_id,
                          "n_features": len(prepared.features)})
            for label, column in prepared.features.items():
                design = feature_frame(config.frame, label, column)
                try:
                    diagnostics = validate_feature_design(design, sex_effect=mode, model_variant=MODEL_VARIANT, **options)
                    design_rows.append({"configuration_id": config_id, "sex_effect_choice": mode,
                                        "feature_id": label, "status": "prepared", **diagnostics})
                except ValueError as error:
                    # A degenerate individual parcel remains an explicit attempt.
                    design_rows.append({"configuration_id": config_id, "sex_effect_choice": mode,
                                        "feature_id": label, "status": "failed", "error": str(error)})
    if sources != _source_files(args):
        raise ValueError("Inputs changed during preparation")
    if options.get("formula") and design_rows and all(row["status"] == "failed" for row in design_rows):
        raise ValueError("Custom formula produced no valid feature designs: " + design_rows[0]["error"])
    variants = {mode: {"full": get_model_spec(mode, model_variant=MODEL_VARIANT, **options),
                       "null": get_model_spec(mode, null=True, model_variant=MODEL_VARIANT, **options)} for mode in modes}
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
        "roi_statistic": resolve_roi_statistic(prepared.master),
        "formula_options": options, "cohort_options": cohort_options,
        "fit_settings": {mode: asdict(_settings(mode, options)) for mode in modes},
        "observation_unit": "treatment course", "courses_assumed_independent": True,
        "source_mode": "saved_hcp_clinical_master",
        "clinical_mapping": "preserved from the supplied postprocessing master",
        "patient_random_effect": False, "person_id_role": "alignment and provenance only",
        "outcome": "cgi_start - cgi_end", "representative_session": 2,
        "ef_sf": {"name": "electric field scale factor",
                  "definition": "pulse_width_ms * percent_charge * frequency_hz"},
        "features": prepared.features, "excluded_parcels": ["lh.???", "rh.???"],
        "configurations": configurations, "tasks": tasks,
        "planned_feature_fits": sum(task["n_features"] for task in tasks),
        "planned_null_fits": len(cohorts) * len(modes),
        "prepare_only": args.prepare_only,
        "n_unassigned_courses": len(prepared.unassigned_courses),
        "design_failures": sum(row["status"] == "failed" for row in design_rows),
    }
    return manifest, prepared, cohorts, pd.DataFrame(design_rows)


def preview_plan(args):
    return _safe(build_plan(args)[0])


def prepare_run(args):
    manifest, prepared, cohorts, designs = build_plan(args)
    root = Path(manifest["output_root"])
    root.mkdir(parents=True, exist_ok=False)
    _csv(root / "clinical/master.csv", prepared.master)
    _csv(root / "clinical/unassigned_courses.csv", prepared.unassigned_courses)
    _csv(root / "design_status.csv", designs)
    for entry, config in zip(manifest["configurations"], prepared.configurations):
        _csv(root / entry["path"], config.frame)
        entry["sha256"] = _sha(root / entry["path"])
    _json(root / "tasks.json", manifest["tasks"])
    options = _formula_options(manifest=manifest)
    cohort_options = manifest["cohort_options"]
    manifest["null_artifacts_sha256"] = {}
    for cohort_id, cohort in cohorts.items():
        for mode in manifest["sex_effects"]:
            folder = root / "null" / mode / cohort_id
            _csv(folder / "model_input.csv", cohort)
            if args.prepare_only:
                status = {"status": "prepared", **validate_null_design(
                    cohort, sex_effect=mode, model_variant=MODEL_VARIANT, **options)}
                coefficients = pd.DataFrame()
            else:
                coefficients, status = fit_null(cohort, _settings(mode, manifest=manifest))
            status.update(sex_effect_choice=mode, cohort_id=cohort_id,
                          roi_statistic=manifest["roi_statistic"],
                          cohort_sha256=cohort_sha256(cohort, **cohort_options))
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
    _validate_sources(manifest)
    return root, manifest


def _read_config(root, entry, cohort_options=None):
    path = validate_output_path(root / entry["path"])
    if not path.is_relative_to(root) or _sha(path) != entry["sha256"]:
        raise ValueError("Prepared configuration data changed")
    frame = pd.read_csv(path, float_precision="round_trip", keep_default_na=False, na_values=[""])
    if cohort_sha256(frame, **(cohort_options or {"model_variant": MODEL_VARIANT})) != entry["cohort_sha256"]:
        raise ValueError("Prepared configuration cohort hash differs")
    return frame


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
    cohort = pd.read_csv(root / "null" / mode / task["cohort_id"] / "model_input.csv",
                         float_precision="round_trip", keep_default_na=False, na_values=[""])
    require_same_cohort(cohort, frame, **cohort_options)
    statuses, coefficients = [], []
    identity = {key: value for key, value in entry.items() if key not in {"path", "sha256"}}
    # Source datasets are retained per observation in configurations/*.csv.
    identity.update({name: json.dumps(identity[name], sort_keys=True) for name in (
        "source_dataset_roots", "source_dataset_counts")})
    for label, column in manifest["features"].items():
        data = feature_frame(frame, label, column)
        fitted, status = fit_feature(data, _settings(mode, manifest=manifest))
        status = {**identity, **status, "feature_id": label, "roi_name": label,
                  "sex_effect_choice": mode, "patient_random_effect": False}
        statuses.append(status)
        if not fitted.empty:
            coefficients.append(fitted.assign(**{**identity, "feature_id": label, "roi_name": label,
                                                  "sex_effect_choice": mode, "model_id": status["model_id"]}))
    status_table = pd.DataFrame(statuses)
    _csv(folder / "fit_status.csv", status_table)
    _csv(folder / "coefficients.csv", pd.concat(coefficients, ignore_index=True) if coefficients else pd.DataFrame())
    summary = {**task, "attempted": len(statuses), "valid_wald": int(status_table.status.eq("ok").sum()),
               "failed_wald": int(status_table.status.eq("failed").sum()),
               "converged": int(status_table.converged.eq(True).sum()), "status": "complete",
               "artifacts_sha256": {name: _sha(folder / name) for name in ("fit_status.csv", "coefficients.csv")}}
    _json(folder / "complete.json", summary)
    return summary


def finalize_run(analysis_name):
    from .hcp_aic import compare_hcp_models, save_hcp_aic_plots
    root, manifest = _load_run(analysis_name)
    options = _formula_options(manifest=manifest)
    cohort_options = manifest.get("cohort_options", _cohort_options(options))
    if (root / "summary.json").exists():
        raise FileExistsError("Run already finalized")
    statuses, coefficients, receipts = [], [], []
    for task in manifest["tasks"]:
        config_entry = next(entry for entry in manifest["configurations"]
                            if entry["configuration_id"] == task["configuration_id"])
        _read_config(root, config_entry, cohort_options)
        folder = root / "fits" / task["sex_effect"] / task["configuration_id"]
        receipt = json.loads((folder / "complete.json").read_text())
        if receipt["attempted"] != task["n_features"]:
            raise ValueError("Incomplete parcel-fit task")
        for name, digest in receipt["artifacts_sha256"].items():
            if _sha(folder / name) != digest:
                raise ValueError("Fit artifacts changed after completion")
        table = pd.read_csv(folder / "fit_status.csv")
        if len(table) != task["n_features"] or set(table.feature_id) != set(manifest["features"]):
            raise ValueError("Missing or duplicated parcel results")
        if table.sex_effect_choice.ne(task["sex_effect"]).any() or table.configuration_id.ne(task["configuration_id"]).any():
            raise ValueError("Fit-task identity mismatch")
        statuses.append(table)
        if (folder / "coefficients.csv").stat().st_size > 1:
            coefficients.append(pd.read_csv(folder / "coefficients.csv"))
        receipts.append(receipt)
    all_status = pd.concat(statuses, ignore_index=True)
    if len(all_status) != manifest["planned_feature_fits"]:
        raise ValueError("Overall parcel-fit count differs from plan")
    aic_tables, null_statuses = [], []
    for mode in manifest["sex_effects"]:
        for cohort_id in sorted({entry["cohort_id"] for entry in manifest["configurations"]}):
            folder = root / "null" / mode / cohort_id
            null = json.loads((folder / "status.json").read_text())
            cohort = pd.read_csv(folder / "model_input.csv", float_precision="round_trip",
                                 keep_default_na=False, na_values=[""])
            if cohort_sha256(cohort, **cohort_options) != null["cohort_sha256"]:
                raise ValueError("Null-model data changed after preparation")
            null_statuses.append(null)
            selected = all_status.loc[all_status.sex_effect_choice.eq(mode) & all_status.cohort_id.eq(cohort_id)]
            for config_id, config_status in selected.groupby("configuration_id", sort=True):
                entry = next(item for item in manifest["configurations"] if item["configuration_id"] == config_id)
                frame = _read_config(root, entry, cohort_options)
                def data_for_feature(label):
                    return feature_frame(frame, label, manifest["features"][label])
                aic_tables.append(compare_hcp_models(
                    config_status, null, sex_effect=mode, cohort=cohort, **options,
                    cohort_columns=cohort_options.get("extra_columns", []),
                    feature_data=data_for_feature,
                ))
    aic = pd.concat(aic_tables, ignore_index=True)
    # The comparison helper's legacy null-reference schema omits this field;
    # every row belongs to the one statistic validated for this master.
    aic["roi_statistic"] = manifest.get("roi_statistic", "mean")
    # Reserve final output before writing so concurrent finalizers cannot collide.
    (root / "aic").mkdir(exist_ok=False)
    _csv(root / "fit_status.csv", all_status)
    _csv(root / "coefficients.csv", pd.concat(coefficients, ignore_index=True) if coefficients else pd.DataFrame())
    _csv(root / "null_results.csv", pd.DataFrame(null_statuses))
    _csv(root / "aic/comparisons.csv", aic)
    plots = []
    for mode in manifest["sex_effects"]:
        selected = aic.loc[aic.sex_effect_choice.eq(mode)]
        plots.extend(save_hcp_aic_plots(selected, root / "aic/plots" / mode, sex_effect=mode, **options))
    mode_counts = {}
    for mode, table in all_status.groupby("sex_effect_choice"):
        comparisons = aic.loc[aic.sex_effect_choice.eq(mode) & ~aic.is_null]
        mode_counts[mode] = {"attempted": len(table), "valid_wald": int(table.status.eq("ok").sum()),
                             "failed_wald": int(table.status.eq("failed").sum()),
                             "converged": int(table.converged.eq(True).sum()),
                             "aic_eligible": int(comparisons.aic_eligible.sum()),
                             "aic_comparison_available": int(comparisons.aic_comparison_available.sum()),
                             "failure_reasons": table.loc[table.status.eq("failed"), "error"].value_counts().to_dict()}
    summary = {"status": "complete", "planned_feature_fits": manifest["planned_feature_fits"],
               "roi_statistic": manifest.get("roi_statistic", "mean"),
               "attempted_feature_fits": len(all_status), "null_fits": len(null_statuses),
               "n_configurations": len(manifest["configurations"]), "n_features": len(manifest["features"]),
               "sex_effects": mode_counts, "plots": plots, "tasks": receipts,
               "completed_at_utc": datetime.now(timezone.utc).isoformat()}
    _json(root / "summary.json", summary)
    return _safe(summary)
