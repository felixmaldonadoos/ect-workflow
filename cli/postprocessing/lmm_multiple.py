#!/usr/bin/env python3
"""Validate and stage a master-by-formula LMM batch without launching workers."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from zoneinfo import ZoneInfo


sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _bootstrap import configure_imports
from _master_registry import load_master_registry

REPOSITORY_ROOT = configure_imports()

from series_models.model_spec import get_model_spec


_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")
_OPTIONS = ("include_baseline", "include_ef_interaction", "age_sex_interaction")
_DEFAULTS = dict(include_baseline=True, include_ef_interaction=True, age_sex_interaction=False)
_TOP_KEYS = {"master_path", "atlas", "field_name", "all_datasets", "features", "experiments", "link_function", "global_field_normalization"}
_EXPERIMENT_KEYS = {"name", "sex_effect", "link_function", "formula", "null_formula", "features", "global_field_normalization", *_OPTIONS}
_REGISTRY_COLUMNS = ("analysis", "atlas", "roi_statistic", "master_path")
_ANALYSIS_COLUMNS = ("analysis", "atlas", "roi_statistic", "formula_name", "link_function",
                     "distribution_family", "global_field_normalization", "sex_effect", "master_path")


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _name(value, label):
    if not isinstance(value, str) or _NAME.fullmatch(value) is None:
        raise ValueError(f"{label} requires filename-safe letters, digits, underscores, hyphens, or periods")
    return value


def _readable_file(value, label):
    path = Path(value).expanduser().resolve(strict=True)
    if not path.is_file() or not os.access(path, os.R_OK):
        raise ValueError(f"{label} is missing or unreadable: {path}")
    return path


def _features(value, label):
    if value is None:
        return None
    if not isinstance(value, list) or not value or any(
        not isinstance(item, str) or not item or item != item.strip() or "\0" in item
        for item in value
    ) or len(value) != len(set(value)):
        raise ValueError(f"{label} must contain unique, nonempty, unpadded feature strings")
    return list(value)


def _links(value, label, *, multiple=False):
    if not isinstance(value, str):
        raise ValueError(f"{label} must name identity or log")
    choices = value.split() if multiple else [value]
    if not choices or len(choices) != len(set(choices)) or any(link not in ("identity", "log") for link in choices):
        raise ValueError(f"{label} must contain unique supported links: identity and/or log")
    return choices


def _normalizations(value, label):
    if not isinstance(value, str) or value not in ("as-is", "raw", "normalized", "both"):
        raise ValueError(f"{label} must be as-is, raw, normalized, or both")
    return ["raw", "normalized"] if value == "both" else [value]


def load_experiment_config(path, *, environment=None):
    """Read the existing experiment schema, using the master registry as source.

    Top-level master_path and atlas are deliberately ignored: the same formula
    descriptions are applied to every validated registry master.
    """
    env = os.environ if environment is None else environment
    source = _readable_file(path, "Formula experiment configuration")
    with source.open(encoding="utf-8-sig") as stream:
        config = json.load(stream, object_pairs_hook=_object)
    if not isinstance(config, dict):
        raise ValueError("Experiment configuration must be a JSON object")
    if unknown := set(config) - _TOP_KEYS:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
    if config.get("all_datasets", True) is not True:
        raise ValueError("Formula batches require all_datasets=true")
    field = _name(env.get("FIELD_NAME", config.get("field_name", "magnE_mean")), "field_name")
    fallback_sex = env.get("SEX_EFFECT", "both")
    if not isinstance(fallback_sex, str) or fallback_sex not in ("fixed", "random", "both"):
        raise ValueError("SEX_EFFECT must be fixed, random, or both")
    shared_links = _links(config.get("link_function", "identity"), "link_function")
    if "LINK_FUNCTIONS" in env:
        shared_links = _links(env["LINK_FUNCTIONS"], "LINK_FUNCTIONS", multiple=True)
    shared_normalization = env.get("GLOBAL_FIELD_NORMALIZATION", config.get("global_field_normalization", "as-is"))
    shared_normalizations = _normalizations(shared_normalization, "global_field_normalization")
    shared_features = _features(config.get("features"), "features")
    experiments = config.get("experiments")
    if not isinstance(experiments, list) or not experiments:
        raise ValueError("experiments must be a nonempty list")
    normalized, names = [], set()
    for number, experiment in enumerate(experiments, 1):
        if not isinstance(experiment, dict):
            raise ValueError(f"Experiment {number} must be an object")
        if unknown := set(experiment) - _EXPERIMENT_KEYS:
            raise ValueError(f"Experiment {number} has unknown keys: {sorted(unknown)}")
        name = _name(experiment.get("name"), f"Experiment {number} name")
        if name in names:
            raise ValueError(f"Duplicate experiment name: {name}")
        names.add(name)
        sex = experiment.get("sex_effect", fallback_sex)
        if not isinstance(sex, str) or sex not in ("fixed", "random", "both"):
            raise ValueError(f"Experiment {name}: sex_effect must be fixed, random, or both")
        links = (_links(experiment["link_function"], f"Experiment {name} link_function")
                 if "link_function" in experiment else list(shared_links))
        item = {"name": name, "sex_effect": sex, "link_functions": links,
                "features": _features(experiment.get("features", shared_features), f"Experiment {name} features"),
                "global_field_normalizations": _normalizations(
                    experiment.get("global_field_normalization", shared_normalization),
                    f"Experiment {name} global_field_normalization")}
        supplied = [key in experiment for key in ("formula", "null_formula")]
        if any(supplied):
            if not all(supplied):
                raise ValueError(f"Experiment {name}: formula and null_formula must be supplied together")
            if any(option in experiment for option in _OPTIONS):
                raise ValueError(f"Experiment {name}: explicit formulas cannot be mixed with preset options")
            for key in ("formula", "null_formula"):
                value = experiment[key]
                if not isinstance(value, str) or not value.strip() or "\0" in value:
                    raise ValueError(f"Experiment {name}: {key} must be a nonempty formula string")
                item[key] = value
        else:
            for key, default in _DEFAULTS.items():
                value = experiment.get(key, default)
                if not isinstance(value, bool):
                    raise ValueError(f"Experiment {name}: {key} must be Boolean")
                item[key] = value
        normalized.append(item)
    parallel = env.get("SLURM_NTASKS", "1")
    if not isinstance(parallel, str) or re.fullmatch(r"[1-9][0-9]*", parallel) is None:
        raise ValueError("SLURM_NTASKS must be a positive integer")
    return {"field_name": field, "all_datasets": True, "features": shared_features,
            "default_sex_effect": fallback_sex, "link_functions": shared_links,
            "global_field_normalizations": shared_normalizations,
            "max_parallel": int(parallel), "experiments": normalized}


def _formula_identity(formula):
    """Compare Patsy model terms independently of textual term ordering."""
    from patsy import ModelDesc

    description = ModelDesc.from_formula(formula)
    return tuple(sorted(tuple(sorted(factor.code for factor in term.factors))
                        for term in description.rhs_termlist))


def _overlap(first, second):
    return first is None or second is None or bool(set(first).intersection(second))


def _provenance(path, content):
    return {"path": str(path), "sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)}


def build_batch_plan(masters_tsv, config_path, results_root, *, run_id=None,
                     prepare_only=False, environment=None):
    """Validate every source, name, and model before any output is created.

    Core workers subsequently validate their numerical designs and cohorts.
    Planning never launches fitting, preparation jobs, or child processes.
    """
    env = os.environ if environment is None else environment
    registry = _readable_file(masters_tsv, "Master registry")
    config = _readable_file(config_path, "Formula experiment configuration")
    registry_content, config_content = registry.read_bytes(), config.read_bytes()
    masters = load_master_registry(registry)
    settings = load_experiment_config(config, environment=env)
    if registry_content != registry.read_bytes() or config_content != config.read_bytes():
        raise ValueError("Inputs changed during formula-batch validation")
    identifier = _name(datetime.now(ZoneInfo("America/Chicago")).strftime("%Y%m%d_%H%M%S_%f")
                       if run_id is None else run_id, "run_id")
    parent = Path(results_root).expanduser().resolve()
    if parent.exists() and not parent.is_dir():
        raise ValueError(f"Results root must be a directory: {parent}")
    output = parent / f"lmm_multiple_{identifier}"
    if len(output.name.encode("utf-8")) > 255:
        raise ValueError("run_id is too long for a batch directory name")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Batch directory already exists; choose a fresh run ID: {output}")
    runner = _readable_file(REPOSITORY_ROOT / "cli/postprocessing/lmm.py", "LMM runner")
    executable = env.get("SIMNIBS_PYTHON") or sys.executable
    plans, names, identities = [], set(), {}
    for master in masters:
        for experiment in settings["experiments"]:
            explicit = "formula" in experiment
            options = ({"formula": experiment["formula"], "null_formula": experiment["null_formula"]}
                       if explicit else {key: experiment[key] for key in _OPTIONS})
            modes = ("fixed", "random") if experiment["sex_effect"] == "both" else (experiment["sex_effect"],)
            for normalization in experiment["global_field_normalizations"]:
                for link in experiment["link_functions"]:
                    name = re.sub(r"_+", "_", f"{master['analysis']}_{experiment['name']}"
                                  + ("" if normalization == "as-is" else f"_{normalization}")
                                  + ("_log" if link == "log" else ""))
                    _name(name, "Expanded analysis name")
                    if len((name + ".args").encode("utf-8")) > 255:
                        raise ValueError(f"Expanded analysis name is too long: {name}")
                    if name in names:
                        raise ValueError(f"Expanded analysis name collision: {name}")
                    names.add(name)
                    specifications = {}
                    for sex in modes:
                        full = get_model_spec(sex, model_variant="baseline_dose", link_function=link, **options)
                        null = get_model_spec(sex, null=True, model_variant="baseline_dose", link_function=link, **options)
                        key = (master["master_path"], sex, link, normalization,
                               _formula_identity(full["full_formula"]), _formula_identity(full["null_formula"]))
                        for previous in identities.get(key, []):
                            if _overlap(experiment["features"], previous["features"]):
                                raise ValueError(
                                    f"Duplicate overlapping model specifications: {previous['analysis']} and {name} "
                                    f"({sex}, {link}); choose distinct full/null formulas or disjoint features"
                                )
                        identities.setdefault(key, []).append({"analysis": name, "features": experiment["features"]})
                        specifications[sex] = {"full": full, "null": null}
                    arguments = ["--master-path", master["master_path"], "--analysis-name", name,
                                 "--atlas", master["atlas"], "--field-name", settings["field_name"],
                                 "--sex-effect", experiment["sex_effect"], "--link-function", link,
                                 "--global-field-normalization", normalization, "--all-datasets"]
                    if explicit:
                        arguments += ["--formula", experiment["formula"], "--null-formula", experiment["null_formula"]]
                    else:
                        arguments += ["--baseline" if experiment["include_baseline"] else "--no-baseline",
                                      "--ef-interaction" if experiment["include_ef_interaction"] else "--no-ef-interaction"]
                        if experiment["age_sex_interaction"]:
                            arguments.append("--age-sex-interaction")
                    if experiment["features"] is not None:
                        arguments += ["--features", *experiment["features"]]
                    if prepare_only:
                        arguments.append("--prepare-only")
                    if any("\0" in value for value in arguments):
                        raise ValueError(f"Analysis arguments cannot contain NUL bytes: {name}")
                    plans.append({
                        "analysis": name, "analysis_name": name, "atlas": master["atlas"],
                        "roi_statistic": master["roi_statistic"], "formula_name": experiment["name"],
                        "link_function": link, "distribution_family": "gaussian",
                        "global_field_normalization": normalization, "sex_effect": experiment["sex_effect"],
                        "master_path": master["master_path"], "features": experiment["features"],
                        "formula": experiment.get("formula", specifications[modes[0]]["full"]["fixed_formula"]),
                        "null_formula": experiment.get("null_formula", specifications[modes[0]]["null"]["fixed_formula"]),
                        "model_specifications": specifications, "arguments": arguments,
                        "command": [executable, "-B", "-u", str(runner), *arguments],
                        "output_root": str(output / "lmm" / name),
                    })
    return {
        "schema_version": 1, "mode": "prepare-only" if prepare_only else "run", "run_id": identifier,
        "output_root": str(output), "results_root": str(parent), "runner_path": str(runner),
        "masters_tsv": str(registry), "config_path": str(config), "settings": settings,
        "max_parallel": settings["max_parallel"], "n_masters": len(masters),
        "n_experiments": len(settings["experiments"]), "n_analyses": len(plans),
        "inputs": {"masters_tsv": _provenance(registry, registry_content),
                   "config": _provenance(config, config_content)},
        "source_masters": masters, "analyses": plans,
    }


def _write_registry(path, fields, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def stage_batch(plan):
    """Save a complete validated batch for the shell's bounded worker pool."""
    output = Path(plan["output_root"])
    snapshots = {}
    for key in ("masters_tsv", "config"):
        source = plan["inputs"][key]
        content = Path(source["path"]).read_bytes()
        if hashlib.sha256(content).hexdigest() != source["sha256"]:
            raise ValueError(f"Input changed after formula-batch validation: {source['path']}")
        snapshots[key] = content
    # Finish serialization before creating directories, so malformed argument
    # records or plan values cannot leave a partially staged scientific batch.
    encoded_plan = (json.dumps(plan, indent=2, allow_nan=False) + "\n").encode("utf-8")
    command_files = {}
    for analysis in plan["analyses"]:
        name = _name(analysis["analysis"], "Expanded analysis name")
        arguments = analysis["arguments"]
        if any(not isinstance(value, str) or "\0" in value for value in arguments):
            raise ValueError(f"Invalid analysis argument: {name}")
        command_files[name] = b"\0".join(value.encode("utf-8") for value in arguments) + b"\0"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)
    (output / "commands").mkdir()
    (output / "input_masters.tsv").write_bytes(snapshots["masters_tsv"])
    (output / "input_formula_experiments.json").write_bytes(snapshots["config"])
    _write_registry(output / "masters.tsv", _REGISTRY_COLUMNS, plan["source_masters"])
    _write_registry(output / "analyses.tsv", _ANALYSIS_COLUMNS, plan["analyses"])
    (output / "plan.json").write_bytes(encoded_plan)
    (output / "analysis_names.txt").write_text("".join(name + "\n" for name in command_files), encoding="utf-8")
    for name, content in command_files.items():
        (output / "commands" / f"{name}.args").write_bytes(content)
    return output


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--masters-tsv", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--run-id", help="Fresh batch identifier; defaults to a Chicago timestamp")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Print the expanded plan without creating files or jobs")
    mode.add_argument("--prepare-only", action="store_true", help="Stage worker arguments that export designs without fitting")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        plan = build_batch_plan(args.masters_tsv, args.config, args.results_root,
                                run_id=args.run_id, prepare_only=args.prepare_only)
        if args.dry_run:
            plan["mode"] = "dry-run"
            print(json.dumps(plan, indent=2, allow_nan=False))
        else:
            print(stage_batch(plan))
    except (OSError, ValueError, RuntimeError, KeyError, csv.Error) as error:
        print(f"Multiple LMM: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
