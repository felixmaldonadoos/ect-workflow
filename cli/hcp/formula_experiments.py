#!/usr/bin/env python3
"""Plan multiple explicit HCP full/null formulas; preview is the default mode."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _bootstrap import configure_imports

configure_imports()

from analysis_paths import lmm_run_dir
from series_models.model_spec import get_model_spec
from simnibs_parcel_analysis.field_normalization import normalization_modes


_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")
_OPTIONS = ("include_baseline", "include_ef_interaction", "age_sex_interaction")
_DEFAULTS = dict(include_baseline=True, include_ef_interaction=True, age_sex_interaction=False)
_MODES = ("dry-run", "prepare-only", "submit")


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _name(value, label):
    if not isinstance(value, str) or _NAME.fullmatch(value) is None:
        raise ValueError(f"{label} requires letters, digits, underscores, hyphens, or periods and an alphanumeric start")
    return value


def _file(value, label, *, base_dir):
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError(f"{label} must name a readable file")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    path = path.resolve()
    if not path.is_file() or not os.access(path, os.R_OK):
        raise ValueError(f"{label} is missing or unreadable: {path}")
    return path


def _features(value, label):
    if value is None:
        return None
    if not isinstance(value, list) or not value or any(
        not isinstance(item, str) or not item or item != item.strip() for item in value
    ) or len(value) != len(set(value)):
        raise ValueError(f"{label} must contain unique, nonempty, unpadded feature strings")
    return list(value)


def _normalize_config(config, *, base_dir, environment=None, resolve_normalization=True):
    env = os.environ if environment is None else environment
    if not isinstance(config, dict):
        raise ValueError("Experiment configuration must be a JSON object")
    unknown = set(config) - {"master_path", "field_name", "atlas", "link_function", "all_datasets", "features", "experiments", "global_field_normalization"}
    if unknown:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
    master = _file(config.get("master_path"), "master_path", base_dir=base_dir)
    field_name = _name(config.get("field_name", "magnE_mean"), "field_name")
    atlas = _name(config["atlas"], "atlas") if config.get("atlas") is not None else None
    shared_link = config.get("link_function", "identity")
    if shared_link not in ("identity", "log"):
        raise ValueError("link_function must be identity or log")
    shared_normalization = env.get("GLOBAL_FIELD_NORMALIZATION", config.get("global_field_normalization", "as-is"))
    normalization_modes(shared_normalization)
    if config.get("all_datasets", True) is not True:
        raise ValueError("HCP formula experiments require all_datasets=true")
    shared_features = _features(config.get("features"), "features")
    experiments = config.get("experiments")
    if not isinstance(experiments, list) or not experiments:
        raise ValueError("experiments must be a nonempty list")
    normalized, names = [], set()
    for number, experiment in enumerate(experiments, 1):
        if not isinstance(experiment, dict):
            raise ValueError(f"Experiment {number} must be an object")
        unknown = set(experiment) - {"name", "sex_effect", "link_function", "formula", "null_formula", "features", "global_field_normalization", *_OPTIONS}
        if unknown:
            raise ValueError(f"Experiment {number} has unknown keys: {sorted(unknown)}")
        name = _name(experiment.get("name"), f"Experiment {number} name")
        if name in names:
            raise ValueError(f"Duplicate experiment name: {name}")
        names.add(name)
        sex_effect = experiment.get("sex_effect", "fixed")
        if not isinstance(sex_effect, str) or sex_effect not in {"fixed", "random", "both"}:
            raise ValueError(f"Experiment {name}: sex_effect must be fixed, random, or both")
        link = experiment.get("link_function", shared_link)
        if link not in ("identity", "log"):
            raise ValueError(f"Experiment {name}: link_function must be identity or log")
        normalization = experiment.get("global_field_normalization", shared_normalization)
        normalization_modes(normalization)
        item = {"name": name, "sex_effect": sex_effect,
                "link_function": link,
                "features": _features(experiment.get("features", shared_features), f"Experiment {name} features")}
        # Loading validates inherited modes without freezing them into an
        # apparent experiment override before the plan's environment resolves.
        if resolve_normalization or "global_field_normalization" in experiment:
            item["global_field_normalization"] = normalization
        supplied = [key in experiment for key in ("formula", "null_formula")]
        if any(supplied):
            if not all(supplied):
                raise ValueError(f"Experiment {name}: formula and null_formula must be supplied together")
            if any(option in experiment for option in _OPTIONS):
                raise ValueError(f"Experiment {name}: explicit formulas cannot be mixed with preset options")
            for key in ("formula", "null_formula"):
                value = experiment[key]
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"Experiment {name}: {key} must be a nonempty formula string")
                item[key] = value
        else:
            for option, default in _DEFAULTS.items():
                value = experiment.get(option, default)
                if not isinstance(value, bool):
                    raise ValueError(f"Experiment {name}: {option} must be Boolean")
                item[option] = value
        normalized.append(item)
    return {"master_path": str(master), "field_name": field_name, "atlas": atlas,
            "link_function": shared_link, "all_datasets": True,
            "global_field_normalization": (shared_normalization if resolve_normalization
                                           else config.get("global_field_normalization", "as-is")),
            "features": shared_features, "experiments": normalized}


def load_experiment_config(path, *, environment=None):
    """Read strict JSON; relative master paths are resolved beside the config."""
    source = _file(path, "config", base_dir=Path.cwd())
    with source.open(encoding="utf-8") as stream:
        config = json.load(stream, object_pairs_hook=_object)
    return _normalize_config(config, base_dir=source.parent, environment=environment,
                             resolve_normalization=False)


def build_experiment_plan(config, analysis_prefix, *, launcher_path=None, mode="dry-run", environment=None):
    """Return independently named experiments and shell-free command arrays.

    Explicit full/null pairs are passed unchanged to the launcher. Preset
    booleans are an optional shorthand when an experiment omits both formulas.
    The core validates every model specification before the plan is returned.
    """
    prefix = _name(analysis_prefix, "analysis_prefix")
    if mode not in _MODES:
        raise ValueError(f"mode must be one of {_MODES}")
    settings = _normalize_config(config, base_dir=Path.cwd(), environment=environment)
    launcher = _file(launcher_path or Path(__file__).with_name("submit_lmm.sh"),
                     "launcher", base_dir=Path.cwd())
    plans, names = [], set()
    for experiment in settings["experiments"]:
        for normalization in normalization_modes(experiment["global_field_normalization"]):
            analysis_name = f"{prefix}_{experiment['name']}"
            if normalization != "as-is":
                analysis_name += f"_{normalization}"
                if experiment["link_function"] == "log":
                    analysis_name += "_log"
            if analysis_name in names:
                raise ValueError(f"Expanded analysis name collision: {analysis_name}")
            names.add(analysis_name)
            output = lmm_run_dir(analysis_name)
            if output.exists():
                raise FileExistsError(f"Run directory already exists; choose a fresh prefix: {output}")
            explicit = "formula" in experiment
            options = ({"formula": experiment["formula"], "null_formula": experiment["null_formula"]}
                       if explicit else {key: experiment[key] for key in _OPTIONS})
            modes = ("fixed", "random") if experiment["sex_effect"] == "both" else (experiment["sex_effect"],)
            specifications = {
                sex: {"full": get_model_spec(sex, model_variant="baseline_dose", link_function=experiment["link_function"], **options),
                      "null": get_model_spec(sex, null=True, model_variant="baseline_dose",
                                             link_function=experiment["link_function"], **options)}
                for sex in modes
            }
            command = ["bash", str(launcher), analysis_name, "--master-path", settings["master_path"],
                       "--field-name", settings["field_name"], "--all-datasets",
                       "--sex-effect", experiment["sex_effect"], "--link-function", experiment["link_function"],
                       "--global-field-normalization", normalization]
            if settings["atlas"]:
                command += ["--atlas", settings["atlas"]]
            if explicit:
                command += ["--formula", experiment["formula"], "--null-formula", experiment["null_formula"]]
            else:
                command += ["--baseline" if experiment["include_baseline"] else "--no-baseline",
                            "--ef-interaction" if experiment["include_ef_interaction"] else "--no-ef-interaction"]
                if experiment["age_sex_interaction"]:
                    command.append("--age-sex-interaction")
            if experiment["features"]:
                command += ["--features", *experiment["features"]]
            commands = {"dry-run": [*command, "--dry-run"],
                        "prepare-only": [*command, "--prepare-only"], "submit": command}
            plans.append({"name": experiment["name"], "analysis_name": analysis_name,
                          "output_root": str(output), "sex_effect": experiment["sex_effect"],
                          "link_function": experiment["link_function"], "distribution_family": "gaussian",
                          "global_field_normalization": normalization,
                          "atlas": settings["atlas"],
                          "formula": experiment.get("formula", specifications[modes[0]]["full"]["fixed_formula"]),
                          "null_formula": experiment.get("null_formula", specifications[modes[0]]["null"]["fixed_formula"]),
                          "model_specifications": specifications, "commands": commands,
                          "command": commands[mode], "command_text": shlex.join(commands[mode])})
    return {"schema_version": 1, "mode": mode, "analysis_prefix": prefix,
            "master_path": settings["master_path"], "field_name": settings["field_name"],
            "link_function": settings["link_function"], "distribution_family": "gaussian", "atlas": settings["atlas"],
            "all_datasets": True, "global_field_normalization": settings["global_field_normalization"],
            "n_experiments": len(plans), "experiments": plans}


def execute_experiment_plan(plan, *, runner=None, progress=None):
    """Run the requested mode directly; numerical previews are explicit only.

    Submission queues each experiment's preparation job immediately. Its data
    and design checks execute on the compute node before fitting is scheduled.
    """
    if plan.get("mode") not in _MODES or not plan.get("experiments"):
        raise ValueError("Invalid experiment plan")
    run = subprocess.run if runner is None else runner
    preflights, executions = [], []

    def invoke(experiment, mode):
        command = experiment["commands"][mode]
        if progress is not None:
            progress(f"{mode}: {experiment['name']}")
        completed = run(command, capture_output=True, text=True)
        if completed.returncode:
            detail = completed.stderr.strip() or completed.stdout.strip()
            raise RuntimeError(f"Experiment {experiment['name']} {mode} failed: {detail}")
        if progress is not None and mode != "dry-run" and completed.stdout.strip():
            progress(completed.stdout.rstrip())
        return {"name": experiment["name"], "command": command,
                "stdout": completed.stdout, "stderr": completed.stderr}

    for experiment in plan["experiments"]:
        result = invoke(experiment, plan["mode"])
        (preflights if plan["mode"] == "dry-run" else executions).append(result)
    return {**plan, "preflights": preflights, "executions": executions}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--analysis-prefix", required=True,
                        help="Fresh prefix; each experiment gets its own named run")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", dest="mode", action="store_const", const="dry-run",
                      help="Validate all experiments and print plans without writes or jobs (default)")
    mode.add_argument("--prepare-only", dest="mode", action="store_const", const="prepare-only",
                      help="Export designs without fitting or jobs")
    mode.add_argument("--submit", dest="mode", action="store_const", const="submit",
                      help="Submit each preparation job immediately; data/design validation runs on the cluster")
    parser.set_defaults(mode="dry-run")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        plan = build_experiment_plan(load_experiment_config(args.config), args.analysis_prefix, mode=args.mode)
        result = execute_experiment_plan(plan, progress=lambda message: print(message, file=sys.stderr, flush=True))
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, OSError, RuntimeError, KeyError) as error:
        print(f"HCP formula experiments: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
