#!/usr/bin/env bash
# Queue preparation on Slurm, then submit its array and dependent AIC there.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${HCP_LMM_PYTHON:-}" ]]; then
    ANALYSIS_PYTHON="$HCP_LMM_PYTHON"
else
    CONDA_INIT_SCRIPT="${HCP_LMM_CONDA_SH:-$HOME/software/miniconda3/etc/profile.d/conda.sh}"
    if [[ ! -f "$CONDA_INIT_SCRIPT" || ! -r "$CONDA_INIT_SCRIPT" ]]; then
        echo "Error: Conda initialization script is missing or unreadable: $CONDA_INIT_SCRIPT" >&2
        exit 1
    fi
    set +u
    # shellcheck source=/dev/null
    source "$CONDA_INIT_SCRIPT"
    conda activate "${HCP_LMM_CONDA_ENV:-simnibs_env}"
    set -u
    ANALYSIS_PYTHON=python
fi

export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
exec "$ANALYSIS_PYTHON" -B - "$SCRIPT_DIR" "$@" <<'PY'
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
from zoneinfo import ZoneInfo


script_dir = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(script_dir.parent))
from _bootstrap import configure_imports

repository_root = configure_imports()
from analysis_paths import lmm_analysis_name, lmm_run_dir
from series_models.model_spec import get_model_spec, model_descriptor, resolve_formula_options_by_sex


def readable_file(value):
    path = Path(value).expanduser().resolve()
    if not path.is_file() or not os.access(path, os.R_OK):
        raise ValueError(f"Required file is missing or unreadable: {path}")
    return path


def command_json(command):
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.stderr:
        print(completed.stderr, end="", file=sys.stderr, flush=True)
    if completed.returncode:
        if completed.stdout:
            print(completed.stdout, end="", file=sys.stderr)
        raise RuntimeError(f"Command failed ({completed.returncode}): {shlex.join(command)}")
    try:
        value = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise RuntimeError("HCP LMM preparation did not return its JSON plan") from error
    if not isinstance(value, dict):
        raise ValueError("HCP LMM preparation must return a JSON object")
    return value


def main():
    parser = argparse.ArgumentParser(
        description="Prepare an HCP session-2 run and submit model fits plus dependent AIC.",
        allow_abbrev=False,
    )
    parser.add_argument("analysis_name", help="Fresh run name under RESULTS_DIR/lmm/.")
    parser.add_argument("--master-path", default=os.environ.get(
        "HCP_LMM_MASTER_PATH", "/projects/p32903/Alex2/results/hpc/hpc_20261202/clinical_20261203_033426/magnE_mean_clinical_master.csv"))
    parser.add_argument("--field-name", default="magnE_mean")
    parser.add_argument("--global-field-normalization", choices=("as-is", "raw", "normalized"),
                        default="as-is", help="Preserve saved values, require raw values, or normalize by the saved global field mean")
    parser.add_argument("--atlas", help="Atlas label for standalone report discovery")
    parser.add_argument("--link-function", choices=("identity", "log"), default="identity")
    parser.add_argument("--model-comparison", choices=("none", "auto"), default="none",
                        help="Optional full/null partial F or bidirectional J comparison for identity/fixed fits")
    parser.add_argument("--sex-effect", choices=("fixed", "random", "both"), default="both")
    parser.add_argument("--formula", help="Explicit full-model fixed-effects formula")
    parser.add_argument("--null-formula", help="Explicit matching null-model fixed-effects formula")
    for sex in ("fixed", "random"):
        parser.add_argument(f"--{sex}-formula", help=f"Exact full formula for {sex} sex; overrides --formula")
        parser.add_argument(f"--{sex}-null-formula", help=f"Matching null formula for {sex} sex")
    baseline = parser.add_mutually_exclusive_group()
    baseline.add_argument("--baseline", dest="include_baseline", action="store_true")
    baseline.add_argument("--no-baseline", dest="include_baseline", action="store_false")
    ef_interaction = parser.add_mutually_exclusive_group()
    ef_interaction.add_argument("--ef-interaction", dest="include_ef_interaction", action="store_true")
    ef_interaction.add_argument("--no-ef-interaction", dest="include_ef_interaction", action="store_false")
    parser.add_argument("--age-sex-interaction", action="store_true")
    # None records that the caller left the preset at the core's default.
    parser.set_defaults(include_baseline=None, include_ef_interaction=None)
    parser.add_argument("--all-datasets", action="store_true",
                        help="Pool datasets; this study launcher always enables pooling.")
    parser.add_argument("--features", nargs="+")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true",
                        help="Export designs only, without fitting or submitting jobs.")
    mode.add_argument("--dry-run", action="store_true",
                        help="Validate and print commands without writing files or submitting jobs.")
    mode.add_argument("--prepare-and-submit", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(sys.argv[2:])
    for prefix in ("", "fixed_", "random_"):
        if (getattr(args, prefix + "formula") is None) != (getattr(args, prefix + "null_formula") is None):
            option = prefix.replace("_", "-")
            parser.error(f"--{option}formula and --{option}null-formula must be supplied together")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.field_name):
        parser.error("--field-name requires a nonempty field identifier")
    if args.atlas is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.atlas):
        parser.error("--atlas requires a nonempty atlas identifier")
    if args.features and (len(args.features) != len(set(args.features))
                          or any(not name or name != name.strip() for name in args.features)):
        parser.error("--features requires unique, nonempty, unpadded parcel identifiers")

    runner = readable_file(script_dir / "lmm.py")
    readable_file(script_dir / "lmm.slurm")
    preparation_worker = readable_file(script_dir / "prepare_lmm.slurm")
    master = readable_file(args.master_path)
    namespace = lmm_analysis_name(args.analysis_name)
    if len(namespace.split("/")) != 2 or namespace.split("/")[-1] == "submission_logs":
        raise ValueError("Use a fresh run name without an output component or reserved submission_logs name")
    run_root = lmm_run_dir(namespace)
    if run_root.exists():
        raise FileExistsError(f"Run directory already exists; choose a fresh name: {run_root}")
    reservation = run_root.parent / "submission_logs" / run_root.name
    if reservation.resolve() != reservation:
        raise ValueError("Submission reservation cannot be redirected through a symlink")
    if reservation.exists() and not args.prepare_and_submit:
        raise FileExistsError(f"Preparation is already reserved for this run; choose a fresh name: {reservation}")
    formula_args = argparse.Namespace(**vars(args))
    formula_args.include_baseline = True if args.include_baseline is None else args.include_baseline
    formula_args.include_ef_interaction = True if args.include_ef_interaction is None else args.include_ef_interaction
    options_by_sex = resolve_formula_options_by_sex(formula_args)
    modes = ["fixed", "random"] if args.sex_effect == "both" else [args.sex_effect]
    descriptors = {mode: model_descriptor(mode, args.link_function) for mode in modes}
    for sex_effect in modes:
        # Syntax/specification checks only: no master rows or design matrices.
        get_model_spec(sex_effect, model_variant="baseline_dose", link_function=args.link_function,
                       **options_by_sex[sex_effect])

    workflow_args = [args.analysis_name, "--master-path", str(master), "--field-name", args.field_name,
                     "--global-field-normalization", args.global_field_normalization,
                     "--sex-effect", args.sex_effect, "--link-function", args.link_function, "--all-datasets"]
    prepare = [sys.executable, "-B", "-u", str(runner), "prepare",
               "--analysis-name", args.analysis_name,
               "--master-path", str(master),
               "--field-name", args.field_name, "--sex-effect", args.sex_effect,
               "--global-field-normalization", args.global_field_normalization,
               "--link-function", args.link_function,
               "--all-datasets"]
    if args.atlas is not None:
        prepare += ["--atlas", args.atlas]
        workflow_args += ["--atlas", args.atlas]
    if args.model_comparison != "none":
        prepare += ["--model-comparison", args.model_comparison]
        workflow_args += ["--model-comparison", args.model_comparison]
    if args.formula is not None:
        prepare += ["--formula", args.formula, "--null-formula", args.null_formula]
        workflow_args += ["--formula", args.formula, "--null-formula", args.null_formula]
    for sex in ("fixed", "random"):
        formula = getattr(args, sex + "_formula")
        if formula is not None:
            pair = [f"--{sex}-formula", formula, f"--{sex}-null-formula", getattr(args, sex + "_null_formula")]
            prepare += pair
            workflow_args += pair
    if args.include_baseline is not None:
        prepare.append("--baseline" if args.include_baseline else "--no-baseline")
        workflow_args.append("--baseline" if args.include_baseline else "--no-baseline")
    if args.include_ef_interaction is not None:
        prepare.append("--ef-interaction" if args.include_ef_interaction else "--no-ef-interaction")
        workflow_args.append("--ef-interaction" if args.include_ef_interaction else "--no-ef-interaction")
    if args.age_sex_interaction:
        prepare.append("--age-sex-interaction")
        workflow_args.append("--age-sex-interaction")
    if args.features:
        prepare += ["--features", *args.features]
        workflow_args += ["--features", *args.features]
    if args.prepare_only:
        prepare.append("--prepare-only")

    def save_json(path, value):
        path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    def submit_job(command, *, environment):
        completed = subprocess.run(command, capture_output=True, text=True, env=environment)
        if completed.returncode:
            raise RuntimeError(f"Submission failed: {completed.stderr.strip() or completed.stdout.strip()}")
        match = re.fullmatch(r"([0-9]+)(?:;[^\s;]+)?", completed.stdout.strip())
        if match is None:
            raise RuntimeError(f"Unexpected sbatch --parsable response: {completed.stdout!r}")
        return match.group(1)

    resources = ["sbatch", "--parsable", "--export=ALL", "--account=p32903", "--partition=short",
                 "--nodes=1", "--ntasks=1", "--cpus-per-task=1", "--mem=2G", "--time=01:00:00"]

    if not (args.dry_run or args.prepare_only or args.prepare_and_submit):
        if shutil.which("sbatch") is None:
            raise ValueError("sbatch is unavailable; use --dry-run on this machine")
        # This reservation is separate from the scientific run directory, which
        # heavy preparation must create itself on the compute allocation.
        reservation.mkdir(parents=True, exist_ok=False)
        receipt_path = reservation / "submission.json"
        receipt = {"schema_version": 1, "status": "reserved", "analysis_name": args.analysis_name,
                   "output_root": str(run_root), "reservation_dir": str(reservation),
                   "link_function": args.link_function, "distribution_family": "gaussian",
                   "global_field_normalization": args.global_field_normalization,
                   "atlas": args.atlas, "model_descriptors": descriptors,
                   "comparison_settings": {"method": args.model_comparison},
                   "master_path": str(master), "created_at": datetime.now(ZoneInfo("America/Chicago")).isoformat()}
        save_json(receipt_path, receipt)
        try:
            runtime = reservation / "runtime"
            shutil.copytree(repository_root / "src", runtime / "src",
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            for relative in ("pyproject.toml", "cli/_bootstrap.py", "cli/hcp/lmm.py", "cli/hcp/lmm.slurm",
                             "cli/hcp/submit_lmm.sh", "cli/hcp/prepare_lmm.slurm"):
                target = runtime / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(readable_file(repository_root / relative), target)
            log_dir = reservation / "logs"
            log_dir.mkdir()
            runtime_dir = runtime / "cli/hcp"
            command = [*resources, f"--chdir={runtime_dir}", "--job-name=hcp_lmm_prepare",
                       f"--output={log_dir}/prepare_%j.out", f"--error={log_dir}/prepare_%j.err",
                       str(runtime_dir / preparation_worker.name), *workflow_args]
            receipt["command"] = command
            save_json(receipt_path, receipt)
            environment = {**os.environ, "HCP_LMM_SCRIPT_DIR": str(runtime_dir),
                           "HCP_LMM_PYTHON": sys.executable, "HCP_LMM_CONTROLLER_DIR": str(reservation)}
            job_id = submit_job(command, environment=environment)
            receipt.update(status="controller_submitted", controller_job_id=job_id)
            save_json(receipt_path, receipt)
        except Exception as error:
            receipt.update(status="submission_failed", error=str(error))
            save_json(receipt_path, receipt)
            raise
        print(f"Submitted preparation job {job_id}", flush=True)
        print(f"Preparation logs: {log_dir}")
        print(f"Submission receipt: {receipt_path}")
        return 0

    controller_directory = os.environ.get("HCP_LMM_CONTROLLER_DIR") if args.prepare_and_submit else None
    controller_status = {"status": "preparing", "analysis_name": args.analysis_name,
                         "global_field_normalization": args.global_field_normalization,
                         "link_function": args.link_function, "distribution_family": "gaussian", "atlas": args.atlas,
                         "comparison_settings": {"method": args.model_comparison},
                         "output_root": str(run_root), "controller_job_id": os.environ.get("SLURM_JOB_ID")}

    def save_controller_status(status, **details):
        if controller_directory:
            controller_status.update(status=status, **details)
            save_json(Path(controller_directory) / "controller_status.json", controller_status)

    save_controller_status("preparing")
    try:
        # Actual preparation is intentionally called once. Only an explicit
        # dry run requests the full local validator instead.
        prepared = command_json([*prepare, "--dry-run"] if args.dry_run else prepare)
    except Exception as error:
        save_controller_status("preparation_failed", error=str(error))
        raise
    if prepared.get("output_root") != str(run_root):
        save_controller_status("preparation_failed", error="Prepared output_root differs from requested run")
        raise ValueError("Prepared output_root differs from the requested run")
    tasks = prepared["tasks"]
    if not isinstance(tasks, list) or not tasks or [t.get("task_id") for t in tasks] != list(range(len(tasks))):
        raise ValueError("Preparation must return a nonempty list of consecutive task IDs starting at zero")
    if args.prepare_only:
        print(f"Output: {run_root}")
        print("Design preparation complete; no fits or jobs were requested.")
        return 0

    log_dir = run_root / "logs"

    def submission_commands(runtime_dir):
        runtime_worker = runtime_dir / "lmm.slurm"
        common = ["sbatch", "--parsable", "--export=ALL", f"--chdir={runtime_dir}",
                  "--account=p32903", "--partition=short", "--nodes=1", "--ntasks=1",
                  "--cpus-per-task=1", "--mem=2G", "--time=01:00:00"]
        array = [*common, f"--array=0-{len(tasks)-1}%4", "--job-name=hcp_lmm",
                 f"--output={log_dir}/fit_%A_%a.out", f"--error={log_dir}/fit_%A_%a.err",
                 str(runtime_worker), "fit", "--analysis-name", args.analysis_name]

        def finalize(job_id):
            return [*common, f"--dependency=afterok:{job_id}", "--kill-on-invalid-dep=yes",
                    "--job-name=hcp_lmm_finalize", f"--output={log_dir}/finalize_%j.out",
                    f"--error={log_dir}/finalize_%j.err", str(runtime_worker), "finalize",
                    "--analysis-name", args.analysis_name]

        return array, finalize

    runtime_dir = Path(prepared.get("runtime_script_dir", script_dir))
    if not runtime_dir.is_absolute():
        raise ValueError("Preparation must return an absolute runtime_script_dir")
    array, finalize = submission_commands(runtime_dir)

    print(f"Output: {run_root}")
    print(f"Tasks: {len(tasks)}; maximum simultaneous tasks: 4")
    print("Prepare: " + shlex.join(prepare), flush=True)
    if args.dry_run:
        print("Array: " + shlex.join(array))
        print("Finalize: " + shlex.join(finalize("ARRAY_JOB_ID")))
        return 0
    if shutil.which("sbatch") is None:
        raise ValueError("sbatch is unavailable; use --dry-run on this machine")

    runtime_dir = Path(prepared.get("runtime_script_dir", script_dir))
    if not runtime_dir.is_absolute():
        raise ValueError("Prepared runtime_script_dir must be absolute")
    readable_file(runtime_dir / "lmm.py")
    readable_file(runtime_dir / "lmm.slurm")
    array, finalize = submission_commands(runtime_dir)

    log_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = run_root / "submission.json"
    receipt = {"schema_version": 1, "status": "prepared", "output_root": str(run_root),
               "analysis_name": args.analysis_name, "n_tasks": len(tasks),
               "link_function": args.link_function, "distribution_family": "gaussian",
               "global_field_normalization": args.global_field_normalization,
               "atlas": args.atlas, "model_descriptors": descriptors,
               "comparison_settings": {"method": args.model_comparison},
               "created_at": datetime.now(ZoneInfo("America/Chicago")).isoformat(),
               "prepare_command": prepare, "jobs": []}

    def save_receipt(status, **details):
        receipt.update(status=status, **details)
        receipt_path.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    save_receipt("prepared")
    environment = {**os.environ, "HCP_LMM_SCRIPT_DIR": str(runtime_dir),
                   "HCP_LMM_PYTHON": sys.executable}

    def submit(command, kind):
        job_id = submit_job(command, environment=environment)
        receipt["jobs"].append({"kind": kind, "job_id": job_id, "command": command})
        save_receipt(f"{kind}_submitted")
        print(f"Submitted {kind} job {job_id}", flush=True)
        return job_id

    try:
        array_id = submit(array, "array")
        submit(finalize(array_id), "finalize")
    except Exception as error:
        save_receipt("submission_failed", error=str(error))
        save_controller_status("child_submission_failed", error=str(error))
        raise
    save_receipt("submitted")
    save_controller_status("children_submitted", jobs=receipt["jobs"], submission_receipt=str(receipt_path))
    print(f"Submission receipt: {receipt_path}")
    return 0


try:
    raise SystemExit(main())
except (ValueError, OSError, RuntimeError, KeyError) as error:
    print(f"HCP LMM submission: {error}", file=sys.stderr)
    raise SystemExit(2)
PY
