"""Exercise HCP LMM submissions without fitting data or contacting Slurm."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import textwrap

import pytest


SOURCE = Path(__file__).resolve().parents[1] / "cli/hcp"


@pytest.fixture
def sandbox(tmp_path):
    hcp = tmp_path / "checkout with spaces/cli/hcp"
    hcp.mkdir(parents=True)
    for name in ("submit_lmm.sh", "lmm.slurm", "prepare_lmm.slurm"):
        shutil.copy2(SOURCE / name, hcp / name)
    repo = hcp.parents[1]
    (repo / "src/series_models").mkdir(parents=True)
    (repo / "src/series_models/__init__.py").write_text("")
    for relative in ("src/analysis_paths.py", "src/series_models/model_spec.py", "cli/_bootstrap.py"):
        shutil.copy2(SOURCE.parents[1] / relative, repo / relative)
    (repo / "pyproject.toml").write_text("[project]\nname='launcher-fixture'\nversion='0.0.0'\n")
    runner = hcp / "lmm.py"
    runner.write_text(textwrap.dedent("""\
        import argparse
        import json
        import os
        from pathlib import Path
        import shutil
        import sys

        capture = Path(os.environ['PREPARER_CAPTURE'])
        calls = json.loads(capture.read_text()) if capture.exists() else []
        calls.append(sys.argv[1:])
        capture.write_text(json.dumps(calls))

        if sys.argv[1] != 'prepare':
            Path(os.environ['WORKER_CAPTURE']).write_text(json.dumps({
                'argv': sys.argv[1:],
                'threads': {key: os.environ[key] for key in
                    ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')},
            }))
            print('{}')
            raise SystemExit(0)
        p = argparse.ArgumentParser()
        p.add_argument('mode')
        p.add_argument('--analysis-name', required=True)
        p.add_argument('--master-path', required=True)
        p.add_argument('--field-name')
        p.add_argument('--global-field-normalization', default='as-is')
        p.add_argument('--atlas')
        p.add_argument('--link-function', default='identity')
        p.add_argument('--model-comparison', default='none')
        p.add_argument('--sex-effect')
        p.add_argument('--formula')
        p.add_argument('--null-formula')
        for sex in ('fixed', 'random'):
            p.add_argument('--' + sex + '-formula')
            p.add_argument('--' + sex + '-null-formula')
        baseline = p.add_mutually_exclusive_group()
        baseline.add_argument('--baseline', dest='include_baseline', action='store_true')
        baseline.add_argument('--no-baseline', dest='include_baseline', action='store_false')
        ef_interaction = p.add_mutually_exclusive_group()
        ef_interaction.add_argument('--ef-interaction', dest='include_ef_interaction', action='store_true')
        ef_interaction.add_argument('--no-ef-interaction', dest='include_ef_interaction', action='store_false')
        p.add_argument('--age-sex-interaction', action='store_true')
        p.set_defaults(include_baseline=True, include_ef_interaction=True)
        p.add_argument('--all-datasets', action='store_true')
        p.add_argument('--features', nargs='+')
        p.add_argument('--prepare-only', action='store_true')
        p.add_argument('--dry-run', action='store_true')
        a = p.parse_args()
        if os.environ.get('FAIL_PREVIEW'):
            p.error('invalid clinical input')
        root = Path(os.environ['RESULTS_DIR']) / 'lmm' / a.analysis_name
        plan = {'output_root': str(root), 'tasks': [
            {'task_id': 0, 'configuration_id': 'configuration_0001', 'sex_effect': 'fixed'},
            {'task_id': 1, 'configuration_id': 'configuration_0001', 'sex_effect': 'random'},
        ]}
        if os.environ.get('MOCK_RUNTIME'):
            plan['runtime_script_dir'] = str(root / 'runtime/cli/hcp')
        if not a.dry_run:
            root.mkdir(parents=True, exist_ok=False)
            (root / 'arguments.json').write_text(json.dumps(vars(a)))
            (root / 'tasks.json').write_text(json.dumps(plan['tasks']))
            if os.environ.get('MOCK_RUNTIME'):
                runtime = Path(plan['runtime_script_dir'])
                runtime.mkdir(parents=True)
                for name in ('lmm.py', 'lmm.slurm'):
                    shutil.copy2(Path(__file__).parent / name, runtime / name)
        print(json.dumps(plan))
    """))
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    scheduler = bin_dir / "sbatch"
    scheduler.write_text(f"#!{sys.executable}\n" + textwrap.dedent("""\
        import json
        import os
        from pathlib import Path
        import sys
        path = Path(os.environ['SCHEDULER_CAPTURE'])
        calls = json.loads(path.read_text()) if path.exists() else []
        calls.append({'argv': sys.argv[1:], 'script_dir': os.environ.get('HCP_LMM_SCRIPT_DIR'),
                      'python': os.environ.get('HCP_LMM_PYTHON'),
                      'controller_dir': os.environ.get('HCP_LMM_CONTROLLER_DIR')})
        path.write_text(json.dumps(calls))
        if os.environ.get('FAIL_FINALIZE') and len(calls) == 2:
            print('scheduler unavailable', file=sys.stderr)
            raise SystemExit(1)
        print(str(12344 + len(calls)) + ';testcluster')
    """))
    scheduler.chmod(0o755)
    srun = bin_dir / "srun"
    srun.write_text('#!/usr/bin/env bash\nif [[ "$1" == --ntasks=1 ]]; then shift; fi\nexec "$@"\n')
    srun.chmod(0o755)
    master = tmp_path / 'clinical master $(touch unwanted).csv'
    master.write_text("synthetic fixture\n")
    capture = tmp_path / "scheduler.json"
    worker_capture = tmp_path / "worker.json"
    preparer_capture = tmp_path / "preparer.json"
    results = tmp_path / "new results"
    env = {key: value for key, value in os.environ.items() if not key.startswith("HCP_LMM_")}
    env.update({"PATH": str(bin_dir) + os.pathsep + env.get("PATH", ""),
                "HCP_LMM_PYTHON": sys.executable, "HCP_LMM_MASTER_PATH": str(master),
                "RESULTS_DIR": str(results), "SCHEDULER_CAPTURE": str(capture),
                "WORKER_CAPTURE": str(worker_capture), "PREPARER_CAPTURE": str(preparer_capture)})
    return {"root": tmp_path, "hcp": hcp, "env": env, "master": master, "capture": capture,
            "worker_capture": worker_capture, "preparer_capture": preparer_capture,
            "reservation": results / "lmm/submission_logs/study", "run": results / "lmm/study"}


def launch(sandbox, *args, **overrides):
    return subprocess.run(["bash", str(sandbox["hcp"] / "submit_lmm.sh"), "study", *args],
                          cwd=sandbox["root"], env={**sandbox["env"], **overrides},
                          capture_output=True, text=True)


def test_dry_run_validates_and_prints_array_without_writes(sandbox):
    result = launch(sandbox, "--dry-run")
    assert result.returncode == 0, result.stderr
    assert "--array=0-1%4" in result.stdout
    assert "--dependency=afterok:ARRAY_JOB_ID" in result.stdout
    assert not sandbox["run"].exists()
    assert not sandbox["capture"].exists()
    assert not (sandbox["root"] / "unwanted").exists()


def test_link_and_atlas_are_frozen_into_preparation_and_submission_receipt(sandbox):
    result = launch(sandbox, "--prepare-and-submit", "--link-function", "log", "--atlas", "hcp_parcel")
    assert result.returncode == 0, result.stderr
    arguments = json.loads((sandbox["run"] / "arguments.json").read_text())
    assert arguments["link_function"] == "log" and arguments["atlas"] == "hcp_parcel"
    receipt = json.loads((sandbox["run"] / "submission.json").read_text())
    assert receipt["link_function"] == "log"
    assert receipt["model_descriptors"]["random"]["estimation_convention"] == "marginal_ml_adaptive_quadrature"


@pytest.mark.parametrize("execution", ["--dry-run", "--prepare-only", "--prepare-and-submit"])
def test_global_field_normalization_reaches_staged_preparation(sandbox, execution):
    result = launch(sandbox, execution, "--global-field-normalization", "normalized")
    assert result.returncode == 0, result.stderr
    calls = json.loads(sandbox["preparer_capture"].read_text())
    assert calls[0][calls[0].index("--global-field-normalization") + 1] == "normalized"
    if execution != "--dry-run":
        arguments = json.loads((sandbox["run"] / "arguments.json").read_text())
        assert arguments["global_field_normalization"] == "normalized"
    if execution == "--prepare-and-submit":
        receipt = json.loads((sandbox["run"] / "submission.json").read_text())
        assert receipt["global_field_normalization"] == "normalized"


def test_global_field_normalization_is_frozen_in_submission_controller(sandbox):
    result = launch(sandbox, "--global-field-normalization", "normalized")
    assert result.returncode == 0, result.stderr
    receipt = json.loads((sandbox["reservation"] / "submission.json").read_text())
    assert receipt["global_field_normalization"] == "normalized"
    command = json.loads(sandbox["capture"].read_text())[0]["argv"]
    assert command[command.index("--global-field-normalization") + 1] == "normalized"


def test_model_comparison_reaches_controller_preparation_and_receipt(sandbox):
    result = launch(sandbox, "--model-comparison", "auto")
    assert result.returncode == 0, result.stderr
    receipt = json.loads((sandbox["reservation"] / "submission.json").read_text())
    assert receipt["comparison_settings"] == {"method": "auto"}
    calls = json.loads(sandbox["capture"].read_text())
    command = calls[0]["argv"]
    assert command[command.index("--model-comparison") + 1] == "auto"


def test_model_comparison_reaches_prepared_frozen_execution(sandbox):
    result = launch(sandbox, "--prepare-and-submit", "--model-comparison", "auto", MOCK_RUNTIME="1")
    assert result.returncode == 0, result.stderr
    arguments = json.loads((sandbox["run"] / "arguments.json").read_text())
    assert arguments["model_comparison"] == "auto"
    receipt = json.loads((sandbox["run"] / "submission.json").read_text())
    assert receipt["comparison_settings"] == {"method": "auto"}


def test_invalid_model_comparison_rejected_without_submission(sandbox):
    result = launch(sandbox, "--model-comparison", "f")
    assert result.returncode != 0
    assert not sandbox["capture"].exists()
    assert not sandbox["run"].exists()


def test_array_and_dependent_finalization_have_receipt(sandbox):
    result = launch(sandbox, "--prepare-and-submit")
    assert result.returncode == 0, result.stderr
    calls = json.loads(sandbox["capture"].read_text())
    assert len(calls) == 2
    array, final = [call["argv"] for call in calls]
    assert "--array=0-1%4" in array
    assert "--dependency=afterok:12345" in final
    assert "--kill-on-invalid-dep=yes" in final
    for args in (array, final):
        assert "--cpus-per-task=1" in args
        assert "--mem=2G" in args and "--time=01:00:00" in args
        assert "--partition=short" in args and "--account=p32903" in args
        assert str(sandbox["hcp"] / "lmm.slurm") in args
    assert all(call["script_dir"] == str(sandbox["hcp"]) for call in calls)
    receipt = json.loads((sandbox["run"] / "submission.json").read_text())
    assert receipt["status"] == "submitted"
    assert [job["job_id"] for job in receipt["jobs"]] == ["12345", "12346"]
    assert (sandbox["run"] / "logs").is_dir()
    assert len(json.loads(sandbox["preparer_capture"].read_text())) == 1


def test_default_submit_queues_only_controller_without_local_preparation(sandbox):
    result = launch(sandbox, FAIL_PREVIEW="1")
    assert result.returncode == 0, result.stderr
    calls = json.loads(sandbox["capture"].read_text())
    assert len(calls) == 1
    runtime = sandbox["reservation"] / "runtime"
    command = calls[0]["argv"]
    assert str(runtime / "cli/hcp/prepare_lmm.slurm") in command
    assert "--array=0-1%4" not in command
    assert not sandbox["preparer_capture"].exists()
    assert not sandbox["run"].exists()
    assert (runtime / "src/series_models/model_spec.py").is_file()
    assert (runtime / "cli/_bootstrap.py").is_file()
    receipt = json.loads((sandbox["reservation"] / "submission.json").read_text())
    assert receipt["status"] == "controller_submitted" and receipt["controller_job_id"] == "12345"
    assert "Submitted preparation job 12345" in result.stdout
    assert (sandbox["reservation"] / "logs").is_dir()


def test_default_controller_reservation_prevents_duplicate_queued_run(sandbox):
    first = launch(sandbox)
    assert first.returncode == 0, first.stderr
    second = launch(sandbox)
    assert second.returncode != 0
    assert len(json.loads(sandbox["capture"].read_text())) == 1
    assert not sandbox["run"].exists() and not sandbox["preparer_capture"].exists()


def test_prepare_only_exports_without_scheduler(sandbox):
    result = launch(sandbox, "--prepare-only")
    assert result.returncode == 0, result.stderr
    saved = json.loads((sandbox["run"] / "arguments.json").read_text())
    assert saved["prepare_only"] is True
    assert not sandbox["capture"].exists()
    assert not (sandbox["run"] / "logs").exists()
    calls = json.loads(sandbox["preparer_capture"].read_text())
    assert len(calls) == 1 and "--dry-run" not in calls[0]


def test_submitted_workers_use_frozen_runtime(sandbox):
    result = launch(sandbox, "--prepare-and-submit", MOCK_RUNTIME="1")
    assert result.returncode == 0, result.stderr
    runtime = sandbox["run"] / "runtime/cli/hcp"
    calls = json.loads(sandbox["capture"].read_text())
    for call in calls:
        assert call["script_dir"] == str(runtime)
        assert f"--chdir={runtime}" in call["argv"]
        assert str(runtime / "lmm.slurm") in call["argv"]
        assert str(sandbox["hcp"] / "lmm.slurm") not in call["argv"]


def test_dry_run_prints_planned_runtime_without_creating_it(sandbox):
    result = launch(sandbox, "--dry-run", MOCK_RUNTIME="1")
    assert result.returncode == 0, result.stderr
    # shlex quoting keeps this path, which contains spaces, a single argument.
    assert str(sandbox["run"] / "runtime/cli/hcp/lmm.slurm") in result.stdout
    assert not sandbox["run"].exists() and not sandbox["capture"].exists()


def test_arguments_remain_separate_and_paths_are_absolute(sandbox):
    result = launch(sandbox, "--prepare-only", "--features", "lh.V1", "rh.V1",
                    "--master-path", sandbox["master"].name, "--sex-effect", "fixed")
    assert result.returncode == 0, result.stderr
    saved = json.loads((sandbox["run"] / "arguments.json").read_text())
    assert saved["master_path"] == str(sandbox["master"])
    assert "qoi_path" not in saved and "clinical_path" not in saved and "subject_scan_map" not in saved
    assert saved["features"] == ["lh.V1", "rh.V1"]
    assert saved["sex_effect"] == "fixed" and saved["all_datasets"] is True
    assert not (sandbox["root"] / "unwanted").exists()


def test_explicit_formula_pair_is_forwarded_exactly_without_shell_evaluation(sandbox):
    formula = "cgi_change ~ E + age + C(sex, Treatment(reference='$(touch unwanted)'))"
    null_formula = "cgi_change ~ age + C(sex, Treatment(reference='$(touch unwanted)'))"
    result = launch(sandbox, "--prepare-only", "--sex-effect", "fixed",
                    "--formula", formula, "--null-formula", null_formula)
    assert result.returncode == 0, result.stderr
    saved = json.loads((sandbox["run"] / "arguments.json").read_text())
    assert saved["formula"] == formula and saved["null_formula"] == null_formula
    assert not (sandbox["root"] / "unwanted").exists()


def test_preset_flags_are_forwarded(sandbox):
    result = launch(sandbox, "--prepare-only", "--sex-effect", "fixed",
                    "--no-baseline", "--no-ef-interaction", "--age-sex-interaction")
    assert result.returncode == 0, result.stderr
    saved = json.loads((sandbox["run"] / "arguments.json").read_text())
    assert saved["include_baseline"] is False
    assert saved["include_ef_interaction"] is False
    assert saved["age_sex_interaction"] is True


def test_sex_specific_formula_pairs_are_forwarded_through_staged_preparation(sandbox):
    pairs = {"fixed_formula": "cgi_change ~ E + age + C(sex)",
             "fixed_null_formula": "cgi_change ~ age + C(sex)",
             "random_formula": "cgi_change ~ E + age", "random_null_formula": "cgi_change ~ age"}
    flags = [item for key, value in pairs.items() for item in ("--" + key.replace("_", "-"), value)]
    result = launch(sandbox, "--prepare-only", *flags)
    assert result.returncode == 0, result.stderr
    saved = json.loads((sandbox["run"] / "arguments.json").read_text())
    assert all(saved[key] == value for key, value in pairs.items())


@pytest.mark.parametrize("arguments,overrides", [
    (("--dry-run",), {"FAIL_PREVIEW": "1"}),
    (("--master-path", "/missing/master.csv"), {}),
    (("--qoi-path", "/unused/roi.csv"), {}),
    (("--clinical-path", "/unused/workbook.xlsx"), {}),
    (("--subject-scan-map", "/unused/scan_map.json"), {}),
    (("--sex-effect", "invalid"), {}),
    (("--formula", "cgi_change ~ E"), {}),
    (("--null-formula", "cgi_change ~ age"), {}),
    (("--fixed-formula", "cgi_change ~ E + age"), {}),
    (("--fixed-null-formula", "cgi_change ~ age"), {}),
    (("--random-formula", "cgi_change ~ E + age"), {}),
    (("--random-null-formula", "cgi_change ~ age"), {}),
    (("--baseline", "--no-baseline"), {}),
    (("--ef-interaction", "--no-ef-interaction"), {}),
    (("--unexpected",), {}),
])
def test_invalid_inputs_stop_before_outputs_and_scheduler(sandbox, arguments, overrides):
    result = launch(sandbox, *arguments, **overrides)
    assert result.returncode != 0
    assert not sandbox["run"].exists() and not sandbox["capture"].exists()


def test_existing_run_is_never_reused(sandbox):
    sandbox["run"].mkdir(parents=True)
    marker = sandbox["run"] / "keep.txt"
    marker.write_text("preserve")
    result = launch(sandbox, "--dry-run")
    assert result.returncode != 0
    assert marker.read_text() == "preserve"
    assert not sandbox["capture"].exists()


def test_second_submission_failure_preserves_array_receipt(sandbox):
    result = launch(sandbox, "--prepare-and-submit", FAIL_FINALIZE="1")
    assert result.returncode != 0
    receipt = json.loads((sandbox["run"] / "submission.json").read_text())
    assert receipt["status"] == "submission_failed"
    assert receipt["jobs"][0]["job_id"] == "12345"
    assert len(receipt["jobs"]) == 1
    assert "scheduler unavailable" in receipt["error"]


def test_controller_prepares_once_then_queues_children_without_recursion(sandbox):
    initial = launch(sandbox)
    assert initial.returncode == 0, initial.stderr
    queued = json.loads(sandbox["capture"].read_text())[0]
    preparation_worker = Path(queued["script_dir"]) / "prepare_lmm.slurm"
    arguments = queued["argv"][queued["argv"].index(str(preparation_worker)) + 1:]
    result = subprocess.run(
        ["bash", str(preparation_worker), *arguments], cwd=sandbox["root"],
        env={**sandbox["env"], "HCP_LMM_SCRIPT_DIR": queued["script_dir"],
             "HCP_LMM_CONTROLLER_DIR": queued["controller_dir"], "SLURM_JOB_ID": "12345"},
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    calls = json.loads(sandbox["capture"].read_text())
    assert len(calls) == 3
    assert "--array=0-1%4" in calls[1]["argv"]
    assert "--dependency=afterok:12346" in calls[2]["argv"]
    preparer_calls = json.loads(sandbox["preparer_capture"].read_text())
    assert len(preparer_calls) == 1 and "--dry-run" not in preparer_calls[0]
    status = json.loads((sandbox["reservation"] / "controller_status.json").read_text())
    assert status["status"] == "children_submitted"


def test_controller_failure_is_recorded_without_child_jobs(sandbox):
    sandbox["reservation"].mkdir(parents=True)
    result = launch(sandbox, "--prepare-and-submit", FAIL_PREVIEW="1",
                    HCP_LMM_CONTROLLER_DIR=str(sandbox["reservation"]))
    assert result.returncode != 0
    status = json.loads((sandbox["reservation"] / "controller_status.json").read_text())
    assert status["status"] == "preparation_failed" and "error" in status
    assert not sandbox["capture"].exists()
    assert len(json.loads(sandbox["preparer_capture"].read_text())) == 1


@pytest.mark.parametrize("mode,expected", [
    ("fit", ["fit", "--analysis-name", "study", "--task-id", "7"]),
    ("finalize", ["finalize", "--analysis-name", "study"]),
])
def test_worker_runs_requested_mode_with_one_native_thread(sandbox, mode, expected):
    result = subprocess.run(
        ["bash", str(sandbox["hcp"] / "lmm.slurm"), mode, "--analysis-name", "study"],
        cwd=sandbox["root"], env={**sandbox["env"], "HCP_LMM_SCRIPT_DIR": str(sandbox["hcp"]),
                                  "SLURM_ARRAY_TASK_ID": "7"}, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    saved = json.loads(sandbox["worker_capture"].read_text())
    assert saved["argv"] == expected
    assert set(saved["threads"].values()) == {"1"}


def test_worker_rejects_invalid_task_id(sandbox):
    result = subprocess.run(
        ["bash", str(sandbox["hcp"] / "lmm.slurm"), "fit", "--analysis-name", "study"],
        cwd=sandbox["root"], env={**sandbox["env"], "HCP_LMM_SCRIPT_DIR": str(sandbox["hcp"]),
                                  "SLURM_ARRAY_TASK_ID": "-1"}, capture_output=True, text=True)
    assert result.returncode != 0
    assert not sandbox["worker_capture"].exists()
