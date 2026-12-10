"""Complete per-master LMM execution and the one-job multi-master adapter."""

from __future__ import annotations

import importlib.util
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pandas as pd
import pytest

from series_models import hcp_workflow
from test_hcp_lmm_workflow import clinical_master


ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "cli/postprocessing/lmm.py"
LAUNCHER = ROOT / "runners/analysis/lmm_cgi_change_qoi/run_lmm.sh"


@pytest.fixture
def cli():
    specification = importlib.util.spec_from_file_location("complete_master_lmm_cli", CLI)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


@pytest.fixture
def workflow(tmp_path, monkeypatch, cli):
    runtime = tmp_path / "frozen runtime with spaces"
    runtime.mkdir()
    frozen = runtime / "lmm.py"
    frozen.write_text("# runtime fixture; numerical work is stubbed\n")
    plan = {
        "output_root": str(tmp_path / "results/lmm/example"),
        "runtime_script_dir": str(runtime),
        "tasks": [{"task_id": 0}, {"task_id": 1}],
    }
    preparations, previews, commands = [], [], []

    def prepare(args):
        preparations.append(args)
        return plan

    def preview(args):
        previews.append(args)
        return plan

    def run(command, **kwargs):
        assert kwargs.get("check") is True
        commands.append(command)
        return SimpleNamespace(returncode=0, stdout="{}\n")

    monkeypatch.setattr(hcp_workflow, "prepare_run", prepare)
    monkeypatch.setattr(hcp_workflow, "preview_plan", preview)
    # Also support explicit module imports without tying the contract to import style.
    monkeypatch.setattr(cli, "prepare_run", prepare, raising=False)
    monkeypatch.setattr(cli, "preview_plan", preview, raising=False)
    monkeypatch.setattr(cli.subprocess, "run", run)
    return SimpleNamespace(plan=plan, preparations=preparations, previews=previews,
                           commands=commands, frozen=frozen)


def arguments(*extra):
    return ["--master-path", "/unused/prepared master.csv", "--analysis-name", "example", *extra]


def test_complete_workflow_fits_every_task_using_frozen_code_then_finalizes(cli, workflow):
    assert cli.main(arguments()) == 0
    assert len(workflow.preparations) == 1 and not workflow.previews
    prepared = workflow.preparations[0]
    assert prepared.all_datasets is True
    assert prepared.sex_effect == "both"
    assert prepared.field_name == "magnE_mean"
    assert prepared.features is None
    assert prepared.prepare_only is False
    commands = workflow.commands
    assert len(commands) == 3
    assert [command[4] for command in commands] == ["fit", "fit", "finalize"]
    for command in commands:
        assert command[:4] == [sys.executable, "-B", "-u", str(workflow.frozen)]
        assert command[command.index("--analysis-name") + 1] == "example"
    assert [command[command.index("--task-id") + 1] for command in commands[:2]] == ["0", "1"]


@pytest.mark.parametrize("mode", ["--dry-run", "--prepare-only"])
def test_preview_and_preparation_only_never_fit_or_finalize(cli, workflow, mode):
    assert cli.main(arguments(mode)) == 0
    assert not workflow.commands
    assert len(workflow.previews) == (1 if mode == "--dry-run" else 0)
    assert len(workflow.preparations) == (1 if mode == "--prepare-only" else 0)
    if workflow.preparations:
        assert workflow.preparations[0].prepare_only is True


def test_fit_failure_stops_later_tasks_and_finalization(cli, workflow, monkeypatch):
    attempted = []

    def fail(command, **kwargs):
        attempted.append(command)
        raise subprocess.CalledProcessError(23, command)

    monkeypatch.setattr(cli.subprocess, "run", fail)
    assert cli.main(arguments()) == 2
    assert len(attempted) == 1
    assert "fit" in attempted[0] and "finalize" not in attempted[0]


def test_explicit_model_options_and_dataset_separation_reach_preparation(cli, workflow):
    full = "cgi_change ~ E + age + C(sex)"
    null = "cgi_change ~ age + C(sex)"
    assert cli.main(arguments(
        "--prepare-only", "--sex-effect", "fixed", "--separate-datasets",
        "--no-baseline", "--no-ef-interaction", "--formula", full,
        "--null-formula", null, "--features", "lh.custom_roi",
    )) == 0
    prepared = workflow.preparations[0]
    assert prepared.all_datasets is False
    assert prepared.sex_effect == "fixed"
    assert prepared.include_baseline is False and prepared.include_ef_interaction is False
    assert prepared.formula == full and prepared.null_formula == null
    assert prepared.features == ["lh.custom_roi"]


def test_unpaired_formula_is_rejected_before_preparation(cli, workflow):
    with pytest.raises(SystemExit):
        cli.parse_args(arguments("--formula", "cgi_change ~ E + age"))
    assert not workflow.preparations and not workflow.commands


@pytest.fixture
def launcher(tmp_path):
    masters = {}
    for name in ("mni_yeo2011", "hcp_parcel", "hcp_cortex"):
        folder = tmp_path / "source masters with spaces" / name
        folder.mkdir(parents=True)
        path = folder / "magnE_mean_clinical_master.csv"
        path.write_text("roi_statistic,person_id,series_num\nmean,fixture,1\n")
        masters[f"{name}_mean"] = path
    registry = tmp_path / "masters.tsv"
    with registry.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["atlas", "roi_statistic", "master_path"], delimiter="\t")
        writer.writeheader()
        writer.writerows({"atlas": name.removesuffix("_mean"), "roi_statistic": "mean", "master_path": str(path)}
                         for name, path in masters.items())
    capture = tmp_path / "calls.jsonl"
    interpreter = tmp_path / "stub interpreter"
    interpreter.write_text(f"#!{sys.executable}\n" + textwrap.dedent(r'''
        import csv
        import fcntl
        import json
        import os
        from pathlib import Path
        import sys
        import time
        arguments = sys.argv[1:]
        assert arguments[:2] == ['-B', '-u']
        assert arguments[2].endswith('/cli/postprocessing/lmm.py')
        options = {}
        flags = []
        position = 3
        while position < len(arguments):
            option = arguments[position]
            if option in ('--all-datasets', '--separate-datasets', '--baseline',
                          '--no-baseline', '--ef-interaction', '--no-ef-interaction'):
                flags.append(option)
                position += 1
            else:
                options[option] = arguments[position + 1]
                position += 2
        with Path(os.environ['LMM_RUNNER_CAPTURE']).open('a') as stream:
            stream.write(json.dumps({'options': options, 'flags': flags,
                                     'results_dir': os.environ.get('RESULTS_DIR')}) + '\n')
        name = options['--analysis-name']
        print('stdout:' + name, flush=True)
        print('stderr:' + name, file=sys.stderr, flush=True)
        state_path = os.environ.get('LMM_POOL_STATE')

        def state(change=0):
            with Path(state_path).open('a+') as stream:
                fcntl.flock(stream, fcntl.LOCK_EX)
                stream.seek(0)
                text = stream.read()
                value = json.loads(text) if text else {'active': 0, 'peak': 0, 'started': [], 'finished': []}
                if change:
                    value['active'] += change
                    value['peak'] = max(value['peak'], value['active'])
                    value['started' if change > 0 else 'finished'].append(name)
                    stream.seek(0)
                    stream.truncate()
                    json.dump(value, stream)
                    stream.flush()
                return value

        if state_path:
            with (Path(os.environ['RESULTS_DIR']) / 'masters.tsv').open() as stream:
                registered = list(csv.DictReader(stream, delimiter='\t'))
            assert len(registered) == 3, 'Complete registry must exist before workers launch'
            state(1)
        try:
            if state_path:
                deadline = time.monotonic() + 5
                while state()['peak'] < 2:
                    assert time.monotonic() < deadline, 'Master processes did not overlap'
                    time.sleep(0.01)
            if os.environ.get('LMM_RUNNER_FAIL') in ('1', name):
                raise SystemExit(23)
            output = Path(os.environ['RESULTS_DIR']) / 'lmm' / name
            output.mkdir(parents=True)
            (output / 'summary.json').write_text('{"status":"complete"}\n')
        finally:
            if state_path:
                state(-1)
    ''').lstrip())
    interpreter.chmod(0o755)
    binaries = tmp_path / "bin"
    binaries.mkdir()
    scheduler = binaries / "sbatch"
    scheduler.write_text("#!/usr/bin/env bash\necho 'Nested jobs are forbidden in this test' >&2\nexit 99\n")
    scheduler.chmod(0o755)
    srun_capture = tmp_path / "srun calls.jsonl"
    srun = binaries / "srun"
    srun.write_text(f"#!{sys.executable}\n" + textwrap.dedent(r'''
        import json
        import os
        from pathlib import Path
        import sys
        arguments = sys.argv[1:]
        prefix = ['--exclusive', '--exact', '--nodes=1', '--ntasks=1', '--cpus-per-task=1', '--mem=0']
        assert arguments[:len(prefix)] == prefix
        with Path(os.environ['LMM_SRUN_CAPTURE']).open('a') as stream:
            stream.write(json.dumps(arguments) + '\n')
        os.execv(arguments[len(prefix)], arguments[len(prefix):])
    ''').lstrip())
    srun.chmod(0o755)
    environment = {
        **os.environ, "ECT_WORKFLOW_ROOT": str(ROOT), "SIMNIBS_PYTHON": str(interpreter),
        "RESULTS_ROOT": str(tmp_path / "result root with spaces"),
        "MASTERS_TSV": str(registry),
        "LMM_RUNNER_CAPTURE": str(capture), "SLURM_JOB_ID": "test_job", "SLURM_NTASKS": "1",
        "LMM_SRUN_CAPTURE": str(srun_capture),
        "SEX_EFFECT": "both", "FIELD_NAME": "magnE_mean",
        "PATH": str(binaries) + os.pathsep + os.environ.get("PATH", ""),
    }
    return SimpleNamespace(root=tmp_path, masters=masters, registry=registry,
                           capture=capture, srun_capture=srun_capture, environment=environment)


def test_named_master_launcher_uses_one_batch_root_and_pooled_models(launcher):
    completed = subprocess.run(["bash", str(LAUNCHER)], cwd=launcher.root,
                               env=launcher.environment, text=True, capture_output=True, timeout=60)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    calls = [json.loads(line) for line in launcher.capture.read_text().splitlines()]
    assert len(calls) == 3
    assert {call["options"]["--master-path"] for call in calls} == {
        str(path.resolve()) for path in launcher.masters.values()
    }
    assert {call["options"]["--analysis-name"] for call in calls} == set(launcher.masters)
    roots = {Path(call["results_dir"]) for call in calls}
    assert len(roots) == 1
    batch = roots.pop()
    assert batch.parent == Path(launcher.environment["RESULTS_ROOT"])
    assert (batch / "input_masters.tsv").read_bytes() == launcher.registry.read_bytes()
    for call in calls:
        assert "--all-datasets" in call["flags"]
        assert "--srun" not in call["flags"]
        assert "--workers" not in call["options"]
        assert call["options"]["--sex-effect"] == "both"
        assert (batch / "lmm" / call["options"]["--analysis-name"] / "summary.json").is_file()
    assert all(path.read_text() == "roi_statistic,person_id,series_num\nmean,fixture,1\n"
               for path in launcher.masters.values())
    assert not launcher.srun_capture.exists()


def test_launcher_parallelizes_masters_with_bounded_slurm_steps_and_separate_logs(launcher):
    state_path = launcher.root / "pool.json"
    completed = subprocess.run(
        ["bash", str(LAUNCHER)], cwd=launcher.root,
        env={**launcher.environment, "SLURM_NTASKS": "2", "LMM_POOL_STATE": str(state_path)},
        text=True, capture_output=True, timeout=60,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    state = json.loads(state_path.read_text())
    assert state["peak"] == 2
    assert state["active"] == 0
    assert sorted(state["started"]) == sorted(launcher.masters)
    assert sorted(state["finished"]) == sorted(launcher.masters)
    calls = [json.loads(line) for line in launcher.capture.read_text().splitlines()]
    assert len(calls) == 3
    roots = {Path(call["results_dir"]) for call in calls}
    assert len(roots) == 1
    batch = roots.pop()
    with (batch / "masters.tsv").open() as stream:
        registry = list(csv.DictReader(stream, delimiter="\t"))
    assert {row["analysis"] for row in registry} == set(launcher.masters)
    assert (batch / "input_masters.tsv").read_bytes() == launcher.registry.read_bytes()
    for call in calls:
        name = call["options"]["--analysis-name"]
        assert call["options"]["--master-path"] == str(launcher.masters[name].resolve())
        assert "--all-datasets" in call["flags"]
        assert "--workers" not in call["options"] and "--srun" not in call["flags"]
        assert "stdout:" + name in (batch / "logs" / f"{name}.out").read_text()
        assert "stderr:" + name in (batch / "logs" / f"{name}.err").read_text()
        assert json.loads((batch / "lmm" / name / "summary.json").read_text())["status"] == "complete"
    srun_calls = [json.loads(line) for line in launcher.srun_capture.read_text().splitlines()]
    assert len(srun_calls) == 3
    assert {command[command.index("--analysis-name") + 1] for command in srun_calls} == set(launcher.masters)
    assert "All LMM runs complete:" in completed.stdout


def test_parallel_master_failure_is_nonzero_and_never_reports_success(launcher):
    state_path = launcher.root / "pool.json"
    completed = subprocess.run(
        ["bash", str(LAUNCHER)], cwd=launcher.root,
        env={**launcher.environment, "SLURM_NTASKS": "2", "LMM_POOL_STATE": str(state_path),
             "LMM_RUNNER_FAIL": "mni_yeo2011_mean"},
        text=True, capture_output=True, timeout=60,
    )
    assert completed.returncode != 0
    assert "All LMM runs complete:" not in completed.stdout
    state = json.loads(state_path.read_text())
    assert state["peak"] <= 2 and state["active"] == 0
    assert "mni_yeo2011_mean" in state["finished"]
    assert len(state["started"]) == len(set(state["started"]))


@pytest.mark.parametrize("tasks", ["0", "-1", "1.5", "many"])
def test_launcher_rejects_invalid_slurm_task_counts_before_outputs(launcher, tasks):
    completed = subprocess.run(
        ["bash", str(LAUNCHER)], cwd=launcher.root,
        env={**launcher.environment, "SLURM_NTASKS": tasks},
        text=True, capture_output=True, timeout=60,
    )
    assert completed.returncode != 0
    assert not launcher.capture.exists()
    assert not Path(launcher.environment["RESULTS_ROOT"]).exists()


def test_launcher_rejects_multiple_slurm_tasks_outside_an_allocation(launcher):
    environment = {**launcher.environment, "SLURM_NTASKS": "4"}
    environment.pop("SLURM_JOB_ID", None)
    completed = subprocess.run(
        ["bash", str(LAUNCHER)], cwd=launcher.root, env=environment,
        text=True, capture_output=True, timeout=60,
    )
    assert completed.returncode != 0
    assert not launcher.capture.exists()
    assert not Path(launcher.environment["RESULTS_ROOT"]).exists()


def test_missing_master_fails_before_output_and_worker_failure_stops_batch(launcher):
    results = Path(launcher.environment["RESULTS_ROOT"])
    missing = subprocess.run(
        ["bash", str(LAUNCHER)], cwd=launcher.root,
        env={**launcher.environment, "MASTERS_TSV": str(launcher.root / "absent.tsv")},
        text=True, capture_output=True, timeout=60,
    )
    assert missing.returncode != 0
    assert not results.exists() and not launcher.capture.exists()
    failed = subprocess.run(
        ["bash", str(LAUNCHER)], cwd=launcher.root,
        env={**launcher.environment, "LMM_RUNNER_FAIL": "1"},
        text=True, capture_output=True, timeout=60,
    )
    assert failed.returncode == 23
    assert len(launcher.capture.read_text().splitlines()) == 1


def test_real_cli_runs_small_fixed_model_through_frozen_fit_and_finalize(tmp_path):
    master = tmp_path / "master.csv"
    clinical_master(all_configurations=False).to_csv(master, index=False)
    results = tmp_path / "results"
    environment = {
        **os.environ, "RESULTS_DIR": str(results), "PYTHONDONTWRITEBYTECODE": "1",
        "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MPLBACKEND": "Agg",
    }
    completed = subprocess.run(
        [sys.executable, "-B", str(CLI), "--master-path", str(master),
         "--analysis-name", "tiny_models", "--sex-effect", "fixed"],
        cwd=tmp_path, env=environment, text=True, capture_output=True, timeout=120,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    root = results / "lmm/tiny_models"
    run = json.loads((root / "run.json").read_text())
    assert run["arguments"]["all_datasets"] is True
    assert run["planned_feature_fits"] == 2
    assert len(run["tasks"]) == 1
    assert json.loads((root / "summary.json").read_text())["status"] == "complete"
    statuses = pd.read_csv(root / "fit_status.csv")
    assert len(statuses) == 2
    assert set(statuses["feature_id"]) == {"lh.V1", "rh.V1"}
    assert statuses["dataset_root"].eq("all_datasets").all()
