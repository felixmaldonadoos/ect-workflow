"""Exercise renamed extraction launchers with temporary scheduler/Python stubs."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest


HCP = Path(__file__).resolve().parents[1] / "cli/postprocessing/hcp"
SUBMITTER = HCP / "submit_extract_roi_values.sh"
WORKER = HCP / "extract_roi_values.slurm"
RUNNER = HCP / "extract_roi_values.py"


@pytest.fixture
def sandbox(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    capture = tmp_path / "scheduler.json"
    query = tmp_path / "query with spaces.csv"
    query.write_text("full_file_path\nsynthetic.msh\n")
    logs = tmp_path / "new extraction logs"
    executable = bin_dir / "sbatch"
    executable.write_text(f"#!{sys.executable}\n" + textwrap.dedent("""\
        import json
        import os
        from pathlib import Path
        import sys
        Path(os.environ['CAPTURE']).write_text(json.dumps({
            'argv': sys.argv[1:], 'script_dir': os.environ.get('HCP_SCRIPT_DIR'),
        }))
        print('Submitted stub job')
    """))
    executable.chmod(0o755)
    env = {key: value for key, value in os.environ.items() if not key.startswith("HCP_")}
    env.update({"PATH": str(bin_dir) + os.pathsep + env.get("PATH", ""),
                "CAPTURE": str(capture), "HCP_QUERY_PATH": str(query),
                "HCP_RESULTS_ROOT": str(tmp_path / "results"),
                "HCP_EXTRACT_ROI_LOG_DIR": str(logs), "HCP_CPUS": "3"})
    return tmp_path, env, query, logs, capture


def submit(sandbox, *args, **overrides):
    root, env, query, logs, capture = sandbox
    return subprocess.run(["bash", str(SUBMITTER), *args], cwd=root,
                          env={**env, **overrides}, capture_output=True, text=True)


def test_new_entrypoints_exist_and_old_names_are_removed():
    for path in (SUBMITTER, WORKER, RUNNER):
        assert path.is_file()
    for name in ("analysis.py", "analysis.slurm", "submit_analysis.sh"):
        assert not (HCP / name).exists()


def test_single_job_forwards_cpu_and_default_both_level(sandbox):
    root, env, query, logs, capture = sandbox
    completed = submit(sandbox)
    assert completed.returncode == 0, completed.stderr
    recorded = json.loads(capture.read_text())
    args = recorded["argv"]
    assert args.count(str(WORKER)) == 1
    assert "--cpus-per-task=3" in args
    assert args[args.index("--cpus") + 1] == "3"
    assert args[args.index("--roi-level") + 1] == "both"
    assert args[args.index("--query-path") + 1] == str(query.resolve())
    assert f"--output={logs}/extract_roi_values_%j.out" in args
    assert f"--error={logs}/extract_roi_values_%j.err" in args
    assert recorded["script_dir"] == str(HCP)
    assert "--region-labels" not in args
    assert logs.is_dir()


@pytest.mark.parametrize("level", ["parcel", "cortex", "both"])
def test_explicit_level_and_labels_are_forwarded(sandbox, level):
    root, env, query, logs, capture = sandbox
    labels = root / "labels with spaces.csv"
    labels.write_text("region,LR,regionLongName\nA,L,Area_A_L\n")
    completed = submit(sandbox, HCP_ROI_LEVEL=level, HCP_REGION_LABELS_PATH=str(labels))
    assert completed.returncode == 0, completed.stderr
    args = json.loads(capture.read_text())["argv"]
    assert args[args.index("--roi-level") + 1] == level
    assert args[args.index("--region-labels") + 1] == str(labels.resolve())


def test_dry_run_does_not_submit_or_create_logs(sandbox):
    root, env, query, logs, capture = sandbox
    completed = submit(sandbox, "--dry-run")
    assert completed.returncode == 0, completed.stderr
    assert "extract_roi_values.slurm" in completed.stdout
    assert "--roi-level both" in completed.stdout
    assert not capture.exists() and not logs.exists()


@pytest.mark.parametrize("overrides, arguments", [
    ({"HCP_CPUS": "0"}, ()), ({"HCP_ROI_LEVEL": "network"}, ()),
    ({"HCP_FIELD_NAME": " "}, ()), ({"HCP_QUERY_PATH": "/missing/query.csv"}, ()),
    ({"HCP_REGION_LABELS_PATH": "/missing/labels.csv"}, ()), ({}, ("--unknown",)),
])
def test_invalid_submission_stops_before_scheduler_and_logs(sandbox, overrides, arguments):
    root, env, query, logs, capture = sandbox
    completed = submit(sandbox, *arguments, **overrides)
    assert completed.returncode != 0
    assert not capture.exists() and not logs.exists()


def test_help_is_only_launcher_help(sandbox):
    root, env, query, logs, capture = sandbox
    completed = submit(sandbox, "--help")
    assert completed.returncode == 0, completed.stderr
    assert "submit_extract_roi_values.sh" in completed.stdout
    assert "HCP_EXTRACT_ROI_LOG_DIR" in completed.stdout
    assert not capture.exists() and not logs.exists()


def test_worker_preserves_resources_and_forwards_arguments(sandbox):
    root, env, query, logs, capture = sandbox
    text = WORKER.read_text()
    assert "#SBATCH --mem=13G" in text
    assert "#SBATCH --time=00:50:00" in text
    assert "#SBATCH --ntasks=1" in text
    runner = root / "extract_roi_values.py"
    runner.write_text(textwrap.dedent("""\
        import json
        import os
        from pathlib import Path
        import sys
        Path(os.environ['CAPTURE']).write_text(json.dumps({
            'argv': sys.argv[1:],
            'threads': {name: os.environ[name] for name in
                        ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')},
        }))
    """))
    srun = root / "bin" / "srun"
    srun.write_text('#!/usr/bin/env bash\nexec "$@"\n')
    srun.chmod(0o755)
    completed = subprocess.run(
        ["bash", str(WORKER), "--roi-level", "cortex", "--cpus", "3"], cwd=root,
        env={**env, "HCP_SCRIPT_DIR": str(root), "SIMNIBS_PYTHON": sys.executable},
        capture_output=True, text=True,
    )
    assert completed.returncode == 0, completed.stderr
    saved = json.loads(capture.read_text())
    assert saved["argv"] == ["--roi-level", "cortex", "--cpus", "3"]
    assert set(saved["threads"].values()) == {"1"}


def test_cli_help_is_available_without_simnibs_import(tmp_path):
    blocker = tmp_path / "simnibs.py"
    blocker.write_text("raise RuntimeError('unexpected SimNIBS import')\n")
    completed = subprocess.run(
        [sys.executable, "-B", str(RUNNER), "--help"], cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(tmp_path)}, capture_output=True, text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert "--roi-level {parcel,cortex,both}" in completed.stdout
    assert "--region-labels" in completed.stdout
