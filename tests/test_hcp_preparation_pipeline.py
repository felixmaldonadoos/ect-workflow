"""Exercise frozen Slurm preparation with real model code and a fake scheduler."""

from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from test_hcp_lmm_workflow import clinical_master


ROOT = Path(__file__).resolve().parents[1]


def scheduler_fixture(tmp_path):
    executable_dir = tmp_path / "scheduler"
    executable_dir.mkdir()
    scheduler = executable_dir / "sbatch"
    scheduler.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys\n"
        "path = pathlib.Path(os.environ['TEST_SCHEDULER_LOG'])\n"
        "count = len(path.read_text().splitlines()) if path.exists() else 0\n"
        "job_id = str(70001 + count)\n"
        "record = {'argv': sys.argv[1:], 'job_id': job_id,\n"
        "          'environment': {name: os.environ.get(name) for name in\n"
        "              ('HCP_LMM_SCRIPT_DIR', 'HCP_LMM_PYTHON', 'HCP_LMM_CONTROLLER_DIR')}}\n"
        "with path.open('a') as stream: stream.write(json.dumps(record) + '\\n')\n"
        "print(job_id)\n",
        encoding="utf-8",
    )
    scheduler.chmod(0o755)
    environment = {
        **os.environ,
        "PATH": str(executable_dir) + os.pathsep + os.environ.get("PATH", ""),
        "RESULTS_DIR": str(tmp_path / "results"),
        "HCP_LMM_PYTHON": sys.executable,
        "TEST_SCHEDULER_LOG": str(tmp_path / "scheduler.jsonl"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
    }
    # Every subprocess sees this executable, which records jobs without executing them.
    assert shutil.which("sbatch", path=environment["PATH"]) == str(scheduler)
    return environment


def submitted_jobs(environment):
    path = Path(environment["TEST_SCHEDULER_LOG"])
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


@pytest.mark.parametrize("missing_covariate", [False, True], ids=["valid-preparation", "invalid-data"])
def test_real_frozen_preparation_runs_after_queue_and_submits_only_valid_children(tmp_path, missing_covariate):
    environment = scheduler_fixture(tmp_path)
    master_path = tmp_path / "magnE_mean_clinical_master.csv"
    clinical_master(all_configurations=False).to_csv(master_path, index=False)
    name = "actual_preparation"
    scientific_root = Path(environment["RESULTS_DIR"]) / "lmm" / name
    operational_root = scientific_root.parent / "submission_logs" / name
    full = (
        "cgi_change ~ E + absent_covariate" if missing_covariate
        else "cgi_change ~ cgi_baseline + ef_sf + E + E:ef_sf + age + C(sex)"
    )
    null = "cgi_change ~ 1" if missing_covariate else "cgi_change ~ cgi_baseline + ef_sf + age + C(sex)"
    queued = subprocess.run(
        ["bash", str(ROOT / "cli/hcp/submit_lmm.sh"), name,
         "--master-path", str(master_path), "--sex-effect", "fixed",
         "--formula", full, "--null-formula", null, "--features", "lh.V1", "rh.V1"],
        cwd=ROOT, env=environment, text=True, capture_output=True, timeout=120,
    )
    assert queued.returncode == 0, queued.stdout + queued.stderr
    initial = submitted_jobs(environment)
    assert len(initial) == 1
    assert "--job-name=hcp_lmm_prepare" in initial[0]["argv"]
    assert not scientific_root.exists()
    assert not (operational_root / "controller_status.json").exists()
    queue_receipt = json.loads((operational_root / "submission.json").read_text())
    assert queue_receipt["status"] == "controller_submitted"
    assert queue_receipt["controller_job_id"] == initial[0]["job_id"]

    worker_index = next(index for index, value in enumerate(initial[0]["argv"])
                        if value.endswith("/prepare_lmm.slurm"))
    worker = Path(initial[0]["argv"][worker_index])
    frozen_controller = operational_root / "runtime/cli/hcp"
    assert worker == frozen_controller / "prepare_lmm.slurm"
    assert initial[0]["environment"]["HCP_LMM_SCRIPT_DIR"] == str(frozen_controller)
    assert initial[0]["environment"]["HCP_LMM_CONTROLLER_DIR"] == str(operational_root)
    assert Path(initial[0]["environment"]["HCP_LMM_PYTHON"]).resolve() == Path(sys.executable).resolve()
    assert (operational_root / "runtime/src/series_models/hcp_workflow.py").is_file()
    assert (operational_root / "runtime/pyproject.toml").is_file()

    controller_environment = {
        **environment, **initial[0]["environment"],
        "SLURM_JOB_ID": initial[0]["job_id"], "SLURM_CPUS_PER_TASK": "1",
    }
    prepared = subprocess.run(
        ["bash", str(worker), *initial[0]["argv"][worker_index + 1:]],
        cwd=frozen_controller, env=controller_environment, text=True, capture_output=True, timeout=120,
    )
    controller_status = json.loads((operational_root / "controller_status.json").read_text())
    jobs = submitted_jobs(environment)
    if missing_covariate:
        # The queued job performs the actual source/design validation and blocks children.
        assert prepared.returncode != 0
        assert controller_status["status"] == "preparation_failed"
        assert "absent_covariate" in controller_status["error"] + prepared.stderr
        assert len(jobs) == 1
        assert not scientific_root.exists()
        return

    assert prepared.returncode == 0, prepared.stdout + prepared.stderr
    assert controller_status["status"] == "children_submitted"
    assert len(jobs) == 3
    assert "--array=0-0%4" in jobs[1]["argv"]
    assert f"--dependency=afterok:{jobs[1]['job_id']}" in jobs[2]["argv"]
    assert "--job-name=hcp_lmm_finalize" in jobs[2]["argv"]
    scientific_runtime = scientific_root / "runtime/cli/hcp"
    for child in jobs[1:]:
        assert str(scientific_runtime / "lmm.slurm") in child["argv"]
        assert child["environment"]["HCP_LMM_SCRIPT_DIR"] == str(scientific_runtime)
        assert (scientific_runtime / "lmm.py").is_file()

    manifest = json.loads((scientific_root / "run.json").read_text())
    assert manifest["planned_feature_fits"] == 2
    assert manifest["planned_null_fits"] == 1
    assert len(manifest["tasks"]) == len(manifest["configurations"]) == 1
    assert manifest["sex_effects"] == ["fixed"]
    assert manifest["design_failures"] == 0
    assert manifest["inputs"]["master_path"]["sha256"] == sha256(master_path.read_bytes()).hexdigest()
    assert all(Path(path).is_relative_to(scientific_root / "runtime") for path in manifest["code_sha256"])
    configurations = pd.read_csv(scientific_root / manifest["configurations"][0]["path"])
    assert len(configurations) == 24
    assert set(configurations.dataset_root) == {"original", "synthsr"}
    design_status = pd.read_csv(scientific_root / "design_status.csv")
    assert len(design_status) == 2
    assert design_status.status.eq("prepared").all()
    assert set(design_status.feature_id) == {"lh.V1", "rh.V1"}
    null_status_path = next((scientific_root / "null").rglob("status.json"))
    null_status = json.loads(null_status_path.read_text())
    assert null_status["status"] == "ok"
    assert null_status["n_observations"] == 24
    assert null_status["fit_backend"] == "ols"
    assert null_status["fit_algorithm"] == "analytic_ols"
    assert np.isfinite(null_status["log_likelihood"])
    null_coefficients = pd.read_csv(null_status_path.with_name("coefficients.csv"))
    assert set(null_coefficients.term) == {"Intercept", "C(sex)[T.M]", "cgi_start", "ef_sf", "age"}
    receipt = json.loads((scientific_root / "submission.json").read_text())
    assert receipt["status"] == "submitted"
    assert [job["job_id"] for job in receipt["jobs"]] == [job["job_id"] for job in jobs[1:]]
    assert not (scientific_root / "fits").exists()
    assert not (scientific_root / "summary.json").exists()
