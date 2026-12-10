"""Exercise the local HCP shell launcher using synthetic inputs only."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

from test_hcp_correlations import (
    cortex_master_fixture,
    cortex_region_labels,
    disjoint_dataset_master_fixture,
    master_fixture,
    synthetic_hcp_region_labels,
)


LAUNCHER = Path(__file__).resolve().parents[1] / "cli/postprocessing/hcp/correlations.slurm"


def run_launcher(cwd, master_path, *arguments):
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith("HCP_") or key == "HCP_REGION_LABELS_PATH"}
    environment.update(SIMNIBS_PYTHON=sys.executable, HCP_MASTER_PATH=str(master_path))
    return subprocess.run(
        ["bash", str(LAUNCHER), *arguments], cwd=cwd, env=environment,
        capture_output=True, text=True, timeout=60,
    )


def test_local_launcher_runs_from_another_directory_and_forwards_overrides(tmp_path):
    inputs = tmp_path / "input directory with spaces"
    inputs.mkdir()
    master = inputs / "clinical master.csv"
    master_fixture().to_csv(master, index=False)
    output = tmp_path / "correlation output with spaces"

    completed = run_launcher(
        tmp_path, master, "--n-permutations", "7", "--batch-size", "3",
        "--output-dir", str(output),
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert manifest["settings"]["n_permutations"] == 7
    assert manifest["settings"]["batch_size"] == 3
    for family in ("raw", "scaled"):
        results = pd.read_csv(output / f"spearman_{family}.csv")
        assert len(results) == 3
        assert results["source_master_path"].eq(str(master.resolve())).all()
        assert results["permutation_n_resamples_actual"].eq(7).all()
        assert all((output / path).is_file()
                   for path in results["permutation_audit_path"].unique())


def test_local_launcher_help_never_reads_the_default_master(tmp_path):
    before = set(tmp_path.iterdir())
    completed = run_launcher(tmp_path, tmp_path / "missing master.csv", "--help")

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "--master-path" in completed.stdout
    assert "--n-permutations" in completed.stdout
    assert set(tmp_path.iterdir()) == before


def test_local_launcher_skip_permutations_retains_ordinary_outputs(tmp_path):
    master = tmp_path / "clinical master.csv"
    master_fixture().to_csv(master, index=False)
    output = tmp_path / "ordinary-only output"

    completed = run_launcher(
        tmp_path, master, "--skip-permutations", "--output-dir", str(output),
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["settings"]["skip_permutations"] is True
    for family in ("raw", "scaled"):
        results = pd.read_csv(output / f"spearman_{family}.csv")
        assert len(results) == 3
        assert results["rho"].notna().all()
        assert results["p_value"].notna().all()
        assert results["p_permutation"].isna().all()
        assert results["permutation_enabled"].eq(False).all()
        assert results["permutation_n_resamples_actual"].eq(0).all()
        for path in results["permutation_audit_path"].unique():
            with np.load(output / path, allow_pickle=False) as audit:
                assert audit["null_distributions"].shape == (3, 0)


def test_local_launcher_all_datasets_flag_selects_pooled_results(tmp_path):
    master = tmp_path / "pooled clinical master.csv"
    disjoint_dataset_master_fixture().to_csv(master, index=False)
    output = tmp_path / "pooled output"

    completed = run_launcher(
        tmp_path, master, "--all-datasets", "--skip-permutations",
        "--output-dir", str(output),
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["dataset_mode"] == "pooled"
    assert manifest["settings"]["all_datasets"] is True
    assert manifest["source_dataset_roots"] == ["original", "synthsr"]
    for family in ("raw", "scaled"):
        results = pd.read_csv(output / f"spearman_{family}.csv")
        assert len(results) == 3
        assert results["dataset_root"].eq("all_datasets").all()
        assert results["dataset_mode"].eq("pooled").all()
        assert results["n_series"].eq(8).all()
        assert results["n_people"].eq(6).all()


def test_local_launcher_infers_cortex_master_and_keeps_default_pooled_mode(tmp_path,
                                                                        cortex_region_labels):
    master = tmp_path / "cortex clinical master.csv"
    cortex_master_fixture(disjoint=True).to_csv(master, index=False)
    output = tmp_path / "cortex output"

    completed = run_launcher(
        tmp_path, master, "--region-labels", str(cortex_region_labels),
        "--skip-permutations", "--output-dir", str(output),
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["roi_level"] == "cortex"
    assert manifest["dataset_mode"] == "pooled"
    for family in ("raw", "scaled"):
        result = pd.read_csv(output / f"spearman_{family}.csv")
        assert len(result) == 44
        assert result["roi_level"].eq("cortex").all()
        assert result["n_series"].eq(8).all()


def test_local_launcher_propagates_input_failure_without_creating_output(tmp_path):
    output = tmp_path / "failed output"
    completed = run_launcher(
        tmp_path, tmp_path / "missing master.csv", "--output-dir", str(output),
    )

    assert completed.returncode == 1, completed.stdout + completed.stderr
    assert "FileNotFoundError" in completed.stderr
    assert not output.exists()


def test_spool_copy_uses_explicit_source_directory_and_bypasses_conda(tmp_path):
    source_dir = tmp_path / "source checkout with spaces" / "cli/postprocessing/hcp"
    source_dir.mkdir(parents=True)
    runner = source_dir.parents[1] / "hcp/correlations.py"
    runner.parent.mkdir()
    runner.write_text("# The stub interpreter records this path without executing it.\n")
    spool = tmp_path / "Slurm spool"
    spool.mkdir()
    copied = spool / "slurm_script"
    shutil.copyfile(LAUNCHER, copied)
    capture = tmp_path / "interpreter arguments.txt"
    interpreter = tmp_path / "stub interpreter"
    interpreter.write_text(
        '#!/usr/bin/env bash\n'
        'printf "%s\\n" "$@" > "$HCP_TEST_CAPTURE"\n'
    )
    interpreter.chmod(0o755)
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith("HCP_")}
    environment.update(
        HCP_SCRIPT_DIR=str(source_dir), SIMNIBS_PYTHON=str(interpreter),
        CONDA_INIT_SCRIPT=str(tmp_path / "missing conda.sh"),
        HCP_MASTER_PATH=str(tmp_path / "unused master.csv"),
        HCP_ALL_DATASETS="true",
        HCP_TEST_CAPTURE=str(capture),
    )

    completed = subprocess.run(
        ["bash", str(copied), "--skip-permutations"],
        cwd=spool, env=environment, capture_output=True, text=True, timeout=60,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    arguments = capture.read_text().splitlines()
    assert arguments[:2] == ["-B", "-u"]
    assert Path(arguments[2]).resolve() == runner.resolve()
    assert arguments[-1] == "--skip-permutations"
    assert "--master-path" in arguments
    assert arguments.count("--all-datasets") == 1
