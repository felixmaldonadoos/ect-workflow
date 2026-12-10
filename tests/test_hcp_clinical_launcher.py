"""Clinical launcher normalization settings and explicit overrides."""

import os
from pathlib import Path
import subprocess

import pytest


LAUNCHER = Path(__file__).resolve().parents[1] / "cli/postprocessing/hcp/prep_clinical_table.sh"


@pytest.mark.parametrize("column", ["", "magnE_mean_brain_mean", "course divisor"])
def test_clinical_launcher_forwards_optional_normalization_and_cli_override(tmp_path, column):
    capture = tmp_path / "arguments.txt"
    interpreter = tmp_path / "stub interpreter"
    interpreter.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" > "$HCP_TEST_CAPTURE"\n')
    interpreter.chmod(0o755)
    environment = {key: value for key, value in os.environ.items() if not key.startswith("HCP_")}
    environment.update(SIMNIBS_PYTHON=str(interpreter), HCP_TEST_CAPTURE=str(capture),
                       HCP_SUBJECT_SCAN_MAP="", HCP_NORMALIZATION_COLUMN=column)
    override = ["--normalization-column", "explicit divisor"]

    completed = subprocess.run(
        ["bash", str(LAUNCHER), *override], cwd=tmp_path, env=environment,
        capture_output=True, text=True, timeout=60,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    arguments = capture.read_text().splitlines()
    assert arguments[-2:] == override
    defaults = arguments[:-2]
    if column:
        assert defaults[defaults.index("--normalization-column") + 1] == column
    else:
        assert "--normalization-column" not in defaults
