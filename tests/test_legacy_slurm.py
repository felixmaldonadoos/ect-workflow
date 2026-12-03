"""Legacy task selection and external logs without real Slurm jobs."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SUBMIT = ROOT / "runners/analysis/legacy/run_lmm_submit.sh"
WORKER = SUBMIT.with_name("run_lmm.slurm")


class TestLegacyLmmSlurm(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.bin = self.directory / "bin"
        self.bin.mkdir()
        self.capture = self.directory / "arguments.json"
        sbatch = self.bin / "sbatch"
        sbatch.write_text(
            f"#!{sys.executable}\n"
            "import json, os, pathlib, sys\n"
            "pathlib.Path(os.environ['SBATCH_CAPTURE']).write_text(json.dumps(sys.argv[1:]))\n"
        )
        sbatch.chmod(0o755)
        self.environment = dict(
            os.environ,
            RESULTS_DIR=str(self.directory / "results"),
            SBATCH_CAPTURE=str(self.capture),
            PATH=str(self.bin) + os.pathsep + os.environ["PATH"],
            ECT_WORKFLOW_ROOT=str(ROOT),
        )

    def test_default_array_contains_only_active_combinations(self):
        result = subprocess.run(["bash", str(SUBMIT)], cwd=self.directory,
                                env=self.environment, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        arguments = json.loads(self.capture.read_text())
        self.assertIn("--array=0-3%4", arguments)
        self.assertIn(str(WORKER), arguments)
        self.assertTrue((self.directory / "results/legacy/lmm/logs").is_dir())

    def test_out_of_bounds_array_prevents_submission_and_directory_creation(self):
        result = subprocess.run(["bash", str(SUBMIT)], cwd=self.directory,
                                env=dict(self.environment, ARRAY_TASKS="0-7"),
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("out-of-bounds", result.stderr)
        self.assertFalse(self.capture.exists())
        self.assertFalse((self.directory / "results").exists())

    def test_worker_rejects_unconfigured_task_before_reading_inputs(self):
        result = subprocess.run(["bash", str(WORKER)], cwd=self.directory,
                                env=dict(self.environment, SLURM_ARRAY_TASK_ID="4"),
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("expected 0-3", result.stderr)
        self.assertFalse(self.capture.exists())


if __name__ == "__main__":
    unittest.main()
