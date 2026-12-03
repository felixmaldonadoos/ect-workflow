"""Check debug flag routing with fake Slurm commands and no scientific CLIs."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


NETWORKS = Path(__file__).resolve().parents[1] / "cli/yeo2011"
RUNNERS = Path(__file__).resolve().parents[1] / "runners/analysis/yeo2011"


class TestYeoDebugLaunchers(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="yeo_debug_launchers_")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.scripts = self.root / "networks"
        self.scripts.mkdir()
        for name in ["run_mni_yeo2011_submit.sh", "run_mni_yeo2011_all.sh",
                     "run_mni_yeo2011_prep.sh"]:
            shutil.copyfile(NETWORKS / name, self.scripts / name)
        for name in ["mni_yeo2011_prep_data.py", "mni_yeo2011_normalize_brain.py",
                     "mni_yeo2011_correlations.py", "mni_yeo2011_correlations_perm.py",
                     "mni_yeo2011_plot_correlations.py", "freeze_yeo2011_provenance.py",
                     "run_mni_yeo2011_correlations.sh"]:
            (self.scripts / name).write_text("# Synthetic fixture: never executed.\n")
        self.results = self.root / "results"
        self.capture = self.root / "commands.jsonl"
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.conda = self.root / "conda.sh"
        self.conda.write_text("conda() { :; }\n")
        self.validator = self.bin / "validate-python"
        self.executable(self.validator,
                        "import os, sys\nfrom pathlib import Path\n"
                        "print(Path(os.environ['RESULTS_DIR']) / sys.argv[-2])\n")
        capture = (
            "import json, os, sys\nfrom pathlib import Path\n"
            "with open(os.environ['YEO_TEST_CAPTURE'], 'a') as stream:\n"
            "    stream.write(json.dumps({'tool': Path(sys.argv[0]).name, 'args': sys.argv[1:], "
            "'debug': os.environ.get('YEO_DEBUG')}) + '\\n')\n"
        )
        self.executable(self.bin / "sbatch", capture + "print('999')\n")
        self.executable(self.bin / "srun", capture +
                        "if '--output-path' in sys.argv:\n"
                        "    output = Path(sys.argv[sys.argv.index('--output-path') + 1])\n"
                        "    output.parent.mkdir(parents=True, exist_ok=True)\n"
                        "    output.write_text('synthetic output\\n')\n")
        self.executable(self.bin / "module", "")

    def executable(self, path, code):
        path.write_text(f"#!{sys.executable}\n" + code)
        path.chmod(0o755)

    def records(self):
        return [json.loads(line) for line in self.capture.read_text().splitlines()] if self.capture.exists() else []

    def run_launcher(self, name, *arguments, **overrides):
        environment = dict(os.environ)
        environment.pop("YEO_DEBUG", None)
        environment.update(RESULTS_DIR=str(self.results), ANALYSIS_NAME="fresh_debug_run",
                           FIELD_NAME="magnE_mean", YEO_SCRIPT_ROOT=str(self.scripts),
                           YEO_CONDA_SH=str(self.conda), YEO_VALIDATE_PYTHON=str(self.validator),
                           YEO_TEST_CAPTURE=str(self.capture),
                           YEO_PROVENANCE_SCRIPT=str(self.scripts / "freeze_yeo2011_provenance.py"),
                           PATH=str(self.bin) + os.pathsep + os.environ["PATH"])
        environment.update(overrides)
        start = len(self.records())
        result = subprocess.run(["bash", str(self.scripts / name), *arguments],
                                env=environment, cwd=self.root, text=True,
                                capture_output=True, timeout=20)
        return result, self.records()[start:]

    def test_submitter_exports_boolean_debug_for_all_and_prep(self):
        for stage in ["all", "prep"]:
            for flags, expected in [((), "0"), (("--debug",), "1")]:
                with self.subTest(stage=stage, flags=flags):
                    result, records = self.run_launcher("run_mni_yeo2011_submit.sh",
                                                        "fresh_debug_run", "--stage", stage, *flags)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(len(records), 1)
                    self.assertEqual(records[0]["tool"], "sbatch")
                    self.assertEqual(records[0]["debug"], expected)
                    self.assertTrue(records[0]["args"][-1].endswith(f"run_mni_yeo2011_{stage}.sh"))

    def test_correlation_only_or_invalid_debug_never_submits(self):
        for flags, environment in [(("--debug",), {}), ((), {"YEO_DEBUG": "1"}),
                                    ((), {"YEO_DEBUG": "invalid"})]:
            with self.subTest(flags=flags, environment=environment):
                result, records = self.run_launcher("run_mni_yeo2011_submit.sh",
                                                    "fresh_debug_run", "--stage", "correlations",
                                                    *flags, **environment)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("debug", result.stderr.lower())
                self.assertEqual(records, [])

    def test_all_and_prep_forward_debug_only_to_python_preparation(self):
        for launcher in ["run_mni_yeo2011_all.sh", "run_mni_yeo2011_prep.sh"]:
            for flags, environment, enabled in [((), {}, False), (("--debug",), {}, True),
                                                  ((), {"YEO_DEBUG": "1"}, True)]:
                with self.subTest(launcher=launcher, flags=flags, environment=environment):
                    result, records = self.run_launcher(launcher, *flags, **environment)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    preparation = [record for record in records if any(
                        argument.endswith("mni_yeo2011_prep_data.py") for argument in record["args"]
                    )]
                    self.assertEqual(len(preparation), 1)
                    self.assertEqual("--debug" in preparation[0]["args"], enabled)
                    self.assertTrue(all(record["debug"] == ("1" if enabled else "0") for record in records))
                    for record in records:
                        if record is not preparation[0]:
                            self.assertNotIn("--debug", record["args"])

    def test_manual_analysis_job_routes_debug_through_existing_full_runner(self):
        # Replace only configuration paths in a disposable script copy. Every
        # srun is intercepted; no provenance, oracle, or analysis code executes.
        text = (RUNNERS / "run_mni_yeo2011_analysis_job.sh").read_text()
        replacements = {
            "export RESULTS_DIR=/projects/p32903/Alex2/results/mni_yeo2011_nov17":
                f"export RESULTS_DIR={self.results}",
            "export ANALYSIS_NAME=mni_yeo2011_roi_gmwm_support_slurm":
                "export ANALYSIS_NAME=fresh_debug_run",
            "export YEO_SCRIPT_ROOT=/projects/p32903/Alex2/ect-workflow/cli/yeo2011":
                f"export YEO_SCRIPT_ROOT={self.scripts}",
            "export YEO_CONDA_SH=/home/vum3263/software/miniconda3/etc/profile.d/conda.sh":
                f"export YEO_CONDA_SH={self.conda}",
            "export YEO_VALIDATE_PYTHON=/home/vum3263/software/miniconda3/envs/simnibs_env/bin/python":
                f"export YEO_VALIDATE_PYTHON={self.validator}",
        }
        for before, after in replacements.items():
            self.assertIn(before, text)
            text = text.replace(before, after, 1)
        (self.scripts / "run_mni_yeo2011_analysis_job.sh").write_text(text)
        archived = self.results / "mni_yeo2011_roi_gmwm_support/evaluation"
        archived.mkdir(parents=True)
        for name in ["independent_voxel_oracle.py", "correlation_audit.py"]:
            (archived / name).write_text("# Synthetic audit fixture: never executed.\n")
        result, records = self.run_launcher("run_mni_yeo2011_analysis_job.sh", "--debug")
        self.assertEqual(result.returncode, 0, result.stderr)
        preparation = [record for record in records if any(
            argument.endswith("mni_yeo2011_prep_data.py") for argument in record["args"]
        )]
        self.assertEqual(len(preparation), 1)
        self.assertEqual(preparation[0]["args"].count("--debug"), 1)
        self.assertTrue(all(record["debug"] == "1" for record in records))
        self.assertFalse(any(record["tool"] == "sbatch" for record in records))


if __name__ == "__main__":
    unittest.main()
