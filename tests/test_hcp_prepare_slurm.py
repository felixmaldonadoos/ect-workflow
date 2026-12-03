"""Validate HCP preparation submission and workers without real Slurm jobs."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest


HCP = Path(__file__).resolve().parents[1] / "cli/postprocessing/hcp"
WORKER = HCP / "prepare_inputs.slurm"
SUBMITTER = HCP / "submit_prepare_inputs.sh"
BASH = shutil.which("bash") or "/bin/bash"
THREAD_VARIABLES = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
)


class HcpSlurmFixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="hcp worker, ")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cwd = self.root / "unrelated caller directory"
        self.cwd.mkdir()
        self.script_dir = self.root / "worker sources, with spaces"
        self.script_dir.mkdir()
        self.prepare = self.script_dir / "prepare_inputs.py"
        self.prepare.write_text("# The interpreter stub records this path without executing it.\n")
        self.query = self.cwd / "query, with spaces.csv"
        self.query.write_text("inventory fixture\n")
        self.datasets = self.cwd / "dataset root, with spaces"
        self.datasets.mkdir()
        self.inputs = self.root / "prepared output" / "inputs quoted, with spaces.txt"
        self.logs = self.root / "logs, with spaces" / "prepare_inputs"
        self.capture = self.root / "events.jsonl"
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.python = self.bin / "python override, selected"
        self.write_interpreter(self.python)
        self.conda_bin = self.root / "fake conda environment" / "bin"
        self.conda_bin.mkdir(parents=True)
        self.conda_python = self.conda_bin / "python"
        self.write_interpreter(self.conda_python)
        srun = self.bin / "srun"
        srun.write_text(f"#!{sys.executable}\n" + textwrap.dedent("""\
            import json
            import os
            from pathlib import Path
            import sys

            with Path(os.environ['HCP_WORKER_CAPTURE']).open('a') as stream:
                stream.write(json.dumps({
                    'event': 'srun', 'args': sys.argv[1:], 'cwd': os.getcwd(),
                }) + '\\n')
            os.execvp(sys.argv[1], sys.argv[1:])
            """))
        srun.chmod(0o755)
        sbatch = self.bin / "sbatch"
        sbatch.write_text(f"#!{sys.executable}\n" + textwrap.dedent("""\
            import json
            import os
            from pathlib import Path
            import sys

            options = dict(arg[2:].split('=', 1) for arg in sys.argv[1:-1])
            assert options['export'] == 'ALL'
            assert Path(options['output']).parent.is_dir(), 'log directory must exist before sbatch'
            assert Path(options['error']).parent.is_dir()
            assert Path(os.environ['HCP_INPUTS_PATH']).parent.is_dir(), 'output parent must exist before sbatch'
            with Path(os.environ['HCP_WORKER_CAPTURE']).open('a') as stream:
                stream.write(json.dumps({
                    'event': 'sbatch', 'args': sys.argv[1:], 'cwd': os.getcwd(),
                    'environment': {name: os.environ.get(name) for name in (
                        'HCP_SCRIPT_DIR', 'HCP_QUERY_PATH', 'HCP_DATASETS_ROOT', 'HCP_INPUTS_PATH',
                    )},
                    'conda_sourced': os.environ.get('HCP_CONDA_SOURCED'),
                }) + '\\n')
            sys.exit(int(os.environ.get('HCP_SBATCH_EXIT', '0')))
            """))
        sbatch.chmod(0o755)
        self.conda_init = self.root / "conda init, with spaces.sh"
        self.conda_init.write_text(
            'HCP_SOURCE_UNSET_CHECK="$HCP_UNSET_DURING_SOURCE"\n'
            'export HCP_CONDA_SOURCED=1\n'
            'conda() {\n'
            '    HCP_ACTIVATION_UNSET_CHECK="$HCP_UNSET_DURING_ACTIVATION"\n'
            '    [[ "$1" == activate ]] || return 42\n'
            '    export HCP_ACTIVATED_ENV="$2"\n'
            f'    export PATH={shlex.quote(str(self.conda_bin))}:"$PATH"\n'
            '}\n'
        )
        self.environment = dict(
            os.environ,
            SIMNIBS_PYTHON=str(self.python),
            HCP_SCRIPT_DIR=str(self.script_dir),
            HCP_QUERY_PATH=str(self.query),
            HCP_DATASETS_ROOT=str(self.datasets),
            HCP_INPUTS_PATH=str(self.inputs),
            HCP_LOG_DIR=str(self.logs),
            HCP_WORKER_CAPTURE=str(self.capture),
            PATH=str(self.bin) + os.pathsep + os.environ["PATH"],
            SLURM_JOB_ID="81234",
            SLURM_CPUS_PER_TASK="",
            SIMNIBS_CONDA_ENV="",
            PYTHONDONTWRITEBYTECODE="",
        )
        for name in (*THREAD_VARIABLES, "HCP_UNSET_DURING_SOURCE", "HCP_UNSET_DURING_ACTIVATION",
                     "HCP_CONDA_SOURCED", "HCP_ACTIVATED_ENV", "HCP_WORKER_EXIT", "HCP_SBATCH_EXIT"):
            self.environment.pop(name, None)

    def write_interpreter(self, path):
        path.write_text(f"#!{sys.executable}\n" + textwrap.dedent("""\
            import json
            import os
            from pathlib import Path
            import sys

            with Path(os.environ['HCP_WORKER_CAPTURE']).open('a') as stream:
                stream.write(json.dumps({
                    'event': 'python', 'interpreter': str(Path(__file__).resolve()),
                    'args': sys.argv[1:], 'cwd': os.getcwd(),
                    'threads': {name: os.environ.get(name) for name in (
                        'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                        'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
                    )},
                    'no_bytecode': os.environ.get('PYTHONDONTWRITEBYTECODE'),
                    'conda_sourced': os.environ.get('HCP_CONDA_SOURCED'),
                    'conda_env': os.environ.get('HCP_ACTIVATED_ENV'),
                }) + '\\n')
            sys.exit(int(os.environ.get('HCP_WORKER_EXIT', '0')))
            """))
        path.chmod(0o755)

    def run_worker(self, *arguments, script=None, **environment):
        return subprocess.run(
            [BASH, str(script or WORKER), *arguments], cwd=self.cwd,
            env=dict(self.environment, **environment), capture_output=True, text=True,
        )

    def run_submitter(self, *arguments, **environment):
        return subprocess.run(
            [BASH, str(SUBMITTER), *arguments], cwd=self.cwd,
            env=dict(self.environment, **environment), capture_output=True, text=True,
        )

    def events(self, kind=None):
        events = [json.loads(line) for line in self.capture.read_text().splitlines()] if self.capture.exists() else []
        return [event for event in events if kind is None or event["event"] == kind]

    def fixed_python_arguments(self):
        return ["-B", "-u", str(self.prepare), "--query-path", str(self.query),
                "--datasets-root", str(self.datasets), "--output", str(self.inputs)]


class TestHcpPreparationSlurmWorker(HcpSlurmFixture):
    def test_runs_fixed_preparation_options_from_quoted_environment_paths(self):
        self.inputs = self.root / "prepared output" / "output $UNEXPANDED `literal` $(literal).txt"
        result = self.run_worker(HCP_INPUTS_PATH=str(self.inputs))
        self.assertEqual(result.returncode, 0, result.stderr)
        srun = self.events("srun")
        python = self.events("python")
        self.assertEqual(len(srun), 1)
        self.assertEqual(len(python), 1)
        self.assertEqual(srun[0]["args"], [str(self.python), *self.fixed_python_arguments()])
        self.assertEqual(python[0]["args"], self.fixed_python_arguments())
        self.assertEqual(python[0]["interpreter"], str(self.python))
        self.assertEqual(srun[0]["cwd"], str(self.cwd))
        self.assertEqual(python[0]["cwd"], str(self.cwd))
        self.assertIn("81234", result.stdout + result.stderr)
        self.assertIn(str(self.python), result.stdout + result.stderr)
        self.assertEqual(self.events("sbatch"), [])

    def test_defaults_thread_limits_to_one_and_disables_bytecode(self):
        result = self.run_worker()
        self.assertEqual(result.returncode, 0, result.stderr)
        python = self.events("python")[0]
        self.assertEqual(python["threads"], dict.fromkeys(THREAD_VARIABLES, "1"))
        self.assertEqual(python["no_bytecode"], "1")
        self.assertIsNone(python["conda_sourced"])

    def test_uses_allocated_threads_and_propagates_interpreter_exit_status(self):
        result = self.run_worker(SLURM_CPUS_PER_TASK="6", HCP_WORKER_EXIT="23")
        self.assertEqual(result.returncode, 23, result.stderr)
        python = self.events("python")[0]
        self.assertEqual(python["threads"], dict.fromkeys(THREAD_VARIABLES, "6"))
        self.assertEqual(python["args"], self.fixed_python_arguments())

    def test_conda_initialization_and_default_environment_allow_unset_variables(self):
        result = self.run_worker(SIMNIBS_PYTHON="", CONDA_INIT_SCRIPT=str(self.conda_init))
        self.assertEqual(result.returncode, 0, result.stderr)
        python = self.events("python")[0]
        self.assertEqual(python["interpreter"], str(self.conda_python))
        self.assertEqual(python["conda_sourced"], "1")
        self.assertEqual(python["conda_env"], "simnibs_env")
        self.assertEqual(python["args"], self.fixed_python_arguments())

    def test_conda_environment_override_is_preserved_as_one_argument(self):
        environment_path = "/custom conda/env, with spaces"
        result = self.run_worker(
            SIMNIBS_PYTHON="", CONDA_INIT_SCRIPT=str(self.conda_init),
            SIMNIBS_CONDA_ENV=environment_path,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        python = self.events("python")[0]
        self.assertEqual(python["conda_env"], environment_path)
        self.assertEqual(python["interpreter"], str(self.conda_python))
        self.assertEqual(python["args"], self.fixed_python_arguments())

    def test_copied_slurm_spool_script_uses_exported_source_directory(self):
        spool = self.root / "slurm spool"
        spool.mkdir()
        copied = spool / "slurm_script"
        shutil.copyfile(WORKER, copied)
        result = self.run_worker(script=copied)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.events("python")[0]["args"], self.fixed_python_arguments())

    def test_worker_requires_each_exported_input_variable(self):
        for variable in ("HCP_SCRIPT_DIR", "HCP_QUERY_PATH", "HCP_DATASETS_ROOT", "HCP_INPUTS_PATH"):
            with self.subTest(variable=variable):
                result = self.run_worker(**{variable: ""})
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(variable, result.stderr)
                self.assertEqual(self.events(), [])

    def test_missing_conda_initialization_fails_before_srun(self):
        result = self.run_worker(
            SIMNIBS_PYTHON="", CONDA_INIT_SCRIPT=str(self.root / "missing conda.sh"),
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("conda", result.stderr.lower())
        self.assertEqual(self.events(), [])

    def test_missing_preparation_python_script_fails_before_srun(self):
        result = self.run_worker(HCP_SCRIPT_DIR=str(self.root / "missing source directory"))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("prepare_inputs.py", result.stderr)
        self.assertEqual(self.events(), [])

    def test_worker_rejects_command_line_arguments(self):
        result = self.run_worker("--limit", "1")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.events(), [])


class TestHcpPreparationSubmitter(HcpSlurmFixture):
    def assert_no_submission_or_output_directories(self):
        self.assertEqual(self.events(), [])
        self.assertFalse(self.logs.exists())
        self.assertFalse(self.inputs.parent.exists())

    def test_submits_only_slurm_worker_with_exported_absolute_paths(self):
        result = self.run_submitter(
            SIMNIBS_PYTHON="", CONDA_INIT_SCRIPT=str(self.root / "missing conda.sh"),
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        events = self.events()
        self.assertEqual(len(events), 1)
        submitted = events[0]
        self.assertEqual(submitted["event"], "sbatch")
        self.assertEqual(submitted["args"], [
            "--export=ALL", f"--chdir={HCP}",
            f"--output={self.logs}/prepare_inputs_%j.out",
            f"--error={self.logs}/prepare_inputs_%j.err", str(WORKER),
        ])
        self.assertEqual(submitted["environment"], {
            "HCP_SCRIPT_DIR": str(HCP), "HCP_QUERY_PATH": str(self.query),
            "HCP_DATASETS_ROOT": str(self.datasets), "HCP_INPUTS_PATH": str(self.inputs),
        })
        self.assertEqual(submitted["cwd"], str(self.cwd))
        self.assertIsNone(submitted["conda_sourced"])
        self.assertFalse(self.inputs.exists())
        self.assertTrue(self.logs.is_dir())
        self.assertTrue(self.inputs.parent.is_dir())

    def test_relative_overrides_are_resolved_from_submitters_cwd(self):
        query = Path("relative source, directory/query_hdf5.csv")
        datasets = Path("relative data, directory")
        inputs = Path("relative output, directory/inputs.txt")
        logs = Path("relative logs, directory/preparation")
        (self.cwd / query).parent.mkdir()
        (self.cwd / query).write_text("inventory\n")
        (self.cwd / datasets).mkdir()
        result = self.run_submitter(
            HCP_QUERY_PATH=str(query), HCP_DATASETS_ROOT=str(datasets),
            HCP_INPUTS_PATH=str(inputs), HCP_LOG_DIR=str(logs),
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        submitted = self.events("sbatch")[0]
        self.assertEqual(submitted["environment"], {
            "HCP_SCRIPT_DIR": str(HCP), "HCP_QUERY_PATH": str(self.cwd / query),
            "HCP_DATASETS_ROOT": str(self.cwd / datasets), "HCP_INPUTS_PATH": str(self.cwd / inputs),
        })
        self.assertIn(f"--output={self.cwd / logs}/prepare_inputs_%j.out", submitted["args"])
        self.assertTrue((self.cwd / inputs).parent.is_dir())
        self.assertTrue((self.cwd / logs).is_dir())
        self.assertEqual(self.events("python"), [])
        self.assertEqual(self.events("srun"), [])

    def test_invalid_query_or_dataset_fails_before_submission_and_directory_creation(self):
        for overrides in (
            {"HCP_QUERY_PATH": str(self.root / "missing query.csv")},
            {"HCP_DATASETS_ROOT": str(self.root / "missing dataset")},
        ):
            with self.subTest(overrides=overrides):
                result = self.run_submitter(**overrides)
                self.assertNotEqual(result.returncode, 0)
                self.assert_no_submission_or_output_directories()

    def test_submitter_rejects_arguments_before_creating_directories(self):
        result = self.run_submitter("--limit", "1")
        self.assertNotEqual(result.returncode, 0)
        self.assert_no_submission_or_output_directories()

    def test_missing_sbatch_fails_before_creating_directories(self):
        tools = self.root / "shell tools without Slurm"
        tools.mkdir()
        for name in ("dirname", "realpath", "mkdir", "readlink", "pwd", "basename"):
            executable = shutil.which(name)
            if executable:
                (tools / name).symlink_to(executable)
        result = self.run_submitter(PATH=str(tools))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("sbatch", result.stderr)
        self.assert_no_submission_or_output_directories()

    def test_submission_failure_exit_status_is_propagated(self):
        result = self.run_submitter(HCP_SBATCH_EXIT="31")
        self.assertEqual(result.returncode, 31, result.stderr)
        self.assertEqual(len(self.events("sbatch")), 1)
        self.assertEqual(self.events("python"), [])
        self.assertEqual(self.events("srun"), [])


if __name__ == "__main__":
    unittest.main()
