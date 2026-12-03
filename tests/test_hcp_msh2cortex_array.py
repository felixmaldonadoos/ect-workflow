"""Validate cortical-projection arrays without submitting real Slurm jobs."""

from __future__ import annotations

import csv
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
SUBMITTER = HCP / "submit_msh2cortex_array.sh"
WORKER = HCP / "msh2cortex_array.slurm"
VALIDATOR = HCP / "validate_msh2cortex_array.py"
BASH = shutil.which("bash") or "/bin/bash"
COLUMNS = ("full_file_path", "m2m_dir", "subject_dir")
THREAD_VARIABLES = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
)


class ArrayFixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="cortex array, ")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cwd = self.root / "unrelated caller directory"
        self.cwd.mkdir()
        self.query = self.root / "inventory, with spaces.csv"
        self.m2m = self.root / "arbitrary m2m, shared"
        self.m2m.mkdir()
        self.logs = self.root / "array logs, with spaces"
        self.capture = self.root / "events.jsonl"
        self.modules = self.root / "stub modules"
        self.modules.mkdir()
        (self.modules / "simnibs.py").write_text("raise RuntimeError('unexpected SimNIBS import')\n")
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.python = self.bin / "python override, selected"
        self.write_interpreter(self.python)
        self.conda_bin = self.root / "fake conda environment" / "bin"
        self.conda_bin.mkdir(parents=True)
        self.conda_python = self.conda_bin / "python"
        self.write_interpreter(self.conda_python)
        self.worker_sources = self.root / "worker source, directory"
        self.worker_sources.mkdir()
        (self.worker_sources / "msh2cortex_single.py").write_text("# Never executed by the interpreter stub.\n")
        self.write_srun()
        self.write_sbatch()
        self.conda_init = self.root / "conda init, with spaces.sh"
        self.conda_init.write_text(
            'HCP_SOURCE_TEST="$HCP_UNSET_DURING_SOURCE"\n'
            'export HCP_CONDA_SOURCED=1\n'
            'conda() {\n'
            '    HCP_ACTIVATION_TEST="$HCP_UNSET_DURING_ACTIVATION"\n'
            '    [[ "$1" == activate ]] || return 42\n'
            '    export HCP_ACTIVATED_ENV="$2"\n'
            f'    export PATH={shlex.quote(str(self.conda_bin))}:"$PATH"\n'
            '}\n'
        )
        self.environment = dict(
            os.environ,
            HCP_QUERY_PATH=str(self.query),
            HCP_SCRIPT_DIR=str(self.worker_sources),
            HCP_ARRAY_LOG_DIR=str(self.logs),
            HCP_VALIDATE_PYTHON=sys.executable,
            SIMNIBS_PYTHON=str(self.python),
            SIMNIBS_CONDA_ENV="",
            CONDA_INIT_SCRIPT=str(self.conda_init),
            HCP_ARRAY_CAPTURE=str(self.capture),
            PYTHONPATH=str(self.modules),
            PYTHONDONTWRITEBYTECODE="1",
            PATH=str(self.bin) + os.pathsep + os.environ["PATH"],
            SLURM_ARRAY_TASK_ID="7",
            SLURM_ARRAY_JOB_ID="81234",
            SLURM_JOB_ID="81235",
            SLURM_CPUS_PER_TASK="",
        )
        for name in (*THREAD_VARIABLES, "HCP_ARRAY_THROTTLE", "HCP_ARRAY_MAX_JOBS",
                     "HCP_UNSET_DURING_SOURCE", "HCP_UNSET_DURING_ACTIVATION",
                     "HCP_CONDA_SOURCED", "HCP_ACTIVATED_ENV", "HCP_ARRAY_WORKER_EXIT",
                     "HCP_ARRAY_SBATCH_EXIT"):
            self.environment.pop(name, None)
        self.make_jobs(1)

    def write_interpreter(self, path):
        path.write_text(f"#!{sys.executable}\n" + textwrap.dedent("""\
            import json
            import os
            from pathlib import Path
            import sys

            with Path(os.environ['HCP_ARRAY_CAPTURE']).open('a') as stream:
                stream.write(json.dumps({
                    'event': 'python', 'args': sys.argv[1:], 'cwd': os.getcwd(),
                    'interpreter': str(Path(__file__).resolve()),
                    'threads': {name: os.environ.get(name) for name in (
                        'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                        'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
                    )},
                    'no_bytecode': os.environ.get('PYTHONDONTWRITEBYTECODE'),
                    'conda_sourced': os.environ.get('HCP_CONDA_SOURCED'),
                    'conda_env': os.environ.get('HCP_ACTIVATED_ENV'),
                }) + '\\n')
            sys.exit(int(os.environ.get('HCP_ARRAY_WORKER_EXIT', '0')))
            """))
        path.chmod(0o755)

    def write_srun(self):
        path = self.bin / "srun"
        path.write_text(f"#!{sys.executable}\n" + textwrap.dedent("""\
            import json
            import os
            from pathlib import Path
            import sys

            with Path(os.environ['HCP_ARRAY_CAPTURE']).open('a') as stream:
                stream.write(json.dumps({'event': 'srun', 'args': sys.argv[1:]}) + '\\n')
            os.execvp(sys.argv[1], sys.argv[1:])
            """))
        path.chmod(0o755)

    def write_sbatch(self):
        path = self.bin / "sbatch"
        path.write_text(f"#!{sys.executable}\n" + textwrap.dedent("""\
            import json
            import os
            from pathlib import Path
            import sys

            options = dict(arg[2:].split('=', 1) for arg in sys.argv[1:-1])
            assert Path(options['output']).parent.is_dir(), 'logs must exist before sbatch'
            assert Path(options['error']).parent.is_dir()
            with Path(os.environ['HCP_ARRAY_CAPTURE']).open('a') as stream:
                stream.write(json.dumps({
                    'event': 'sbatch', 'args': sys.argv[1:], 'cwd': os.getcwd(),
                    'script_dir': os.environ.get('HCP_SCRIPT_DIR'),
                    'query': os.environ.get('HCP_QUERY_PATH'),
                    'conda_sourced': os.environ.get('HCP_CONDA_SOURCED'),
                }) + '\\n')
            sys.exit(int(os.environ.get('HCP_ARRAY_SBATCH_EXIT', '0')))
            """))
        path.chmod(0o755)

    def make_jobs(self, count, embedded_newline=False, relative=False):
        rows = []
        for index in range(1, count + 1):
            name = f"step {index}, result"
            if embedded_newline and index == 2:
                name += "\nwith a newline"
            directory = self.root / name
            directory.mkdir(exist_ok=True)
            source = directory / "tdcs_uq_gpc.hdf5"
            source.write_text("stub HDF5")
            rows.append({
                "full_file_path": str(source.relative_to(self.query.parent)) if relative else str(source),
                "m2m_dir": str(self.m2m.relative_to(self.query.parent)) if relative else str(self.m2m),
                "subject_dir": f"subject-{index}",
            })
        self.write_query(rows)
        return rows

    def write_query(self, rows, columns=COLUMNS):
        with self.query.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    def run_submitter(self, *arguments, **environment):
        return subprocess.run(
            [BASH, str(SUBMITTER), *arguments], cwd=self.cwd,
            env=dict(self.environment, **environment), capture_output=True, text=True,
        )

    def run_worker(self, *arguments, script=None, **environment):
        return subprocess.run(
            [BASH, str(script or WORKER), *arguments], cwd=self.cwd,
            env=dict(self.environment, **environment), capture_output=True, text=True,
        )

    def events(self, kind=None):
        events = [json.loads(line) for line in self.capture.read_text().splitlines()] if self.capture.exists() else []
        return [event for event in events if kind is None or event["event"] == kind]

    def assert_submission(self, expected_array):
        events = self.events()
        self.assertEqual(len(events), 1)
        submitted = events[0]
        self.assertEqual(submitted["event"], "sbatch")
        self.assertEqual(submitted["args"], [
            "--export=ALL", f"--chdir={HCP}", f"--array={expected_array}",
            f"--output={self.logs}/msh2cortex_%A_%a.out",
            f"--error={self.logs}/msh2cortex_%A_%a.err", str(WORKER),
        ])
        self.assertEqual(submitted["script_dir"], str(HCP))
        self.assertEqual(submitted["query"], str(self.query))
        self.assertIsNone(submitted["conda_sourced"])
        self.assertEqual(list(self.root.rglob("*.msh")), [])

    def assert_no_submission_or_logs(self):
        self.assertEqual(self.events(), [])
        self.assertFalse(self.logs.exists())
        self.assertEqual(list(self.root.rglob("*.msh")), [])

    def worker_arguments(self, task="7"):
        return ["-B", "-u", str(self.worker_sources / "msh2cortex_single.py"),
                "--query-path", str(self.query), "--row", task]


class TestMsh2cortexArraySubmitter(ArrayFixture):
    def test_default_array_selects_all_rows_and_caps_concurrency_at_100(self):
        self.make_jobs(120)
        result = self.run_submitter(SIMNIBS_PYTHON="", CONDA_INIT_SCRIPT=str(self.root / "missing conda.sh"))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_submission("1-120%100")

    def test_explicit_zero_maximum_selects_all_rows(self):
        self.make_jobs(120)
        result = self.run_submitter(HCP_ARRAY_MAX_JOBS="0")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_submission("1-120%100")

    def test_positive_maximum_still_caps_selected_rows(self):
        self.make_jobs(120)
        result = self.run_submitter(HCP_ARRAY_MAX_JOBS="100")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_submission("1-100%100")

    def test_debug_caps_jobs_and_concurrency_at_five(self):
        self.make_jobs(120)
        result = self.run_submitter("--debug")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_submission("1-5%5")

    def test_debug_caps_explicit_unlimited_maximum_at_five(self):
        self.make_jobs(120)
        result = self.run_submitter("--debug", HCP_ARRAY_MAX_JOBS="0")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_submission("1-5%5")

    def test_debug_preserves_smaller_custom_caps(self):
        self.make_jobs(8)
        result = self.run_submitter("--debug", HCP_ARRAY_MAX_JOBS="3", HCP_ARRAY_THROTTLE="2")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_submission("1-3%2")

    def test_small_csv_also_caps_effective_concurrency(self):
        self.make_jobs(2)
        result = self.run_submitter()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_submission("1-2%2")

    def test_csv_count_handles_bom_quoted_commas_newlines_and_relative_paths(self):
        self.make_jobs(3, embedded_newline=True, relative=True)
        relative_query = os.path.relpath(self.query, self.cwd)
        relative_logs = os.path.relpath(self.logs, self.cwd)
        result = self.run_submitter(HCP_QUERY_PATH=relative_query, HCP_ARRAY_LOG_DIR=relative_logs)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_submission("1-3%3")

    def test_dry_run_prints_array_without_submission_activation_or_writes(self):
        self.make_jobs(12)
        before = set(self.root.rglob("*"))
        result = self.run_submitter("--debug", "--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--array=1-5%5", result.stdout)
        self.assertIn("msh2cortex_array.slurm", result.stdout)
        self.assertEqual(set(self.root.rglob("*")), before)
        self.assert_no_submission_or_logs()

    def test_invalid_limits_fail_before_creating_logs_or_submitting(self):
        for variable, values in (
            ("HCP_ARRAY_THROTTLE", ("0", "-1", "not-an-integer")),
            ("HCP_ARRAY_MAX_JOBS", ("-1", "not-an-integer")),
        ):
            for value in values:
                with self.subTest(variable=variable, value=value):
                    result = self.run_submitter(**{variable: value})
                    self.assertNotEqual(result.returncode, 0)
                    self.assert_no_submission_or_logs()

    def test_empty_inventory_or_missing_columns_fail_without_submission(self):
        row = self.make_jobs(1)[0]
        for rows, columns in (([], COLUMNS), ([row], ("full_file_path",)), ([row], ("m2m_dir",))):
            with self.subTest(rows=rows, columns=columns):
                self.write_query(rows, columns=columns)
                result = self.run_submitter()
                self.assertNotEqual(result.returncode, 0)
                self.assert_no_submission_or_logs()

    def test_missing_paths_and_unsupported_types_fail_without_submission(self):
        original = self.make_jobs(1)[0]
        unsupported = self.root / "unsupported.txt"
        unsupported.write_text("unsupported input")
        changes = (
            {"full_file_path": str(self.root / "missing.hdf5")},
            {"m2m_dir": str(self.root / "missing m2m")},
            {"full_file_path": str(unsupported)},
        )
        for change in changes:
            with self.subTest(change=change):
                self.write_query([dict(original, **change)])
                result = self.run_submitter()
                self.assertNotEqual(result.returncode, 0)
                self.assert_no_submission_or_logs()

    def test_shared_result_parent_is_rejected_before_submission(self):
        first, second = self.make_jobs(2)
        colliding = Path(first["full_file_path"]).with_name("another_result.hdf5")
        colliding.write_text("stub HDF5")
        second["full_file_path"] = str(colliding)
        self.write_query([first, second])
        result = self.run_submitter()
        self.assertNotEqual(result.returncode, 0)
        self.assert_no_submission_or_logs()

    def test_validation_checks_selected_rows_without_rejecting_later_unselected_paths(self):
        first, second = self.make_jobs(2)
        second["full_file_path"] = str(self.root / "unselected missing.hdf5")
        self.write_query([first, second])
        result = self.run_submitter(HCP_ARRAY_MAX_JOBS="1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_submission("1-1%1")

    def test_unlimited_default_validates_rows_beyond_the_old_100_row_cap(self):
        rows = self.make_jobs(120)
        Path(rows[100]["full_file_path"]).unlink()
        result = self.run_submitter()
        self.assertNotEqual(result.returncode, 0)
        self.assert_no_submission_or_logs()

    def test_unrecognized_arguments_do_not_submit_or_create_logs(self):
        for arguments in (("--limit", "2"), ("unexpected-positional",)):
            with self.subTest(arguments=arguments):
                result = self.run_submitter(*arguments)
                self.assertNotEqual(result.returncode, 0)
                self.assert_no_submission_or_logs()

    def test_help_does_not_submit_or_create_logs(self):
        result = self.run_submitter("--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--debug", result.stdout)
        self.assertIn("--dry-run", result.stdout)
        self.assert_no_submission_or_logs()

    def test_sbatch_failure_exit_status_is_propagated(self):
        result = self.run_submitter(HCP_ARRAY_SBATCH_EXIT="31")
        self.assertEqual(result.returncode, 31, result.stderr)
        self.assert_submission("1-1%1")


class TestMsh2cortexArrayValidator(ArrayFixture):
    def test_default_zero_and_positive_limits_print_selected_counts_without_side_effects(self):
        self.make_jobs(120)
        before = set(self.root.rglob("*"))
        for arguments, expected in (
            ((), "120"), (("--max-jobs", "0"), "120"),
            (("--max-jobs", "100"), "100"), (("--max-jobs", "5"), "5"),
            (("--max-jobs", "200"), "120"),
        ):
            with self.subTest(arguments=arguments):
                result = subprocess.run(
                    [sys.executable, "-B", str(VALIDATOR), str(self.query), *arguments],
                    cwd=self.cwd, env=self.environment, capture_output=True, text=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip(), expected)
                self.assertEqual(set(self.root.rglob("*")), before)
                self.assert_no_submission_or_logs()

    def test_negative_and_noninteger_maximum_are_rejected(self):
        for value in ("-1", "not-an-integer"):
            with self.subTest(value=value):
                result = subprocess.run(
                    [sys.executable, "-B", str(VALIDATOR), str(self.query), "--max-jobs", value],
                    cwd=self.cwd, env=self.environment, capture_output=True, text=True,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assert_no_submission_or_logs()


class TestMsh2cortexArrayWorker(ArrayFixture):
    def test_worker_runs_exactly_one_row_selected_by_array_task_id(self):
        result = self.run_worker()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(self.events("srun")), 1)
        self.assertEqual(self.events("srun")[0]["args"], [str(self.python), *self.worker_arguments()])
        python = self.events("python")
        self.assertEqual(len(python), 1)
        self.assertEqual(python[0]["args"], self.worker_arguments())
        self.assertEqual(python[0]["cwd"], str(self.cwd))
        self.assertEqual(python[0]["threads"], dict.fromkeys(THREAD_VARIABLES, "1"))
        self.assertEqual(python[0]["no_bytecode"], "1")
        self.assertEqual(self.events("sbatch"), [])

    def test_worker_allocated_threads_and_interpreter_failure_propagate(self):
        result = self.run_worker(SLURM_CPUS_PER_TASK="6", HCP_ARRAY_WORKER_EXIT="23")
        self.assertEqual(result.returncode, 23, result.stderr)
        self.assertEqual(self.events("python")[0]["threads"], dict.fromkeys(THREAD_VARIABLES, "6"))

    def test_worker_conda_source_and_default_activation_allow_unset_variables(self):
        result = self.run_worker(SIMNIBS_PYTHON="")
        self.assertEqual(result.returncode, 0, result.stderr)
        python = self.events("python")[0]
        self.assertEqual(python["interpreter"], str(self.conda_python))
        self.assertEqual(python["conda_sourced"], "1")
        self.assertEqual(python["conda_env"], "simnibs_env")
        self.assertEqual(python["args"], self.worker_arguments())

    def test_worker_preserves_custom_conda_environment_argument(self):
        result = self.run_worker(SIMNIBS_PYTHON="", SIMNIBS_CONDA_ENV="/env with spaces, custom")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.events("python")[0]["conda_env"], "/env with spaces, custom")

    def test_copied_slurm_script_uses_exported_script_directory(self):
        spool = self.root / "slurm spool"
        spool.mkdir()
        copied = spool / "slurm_script"
        shutil.copyfile(WORKER, copied)
        result = self.run_worker(script=copied)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.events("python")[0]["args"], self.worker_arguments())

    def test_worker_requires_paths_and_positive_array_task_index(self):
        for variable, value in (
            ("HCP_SCRIPT_DIR", ""), ("HCP_QUERY_PATH", ""),
            ("SLURM_ARRAY_TASK_ID", ""), ("SLURM_ARRAY_TASK_ID", "0"),
            ("SLURM_ARRAY_TASK_ID", "-1"), ("SLURM_ARRAY_TASK_ID", "not-an-integer"),
        ):
            with self.subTest(variable=variable, value=value):
                result = self.run_worker(**{variable: value})
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(self.events(), [])

    def test_worker_rejects_arguments_and_missing_environment_files(self):
        cases = (
            (("--row", "2"), {}),
            ((), {"HCP_SCRIPT_DIR": str(self.root / "missing sources")}),
            ((), {"HCP_QUERY_PATH": str(self.root / "missing.csv")}),
            ((), {"SIMNIBS_PYTHON": "", "CONDA_INIT_SCRIPT": str(self.root / "missing conda.sh")}),
        )
        for arguments, environment in cases:
            with self.subTest(arguments=arguments, environment=environment):
                result = self.run_worker(*arguments, **environment)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(self.events(), [])

    def test_one_worker_runs_one_real_single_file_cli_with_stubbed_transformations(self):
        rows = self.make_jobs(3)
        (self.modules / "simnibs.py").write_text(textwrap.dedent("""\
            import json
            import os
            from pathlib import Path
            import sys

            def record(event):
                with Path(os.environ['HCP_ARRAY_CAPTURE']).open('a') as stream:
                    stream.write(json.dumps(event) + '\\n')

            class Mesh:
                def write(self, path):
                    Path(path).write_text('retained E fields')
                    record({'event': 'write', 'path': path})

            class Msh:
                @staticmethod
                def read_hdf5(path, key):
                    assert Path(sys.argv[0]).name == 'hdf5_to_msh.py'
                    assert sys.argv[1:] == [path]
                    assert key == 'mesh_roi'
                    record({'event': 'read', 'path': path})
                    return Mesh()
            """))
        executable = self.bin / "msh2cortex"
        executable.write_text(f"#!{sys.executable}\n" + textwrap.dedent("""\
            import json
            import os
            from pathlib import Path
            import sys

            assert len(sys.argv[1:]) == 8
            args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
            assert set(args) == {'-i', '-m', '-o', '-f'}
            assert Path(args['-i']).read_text() == 'retained E fields'
            with Path(os.environ['HCP_ARRAY_CAPTURE']).open('a') as stream:
                stream.write(json.dumps({'event': 'project', 'args': args}) + '\\n')
            for option in ('-o', '-f'):
                Path(args[option]).mkdir(exist_ok=True)
            """))
        executable.chmod(0o755)
        result = self.run_worker(
            HCP_SCRIPT_DIR=str(HCP), SIMNIBS_PYTHON=sys.executable, SLURM_ARRAY_TASK_ID="2",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([event["event"] for event in self.events()], ["srun", "read", "write", "project"])
        source = Path(rows[1]["full_file_path"])
        self.assertEqual(self.events("read")[0]["path"], str(source))
        self.assertEqual(self.events("project")[0]["args"], {
            "-i": str(source.with_suffix(".msh")), "-m": str(self.m2m),
            "-o": str(source.parent / "subject_overlays"),
            "-f": str(source.parent / "fsavg_overlays"),
        })
        self.assertFalse(Path(rows[0]["full_file_path"]).with_suffix(".msh").exists())
        self.assertFalse(Path(rows[2]["full_file_path"]).with_suffix(".msh").exists())
        self.assertEqual(self.events("sbatch"), [])


if __name__ == "__main__":
    unittest.main()
