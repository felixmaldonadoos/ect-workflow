"""Generic correlation launch and Slurm forwarding without actual job submission."""

import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import textwrap

import pytest


LAUNCHER = Path(__file__).resolve().parents[1] / "cli/postprocessing/run_correlations.sh"


@pytest.fixture
def pipeline(tmp_path):
    source = tmp_path / "source with spaces" / "cli/postprocessing"
    source.mkdir(parents=True)
    shutil.copy2(LAUNCHER, source / LAUNCHER.name)
    (source / "correlations.py").write_text("# runner fixture\n")
    cwd = tmp_path / "caller directory"
    cwd.mkdir()
    (cwd / "input directory").mkdir()
    master = cwd / "input directory/master.csv"
    master.write_text("person_id,series_num,cgi_change,feature\na,1,2,3\n")
    binaries = cwd / "stub binaries"
    binaries.mkdir()
    capture = tmp_path / "event.json"
    interpreter = binaries / "stub python"
    interpreter.write_text(f"#!{sys.executable}\n" + textwrap.dedent("""\
        import json
        import os
        from pathlib import Path
        import sys
        Path(os.environ['CORRELATIONS_TEST_CAPTURE']).write_text(json.dumps({
            'event': 'python', 'args': sys.argv[1:], 'cwd': os.getcwd(),
            'threads': {name: os.environ.get(name) for name in
                        ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')},
        }))
        sys.exit(int(os.environ.get('CORRELATIONS_TEST_EXIT', '0')))
    """))
    interpreter.chmod(0o755)
    scheduler = binaries / "sbatch"
    scheduler.write_text(f"#!{sys.executable}\n" + textwrap.dedent("""\
        import json
        import os
        from pathlib import Path
        import sys
        Path(os.environ['CORRELATIONS_TEST_CAPTURE']).write_text(json.dumps({
            'event': 'sbatch', 'args': sys.argv[1:],
            'environment': {name: value for name, value in os.environ.items()
                            if name.startswith('CORRELATIONS_') or name in
                            ('SIMNIBS_PYTHON', 'CONDA_INIT_SCRIPT')},
        }))
        print('Submitted batch job 4242')
    """))
    scheduler.chmod(0o755)
    environment = {name: value for name, value in os.environ.items()
                   if not name.startswith(('CORRELATIONS_', 'SLURM_'))}
    environment.update(
        CORRELATIONS_SCRIPT_DIR=str(source),
        CORRELATIONS_TEST_CAPTURE=str(capture),
        SIMNIBS_PYTHON="stub binaries/stub python",
        PATH=str(binaries) + os.pathsep + environment.get("PATH", ""),
    )
    return dict(cwd=cwd, source=source, capture=capture, environment=environment,
                master=master, interpreter=interpreter)


def invoke(pipeline, *args, overrides=None, launcher=LAUNCHER):
    return subprocess.run(["bash", str(launcher), *args], cwd=pipeline["cwd"],
                          env={**pipeline["environment"], **(overrides or {})},
                          capture_output=True, text=True, timeout=60)


def event(pipeline):
    return json.loads(pipeline["capture"].read_text())


def test_default_submits_once_and_preserves_caller_relative_paths(pipeline):
    args = ["--master-path", "input directory/master.csv", "--feature-metadata", "labels.csv",
            "--output-dir", "new results", "--n-permutations", "999", "--values", "both"]
    completed = invoke(pipeline, *args)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    saved = event(pipeline)
    assert saved["event"] == "sbatch"
    assert f"--chdir={pipeline['cwd']}" in saved["args"]
    assert saved["args"][-len(args)-2:] == [str(pipeline["source"] / LAUNCHER.name), "--local", *args]
    assert "--account=p32903" in saved["args"]
    assert "--partition=short" in saved["args"]
    assert "--cpus-per-task=1" in saved["args"]
    assert saved["environment"]["CORRELATIONS_SCRIPT_DIR"] == str(pipeline["source"])
    assert saved["environment"]["SIMNIBS_PYTHON"] == str(pipeline["interpreter"])
    assert (pipeline["master"].parent / "logs/correlations").is_dir()
    assert not (pipeline["cwd"] / "new results").exists()


def test_local_passes_opaque_feature_names_and_all_numerical_options(pipeline):
    args = ["--master-path", "input directory/master.csv", "--outcome", "a clinical score",
            "--features", "no hemisphere feature", "another_roi", "--group-columns", "atlas", "model",
            "--sample-columns", "participant", "visit", "--missing", "drop", "--seed", "17",
            "--batch-size", "5", "--all-datasets", "--skip-permutations"]
    completed = invoke(pipeline, "--local", *args)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    saved = event(pipeline)
    assert saved["event"] == "python"
    assert saved["args"] == ["-B", "-u", str(pipeline["source"] / "correlations.py"), *args]
    assert saved["cwd"] == str(pipeline["cwd"])
    assert set(saved["threads"].values()) == {"1"}
    assert not (pipeline["master"].parent / "logs").exists()


def test_local_forwards_explicit_separate_datasets_override(pipeline):
    args = ["--master-path", "input directory/master.csv", "--separate-datasets"]
    completed = invoke(pipeline, "--local", *args)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert event(pipeline)["args"] == ["-B", "-u", str(pipeline["source"] / "correlations.py"), *args]


@pytest.mark.parametrize("local", [False, True])
def test_dry_run_does_not_read_master_create_logs_or_execute(pipeline, local):
    before = set(pipeline["cwd"].iterdir())
    args = ["--master-path", "missing directory/missing master.csv", "--dry-run",
            "--feature-prefix", "opaque prefix_"]
    if local:
        args += ["--local"]
    completed = invoke(pipeline, *args)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert ("Submission:" in completed.stdout) is not local
    assert "Correlate prepared master:" in completed.stdout
    command = shlex.split(completed.stdout.split("Correlate prepared master:\n", 1)[1].strip())
    assert "--dry-run" not in command
    assert "--local" not in command
    assert command[-2:] == ["--feature-prefix", "opaque prefix_"]
    assert not pipeline["capture"].exists()
    assert not (pipeline["cwd"] / "missing directory").exists()
    assert set(pipeline["cwd"].iterdir()) == before


def test_help_needs_no_master_or_interpreter(pipeline):
    completed = invoke(pipeline, "--help", overrides={"SIMNIBS_PYTHON": "/missing/python"})
    assert completed.returncode == 0
    assert "--master-path" in completed.stdout
    assert "--n-permutations" in completed.stdout
    assert not pipeline["capture"].exists()


@pytest.mark.parametrize("args", [[], ["--master-path"], ["--master-path", "--values", "raw"],
                                 ["--master-path="], ["--master-path", "missing.csv"]])
def test_invalid_master_does_not_submit_or_create_logs(pipeline, args):
    completed = invoke(pipeline, *args)
    assert completed.returncode == 2
    assert "master" in completed.stderr.lower()
    assert not pipeline["capture"].exists()
    assert not (pipeline["master"].parent / "logs").exists()


def test_spool_copy_uses_source_override_without_resubmitting(pipeline, tmp_path):
    spool = tmp_path / "slurm spool"
    spool.mkdir()
    copied = spool / "slurm_script"
    shutil.copy2(LAUNCHER, copied)
    completed = invoke(pipeline, "--master-path=input directory/master.csv", "--values", "scaled",
                       launcher=copied, overrides={"SLURM_JOB_ID": "4242", "SLURM_CPUS_PER_TASK": "2"})
    assert completed.returncode == 0, completed.stdout + completed.stderr
    saved = event(pipeline)
    assert saved["event"] == "python"
    assert saved["args"][2] == str(pipeline["source"] / "correlations.py")
    assert saved["args"][-3:] == ["--master-path=input directory/master.csv", "--values", "scaled"]


def test_resource_overrides_and_relative_conda_path_are_exported(pipeline):
    overrides = dict(CORRELATIONS_LOG_DIR="other logs", CORRELATIONS_CPUS="3",
                     CORRELATIONS_MEM="8G", CORRELATIONS_TIME="01:00:00",
                     CORRELATIONS_JOB_NAME="custom_spearman", CONDA_INIT_SCRIPT="conda init.sh")
    completed = invoke(pipeline, "--master-path", str(pipeline["master"]), overrides=overrides)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    saved = event(pipeline)
    for value in ("--cpus-per-task=3", "--mem=8G", "--time=01:00:00", "--job-name=custom_spearman"):
        assert value in saved["args"]
    assert saved["environment"]["CONDA_INIT_SCRIPT"] == str(pipeline["cwd"] / "conda init.sh")
    assert (pipeline["cwd"] / "other logs").is_dir()


@pytest.mark.parametrize("overrides", [dict(CORRELATIONS_CPUS="0"), dict(CORRELATIONS_MEM="-1"),
                                        dict(CORRELATIONS_TIME="invalid"),
                                        dict(CORRELATIONS_CPUS="3", SLURM_CPUS_PER_TASK="2")])
def test_invalid_resources_do_not_start_jobs(pipeline, overrides):
    completed = invoke(pipeline, "--master-path", str(pipeline["master"]), overrides=overrides)
    assert completed.returncode == 2
    assert not pipeline["capture"].exists()


def test_local_propagates_worker_failure(pipeline):
    completed = invoke(pipeline, "--local", "--master-path", str(pipeline["master"]),
                       overrides={"CORRELATIONS_TEST_EXIT": "17"})
    assert completed.returncode == 17
