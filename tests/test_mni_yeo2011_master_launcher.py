"""Verify the Yeo master launcher with temporary scheduler and interpreter stubs."""

import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import textwrap

import pytest


LAUNCHER = Path(__file__).resolve().parents[1] / "cli/postprocessing/mni_yeo2011/make_clinical_master.sh"


@pytest.fixture
def pipeline(tmp_path):
    source = tmp_path / "source with spaces" / "cli/postprocessing/mni_yeo2011"
    source.mkdir(parents=True)
    shutil.copy2(LAUNCHER, source / LAUNCHER.name)
    (source / "prep_clinical_table.py").write_text("# runner fixture\n")
    cwd = tmp_path / "caller directory"
    cwd.mkdir()
    paths = {}
    for name in ("query.csv", "clinical.xlsx", "atlas.nii.gz", "lut.txt", "scan map.json"):
        path = cwd / name
        path.write_text("fixture\n")
        paths[name] = path
    capture = tmp_path / "captured.json"
    binaries = cwd / "stub binaries"
    binaries.mkdir()
    interpreter = binaries / "stub python"
    interpreter.write_text(f"#!{sys.executable}\n" + textwrap.dedent("""\
        import json
        import os
        from pathlib import Path
        import sys
        Path(os.environ['YEO_TEST_CAPTURE']).write_text(json.dumps({
            'event': 'python', 'args': sys.argv[1:],
            'threads': {key: os.environ.get(key) for key in
                        ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')},
        }))
        sys.exit(int(os.environ.get('YEO_TEST_EXIT_CODE', '0')))
    """))
    interpreter.chmod(0o755)
    scheduler = binaries / "sbatch"
    scheduler.write_text(f"#!{sys.executable}\n" + textwrap.dedent("""\
        import json
        import os
        from pathlib import Path
        import sys
        Path(os.environ['YEO_TEST_CAPTURE']).write_text(json.dumps({
            'event': 'sbatch', 'args': sys.argv[1:],
            'settings': {key: value for key, value in os.environ.items()
                         if key.startswith('YEO_') or key in ('SIMNIBS_PYTHON', 'CONDA_INIT_SCRIPT')},
        }))
        print('Submitted batch job 4242')
    """))
    scheduler.chmod(0o755)
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith(('YEO_', 'SLURM_'))}
    environment.update(
        PATH=str(binaries) + os.pathsep + environment.get("PATH", ""),
        YEO_SCRIPT_DIR=str(source), YEO_QUERY_PATH="query.csv",
        YEO_CLINICAL_PATH="clinical.xlsx", YEO_ATLAS_PATH="atlas.nii.gz",
        YEO_LUT_PATH="lut.txt", YEO_SUBJECT_SCAN_MAP="scan map.json",
        YEO_RESULTS_ROOT="new results", YEO_MASTER_LOG_DIR="new logs",
        SIMNIBS_PYTHON="stub binaries/stub python", YEO_TEST_CAPTURE=str(capture),
    )
    return {"cwd": cwd, "source": source, "environment": environment,
            "capture": capture, "paths": paths, "interpreter": interpreter}


def invoke(pipeline, *arguments, overrides=None, launcher=LAUNCHER):
    return subprocess.run(
        ["bash", str(launcher), *arguments], cwd=pipeline["cwd"],
        env={**pipeline["environment"], **(overrides or {})},
        capture_output=True, text=True, timeout=60,
    )


def saved(pipeline):
    return json.loads(pipeline["capture"].read_text())


def test_default_submits_once_with_absolute_inputs_and_no_science(pipeline):
    completed = invoke(pipeline)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    event = saved(pipeline)
    assert event["event"] == "sbatch"
    assert event["args"][-2:] == [str(pipeline["source"] / LAUNCHER.name), "--local"]
    assert "--job-name=yeo2011_master" in event["args"]
    assert "--cpus-per-task=1" in event["args"]
    assert "--account=p32903" in event["args"]
    assert "--partition=short" in event["args"]
    assert event["settings"]["YEO_SCRIPT_DIR"] == str(pipeline["source"])
    assert event["settings"]["YEO_QUERY_PATH"] == str(pipeline["paths"]["query.csv"])
    assert event["settings"]["SIMNIBS_PYTHON"] == str(pipeline["interpreter"])
    assert event["settings"]["YEO_RESULTS_ROOT"] == str(pipeline["cwd"] / "new results")
    assert event["settings"]["YEO_STEPS"] == ""
    assert event["settings"]["YEO_EXCLUDE_SUBJECTS"] == ""
    assert (pipeline["cwd"] / "new logs").is_dir()
    assert not (pipeline["cwd"] / "new results").exists()


def test_local_forwards_feature_settings_and_selections_with_spaces(pipeline):
    completed = invoke(pipeline, "--local", overrides={
        "YEO_FIELD_NAME": "magnE_max", "YEO_STEPS": "step_0 step_9",
        "YEO_EXCLUDE_SUBJECTS": "subj-cat-010-001 subj-cat-002-001",
        "YEO_NORMALIZATION_COLUMN": "course divisor",
    })
    assert completed.returncode == 0, completed.stdout + completed.stderr
    event = saved(pipeline)
    assert event["event"] == "python"
    assert event["args"][:3] == ["-B", "-u", str(pipeline["source"] / "prep_clinical_table.py")]
    args = event["args"][3:]
    assert args[args.index("--query-path") + 1] == str(pipeline["paths"]["query.csv"])
    assert args[args.index("--clinical-path") + 1] == str(pipeline["paths"]["clinical.xlsx"])
    assert args[args.index("--subject-scan-map") + 1] == str(pipeline["paths"]["scan map.json"])
    assert args[args.index("--field-name") + 1] == "magnE_max"
    assert args[args.index("--normalization-column") + 1] == "course divisor"
    assert args[args.index("--steps") + 1:args.index("--steps") + 3] == ["step_0", "step_9"]
    assert args.count("--exclude-subject") == 2
    assert set(event["threads"].values()) == {"1"}


def test_empty_optional_settings_are_omitted_and_errors_propagate(pipeline):
    completed = invoke(pipeline, "--local", overrides={
        "YEO_SUBJECT_SCAN_MAP": "", "YEO_TEST_EXIT_CODE": "23",
    })
    assert completed.returncode == 23
    args = saved(pipeline)["args"]
    for option in ("--subject-scan-map", "--steps", "--exclude-subject", "--normalization-column"):
        assert option not in args


def test_dry_run_prints_quoted_commands_without_writes_or_input_checks(pipeline):
    completed = invoke(pipeline, "--dry-run", overrides={"YEO_QUERY_PATH": "not yet created.csv"})
    assert completed.returncode == 0, completed.stdout + completed.stderr
    line = next(line for line in completed.stdout.splitlines() if "prep_clinical_table.py" in line)
    args = shlex.split(line)
    assert args[args.index("--query-path") + 1] == str(pipeline["cwd"] / "not yet created.csv")
    assert "sbatch" in completed.stdout
    assert not pipeline["capture"].exists()
    assert not (pipeline["cwd"] / "new logs").exists()
    assert not (pipeline["cwd"] / "new results").exists()


def test_worker_uses_original_script_directory_from_spool(pipeline, tmp_path):
    spool = tmp_path / "spooled_job"
    shutil.copy2(LAUNCHER, spool)
    completed = invoke(pipeline, overrides={"SLURM_JOB_ID": "4242", "SLURM_CPUS_PER_TASK": "2"}, launcher=spool)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    event = saved(pipeline)
    assert event["event"] == "python"
    assert event["args"][2] == str(pipeline["source"] / "prep_clinical_table.py")


@pytest.mark.parametrize("overrides, arguments", [
    ({"YEO_QUERY_PATH": "missing.csv"}, ()),
    ({"YEO_SUBJECT_SCAN_MAP": "missing.json"}, ()),
    ({"YEO_FIELD_NAME": "../field"}, ("--dry-run",)),
    ({"YEO_CPUS": "0"}, ()),
    ({"YEO_CPUS": "3", "SLURM_CPUS_PER_TASK": "2"}, ()),
    ({"YEO_MASTER_MEM": "bad-memory"}, ()),
    ({"YEO_MASTER_TIME": "bad-time"}, ()),
    ({"YEO_STEPS": "step_bad"}, ()),
    ({"YEO_NORMALIZATION_COLUMN": "  "}, ()),
    ({}, ("--unknown",)),
])
def test_invalid_settings_fail_before_scheduler_or_output(pipeline, overrides, arguments):
    completed = invoke(pipeline, *arguments, overrides=overrides)
    assert completed.returncode != 0
    assert not pipeline["capture"].exists()
    assert not (pipeline["cwd"] / "new logs").exists()
    assert not (pipeline["cwd"] / "new results").exists()


def test_help_needs_no_inputs_or_interpreter(pipeline):
    completed = invoke(pipeline, "--help", overrides={"YEO_SCRIPT_DIR": "/missing"})
    assert completed.returncode == 0, completed.stderr
    assert "YEO_QUERY_PATH" in completed.stdout
    assert "--dry-run" in completed.stdout
    assert not pipeline["capture"].exists()
