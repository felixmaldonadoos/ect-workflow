"""Nested-F orchestration never mixes experiments or submits extra fit jobs."""

import csv
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

import pytest

from test_full_analysis_runner import registry
from test_lmm_master_runner import launcher


ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "runners/analysis/full/main_fscore.sh"
REPORT = MAIN.with_name("fscore_run_report.sh")
FULL = "cgi_change ~ cgi_start + age + C(sex) + C(electrode_placement) + E * ef_sf"
NULLS = {
    "efield": "cgi_change ~ cgi_start + age + C(sex) + C(electrode_placement) + ef_sf",
    "dosage": "cgi_change ~ cgi_start + age + C(sex) + C(electrode_placement) + E",
    "electrode_placement": "cgi_change ~ cgi_start + age + C(sex) + E + ef_sf + E:ef_sf",
}
INTERACTION_NULL = "cgi_change ~ cgi_start + age + C(sex) + C(electrode_placement) + E + ef_sf"


@pytest.fixture
def controller(tmp_path):
    binary = tmp_path / "sbatch"
    binary.write_text(f"#!{sys.executable}\n" + '''\
import json, os, sys
from pathlib import Path
capture = Path(os.environ["CAPTURE_JOBS"])
position = len(capture.read_text().splitlines()) + 1 if capture.exists() else 1
keys = ("MISSING", "GLOBAL_FIELD_NORMALIZATION", "LINK_FUNCTIONS", "SEX_EFFECT", "RESULTS_ROOT",
        "MODEL_COMPARISON", "COMPARISON_BLOCK", "COMPARISON_AGE_VIEW", "FIXED_FORMULA",
        "FIXED_NULL_FORMULA", "INTERACTION_NULL_FORMULA", "RANDOM_FORMULA", "FORMULA")
with capture.open("a") as stream:
    print(json.dumps({"job_id": str(9000 + position), "args": sys.argv[1:],
                      "env": {key: os.getenv(key) for key in keys}}), file=stream)
if os.getenv("FAIL_CALL") == str(position):
    sys.exit("scheduler submission failed")
print(str(9000 + position) + ";local")
''')
    binary.chmod(0o755)
    env = {
        **os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "ECT_WORKFLOW_ROOT": str(ROOT),
        "STANDARD_MASTERS_TSV": registry(tmp_path / "regular inputs", ["mni_yeo2011", "hcp_parcel", "hcp_cortex"]),
        "BINNED_MASTERS_TSV": registry(tmp_path / "binned inputs", ["mni_yeo2011", "hcp_parcel", "hcp_cortex"]),
        "CABNP_MASTERS_TSV": registry(tmp_path / "cabnp inputs", ["cabnp_volume"]),
        "BINNED_CABNP_MASTERS_TSV": registry(tmp_path / "binned cabnp inputs", ["cabnp_volume"]),
        "FSCORE_RESULTS_ROOT": str(tmp_path / "F score results with spaces"),
        "CAPTURE_JOBS": str(tmp_path / "jobs.jsonl"),
        # An inherited incompatible formula must not contaminate this workflow.
        "FORMULA": "cgi_change ~ wrong", "RANDOM_FORMULA": "cgi_change ~ wrong",
    }
    for key in ("GLOBAL_FIELD_NORMALIZATION", "FAIL_CALL", "MODEL_MEM", "MODEL_NTASKS"):
        env.pop(key, None)

    def run(*args, **overrides):
        return subprocess.run(["bash", str(MAIN), *args], cwd=tmp_path,
                              env={**env, **overrides}, text=True, capture_output=True, timeout=30)

    def calls():
        capture = Path(env["CAPTURE_JOBS"])
        return [json.loads(line) for line in capture.read_text().splitlines()] if capture.exists() else []

    return run, calls, env


def test_preview_prints_four_literal_contrasts_and_creates_nothing(controller):
    run, calls, env = controller
    completed = run("--dry-run")
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert not calls() and not Path(env["FSCORE_RESULTS_ROOT"]).exists()
    assert FULL in completed.stdout and INTERACTION_NULL in completed.stdout
    assert all(formula in completed.stdout for formula in NULLS.values())
    submissions = [line for line in completed.stdout.splitlines() if " sbatch " in line]
    assert len(submissions) == 13
    assert sum("--dependency=afterok:" in line for line in submissions) == 1
    batches = [line for line in completed.stdout.splitlines() if line.startswith("Batch:")]
    assert len(batches) == 12
    assert sum("MISSING=error" in line for line in batches) == 6
    assert sum("MISSING=per-feature" in line for line in batches) == 6
    assert all("RESULTS_ROOT=" + env["FSCORE_RESULTS_ROOT"] + "/<new-run>/" in line for line in batches)
    assert "run_correlations.sh" not in completed.stdout
    assert "current_run_report.sh" not in completed.stdout


def test_controller_submits_exact_twelve_models_and_one_all_dependency_report(controller):
    run, calls, env = controller
    completed = run(PARTITION="test_partition", MODEL_TIME="04:00:00", MODEL_MEM="8G", MODEL_NTASKS="3",
                    REPORT_TIME="00:30:00", REPORT_MEM="17G")
    assert completed.returncode == 0, completed.stdout + completed.stderr
    jobs = calls()
    assert len(jobs) == 13
    models, report = jobs[:12], jobs[-1]
    expected = {(block, age, family) for block in NULLS for age in ("standard", "binned")
                for family in ("standard", "cabnp")}
    observed = set()
    for job in models:
        args, settings = job["args"], job["env"]
        assert args[-2] == str(ROOT / "runners/analysis/lmm_cgi_change_qoi/run_lmm.sh")
        block, age = settings["COMPARISON_BLOCK"], settings["COMPARISON_AGE_VIEW"]
        family = "cabnp" if "cabnp" in Path(args[-1]).parent.name else "standard"
        observed.add((block, age, family))
        assert settings["FIXED_FORMULA"] == FULL
        assert settings["FIXED_NULL_FORMULA"] == NULLS[block]
        assert settings["INTERACTION_NULL_FORMULA"] == (INTERACTION_NULL if block == "efield" else None)
        assert settings["SEX_EFFECT"] == "fixed" and settings["LINK_FUNCTIONS"] == "identity"
        assert settings["MODEL_COMPARISON"] == "partial_f"
        assert settings["GLOBAL_FIELD_NORMALIZATION"] == "both"
        assert settings["MISSING"] == ("per-feature" if family == "cabnp" else "error")
        assert settings["RANDOM_FORMULA"] is None and settings["FORMULA"] is None
        for option in ("--partition=test_partition", "--time=04:00:00", "--mem=8G", "--ntasks=3"):
            assert option in args
        parent = ("binned_" if age == "binned" else "") + ("cabnp_lmm" if family == "cabnp" else "lmm")
        if age == "standard" and family == "standard":
            parent = "standard_lmm"
        destination = Path(settings["RESULTS_ROOT"])
        assert destination.is_absolute() and destination.parts[-2:] == (block, parent)
        assert f"--job-name=fscore_{block}_{age}_{family}" in args
    assert observed == expected
    assert report["args"][-2] == str(REPORT)
    assert "--time=00:30:00" in report["args"] and "--mem=17G" in report["args"]
    dependency = next(arg for arg in report["args"] if arg.startswith("--dependency="))
    assert dependency == "--dependency=afterok:" + ":".join(job["job_id"] for job in models)
    run_dir = Path(report["args"][-1])
    with (run_dir / "experiments.tsv").open() as stream:
        experiments = list(csv.DictReader(stream, delimiter="\t"))
    assert len(experiments) == 12
    assert {(row["block"], row["age_view"], row["master_family"]) for row in experiments} == expected
    for row, job in zip(experiments, models, strict=True):
        assert row["results_root"] == job["env"]["RESULTS_ROOT"] and row["job_id"] == job["job_id"]
    with (run_dir / "jobs.tsv").open() as stream:
        receipts = list(csv.DictReader(stream, delimiter="\t"))
    assert len(receipts) == 13 and len({row["job"] for row in receipts}) == 13


@pytest.mark.parametrize("mode", ["as-is", "unknown"])
def test_controller_rejects_implicit_or_invalid_field_modes_before_submitting(controller, mode):
    run, calls, env = controller
    result = run(GLOBAL_FIELD_NORMALIZATION=mode)
    assert result.returncode != 0 and "raw, normalized, or both" in result.stderr
    assert not calls() and not Path(env["FSCORE_RESULTS_ROOT"]).exists()


def test_controller_validates_all_registries_before_first_submission(controller):
    run, calls, env = controller
    result = run(BINNED_CABNP_MASTERS_TSV=str(Path(env["BINNED_CABNP_MASTERS_TSV"]).with_name("absent.tsv")))
    assert result.returncode != 0 and not calls()
    result = run(CABNP_MASTERS_TSV=env["STANDARD_MASTERS_TSV"])
    assert result.returncode != 0 and "Duplicate analysis names" in result.stderr
    assert not calls() and not Path(env["FSCORE_RESULTS_ROOT"]).exists()


def test_controller_records_only_successful_submissions_and_never_submits_report_after_failure(controller):
    run, calls, env = controller
    result = run(FAIL_CALL="5")
    assert result.returncode != 0 and "scheduler submission failed" in result.stderr
    assert len(calls()) == 5
    run_dir, = Path(env["FSCORE_RESULTS_ROOT"]).iterdir()
    for name in ("jobs.tsv", "experiments.tsv"):
        with (run_dir / name).open() as stream:
            assert len(list(csv.DictReader(stream, delimiter="\t"))) == 4


def test_generic_runner_forwards_fscore_metadata_and_preserves_source_registry(launcher):
    environment = {**launcher.environment, "SEX_EFFECT": "fixed", "LINK_FUNCTIONS": "identity",
                   "MODEL_COMPARISON": "partial_f", "COMPARISON_BLOCK": "efield",
                   "COMPARISON_AGE_VIEW": "standard", "FIXED_FORMULA": FULL,
                   "FIXED_NULL_FORMULA": NULLS["efield"], "INTERACTION_NULL_FORMULA": INTERACTION_NULL,
                   "GLOBAL_FIELD_NORMALIZATION": "both"}
    completed = subprocess.run(["bash", str(ROOT / "runners/analysis/lmm_cgi_change_qoi/run_lmm.sh")],
                               cwd=launcher.root, env=environment, text=True, capture_output=True, timeout=60)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    calls = [json.loads(line) for line in launcher.capture.read_text().splitlines()]
    assert len(calls) == 6
    expected = {f"{name}_{normalization}_fscore_efield_standard" for name in launcher.masters
                for normalization in ("raw", "normalized")}
    assert {call["options"]["--analysis-name"] for call in calls} == expected
    for path in (launcher.capture, Path(environment["LMM_PREFLIGHT_CAPTURE"])):
        for call in map(json.loads, path.read_text().splitlines()):
            for key, value in (("--model-comparison", "partial_f"), ("--comparison-block", "efield"),
                               ("--comparison-age-view", "standard"), ("--interaction-null-formula", INTERACTION_NULL)):
                assert call["options"][key] == value
    batch = Path(calls[0]["results_dir"])
    assert (batch / "input_masters.tsv").read_bytes() == launcher.registry.read_bytes()
    with (batch / "analyses.tsv").open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    assert {row["analysis"] for row in rows} == expected
    assert all(row["comparison_block"] == "efield" and row["comparison_age_view"] == "standard" for row in rows)


@pytest.mark.parametrize("overrides", [
    {"MODEL_COMPARISON": "auto"}, {"SEX_EFFECT": "both"}, {"LINK_FUNCTIONS": "identity log"},
    {"COMPARISON_BLOCK": "unknown"}, {"COMPARISON_AGE_VIEW": "continuous"},
    {"COMPARISON_BLOCK": "dosage", "INTERACTION_NULL_FORMULA": INTERACTION_NULL},
])
def test_invalid_fscore_runner_combinations_fail_before_outputs(launcher, overrides):
    environment = {**launcher.environment, "MODEL_COMPARISON": "partial_f", "SEX_EFFECT": "fixed",
                   "LINK_FUNCTIONS": "identity", "COMPARISON_BLOCK": "efield", "COMPARISON_AGE_VIEW": "standard",
                   **overrides}
    result = subprocess.run(["bash", str(ROOT / "runners/analysis/lmm_cgi_change_qoi/run_lmm.sh")],
                            cwd=launcher.root, env=environment, text=True, capture_output=True, timeout=30)
    assert result.returncode != 0
    assert not launcher.capture.exists() and not Path(environment["RESULTS_ROOT"]).exists()


@pytest.mark.parametrize("script,command", [("cli/postprocessing/lmm.py", []), ("cli/hcp/lmm.py", ["prepare"])])
def test_both_cli_interfaces_parse_literal_fscore_arguments(script, command):
    spec = importlib.util.spec_from_file_location("fscore_cli_" + script.replace("/", "_"), ROOT / script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    args = module.parse_args([*command, "--master-path", "input.csv", "--analysis-name", "fscore",
                              "--sex-effect", "fixed", "--link-function", "identity",
                              "--formula", FULL, "--null-formula", NULLS["efield"],
                              "--model-comparison", "partial_f", "--comparison-block", "efield",
                              "--comparison-age-view", "standard", "--interaction-null-formula", INTERACTION_NULL])
    assert args.formula == FULL and args.null_formula == NULLS["efield"]
    assert args.model_comparison == "partial_f" and args.comparison_block == "efield"
    assert args.comparison_age_view == "standard" and args.interaction_null_formula == INTERACTION_NULL


def test_report_worker_uses_caller_paths_and_archives_report_directory(tmp_path):
    repo = tmp_path / "repository with spaces"
    script = repo / "cli/postprocessing/report_fscore.py"
    script.parent.mkdir(parents=True)
    script.write_text('''\
import json, sys
from pathlib import Path
assert sys.argv[1] == "--run-dir"
root = Path(sys.argv[2])
(root / "report_fscore").mkdir()
(root / "report_fscore/index.html").write_text("report")
(root / "report_fscore/manifest.json").write_text(json.dumps({"status": "complete"}))
(root / "report_fscore/f_tests.csv").write_text("comparison_block\\nefield\\n")
''')
    run_dir = tmp_path / "F score run"
    run_dir.mkdir()
    env = {**os.environ, "ECT_WORKFLOW_ROOT": str(repo), "SIMNIBS_PYTHON": sys.executable}
    result = subprocess.run(["bash", str(REPORT), str(run_dir)], cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    archive = run_dir / "report_fscore.tar.gz"
    with tarfile.open(archive) as stream:
        assert set(stream.getnames()) == {"report_fscore", "report_fscore/index.html",
                                         "report_fscore/manifest.json", "report_fscore/f_tests.csv"}
    assert not list(run_dir.glob(".report_fscore.*.tar.gz"))
    previous = archive.read_bytes()
    again = subprocess.run(["bash", str(REPORT), str(run_dir)], cwd=tmp_path, env=env,
                           capture_output=True, text=True, timeout=30)
    assert again.returncode != 0 and "already exists" in again.stderr
    assert archive.read_bytes() == previous


def test_report_failure_does_not_publish_archive(tmp_path):
    repo = tmp_path / "repo"
    script = repo / "cli/postprocessing/report_fscore.py"
    script.parent.mkdir(parents=True)
    script.write_text("raise SystemExit(3)\n")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    result = subprocess.run(["bash", str(REPORT), str(run_dir)], cwd=tmp_path,
                            env={**os.environ, "ECT_WORKFLOW_ROOT": str(repo), "SIMNIBS_PYTHON": sys.executable},
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 3 and not (run_dir / "report_fscore.tar.gz").exists()
