"""Exercise the full launcher with local input registries and an isolated scheduler."""

import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "runners/analysis/full/main.sh"


def registry(root, atlases):
    root.mkdir()
    path = root / "masters.tsv"
    with path.open("w", newline="") as output:
        writer = csv.writer(output, delimiter="\t")
        writer.writerow(["atlas", "roi_statistic", "master_path"])
        for atlas in atlases:
            for stat in ("mean", "trimmean_5", "percentile_95"):
                master = root / f"{atlas}_{stat}.csv"
                with master.open("w", newline="") as stream:
                    rows = csv.writer(stream)
                    rows.writerow(["roi_statistic", "field_name", "normalization_method", "normalization_column",
                                   "magnE_mean_brain_mean", "magnE_mean_lh.V1", "magnE_mean_scaled_lh.V1"])
                    rows.writerow([stat, "magnE_mean", "none", "", 40, 20, 100])
                writer.writerow([atlas, stat, master])
    return str(path)


@pytest.fixture
def launch(tmp_path):
    binary = tmp_path / "sbatch"
    binary.write_text(f"#!{sys.executable}\n" + '''\
import json, os, sys
from pathlib import Path
records = Path(os.environ["CAPTURE_JOBS"])
position = len(records.read_text().splitlines()) + 1 if records.exists() else 1
job = str(2000 + position)
settings = ("MISSING", "GLOBAL_FIELD_NORMALIZATION", "LINK_FUNCTIONS", "SEX_EFFECT", "VALUES", "RESULTS_ROOT")
with records.open("a") as f:
    print(json.dumps(dict(job=job, args=sys.argv[1:], env={k: os.getenv(k) for k in settings})), file=f)
if os.getenv("FAIL_CALL") == str(position):
    sys.exit("submit failed in scheduler")
print(job + ";local")
''')
    binary.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "ECT_WORKFLOW_ROOT": str(ROOT),
           "STANDARD_MASTERS_TSV": registry(tmp_path / "regular inputs", ["mni_yeo2011", "hcp_parcel", "hcp_cortex"]),
           "BINNED_MASTERS_TSV": registry(tmp_path / "binned inputs", ["mni_yeo2011", "hcp_parcel", "hcp_cortex"]),
           "CABNP_MASTERS_TSV": registry(tmp_path / "cabnp inputs", ["cabnp_volume"]),
           "BINNED_CABNP_MASTERS_TSV": registry(tmp_path / "binned cabnp inputs", ["cabnp_volume"]),
           "FULL_RESULTS_ROOT": str(tmp_path / "results with spaces"), "CAPTURE_JOBS": str(tmp_path / "jobs.jsonl")}
    env.pop("GLOBAL_FIELD_NORMALIZATION", None)
    env.pop("FAIL_CALL", None)

    def run(*args, **overrides):
        return subprocess.run(["bash", str(MAIN), *args], cwd=tmp_path, env={**env, **overrides},
                              text=True, capture_output=True, timeout=30)

    def jobs():
        capture = Path(env["CAPTURE_JOBS"])
        return [json.loads(s) for s in capture.read_text().splitlines()] if capture.exists() else []

    return run, jobs, env


def test_preview_and_missing_registry_submit_nothing(launch):
    run, jobs, env = launch
    result = run("--dry-run")
    assert result.returncode == 0, result.stdout + result.stderr
    assert not jobs() and not Path(env["FULL_RESULTS_ROOT"]).exists()
    for cabnp, hcp in (("CABNP_MASTERS_TSV", "STANDARD_MASTERS_TSV"),
                      ("BINNED_CABNP_MASTERS_TSV", "BINNED_MASTERS_TSV")):
        result = run(**{cabnp: str(Path(env[cabnp]).with_name("absent.tsv"))})
        assert result.returncode != 0
        assert not jobs()
        result = run(**{cabnp: env[hcp]})
        assert result.returncode != 0 and "Duplicate analysis names" in result.stderr
        assert not jobs()


@pytest.mark.parametrize("registry_name", ["CABNP_MASTERS_TSV", "BINNED_CABNP_MASTERS_TSV"])
def test_older_cabnp_master_supports_raw_only(launch, registry_name):
    run, jobs, env = launch
    old_master = Path(env[registry_name]).with_name("cabnp_volume_mean.csv")
    old_master.write_text("roi_statistic,field_name\nmean,magnE_mean\n")
    result = run("--dry-run")
    assert result.returncode != 0
    assert "magnE_mean_brain_mean" in result.stderr and str(old_master) in result.stderr
    result = run("--dry-run", GLOBAL_FIELD_NORMALIZATION="raw")
    assert result.returncode == 0, result.stdout + result.stderr
    assert not jobs() and not Path(env["FULL_RESULTS_ROOT"]).exists()


def test_both_analysis_families_and_report_dependencies(launch):
    run, submitted, env = launch
    result = run()
    assert result.returncode == 0, result.stdout + result.stderr
    jobs = submitted()
    assert len(jobs) == 8
    analyses = {}
    reports = {}
    for job in jobs:
        commands = job["args"]
        worker = next((Path(arg).name for arg in commands if arg.endswith(".sh")), None)
        if worker in {"run_lmm.sh", "run_correlations.sh"}:
            registry_path = next(arg for arg in commands if arg.endswith("masters.tsv"))
            assert (worker, registry_path) not in analyses
            analyses[worker, registry_path] = job["job"]
            assert job["env"]["GLOBAL_FIELD_NORMALIZATION"] == "both"
            cabnp_registry = registry_path in (env["CABNP_MASTERS_TSV"], env["BINNED_CABNP_MASTERS_TSV"])
            assert job["env"]["MISSING"] == ("per-feature" if cabnp_registry else "error")
            job_name = next(arg.split("=", 1)[1] for arg in commands if arg.startswith("--job-name="))
            assert Path(job["env"]["RESULTS_ROOT"]).name == job_name
            if registry_path == env["BINNED_CABNP_MASTERS_TSV"]:
                assert job_name == "binned_cabnp_lmm"
            if worker == "run_lmm.sh":
                assert job["env"]["SEX_EFFECT"] == "fixed"
                assert job["env"]["LINK_FUNCTIONS"].split() == ["identity", "log"]
            else:
                assert job["env"]["VALUES"] == "both"
        else:
            dep = next(arg for arg in commands if "afterok:" in arg)
            reports[commands[-1]] = set(dep.split("afterok:", 1)[1].split(":"))
    std, cab, binned, binned_cab = (env[k + "_MASTERS_TSV"] for k in ("STANDARD", "CABNP", "BINNED", "BINNED_CABNP"))
    primary = {analyses[worker, dataset] for worker in ("run_lmm.sh", "run_correlations.sh") for dataset in (std, cab)}
    assert len(analyses) == 6
    assert reports == {"standard": primary, "binned": {analyses["run_lmm.sh", d] for d in (binned, binned_cab)}}
    receipts = list(Path(env["FULL_RESULTS_ROOT"]).glob("*/jobs.tsv"))
    assert len(receipts) == 1
    for job in jobs:
        assert job["job"] in receipts[0].read_text()


def test_partial_scheduler_failure_stops_submissions(launch):
    run, submitted, env = launch
    result = run(FAIL_CALL="2")
    assert result.returncode != 0
    assert len(submitted()) == 2
    assert "submit failed" in result.stderr
    receipts, = Path(env["FULL_RESULTS_ROOT"]).glob("*/jobs.tsv")
    with receipts.open() as stream:
        assert list(csv.DictReader(stream, delimiter="\t")) == [{"job": "standard_lmm", "job_id": "2001"}]


def test_report_worker_uses_current_run_batches_and_forwards_pdf(tmp_path):
    run_dir = tmp_path / "run"
    worker = MAIN.parent / "current_run_report.sh"
    cli = tmp_path / "cli/postprocessing/report.py"
    cli.parent.mkdir(parents=True)
    cli.write_text("import json, sys\nprint(json.dumps(sys.argv[1:]))\n")
    env = {**os.environ, "ECT_WORKFLOW_ROOT": str(tmp_path), "SIMNIBS_PYTHON": sys.executable, "REPORT_PDF": "1"}

    def call(view):
        return subprocess.run(["bash", str(worker), str(run_dir), view], env=env, cwd=tmp_path,
                              text=True, capture_output=True, timeout=30)

    separate_run = tmp_path / "unrelated" / "standard_lmm" / "lmm_newer"
    separate_run.mkdir(parents=True)
    (separate_run / "analyses.tsv").touch()
    assert call("standard").returncode != 0
    for family in ("standard_lmm", "cabnp_lmm", "standard_spearman", "cabnp_spearman", "binned_lmm", "binned_cabnp_lmm"):
        kind = family.rsplit("_", 1)[-1]
        batch = run_dir / family / f"{kind}_batch"
        batch.mkdir(parents=True)
        (batch / "analyses.tsv").touch()
    for view, expected in (
        ("standard", {"standard_lmm", "cabnp_lmm", "standard_spearman", "cabnp_spearman"}),
        ("binned", {"binned_lmm", "binned_cabnp_lmm"}),
    ):
        result = call(view)
        assert result.returncode == 0, result.stdout + result.stderr
        args = json.loads(result.stdout)
        assert "--pdf" in args
        assert args[args.index("--output-dir") + 1] == str(run_dir / f"report_{view}")
        batches = [Path(arg) for index, arg in enumerate(args) if index and args[index - 1] in ("--lmm-run", "--spearman-run")]
        assert {batch.parent.name for batch in batches} == expected
        assert all(batch.parent.parent == run_dir for batch in batches)

    (run_dir / "binned_cabnp_lmm/lmm_batch/analyses.tsv").unlink()
    result = call("binned")
    assert result.returncode != 0 and "binned_cabnp_lmm" in result.stderr

    extra = run_dir / "standard_lmm/lmm_extra"
    extra.mkdir()
    (extra / "analyses.tsv").touch()
    result = call("standard")
    assert result.returncode != 0 and "found 2" in result.stderr
