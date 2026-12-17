"""Both analysis jobs consume one validated, ordered clinical-master registry."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
RUNNERS = {
    "spearman": ROOT / "runners/analysis/spearman_cgi_change_qoi/run_correlations.sh",
    "lmm": ROOT / "runners/analysis/lmm_cgi_change_qoi/run_lmm.sh",
}


def write_registry(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["atlas", "roi_statistic", "master_path"], delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def registry_job(tmp_path):
    inputs = tmp_path / "input registry with spaces"
    inputs.mkdir()
    rows, paths = [], []
    for statistic in ("mean", "trimmean_5", "percentile_95"):
        for atlas in ("mni_yeo2011", "hcp_parcel", "hcp_cortex"):
            path = inputs / "assets" / atlas / statistic / "magnE_mean_clinical_master.csv"
            path.parent.mkdir(parents=True)
            path.write_text(f"roi_statistic,person_id,series_num\n{statistic},fixture,1\n")
            paths.append(path)
            rows.append({"atlas": atlas, "roi_statistic": statistic,
                         "master_path": str(path.relative_to(inputs))})
    registry = inputs / "masters.tsv"
    write_registry(registry, rows)
    caller = tmp_path / "unrelated caller"
    caller.mkdir()
    capture = tmp_path / "worker calls.jsonl"
    interpreter = tmp_path / "stub scientific interpreter"
    interpreter.write_text(f"#!{sys.executable}\n" + textwrap.dedent(r'''
        import json
        import os
        from pathlib import Path
        import sys
        arguments = sys.argv[1:]
        assert arguments[:2] == ['-B', '-u'], arguments
        runner = Path(arguments[2])
        assert runner.name in ('correlations.py', 'lmm.py'), runner
        options, flags = {}, []
        position = 3
        while position < len(arguments):
            name = arguments[position]
            if name in ('--all-datasets', '--dry-run'):
                flags.append(name)
                position += 1
            else:
                options[name] = arguments[position + 1]
                position += 2
        dry_run = '--dry-run' in flags
        capture_key = 'REGISTRY_PREFLIGHT_CAPTURE' if dry_run else 'REGISTRY_RUNNER_CAPTURE'
        with Path(os.environ[capture_key]).open('a') as stream:
            stream.write(json.dumps({'runner': str(runner), 'options': options,
                                     'flags': flags, 'results_dir': os.environ.get('RESULTS_DIR'),
                                     'registry': os.environ.get('MASTERS_TSV')}) + '\n')
        if dry_run:
            assert not Path(os.environ['RESULTS_DIR']).exists()
            if os.environ.get('REGISTRY_PREFLIGHT_FAIL'):
                raise SystemExit(24)
            print('{}')
            raise SystemExit(0)
        if os.environ.get('REGISTRY_RUNNER_FAIL'):
            raise SystemExit(23)
        if runner.name == 'lmm.py':
            output = Path(os.environ['RESULTS_DIR']) / 'lmm' / options['--analysis-name']
            marker = 'summary.json'
        else:
            output = Path(options['--output-dir'])
            marker = 'manifest.json'
        output.mkdir(parents=True)
        (output / marker).write_text('{"status":"complete"}\n')
    ''').lstrip())
    interpreter.chmod(0o755)
    binaries = tmp_path / "binaries"
    binaries.mkdir()
    scheduler = binaries / "sbatch"
    scheduler.write_text("#!/usr/bin/env bash\necho 'Unexpected nested submission' >&2\nexit 99\n")
    scheduler.chmod(0o755)
    environment = {
        **os.environ, "ECT_WORKFLOW_ROOT": str(ROOT),
        "SIMNIBS_PYTHON": str(interpreter), "MASTERS_TSV": str(registry),
        "REGISTRY_RUNNER_CAPTURE": str(capture), "SLURM_JOB_ID": "test_job",
        "REGISTRY_PREFLIGHT_CAPTURE": str(tmp_path / "preflight calls.jsonl"),
        "SLURM_NTASKS": "1",
        "FIELD_NAME": "magnE_mean", "OUTCOME": "cgi_change", "VALUES": "both",
        "N_PERMUTATIONS": "17", "SEED": "7", "BATCH_SIZE": "5",
        "MISSING": "error", "SEX_EFFECT": "both", "FORMULA": "", "NULL_FORMULA": "",
        "FIXED_FORMULA": "", "FIXED_NULL_FORMULA": "", "RANDOM_FORMULA": "", "RANDOM_NULL_FORMULA": "",
        "LINK_FUNCTIONS": "identity",
        "GLOBAL_FIELD_NORMALIZATION": "as-is",
        # Per-atlas overrides must no longer choose inputs independently.
        "YEO_MASTER_PATH": "/unused/stale-yeo.csv",
        "HCP_PARCEL_MASTER_PATH": "/unused/stale-parcel.csv",
        "HCP_CORTEX_MASTER_PATH": "/unused/stale-cortex.csv",
        "PATH": str(binaries) + os.pathsep + os.environ.get("PATH", ""),
    }
    return SimpleNamespace(root=tmp_path, inputs=inputs, rows=rows, paths=paths,
                           registry=registry, caller=caller, capture=capture,
                           environment=environment)


def launch(fixture, kind, *arguments, overrides=None):
    environment = {
        **fixture.environment, "RESULTS_ROOT": str(fixture.root / f"{kind} results"),
        **(overrides or {}),
    }
    return subprocess.run(
        ["bash", str(RUNNERS[kind]), *arguments], cwd=fixture.caller, env=environment,
        text=True, capture_output=True, timeout=60,
    )


def recorded(fixture):
    return [json.loads(line) for line in fixture.capture.read_text().splitlines()]


@pytest.mark.parametrize("kind", RUNNERS)
def test_all_nine_masters_use_tsv_order_and_distinct_analysis_folders(registry_job, kind):
    fixture = registry_job
    relative_registry = os.path.relpath(fixture.registry, fixture.caller)
    completed = launch(
        fixture, kind, relative_registry,
        overrides={"MASTERS_TSV": str(fixture.root / "stale environment registry.tsv")},
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    calls = recorded(fixture)
    assert len(calls) == 9
    expected_names = [f"{row['atlas']}_{row['roi_statistic']}" for row in fixture.rows]
    assert [call["options"]["--master-path"] for call in calls] == [
        str(path.resolve()) for path in fixture.paths
    ]
    assert all("--all-datasets" in call["flags"] for call in calls)
    assert all(call["registry"] == str(fixture.registry.resolve()) for call in calls)
    if kind == "lmm":
        assert [call["options"]["--analysis-name"] for call in calls] == expected_names
        batch = Path(calls[0]["results_dir"])
        assert all(call["results_dir"] == str(batch) for call in calls)
        for name in expected_names:
            assert (batch / "lmm" / name / "summary.json").is_file()
    else:
        folders = [Path(call["options"]["--output-dir"]) for call in calls]
        assert [folder.name for folder in folders] == expected_names
        batch = folders[0].parent
        assert all(folder.parent == batch for folder in folders)
        assert all(call["options"]["--n-permutations"] == "17" for call in calls)
        assert all(call["options"]["--values"] == "both" for call in calls)
        assert all((folder / "manifest.json").is_file() for folder in folders)
    assert batch.parent == fixture.root / f"{kind} results"
    assert (batch / "input_masters.tsv").read_bytes() == fixture.registry.read_bytes()
    with (batch / "masters.tsv").open(newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        assert reader.fieldnames == ["analysis", "atlas", "roi_statistic", "master_path"]
        copied = list(reader)
    assert [row["analysis"] for row in copied] == expected_names
    assert [row["master_path"] for row in copied] == [str(path.resolve()) for path in fixture.paths]
    assert all(path.read_text() == f"roi_statistic,person_id,series_num\n{row['roi_statistic']},fixture,1\n"
               for row, path in zip(fixture.rows, fixture.paths))


@pytest.mark.parametrize("kind", RUNNERS)
def test_environment_registry_is_used_when_no_positional_path_is_supplied(registry_job, kind):
    completed = launch(registry_job, kind)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert len(recorded(registry_job)) == 9


@pytest.mark.parametrize("kind", RUNNERS)
@pytest.mark.parametrize("problem", ["missing_registry", "missing_master", "duplicate_pair", "wrong_statistic"])
def test_invalid_registry_fails_before_outputs_or_any_analysis(registry_job, kind, problem):
    fixture = registry_job
    rows = [dict(row) for row in fixture.rows]
    path = fixture.registry
    if problem == "missing_registry":
        path = fixture.root / "absent registry.tsv"
    elif problem == "missing_master":
        rows[-1]["master_path"] = "missing master.csv"
        write_registry(path, rows)
    elif problem == "duplicate_pair":
        rows[-1]["atlas"] = rows[0]["atlas"]
        rows[-1]["roi_statistic"] = rows[0]["roi_statistic"]
        write_registry(path, rows)
    else:
        fixture.paths[-1].write_text("roi_statistic,person_id,series_num\nmean,fixture,1\n")
    completed = launch(fixture, kind, str(path))
    assert completed.returncode != 0
    assert not fixture.capture.exists()
    assert not (fixture.root / f"{kind} results").exists()


@pytest.mark.parametrize("kind", RUNNERS)
def test_registry_is_required_and_extra_positionals_are_rejected(registry_job, kind):
    fixture = registry_job
    absent = launch(fixture, kind, overrides={"MASTERS_TSV": ""})
    assert absent.returncode != 0
    extra = launch(fixture, kind, str(fixture.registry), str(fixture.registry))
    assert extra.returncode != 0
    assert not fixture.capture.exists()
    assert not (fixture.root / f"{kind} results").exists()


@pytest.mark.parametrize("kind", RUNNERS)
def test_analysis_failure_stops_the_remaining_registry_rows(registry_job, kind):
    completed = launch(registry_job, kind, overrides={"REGISTRY_RUNNER_FAIL": "1"})
    assert completed.returncode == 23
    assert len(recorded(registry_job)) == 1
    assert "All correlations complete:" not in completed.stdout
    assert "All LMM runs complete:" not in completed.stdout


@pytest.mark.parametrize("kind", RUNNERS)
def test_per_feature_missing_policy_reaches_every_master_and_preflight(registry_job, kind):
    completed = launch(registry_job, kind, overrides={"MISSING": "per-feature"})
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert all(call["options"]["--missing"] == "per-feature" for call in recorded(registry_job))
    if kind == "lmm":
        path = Path(registry_job.environment["REGISTRY_PREFLIGHT_CAPTURE"])
        previews = [json.loads(line) for line in path.read_text().splitlines()]
        assert len(previews) == len(registry_job.rows)
        assert all(call["options"]["--missing"] == "per-feature" for call in previews)


def test_lmm_links_expand_result_registry_without_duplicating_source_masters(registry_job):
    fixture = registry_job
    completed = launch(fixture, "lmm", overrides={"LINK_FUNCTIONS": "identity log"})
    assert completed.returncode == 0, completed.stdout + completed.stderr
    calls = recorded(fixture)
    assert len(calls) == 18
    previews = [json.loads(line) for line in Path(fixture.environment["REGISTRY_PREFLIGHT_CAPTURE"]).read_text().splitlines()]
    assert len(previews) == 9
    batch = Path(calls[0]["results_dir"])
    with (batch / "masters.tsv").open(newline="") as stream:
        sources = list(csv.DictReader(stream, delimiter="\t"))
    with (batch / "analyses.tsv").open(newline="") as stream:
        analyses = list(csv.DictReader(stream, delimiter="\t"))
    assert len(sources) == 9 and len(analyses) == 18
    assert len({row["analysis"] for row in analyses}) == 18
    for row, identity, logarithmic in zip(fixture.rows, calls[::2], calls[1::2]):
        name = f"{row['atlas']}_{row['roi_statistic']}"
        assert identity["options"]["--analysis-name"] == name
        assert logarithmic["options"]["--analysis-name"] == name + "_log"
        assert identity["options"]["--master-path"] == logarithmic["options"]["--master-path"]
        assert identity["options"]["--link-function"] == "identity"
        assert logarithmic["options"]["--link-function"] == "log"
        assert logarithmic["options"]["--atlas"] == row["atlas"]
    assert {row["distribution_family"] for row in analyses} == {"gaussian"}


@pytest.mark.parametrize("links", ["", "identity identity", "logit", "identity log identity"])
def test_lmm_invalid_links_fail_before_outputs(registry_job, links):
    completed = launch(registry_job, "lmm", overrides={"LINK_FUNCTIONS": links})
    assert completed.returncode != 0
    assert not registry_job.capture.exists()
    assert not (registry_job.root / "lmm results").exists()


def test_lmm_expanded_name_collisions_fail_before_outputs(registry_job):
    fixture = registry_job
    rows = [dict(row) for row in fixture.rows]
    rows[1].update(atlas=rows[0]["atlas"], roi_statistic=rows[0]["roi_statistic"] + "_log")
    fixture.paths[1].write_text("roi_statistic,person_id,series_num\nmean_log,fixture,1\n")
    write_registry(fixture.registry, rows)
    completed = launch(fixture, "lmm", overrides={"LINK_FUNCTIONS": "identity log"})
    assert completed.returncode != 0
    assert "collision" in completed.stderr
    assert not fixture.capture.exists()
    assert not (fixture.root / "lmm results").exists()


@pytest.mark.parametrize("kind", RUNNERS)
def test_global_field_modes_expand_analyses_but_preserve_source_registry(registry_job, kind):
    fixture = registry_job
    links = ("identity", "log") if kind == "lmm" else (None,)
    completed = launch(fixture, kind, overrides={
        "GLOBAL_FIELD_NORMALIZATION": "both", "LINK_FUNCTIONS": "identity log",
    })
    assert completed.returncode == 0, completed.stdout + completed.stderr
    calls = recorded(fixture)
    expected = [(f"{row['atlas']}_{row['roi_statistic']}_{mode}" + ("_log" if link == "log" else ""), mode)
                for row in fixture.rows for mode in ("raw", "normalized") for link in links]
    names = [(call["options"]["--analysis-name"] if kind == "lmm"
              else Path(call["options"]["--output-dir"]).name,
              call["options"]["--global-field-normalization"]) for call in calls]
    assert names == expected
    batch = Path(calls[0]["results_dir"])
    with (batch / "masters.tsv").open(newline="") as stream:
        sources = list(csv.DictReader(stream, delimiter="\t"))
    with (batch / "analyses.tsv").open(newline="") as stream:
        analyses = list(csv.DictReader(stream, delimiter="\t"))
    assert len(sources) == len(fixture.rows)
    assert [(item["analysis"], item["global_field_normalization"]) for item in analyses] == expected
    previews = [json.loads(line) for line in Path(fixture.environment["REGISTRY_PREFLIGHT_CAPTURE"]).read_text().splitlines()]
    assert len(previews) == len(fixture.rows) * 2
    assert [item["options"]["--global-field-normalization"] for item in previews] == ["raw", "normalized"] * len(fixture.rows)


@pytest.mark.parametrize("kind", RUNNERS)
@pytest.mark.parametrize("mode", ["", "invalid", "raw normalized"])
def test_invalid_global_field_mode_fails_before_writes(registry_job, kind, mode):
    completed = launch(registry_job, kind, overrides={"GLOBAL_FIELD_NORMALIZATION": mode})
    assert completed.returncode != 0
    assert not registry_job.capture.exists()
    assert not (registry_job.root / f"{kind} results").exists()


@pytest.mark.parametrize("kind", RUNNERS)
def test_global_field_preflight_failure_creates_no_batch(registry_job, kind):
    completed = launch(registry_job, kind, overrides={
        "GLOBAL_FIELD_NORMALIZATION": "both", "REGISTRY_PREFLIGHT_FAIL": "1",
    })
    assert completed.returncode == 24
    assert not registry_job.capture.exists()
    assert not (registry_job.root / f"{kind} results").exists()
