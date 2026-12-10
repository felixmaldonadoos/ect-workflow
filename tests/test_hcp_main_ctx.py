"""Source regression coverage for HCP pipelines, with stub commands only."""

import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import textwrap

import pytest


ROOT = Path(__file__).resolve().parents[1]
HCP = ROOT / "cli/postprocessing/hcp"
LAUNCHER = HCP / "main_ctx.sh"
MASTER_LAUNCHER = HCP / "make_clinical_master.sh"


@pytest.fixture
def pipeline(tmp_path):
    workspace = tmp_path / "pipeline fixtures with spaces"
    workspace.mkdir()
    cwd = workspace / "unrelated working directory"
    cwd.mkdir()
    query = workspace / "query input with spaces.csv"
    clinical = workspace / "clinical input with spaces.xlsx"
    labels = workspace / "region labels.csv"
    scan_map = workspace / "scan map.json"
    query.write_text("query fixture, never read by a scientific loader\n")
    clinical.write_text("plain marker, never opened as a workbook\n")
    labels.write_text("region,LR,regionLongName\nV1,L,fixture\n")
    scan_map.write_text("{}\n")
    capture = workspace / "events.jsonl"
    results = workspace / "results with spaces"
    extraction = results / "hcp/hcp_20000101_selected_by_path_file"
    binaries = workspace / "stub executables"
    binaries.mkdir()
    interpreter = binaries / "stub Python interpreter"
    interpreter.write_text(f"#!{sys.executable}\n" + textwrap.dedent("""\
        import json
        import os
        from decimal import Decimal
        from pathlib import Path
        import sys

        args = sys.argv[1:]
        assert args[:2] == ['-B', '-u'], args
        runner = Path(args[2])
        # Boolean flags do not consume a following argument.
        options = {}
        flags = set()
        position = 3
        while position < len(args):
            option = args[position]
            if option in ('--all-datasets', '--skip-permutations'):
                flags.add(option)
                position += 1
            elif option == '--roi-methods':
                position += 1
                methods = []
                while position < len(args) and not args[position].startswith('--'):
                    methods.append(args[position])
                    position += 1
                options[option] = methods
            else:
                options[option] = args[position + 1]
                position += 2
        with Path(os.environ['HCP_CTX_TEST_CAPTURE']).open('a') as handle:
            handle.write(json.dumps({'event': 'stage', 'runner': str(runner),
                                     'args': args, 'options': options,
                                     'flags': sorted(flags)}) + '\\n')
        stage = runner.name
        if os.environ.get('HCP_CTX_TEST_FAIL_STAGE') == stage:
            sys.exit(23)
        omitted = os.environ.get('HCP_CTX_TEST_OMIT', '')
        field = options.get('--field-name', 'magnE_mean')
        methods = options.get('--roi-methods', ['mean'])
        identifiers = []
        for method in methods:
            parameter = options.get('--trim-percent', '5') if method == 'trimmean' else options.get('--percentile', '95')
            tag = format(Decimal(str(float(parameter))).normalize(), 'f')
            identifiers.append('mean' if method == 'mean' else method + '_' + tag)
        if stage == 'extract_roi_values.py':
            level = options['--roi-level']
            suffix = '_cortex' if level == 'cortex' else ''
            destination = Path(os.environ['HCP_CTX_TEST_EXTRACTION'])
            destination.mkdir(parents=True)
            result = destination
            statistics = {}
            for identifier in identifiers:
                folder = destination if identifier == 'mean' else destination / 'statistics' / identifier
                folder.mkdir(parents=True, exist_ok=True)
                statistics[identifier] = {'path': str(folder.relative_to(destination))}
                if omitted not in ('roi_csv', f'{level}_csv', identifier + '_roi_csv'):
                    (folder / f'{field}{suffix}_all.csv').write_text(f'{level} fixture\\n')
            if omitted != 'extraction_manifest':
                manifest = {'status': 'complete'}
                if '--roi-methods' in options:
                    manifest['statistics'] = statistics
                (destination / 'manifest.json').write_text(json.dumps(manifest) + '\\n')
        elif stage == 'prep_clinical_table.py':
            suffix = '_cortex' if Path(options['--qoi-path']).name == f'{field}_cortex_all.csv' else ''
            destination = Path(options['--output-dir'])
            destination.mkdir(parents=True)
            for identifier in identifiers:
                folder = destination if identifier == 'mean' else destination / 'statistics' / identifier
                folder.mkdir(parents=True, exist_ok=True)
                result = folder / f'{field}{suffix}_clinical_master.csv'
                if omitted not in ('clinical_master', identifier + '_clinical_master'):
                    result.write_text('clinical fixture\\n')
                if omitted != 'roi_labels':
                    (folder / 'roi_labels.csv').write_text('roi_org,roi_name\\nfixture,fixture\\n')
        elif stage == 'correlations.py':
            destination = Path(options['--output-dir'])
            destination.mkdir(parents=True)
            result = destination
            if omitted != 'correlation_manifest':
                (destination / 'manifest.json').write_text('{"status":"complete"}\\n')
        else:
            raise AssertionError('Unexpected stage ' + stage)
        if '--result-path-file' in options and omitted != stage + '_path_file':
            receipt = 'relative-run' if omitted == 'relative_receipt' else str(result.resolve())
            Path(options['--result-path-file']).write_text(receipt + '\\n')
        """))
    interpreter.chmod(0o755)
    sbatch = binaries / "sbatch"
    sbatch.write_text(f"#!{sys.executable}\n" + textwrap.dedent("""\
        import json
        import os
        from pathlib import Path
        import sys

        with Path(os.environ['HCP_CTX_TEST_CAPTURE']).open('a') as handle:
            handle.write(json.dumps({'event': 'sbatch', 'args': sys.argv[1:],
                                     'script_dir': os.environ.get('HCP_SCRIPT_DIR'),
                                     'python': os.environ.get('SIMNIBS_PYTHON'),
                                     'conda_init': os.environ.get('CONDA_INIT_SCRIPT'),
                                     'normalization_column': os.environ.get('HCP_NORMALIZATION_COLUMN'),
                                     'roi_level': os.environ.get('HCP_ROI_LEVEL'),
                                     'skip_permutations': os.environ.get('HCP_SKIP_PERMUTATIONS')}) + '\\n')
        print('Submitted batch job 4242')
        """))
    sbatch.chmod(0o755)
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith(('HCP_', 'SLURM_'))
                   and key not in ('ROI_METHODS', 'TRIM_PERCENT', 'PERCENTILE')}
    environment.update(
        PATH=str(binaries) + os.pathsep + environment.get('PATH', ''),
        SIMNIBS_PYTHON=str(interpreter),
        CONDA_INIT_SCRIPT=str(workspace / "missing conda.sh"),
        HCP_QUERY_PATH=str(query), HCP_CLINICAL_PATH=str(clinical),
        HCP_REGION_LABELS_PATH=str(labels), HCP_SUBJECT_SCAN_MAP=str(scan_map),
        HCP_RESULTS_ROOT=str(results), HCP_CTX_LOG_DIR=str(workspace / "job logs"),
        HCP_CTX_TEST_CAPTURE=str(capture), HCP_CTX_TEST_EXTRACTION=str(extraction),
    )
    return {
        "root": workspace, "cwd": cwd, "query": query, "clinical": clinical,
        "labels": labels, "scan_map": scan_map, "capture": capture,
        "results": results, "extraction": extraction, "environment": environment,
        "interpreter": interpreter,
    }


def invoke(pipeline, *arguments, environment=None, launcher=LAUNCHER):
    return subprocess.run(
        ["bash", str(launcher), *arguments], cwd=pipeline["cwd"],
        env={**pipeline["environment"], **(environment or {})},
        capture_output=True, text=True, timeout=60,
    )


def events(pipeline):
    capture = pipeline["capture"]
    return [json.loads(line) for line in capture.read_text().splitlines()] if capture.exists() else []


def snapshot(root):
    return {path.relative_to(root): path.read_bytes() if path.is_file() else None
            for path in root.rglob("*")}


def test_default_submits_one_job_and_no_stages(pipeline):
    completed = invoke(pipeline)

    assert completed.returncode == 0, completed.stdout + completed.stderr
    recorded = events(pipeline)
    assert len(recorded) == 1
    assert recorded[0]["event"] == "sbatch"
    args = recorded[0]["args"]
    assert str(LAUNCHER) in args
    assert "--cpus-per-task=8" in args
    assert "--mem=13G" in args
    assert "--time=01:00:00" in args
    assert "--account=p32903" in args
    assert "--partition=short" in args
    assert "--job-name=hcp_spearman_ctx" in args
    assert recorded[0]["script_dir"] == str(HCP)
    assert recorded[0]["roi_level"] == "cortex"
    assert not pipeline["results"].exists()


def test_local_pipeline_chains_only_exact_stage_outputs_and_quoted_paths(pipeline):
    distractor = pipeline["results"] / "hcp/hcp_99991231_do_not_choose"
    distractor.mkdir(parents=True)
    (distractor / "magnE_mean_cortex_all.csv").write_text("wrong run\\n")

    completed = invoke(pipeline, "--local")

    assert completed.returncode == 0, completed.stdout + completed.stderr
    recorded = events(pipeline)
    assert [Path(event["runner"]).name for event in recorded] == [
        "extract_roi_values.py", "prep_clinical_table.py", "correlations.py",
    ]
    extraction, clinical, correlations = recorded
    assert extraction["options"]["--roi-level"] == "cortex"
    assert extraction["options"]["--query-path"] == str(pipeline["query"])
    assert extraction["options"]["--results-root"] == str(pipeline["results"])
    assert extraction["options"]["--cpus"] == "8"
    assert extraction["options"]["--field-name"] == "magnE_mean"
    assert extraction["options"]["--region-labels"] == str(pipeline["labels"])
    assert "--result-path-file" in extraction["options"]
    run = pipeline["extraction"]
    clinical_dir = run / "clinical_cortex"
    assert clinical["options"]["--qoi-path"] == str(run / "magnE_mean_cortex_all.csv")
    assert clinical["options"]["--clinical-path"] == str(pipeline["clinical"])
    assert clinical["options"]["--region-labels"] == str(pipeline["labels"])
    assert clinical["options"]["--subject-scan-map"] == str(pipeline["scan_map"])
    assert clinical["options"]["--output-dir"] == str(clinical_dir)
    assert "--normalization-column" not in clinical["options"]
    assert correlations["options"]["--master-path"] == str(clinical_dir / "magnE_mean_cortex_clinical_master.csv")
    assert correlations["options"]["--output-dir"] == str(clinical_dir / "spearman_cortex")
    assert correlations["options"]["--outcome"] == "cgi_change"
    assert correlations["options"]["--values"] == "both"
    assert correlations["options"]["--n-permutations"] == "9999"
    assert correlations["options"]["--seed"] == "42"
    assert correlations["options"]["--batch-size"] == "256"
    assert "--all-datasets" in correlations["flags"]
    assert "--skip-permutations" not in correlations["flags"]
    assert (run / "cortex_pipeline_complete.txt").is_file()


@pytest.mark.parametrize("arguments,overrides,pool,skip", [
    (("--local", "--skip-permutations"), {}, True, True),
    (("--local",), {"HCP_ALL_DATASETS": "false", "HCP_SKIP_PERMUTATIONS": "true"}, False, True),
])
def test_pipeline_pooling_and_permutation_choices_are_forwarded(pipeline, arguments, overrides,
                                                              pool, skip):
    completed = invoke(pipeline, *arguments, environment=overrides)

    assert completed.returncode == 0, completed.stdout + completed.stderr
    correlations = events(pipeline)[-1]
    assert ("--all-datasets" in correlations["flags"]) is pool
    assert ("--skip-permutations" in correlations["flags"]) is skip


@pytest.mark.parametrize("column", ["", "magnE_mean_brain_mean", "course divisor"])
def test_pipeline_normalization_column_is_only_forwarded_to_preparation(pipeline, column):
    completed = invoke(pipeline, "--local", environment={"HCP_NORMALIZATION_COLUMN": column})

    assert completed.returncode == 0, completed.stdout + completed.stderr
    extraction, clinical, correlations = events(pipeline)
    assert clinical["options"].get("--normalization-column") == (column or None)
    assert "--normalization-column" not in extraction["options"]
    assert "--normalization-column" not in correlations["options"]


def test_pipeline_normalization_column_survives_submission_and_preview(pipeline):
    column = "course divisor"
    preview = invoke(pipeline, "--dry-run", environment={"HCP_NORMALIZATION_COLUMN": column})

    assert preview.returncode == 0, preview.stdout + preview.stderr
    clinical_line = next(line for line in preview.stdout.splitlines()
                         if "prep_clinical_table.py" in line)
    arguments = shlex.split(clinical_line)
    assert arguments[arguments.index("--normalization-column") + 1] == column
    assert events(pipeline) == []

    submitted = invoke(pipeline, environment={"HCP_NORMALIZATION_COLUMN": column})

    assert submitted.returncode == 0, submitted.stdout + submitted.stderr
    assert events(pipeline)[0]["normalization_column"] == column


@pytest.mark.parametrize("stage,n_calls", [("extract_roi_values.py", 1),
                                          ("prep_clinical_table.py", 2), ("correlations.py", 3)])
def test_stage_error_aborts_remaining_pipeline_and_has_no_completion_marker(pipeline, stage, n_calls):
    completed = invoke(pipeline, "--local", environment={"HCP_CTX_TEST_FAIL_STAGE": stage})

    assert completed.returncode == 23, completed.stdout + completed.stderr
    assert len(events(pipeline)) == n_calls
    assert not (pipeline["extraction"] / "cortex_pipeline_complete.txt").exists()


@pytest.mark.parametrize("omitted,n_calls", [("cortex_csv", 1), ("clinical_master", 2),
                                            ("correlation_manifest", 3),
                                            ("extraction_manifest", 1), ("relative_receipt", 1),
                                            ("extract_roi_values.py_path_file", 1)])
def test_missing_required_stage_output_aborts_without_completion(pipeline, omitted, n_calls):
    completed = invoke(pipeline, "--local", environment={"HCP_CTX_TEST_OMIT": omitted})

    assert completed.returncode != 0
    assert len(events(pipeline)) == n_calls
    assert not (pipeline["extraction"] / "cortex_pipeline_complete.txt").exists()


@pytest.mark.parametrize("arguments", [("--dry-run",), ("--local", "--dry-run"), ("--help",)])
def test_preview_and_help_have_no_activation_submission_or_filesystem_effects(pipeline, arguments):
    before = snapshot(pipeline["root"])

    completed = invoke(pipeline, *arguments, environment={
        "HCP_QUERY_PATH": str(pipeline["root"] / "missing query.csv"),
        "HCP_CLINICAL_PATH": str(pipeline["root"] / "missing clinical.xlsx"),
        "HCP_REGION_LABELS_PATH": str(pipeline["root"] / "missing labels.csv"),
        "HCP_SUBJECT_SCAN_MAP": str(pipeline["root"] / "missing map.json"),
    })

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert events(pipeline) == []
    assert snapshot(pipeline["root"]) == before


def test_batch_spool_copy_runs_stages_without_submitting_another_job(pipeline):
    spool = pipeline["root"] / "spool copy"
    spool.mkdir()
    copied = spool / "slurm_script"
    shutil.copyfile(LAUNCHER, copied)

    completed = invoke(pipeline, launcher=copied,
                       environment={"SLURM_JOB_ID": "4242", "HCP_SCRIPT_DIR": str(HCP)})

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert [Path(event["runner"]).name for event in events(pipeline)] == [
        "extract_roi_values.py", "prep_clinical_table.py", "correlations.py",
    ]


def test_existing_allocation_cpu_count_is_forwarded_to_extraction(pipeline):
    completed = invoke(pipeline, environment={"SLURM_JOB_ID": "4242", "SLURM_CPUS_PER_TASK": "4"})

    assert completed.returncode == 0, completed.stdout + completed.stderr
    recorded = events(pipeline)
    assert len(recorded) == 3
    assert recorded[0]["options"]["--cpus"] == "4"
    assert all(event["event"] == "stage" for event in recorded)


def test_cpu_request_cannot_exceed_existing_allocation(pipeline):
    before = snapshot(pipeline["root"])

    completed = invoke(pipeline, "--local", environment={
        "SLURM_JOB_ID": "4242", "SLURM_CPUS_PER_TASK": "4", "HCP_CPUS": "8",
    })

    assert completed.returncode != 0
    assert "allocated" in completed.stderr
    assert events(pipeline) == []
    assert snapshot(pipeline["root"]) == before


def test_relative_interpreter_and_conda_paths_survive_submission_directory_change(pipeline):
    relative_python = os.path.relpath(pipeline["interpreter"], pipeline["cwd"])
    relative_conda = "../custom Conda directory/conda.sh"

    completed = invoke(pipeline, "--skip-permutations", environment={
        "SIMNIBS_PYTHON": relative_python, "CONDA_INIT_SCRIPT": relative_conda,
    })

    assert completed.returncode == 0, completed.stdout + completed.stderr
    submitted = events(pipeline)[0]
    assert submitted["event"] == "sbatch"
    assert submitted["python"] == str(pipeline["interpreter"].resolve())
    assert submitted["conda_init"] == str((pipeline["cwd"] / relative_conda).resolve())
    assert submitted["skip_permutations"] == "true"


def test_custom_field_and_statistical_options_use_the_fresh_master(pipeline):
    completed = invoke(pipeline, "--local", environment={
        "HCP_FIELD_NAME": "magnJ", "HCP_VALUES": "raw", "HCP_OUTCOME": "custom_outcome",
        "HCP_N_PERMUTATIONS": "13", "HCP_SEED": "7", "HCP_BATCH_SIZE": "5",
        "HCP_SUBJECT_SCAN_MAP": "",
    })

    assert completed.returncode == 0, completed.stdout + completed.stderr
    extraction, clinical, correlations = events(pipeline)
    assert all(stage["options"]["--field-name"] == "magnJ"
               for stage in (extraction, clinical, correlations))
    assert "--subject-scan-map" not in clinical["options"]
    assert clinical["options"]["--qoi-path"].endswith("/magnJ_cortex_all.csv")
    assert correlations["options"]["--master-path"].endswith("/magnJ_cortex_clinical_master.csv")
    assert correlations["options"]["--values"] == "raw"
    assert correlations["options"]["--outcome"] == "custom_outcome"
    assert correlations["options"]["--n-permutations"] == "13"
    assert correlations["options"]["--seed"] == "7"
    assert correlations["options"]["--batch-size"] == "5"


def test_invalid_outcome_whitespace_fails_before_stage_work(pipeline):
    before = snapshot(pipeline["root"])

    completed = invoke(pipeline, "--local", environment={"HCP_OUTCOME": " cgi_change "})

    assert completed.returncode != 0
    assert "HCP_OUTCOME" in completed.stderr
    assert events(pipeline) == []
    assert snapshot(pipeline["root"]) == before


def assert_master_only_complete(pipeline, *, field="magnE_mean", job_id="local", level="parcel"):
    run = pipeline["extraction"]
    suffix = "_cortex" if level == "cortex" else ""
    master = run / f"clinical{suffix}" / f"{field}{suffix}_clinical_master.csv"
    marker = run / f"{level}_master_complete.txt"
    assert master.is_file()
    assert (master.parent / "roi_labels.csv").is_file()
    assert marker.is_file()
    assert dict(line.split("=", 1) for line in marker.read_text().splitlines()) == {
        "roi_level": level, "field_name": field, "extraction_dir": str(run),
        "clinical_master": str(master), "slurm_job_id": job_id,
    }
    for other_level in ("parcel", "cortex"):
        other_suffix = "_cortex" if other_level == "cortex" else ""
        assert not (run / f"{other_level}_pipeline_complete.txt").exists()
        assert not (run / f"clinical{other_suffix}" / f"spearman{other_suffix}").exists()
        if other_level != level:
            assert not (run / f"{other_level}_master_complete.txt").exists()
            assert not (run / f"clinical{other_suffix}").exists()
            assert not (run / f"{field}{other_suffix}_all.csv").exists()


@pytest.mark.parametrize("overrides,level", [({}, "parcel"), ({"HCP_ROI_LEVEL": "cortex"}, "cortex")])
def test_master_launcher_submits_one_job_preserving_master_only_mode(pipeline, overrides, level):
    completed = invoke(pipeline, launcher=MASTER_LAUNCHER,
                       environment={"HCP_NORMALIZATION_COLUMN": "course divisor", **overrides})

    assert completed.returncode == 0, completed.stdout + completed.stderr
    recorded = events(pipeline)
    assert len(recorded) == 1
    submitted = recorded[0]
    assert submitted["event"] == "sbatch"
    args = submitted["args"]
    assert str(LAUNCHER) in args
    stage_arguments = args[args.index(str(LAUNCHER)) + 1:]
    assert "--local" in stage_arguments
    assert "--master-only" in stage_arguments
    assert submitted["normalization_column"] == "course divisor"
    assert submitted["roi_level"] == level
    assert not pipeline["results"].exists()


@pytest.mark.parametrize("normalization_column", ["", "magnJ_brain_mean", "course divisor"])
@pytest.mark.parametrize("overrides,level", [({}, "parcel"), ({"HCP_ROI_LEVEL": "cortex"}, "cortex")])
def test_master_launcher_runs_only_extraction_and_preparation_with_selected_settings(
    pipeline, normalization_column, overrides, level,
):
    completed = invoke(pipeline, "--local", launcher=MASTER_LAUNCHER, environment={
        "HCP_FIELD_NAME": "magnJ", "HCP_CPUS": "3", "HCP_SUBJECT_SCAN_MAP": "",
        "HCP_NORMALIZATION_COLUMN": normalization_column,
        # Master preparation has no statistical stage and ignores these settings.
        "HCP_OUTCOME": " padded outcome ", "HCP_VALUES": "invalid",
        "HCP_N_PERMUTATIONS": "NaN", "HCP_SEED": "-1", "HCP_BATCH_SIZE": "0",
        "HCP_ALL_DATASETS": "maybe", "HCP_SKIP_PERMUTATIONS": "invalid",
        **overrides,
    })

    assert completed.returncode == 0, completed.stdout + completed.stderr
    recorded = events(pipeline)
    assert [Path(event["runner"]).name for event in recorded] == [
        "extract_roi_values.py", "prep_clinical_table.py",
    ]
    extraction, clinical = recorded
    assert extraction["options"]["--roi-level"] == level
    assert extraction["options"]["--query-path"] == str(pipeline["query"])
    assert extraction["options"]["--results-root"] == str(pipeline["results"])
    assert extraction["options"]["--region-labels"] == str(pipeline["labels"])
    assert extraction["options"]["--cpus"] == "3"
    assert extraction["options"]["--field-name"] == "magnJ"
    assert "--normalization-column" not in extraction["options"]
    run = pipeline["extraction"]
    suffix = "_cortex" if level == "cortex" else ""
    assert clinical["options"]["--field-name"] == "magnJ"
    assert clinical["options"]["--clinical-path"] == str(pipeline["clinical"])
    assert clinical["options"]["--region-labels"] == str(pipeline["labels"])
    assert clinical["options"]["--qoi-path"] == str(run / f"magnJ{suffix}_all.csv")
    assert clinical["options"]["--output-dir"] == str(run / f"clinical{suffix}")
    assert clinical["options"].get("--normalization-column") == (normalization_column or None)
    assert "--subject-scan-map" not in clinical["options"]
    assert "correlations.py" not in completed.stdout
    assert f"ROI labels: {run / f'clinical{suffix}' / 'roi_labels.csv'}" in completed.stdout
    assert_master_only_complete(pipeline, field="magnJ", level=level)


@pytest.mark.parametrize("arguments", [("--dry-run",), ("--local", "--dry-run"), ("--help",)])
@pytest.mark.parametrize("overrides,level", [({}, "parcel"), ({"HCP_ROI_LEVEL": "cortex"}, "cortex")])
def test_master_launcher_preview_and_help_are_read_only_and_omit_correlation_stage(
    pipeline, arguments, overrides, level,
):
    before = snapshot(pipeline["root"])
    completed = invoke(pipeline, *arguments, launcher=MASTER_LAUNCHER, environment={
        "HCP_QUERY_PATH": str(pipeline["root"] / "missing query.csv"),
        "HCP_CLINICAL_PATH": str(pipeline["root"] / "missing clinical.xlsx"),
        "HCP_REGION_LABELS_PATH": str(pipeline["root"] / "missing labels.csv"),
        "HCP_SUBJECT_SCAN_MAP": str(pipeline["root"] / "missing map.json"),
        "HCP_NORMALIZATION_COLUMN": "course divisor",
        **overrides,
    })

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert events(pipeline) == []
    assert snapshot(pipeline["root"]) == before
    if "--dry-run" in arguments:
        assert "correlations.py" not in completed.stdout
        assert "spearman_cortex" not in completed.stdout
        stage_lines = [line for line in completed.stdout.splitlines()
                       if "extract_roi_values.py" in line or "prep_clinical_table.py" in line]
        assert len(stage_lines) == 2
        clinical_args = shlex.split(next(line for line in stage_lines if "prep_clinical_table.py" in line))
        extraction_args = shlex.split(next(line for line in stage_lines if "extract_roi_values.py" in line))
        assert clinical_args[clinical_args.index("--normalization-column") + 1] == "course divisor"
        assert extraction_args[extraction_args.index("--roi-level") + 1] == level
        suffix = "_cortex" if level == "cortex" else ""
        assert clinical_args[clinical_args.index("--qoi-path") + 1].endswith(f"/magnE_mean{suffix}_all.csv")
        assert clinical_args[clinical_args.index("--output-dir") + 1].endswith(f"/clinical{suffix}")
        if "--local" not in arguments:
            assert "--master-only" in completed.stdout


@pytest.mark.parametrize("stage,n_calls", [("extract_roi_values.py", 1),
                                          ("prep_clinical_table.py", 2)])
@pytest.mark.parametrize("level", ["parcel", "cortex"])
def test_master_launcher_stage_failure_publishes_no_completion(pipeline, stage, n_calls, level):
    completed = invoke(pipeline, "--local", launcher=MASTER_LAUNCHER,
                       environment={"HCP_CTX_TEST_FAIL_STAGE": stage, "HCP_ROI_LEVEL": level})

    assert completed.returncode == 23, completed.stdout + completed.stderr
    assert len(events(pipeline)) == n_calls
    run = pipeline["extraction"]
    for other_level in ("parcel", "cortex"):
        suffix = "_cortex" if other_level == "cortex" else ""
        assert not (run / f"{other_level}_master_complete.txt").exists()
        assert not (run / f"{other_level}_pipeline_complete.txt").exists()
        assert not (run / f"clinical{suffix}" / f"spearman{suffix}").exists()


@pytest.mark.parametrize("omitted,n_calls", [("roi_csv", 1), ("clinical_master", 2),
                                            ("extraction_manifest", 1), ("relative_receipt", 1),
                                            ("extract_roi_values.py_path_file", 1)])
@pytest.mark.parametrize("level", ["parcel", "cortex"])
def test_master_launcher_requires_stage_outputs_before_completion(pipeline, omitted, n_calls, level):
    completed = invoke(pipeline, "--local", launcher=MASTER_LAUNCHER,
                       environment={"HCP_CTX_TEST_OMIT": omitted, "HCP_ROI_LEVEL": level})

    assert completed.returncode != 0
    assert len(events(pipeline)) == n_calls
    run = pipeline["extraction"]
    for other_level in ("parcel", "cortex"):
        assert not (run / f"{other_level}_master_complete.txt").exists()
        assert not (run / f"{other_level}_pipeline_complete.txt").exists()


@pytest.mark.parametrize("level", ["parcel", "cortex"])
def test_master_only_batch_spool_copy_runs_two_stages_without_resubmission(pipeline, level):
    spool = pipeline["root"] / "master-only spool copy"
    spool.mkdir()
    copied = spool / "slurm_script"
    shutil.copyfile(LAUNCHER, copied)

    completed = invoke(pipeline, "--master-only", launcher=copied,
                       environment={"SLURM_JOB_ID": "4242", "HCP_SCRIPT_DIR": str(HCP),
                                    "HCP_ROI_LEVEL": level})

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert [Path(event["runner"]).name for event in events(pipeline)] == [
        "extract_roi_values.py", "prep_clinical_table.py",
    ]
    assert_master_only_complete(pipeline, job_id="4242", level=level)


def test_master_only_does_not_require_a_correlation_runner(pipeline):
    isolated = pipeline["root"] / "isolated master source"
    isolated.mkdir()
    shutil.copyfile(LAUNCHER, isolated / "main_ctx.sh")
    for runner in ("extract_roi_values.py", "prep_clinical_table.py"):
        (isolated / runner).write_text("# Stub interpreter only checks runner names.\n")

    completed = invoke(pipeline, "--local", launcher=MASTER_LAUNCHER,
                       environment={"HCP_SCRIPT_DIR": str(isolated)})

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert [Path(event["runner"]).parent for event in events(pipeline)] == [isolated, isolated]
    assert events(pipeline)[1]["options"]["--subject-scan-map"] == str(pipeline["scan_map"])
    assert_master_only_complete(pipeline)


@pytest.mark.parametrize("launcher", [LAUNCHER, MASTER_LAUNCHER])
@pytest.mark.parametrize("level", ["both", "invalid"])
def test_invalid_roi_level_fails_before_submission_or_stage_work(pipeline, launcher, level):
    before = snapshot(pipeline["root"])
    completed = invoke(pipeline, "--local", launcher=launcher,
                       environment={"HCP_ROI_LEVEL": level})

    assert completed.returncode != 0
    assert "HCP_ROI_LEVEL" in completed.stderr
    assert events(pipeline) == []
    assert snapshot(pipeline["root"]) == before


def test_full_pipeline_supports_parcel_paths_without_creating_cortex_outputs(pipeline):
    completed = invoke(pipeline, "--local", environment={"HCP_ROI_LEVEL": "parcel"})

    assert completed.returncode == 0, completed.stdout + completed.stderr
    extraction, clinical, correlations = events(pipeline)
    run = pipeline["extraction"]
    master = run / "clinical" / "magnE_mean_clinical_master.csv"
    assert extraction["options"]["--roi-level"] == "parcel"
    assert clinical["options"]["--qoi-path"] == str(run / "magnE_mean_all.csv")
    assert clinical["options"]["--output-dir"] == str(run / "clinical")
    assert clinical["options"]["--region-labels"] == str(pipeline["labels"])
    assert correlations["options"]["--master-path"] == str(master)
    assert correlations["options"]["--output-dir"] == str(run / "clinical" / "spearman")
    marker = run / "parcel_pipeline_complete.txt"
    assert marker.is_file()
    marker_values = dict(line.split("=", 1) for line in marker.read_text().splitlines())
    assert marker_values["roi_level"] == "parcel"
    assert marker_values["clinical_master"] == str(master)
    assert marker_values["correlations_dir"] == str(run / "clinical" / "spearman")
    assert not (run / "cortex_pipeline_complete.txt").exists()
    assert not (run / "clinical_cortex").exists()
    assert not (run / "magnE_mean_cortex_all.csv").exists()


@pytest.mark.parametrize("launcher", [LAUNCHER, MASTER_LAUNCHER])
@pytest.mark.parametrize("level", ["parcel", "cortex"])
def test_missing_roi_lookup_aborts_after_preparation_without_completion(pipeline, launcher, level):
    completed = invoke(pipeline, "--local", launcher=launcher, environment={
        "HCP_ROI_LEVEL": level, "HCP_CTX_TEST_OMIT": "roi_labels",
    })

    assert completed.returncode != 0
    assert "roi_labels.csv" in completed.stderr
    assert [Path(event["runner"]).name for event in events(pipeline)] == [
        "extract_roi_values.py", "prep_clinical_table.py",
    ]
    run = pipeline["extraction"]
    suffix = "_cortex" if level == "cortex" else ""
    assert (run / f"clinical{suffix}" / f"magnE_mean{suffix}_clinical_master.csv").is_file()
    assert not (run / f"clinical{suffix}" / "roi_labels.csv").exists()
    assert not (run / f"clinical{suffix}" / f"spearman{suffix}").exists()
    for other_level in ("parcel", "cortex"):
        assert not (run / f"{other_level}_master_complete.txt").exists()
        assert not (run / f"{other_level}_pipeline_complete.txt").exists()


@pytest.mark.parametrize("level", ["parcel", "cortex"])
def test_pipeline_extracts_once_prepares_once_and_correlates_each_selected_summary(pipeline, level):
    completed = invoke(pipeline, "--local", environment={
        "HCP_ROI_LEVEL": level, "ROI_METHODS": "percentile trimmean mean",
        "TRIM_PERCENT": "10", "PERCENTILE": "90",
    })
    assert completed.returncode == 0, completed.stdout + completed.stderr
    recorded = events(pipeline)
    assert [Path(event["runner"]).name for event in recorded] == [
        "extract_roi_values.py", "prep_clinical_table.py",
        "correlations.py", "correlations.py", "correlations.py",
    ]
    for event in recorded[:2]:
        assert event["options"]["--roi-methods"] == ["percentile", "trimmean", "mean"]
        assert event["options"]["--trim-percent"] == "10"
        assert event["options"]["--percentile"] == "90"
    run = pipeline["extraction"]
    suffix = "_cortex" if level == "cortex" else ""
    clinical = run / f"clinical{suffix}"
    expected = [clinical, clinical / "statistics/percentile_90", clinical / "statistics/trimmean_10"]
    assert [event["options"]["--master-path"] for event in recorded[2:]] == [
        str(folder / f"magnE_mean{suffix}_clinical_master.csv") for folder in expected
    ]
    assert all((folder / f"spearman{suffix}/manifest.json").is_file() for folder in expected)
    registry = (run / f"{level}_masters.tsv").read_text()
    assert all(identifier in registry for identifier in ("mean", "trimmean_10", "percentile_90"))
    assert (run / f"{level}_pipeline_complete.txt").is_file()


def test_master_only_supports_nonmean_summaries_without_mean_qoi_or_master(pipeline):
    completed = invoke(pipeline, "--local", launcher=MASTER_LAUNCHER, environment={
        "ROI_METHODS": "trimmean percentile", "TRIM_PERCENT": "0",
    })
    assert completed.returncode == 0, completed.stdout + completed.stderr
    recorded = events(pipeline)
    assert len(recorded) == 2
    run = pipeline["extraction"]
    assert not (run / "magnE_mean_all.csv").exists()
    assert not (run / "clinical/magnE_mean_clinical_master.csv").exists()
    for identifier in ("trimmean_0", "percentile_95"):
        assert (run / f"clinical/statistics/{identifier}/magnE_mean_clinical_master.csv").is_file()
    marker = dict(line.split("=", 1) for line in (run / "parcel_master_complete.txt").read_text().splitlines())
    assert marker["clinical_master"].endswith("/statistics/trimmean_0/magnE_mean_clinical_master.csv")
    assert "correlations.py" not in completed.stdout


@pytest.mark.parametrize("omitted,n_calls", [("trimmean_5_roi_csv", 1),
                                            ("trimmean_5_clinical_master", 2)])
def test_missing_requested_summary_blocks_completion_and_statistical_stage(pipeline, omitted, n_calls):
    completed = invoke(pipeline, "--local", environment={
        "ROI_METHODS": "mean trimmean", "HCP_CTX_TEST_OMIT": omitted,
    })
    assert completed.returncode != 0
    assert len(events(pipeline)) == n_calls
    assert not (pipeline["extraction"] / "cortex_pipeline_complete.txt").exists()


def test_multiple_summary_dry_run_lists_all_correlations_without_writes(pipeline):
    before = snapshot(pipeline["root"])
    completed = invoke(pipeline, "--dry-run", environment={"ROI_METHODS": "mean trimmean percentile"})
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert snapshot(pipeline["root"]) == before
    assert events(pipeline) == []
    lines = [line for line in completed.stdout.splitlines() if "correlations.py" in line]
    assert len(lines) == 3
    assert any("statistics/trimmean_5" in line for line in lines)
    assert any("statistics/percentile_95" in line for line in lines)


@pytest.mark.parametrize("settings", [{"TRIM_PERCENT": "50"}, {"PERCENTILE": "nan"},
                                     {"ROI_METHODS": "mean mean"}])
def test_invalid_summary_settings_fail_before_submission_or_writes(pipeline, settings):
    before = snapshot(pipeline["root"])
    completed = invoke(pipeline, environment=settings)
    assert completed.returncode != 0
    assert snapshot(pipeline["root"]) == before
    assert events(pipeline) == []
