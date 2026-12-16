"""Clinical joins stay independent of artifact refresh and atlas extraction."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest


DIRECTORY = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("cabnp_input_helpers", DIRECTORY / "_inputs.py")
inputs = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(inputs)


def simulation(root, subject="subj-cat-901-001", placement="BL", step="step_0", run="20261201_120000", filename="tdcs_uq_gpc.msh"):
    values = dict(results_root="results", asf="asf_5", dataset_root="cohort", model_type_dir="skin_single",
                  subject_dir=subject, electrode_configuration=placement, threshold="95", sim_result=run,
                  step=step, step_result="")
    path = root / "results"
    for column in ("asf", "dataset_root", "model_type_dir", "subject_dir", "electrode_configuration", "threshold", "sim_result", "step"):
        path = path / values[column]
    values.update(full_file_path=str(path / filename), m2m_dir=str(root / "models" / "skin_single" / f"m2m_{subject}"))
    return values


def write_query(path, records):
    pd.DataFrame(records).to_csv(path, index=False)
    return path


def workbook(path):
    courses = []
    sessions = []
    for person, series in (("subj-cat-901", 1), ("subj-cat-901", 2), ("subj-cat-902", 1),
                           ("subj-cat-903", 1), ("subj-cat-904", 1), ("subj-cat-905", 1)):
        courses.append(dict(subjid=person, series_num=series, in_stim=True, batch_num=0 if person.endswith("905") else 1,
                            cgi_start=6, cgi_end=3, age=60, sex="F"))
        sessions.append(dict(subjid=person, series_num=series, session_num=1 if person.endswith("903") else 2,
                             electrode_placement="BT", pulse_width_ms=.5, frequency_hz=20,
                             percent_charge=50 * series, age=59, sex="M"))
    with pd.ExcelWriter(path) as writer:
        pd.DataFrame(courses).to_excel(writer, sheet_name="Sheet1", index=False)
        pd.DataFrame(sessions).to_excel(writer, sheet_name="stimulus", index=False)
    return path


@pytest.fixture
def source(tmp_path):
    records = [simulation(tmp_path), simulation(tmp_path, filename="other.msh"),
               simulation(tmp_path, "subj-cat-902-001", filename="native_field.nii.gz"),
               simulation(tmp_path, "subj-cat-903-001")]
    return write_query(tmp_path / "query.csv", records), workbook(tmp_path / "clinical.xlsx"), records


def test_preparation_preserves_course_grain_missing_matches_and_fallback(source, tmp_path):
    query, clinical, _ = source
    destination = inputs.prepare_inputs(query, clinical, tmp_path / "prepared")
    master = pd.read_csv(destination / "clinical_master.csv")
    summary = pd.read_csv(destination / "simulation_summary.csv")
    assert len(master) == 4
    assert master.simulation_match_status.tolist() == ["matched_bl_bt_fallback", "matched_bl_bt_fallback",
                                                     "missing_simulation", "missing_session2"]
    assert master.person_id.tolist() == ["subj-cat-901", "subj-cat-901", "subj-cat-902", "subj-cat-903"]
    assert master.ef_sf.iloc[:2].tolist() == [500, 1000]
    assert master.age.tolist() == [60] * 4
    assert master.cgi_change.tolist() == [3] * 4
    assert master.simulation_id.iloc[:2].nunique() == 1
    assert master.simulation_id.iloc[2:].isna().all()
    assert len(summary) == 1
    assert summary.simulation_id.iloc[0] == master.simulation_id.iloc[0]
    assert not any(column.startswith("magnE_") for column in master)
    assert (destination / "query_snapshot.csv").read_bytes() == query.read_bytes()
    assert pd.read_csv(destination / "unassigned_clinical_series.csv").person_id.tolist() == ["subj-cat-904"]
    manifest = json.loads((destination / "manifest.json").read_text())
    assert manifest["inputs"]["query"]["sha256"] == inputs._digest(query)
    assert manifest["artifacts"]["clinical_master.csv"]["sha256"] == inputs._digest(destination / "clinical_master.csv")
    with pytest.raises(FileExistsError):
        inputs.prepare_inputs(query, clinical, destination)


def test_threshold_roundtrip_and_new_artifacts_do_not_change_pinned_identity(tmp_path):
    row = simulation(tmp_path)
    summary = inputs.simulation_inventory(pd.DataFrame([row]))
    old_id = summary.simulation_id.iloc[0]
    # Pandas may infer a floating threshold when an older table was round-tripped.
    summary["threshold"] = 95.0
    refreshed = [{**row, "threshold": "95.0"}, simulation(tmp_path, filename="new_native_export.nii.gz"),
                 simulation(tmp_path, run="20261202_120000")]
    query = write_query(tmp_path / "refreshed.csv", refreshed)
    resolved = inputs.resolve_simulations(summary, query)
    assert resolved.simulation_id.tolist() == [old_id]
    assert resolved.volume_mesh_path.tolist() == [row["full_file_path"]]
    assert Path(resolved.simulation_run_path.iloc[0]).name == row["sim_result"]
    assert Path(resolved.simulation_step_path.iloc[0]).name == row["step"]


def test_competing_runs_require_explicit_filter_and_never_select_latest(source, tmp_path):
    query, clinical, records = source
    competing = simulation(tmp_path, run="20261202_120000")
    write_query(query, [*records, competing])
    output = tmp_path / "ambiguous"
    with pytest.raises(ValueError, match="Competing simulation runs"):
        inputs.prepare_inputs(query, clinical, output)
    assert not output.exists()
    destination = inputs.prepare_inputs(query, clinical, output, query_filters=["sim_result=20261201_120000"])
    assert pd.read_csv(destination / "simulation_summary.csv").sim_result.tolist() == ["20261201_120000"]
    assert len(pd.read_csv(destination / "query_snapshot.csv")) == len(records) + 1


@pytest.mark.parametrize("change", ["mesh", "m2m", "id", "missing"])
def test_refreshed_query_cannot_change_pinned_simulation_identity(tmp_path, change):
    row = simulation(tmp_path)
    summary = inputs.simulation_inventory(pd.DataFrame([row]))
    refreshed = dict(row)
    if change == "mesh":
        refreshed["full_file_path"] = str(tmp_path / "different_root" / Path(row["full_file_path"]).relative_to(tmp_path))
    elif change == "m2m":
        refreshed["m2m_dir"] = str(tmp_path / "alternative" / "skin_single" / "m2m_subj-cat-901-001")
    elif change == "id":
        summary["simulation_id"] = "invented"
    else:
        refreshed = simulation(tmp_path, run="20261203_120000")
    query = write_query(tmp_path / "refresh.csv", [refreshed])
    with pytest.raises(ValueError, match="pinned|identity"):
        inputs.resolve_simulations(summary, query)


def test_selected_scan_map_is_required_for_multiple_modeled_scans(source, tmp_path):
    query, clinical, records = source
    write_query(query, [*records, simulation(tmp_path, "subj-cat-901-002")])
    with pytest.raises(ValueError, match="multiple candidate scans"):
        inputs.prepare_inputs(query, clinical, tmp_path / "ambiguous")
    mapping = tmp_path / "scan_map.json"
    mapping.write_text(json.dumps({"subj-cat-901": "subj-cat-901-002"}))
    destination = inputs.prepare_inputs(query, clinical, tmp_path / "chosen", subject_scan_map=mapping)
    assert pd.read_csv(destination / "simulation_summary.csv").subject_dir.tolist() == ["subj-cat-901-002"]


def test_optional_file_check_and_cross_scan_m2m_validation(tmp_path):
    row = simulation(tmp_path)
    row["m2m_dir"] = str(tmp_path / "m2m_subj-cat-902-001")
    with pytest.raises(ValueError, match="same modeled scan"):
        inputs.simulation_inventory(pd.DataFrame([row]))
    row = simulation(tmp_path)
    row["m2m_dir"] = row["m2m_dir"].replace("skin_single", "skin_double")
    with pytest.raises(ValueError, match="same model_type_dir"):
        inputs.simulation_inventory(pd.DataFrame([row]))
    query = write_query(tmp_path / "query.csv", [simulation(tmp_path)])
    clinical = workbook(tmp_path / "clinical.xlsx")
    with pytest.raises(FileNotFoundError):
        inputs.prepare_inputs(query, clinical, tmp_path / "checked", check_files=True)
    assert not (tmp_path / "checked").exists()


def test_cli_dry_run_is_independent_of_working_directory_and_writes_nothing(source, tmp_path):
    query, clinical, _ = source
    output = tmp_path / "not_created"
    completed = subprocess.run([sys.executable, "-B", str(DIRECTORY / "prepare_inputs.py"),
                                "--query-path", str(query), "--clinical-path", str(clinical),
                                "--output-dir", str(output), "--dry-run"],
                               cwd=tmp_path, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["n_clinical_rows"] == 4
    assert not output.exists()


@pytest.fixture
def runner_environment(source, tmp_path):
    query, clinical, _ = source
    atlas, key = tmp_path / "atlas.dlabel.nii", tmp_path / "key.tsv"
    atlas.write_text("stub atlas")
    key.write_text("stub key")
    capture = tmp_path / "commands.jsonl"
    interpreter = tmp_path / "scientific interpreter"
    interpreter.write_text(f"#!{sys.executable}\n" + '''import json, os, sys
from pathlib import Path
arguments = sys.argv[3:]
script = Path(arguments[0]).name
with Path(os.environ["CABNP_TEST_CAPTURE"]).open("a") as stream:
    stream.write(json.dumps(arguments) + "\\n")
output = Path(arguments[arguments.index("--output-dir") + 1])
output.mkdir(parents=True)
if script == "prepare_inputs.py":
    (output / "clinical_master.csv").write_text("person_id,series_num\\nfixture,1\\n")
    (output / "simulation_summary.csv").write_text("simulation_id\\nstub\\n")
elif script == "extract_roi_values.py":
    (output / "magnE_mean_all.csv").write_text("simulation_id\\nstub\\n")
else:
    (output / "magnE_mean_clinical_master.csv").write_text("person_id,series_num\\nfixture,1\\n")
    (output / "masters.tsv").write_text("atlas\\troi_statistic\\tmaster_path\\ncabnp_volume\\tmean\\t" + str(output / "magnE_mean_clinical_master.csv") + "\\n")
''')
    interpreter.chmod(0o755)
    root = DIRECTORY.parents[2]
    environment = {**os.environ, "CABNP_REPO_ROOT": str(root), "CABNP_QUERY_PATH": str(query),
                   "CABNP_CLINICAL_PATH": str(clinical), "CABNP_ATLAS_PATH": str(atlas),
                   "CABNP_LUT_PATH": str(key), "CABNP_SUBJECT_SCAN_MAP": "",
                   "SIMNIBS_PYTHON": str(interpreter), "CABNP_TEST_CAPTURE": str(capture),
                   "CABNP_RESULTS_ROOT": str(tmp_path / "results root")}
    environment.pop("SLURM_JOB_ID", None)
    return root / "runners/analysis/cabnp/run.sh", environment, capture


def test_runner_dry_run_creates_nothing_and_preserves_repeated_options(runner_environment, tmp_path):
    runner, environment, capture = runner_environment
    output = tmp_path / "planned run"
    completed = subprocess.run(["bash", str(runner), "--dry-run", "--output-dir", str(output),
                                "--query-filter", "step=step_0", "--query-filter", "step=step_1",
                                "--exclude-roi", "1100", "--exclude-roi", "2030"],
                               cwd=tmp_path, env=environment, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    assert "--cpus-per-task=1" in completed.stdout
    assert "--mem=32G" in completed.stdout
    assert "--time=03:00:00" in completed.stdout
    assert "step=step_0" in completed.stdout and "step=step_1" in completed.stdout
    assert "--exclude-roi 1100" in completed.stdout and "--exclude-roi 2030" in completed.stdout
    assert not output.exists() and not capture.exists()
    assert not Path(environment["CABNP_RESULTS_ROOT"]).exists()


def test_local_runner_chains_stages_then_publishes_registry(runner_environment, tmp_path):
    runner, environment, capture = runner_environment
    output = tmp_path / "local run"
    completed = subprocess.run(["bash", str(runner), "--local", "--output-dir", str(output), "--exclude-roi", "1100"],
                               cwd=tmp_path, env=environment, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    commands = [json.loads(line) for line in capture.read_text().splitlines()]
    assert [Path(command[0]).name for command in commands] == ["prepare_inputs.py", "extract_roi_values.py", "prep_clinical_table.py"]
    assert commands[-1][-2:] == ["--exclude-roi", "1100"]
    assert (output / "masters.tsv").read_bytes() == (output / "clinical/masters.tsv").read_bytes()


def test_runner_reuses_existing_clinical_join_and_summary(runner_environment, tmp_path):
    runner, environment, capture = runner_environment
    master, summary = tmp_path / "saved.csv", tmp_path / "summary.csv"
    master.write_text("stub master")
    summary.write_text("stub summary")
    completed = subprocess.run(["bash", str(runner), "--local", "--output-dir", str(tmp_path / "reused"),
                                "--clinical-master", str(master), "--simulation-summary", str(summary)],
                               cwd=tmp_path, env=environment, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    commands = [json.loads(line) for line in capture.read_text().splitlines()]
    assert [Path(command[0]).name for command in commands] == ["extract_roi_values.py", "prep_clinical_table.py"]
    assert str(master) in commands[-1] and str(summary) in commands[0]


def test_spooled_runner_keeps_repository_paths_and_does_not_submit_nested_jobs(runner_environment, tmp_path):
    runner, environment, capture = runner_environment
    spool = tmp_path / "slurm spool" / "slurm_script"
    spool.parent.mkdir()
    spool.write_bytes(runner.read_bytes())
    binaries = tmp_path / "binaries"
    binaries.mkdir()
    scheduler = binaries / "sbatch"
    scheduler.write_text("#!/usr/bin/env bash\nexit 99\n")
    scheduler.chmod(0o755)
    environment.update(SLURM_JOB_ID="synthetic", PATH=str(binaries) + os.pathsep + environment["PATH"])
    output = tmp_path / "spooled run"
    completed = subprocess.run(["bash", str(spool), "--output-dir", str(output)],
                               cwd=tmp_path, env=environment, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    commands = [json.loads(line) for line in capture.read_text().splitlines()]
    assert all(Path(command[0]).parent == DIRECTORY for command in commands)
    assert (output / "masters.tsv").is_file()


def test_runner_forwards_all_roi_statistics_to_extraction_and_assembly(runner_environment, tmp_path):
    runner, environment, capture = runner_environment
    completed = subprocess.run([
        "bash", str(runner), "--local", "--output-dir", str(tmp_path / "statistics run"),
        "--roi-methods", "mean", "trimmean", "percentile", "--trim-percent", "5", "--percentile", "95",
    ], cwd=tmp_path, env=environment, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    commands = [json.loads(line) for line in capture.read_text().splitlines()]
    for command in commands[1:]:
        start = command.index("--roi-methods")
        assert command[start:start + 4] == ["--roi-methods", "mean", "trimmean", "percentile"]
        assert command[command.index("--trim-percent") + 1] == "5"
        assert command[command.index("--percentile") + 1] == "95"


def test_runner_statistics_environment_and_submission_forwarding(runner_environment, tmp_path):
    runner, environment, capture = runner_environment
    environment.update(CABNP_ROI_METHODS="trimmean percentile", CABNP_TRIM_PERCENT="7.5", CABNP_PERCENTILE="97")
    output = tmp_path / "statistics plan"
    completed = subprocess.run(["bash", str(runner), "--dry-run", "--output-dir", str(output)],
                               cwd=tmp_path, env=environment, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.count("--roi-methods trimmean percentile") == 3
    assert completed.stdout.count("--trim-percent 7.5") == 3
    assert completed.stdout.count("--percentile 97") == 3
    assert not output.exists() and not capture.exists()


@pytest.mark.parametrize("options", [
    ["--roi-methods"], ["--roi-methods", "unknown"], ["--roi-methods", "mean", "mean"],
    ["--trim-percent", "50"], ["--trim-percent", "nan"], ["--percentile", "101"],
    ["--percentile", "-1"],
])
def test_runner_rejects_invalid_statistics_before_creating_outputs(runner_environment, tmp_path, options):
    runner, environment, capture = runner_environment
    output = tmp_path / "invalid statistics"
    completed = subprocess.run(["bash", str(runner), "--dry-run", "--output-dir", str(output), *options],
                               cwd=tmp_path, env=environment, capture_output=True, text=True)
    assert completed.returncode == 2
    assert not output.exists() and not capture.exists()
