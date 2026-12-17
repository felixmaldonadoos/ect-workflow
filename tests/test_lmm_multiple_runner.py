"""Multiple full/null formulas share one bounded, report-compatible LMM job."""

from __future__ import annotations

import csv
from copy import deepcopy
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pandas as pd
import pytest

from test_hcp_lmm_workflow import clinical_master
from test_lmm_master_runner import ROOT, launcher


SCRIPT = ROOT / "runners/analysis/lmm_cgi_change_qoi/run_lmm_multiple.sh"


@pytest.fixture
def multiple_launcher(launcher):
    """Use real validation with stubbed scientific workers and Slurm steps."""
    table = clinical_master(all_configurations=False).assign(
        roi_statistic="mean",
        electrode_placement=["RUL", "RUL", "BT", "BT"] * 6,
    )
    for path in launcher.masters.values():
        table.to_csv(path, index=False)
    worker = Path(launcher.environment["SIMNIBS_PYTHON"])
    hybrid = launcher.root / "validation and worker interpreter"
    hybrid.write_text(f"#!{sys.executable}\n" + textwrap.dedent(f'''\
        import os
        from pathlib import Path
        import sys

        worker = {str(worker)!r}
        scientific = any(value.endswith('/cli/postprocessing/lmm.py') for value in sys.argv[1:])
        executable = worker if scientific else sys.executable
        os.execv(executable, [executable, *sys.argv[1:]])
    '''))
    hybrid.chmod(0o755)
    launcher.environment.update(SIMNIBS_PYTHON=str(hybrid))
    return launcher


def _calls(fixture):
    return [json.loads(line) for line in fixture.capture.read_text().splitlines()]


def _table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


@pytest.fixture
def formula_config(multiple_launcher):
    content = {
        # A batch always takes masters and atlas labels from its registry.
        "master_path": "/unused/stale/master.csv", "atlas": "unused_atlas",
        "field_name": "magnE_mean", "all_datasets": True,
        "experiments": [
            {"name": "baseline",
             "formula": "cgi_change ~ 1 + cgi_start + ef_sf + E + E:ef_sf + age + C(sex)",
             "null_formula": "cgi_change ~ 1 + cgi_start + ef_sf + age + C(sex)"},
            {"name": "placement", "sex_effect": "fixed",
             "formula": "cgi_change ~ electrode_placement + age:C(sex) + cgi_baseline + E + E:ef_sf",
             "null_formula": "cgi_change ~ electrode_placement + age:C(sex) + cgi_baseline"},
        ],
    }
    path = multiple_launcher.root / "formulas $(touch unwanted).json"
    path.write_text(json.dumps(content))
    return SimpleNamespace(path=path, content=content)


@pytest.fixture
def batch_driver():
    source = ROOT / "cli/postprocessing/lmm_multiple.py"
    specification = importlib.util.spec_from_file_location("multiple_lmm_batch_tests", source)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def _environment(fixture, overrides=None):
    environment = dict(fixture.environment)
    for name, value in (overrides or {}).items():
        if value is None:
            environment.pop(name, None)
        else:
            environment[name] = str(value)
    return environment


def _launch(fixture, config, *arguments, overrides=None, registry=None):
    return subprocess.run(
        ["bash", str(SCRIPT), str(registry or fixture.registry), "--config", str(config.path), *arguments],
        cwd=fixture.root, env=_environment(fixture, overrides), text=True, capture_output=True, timeout=120,
    )


def _plan(driver, fixture, config, overrides=None):
    return driver.build_batch_plan(
        fixture.registry, config.path, Path(fixture.environment["RESULTS_ROOT"]),
        run_id="test_plan", environment=_environment(fixture, overrides),
    )


def test_master_formula_link_product_uses_one_job_and_separate_analysis_logs(multiple_launcher, formula_config):
    fixture = multiple_launcher
    originals = {path: path.read_bytes() for path in fixture.masters.values()}
    state_path = fixture.root / "multiple_pool.json"
    completed = _launch(fixture, formula_config, overrides={
        "LINK_FUNCTIONS": "identity log", "SLURM_NTASKS": "2", "LMM_POOL_STATE": str(state_path),
    })
    assert completed.returncode == 0, completed.stdout + completed.stderr
    calls = _calls(fixture)
    assert len(calls) == 12
    expected = {f"{master}_{formula}{suffix}" for master in fixture.masters
                for formula in ("baseline", "placement") for suffix in ("", "_log")}
    assert {call["options"]["--analysis-name"] for call in calls} == expected
    assert len({call["results_dir"] for call in calls}) == 1
    batch = Path(calls[0]["results_dir"])
    assert batch.name.startswith("lmm_multiple_")
    assert (batch / "input_masters.tsv").read_bytes() == fixture.registry.read_bytes()
    assert len(_table(batch / "masters.tsv")) == 3
    inventory = _table(batch / "analyses.tsv")
    assert len(inventory) == 12
    assert {row["analysis"] for row in inventory} == expected
    assert {row["formula_name"] for row in inventory} == {"baseline", "placement"}
    assert {row["distribution_family"] for row in inventory} == {"gaussian"}
    assert set((batch / "analysis_names.txt").read_text().splitlines()) == expected
    plan = json.loads((batch / "plan.json").read_text())
    assert plan["n_analyses"] == 12
    assert {row["analysis"] for row in plan["analyses"]} == expected
    assert (batch / "input_formula_experiments.json").read_bytes() == formula_config.path.read_bytes()
    assert plan["inputs"]["config"]["path"] == str(formula_config.path)
    assert plan["inputs"]["config"]["sha256"] == sha256(formula_config.path.read_bytes()).hexdigest()
    assert plan["inputs"]["masters_tsv"]["sha256"] == sha256(fixture.registry.read_bytes()).hexdigest()
    for call in calls:
        options = call["options"]
        name = options["--analysis-name"]
        experiment = formula_config.content["experiments"][1 if "_placement" in name else 0]
        assert options["--formula"] == experiment["formula"]
        assert options["--null-formula"] == experiment["null_formula"]
        assert options["--sex-effect"] == experiment.get("sex_effect", "both")
        assert options["--link-function"] == ("log" if name.endswith("_log") else "identity")
        source = name.removesuffix("_log").removesuffix("_" + experiment["name"])
        assert options["--master-path"] == str(fixture.masters[source])
        assert options["--atlas"] == source.removesuffix("_mean")
        assert "--all-datasets" in call["flags"]
        assert "--workers" not in options and "--srun" not in call["flags"]
        assert "stdout:" + name in (batch / "logs" / f"{name}.out").read_text()
        assert "stderr:" + name in (batch / "logs" / f"{name}.err").read_text()
        saved_args = (batch / "commands" / f"{name}.args").read_bytes().split(b"\0")
        assert options["--formula"].encode() in saved_args
        assert options["--null-formula"].encode() in saved_args
        assert (batch / "lmm" / name / "summary.json").is_file()
    state = json.loads(state_path.read_text())
    assert state["peak"] == 2 and state["active"] == 0
    assert set(state["started"]) == set(state["finished"]) == expected
    assert len(fixture.srun_capture.read_text().splitlines()) == 12
    assert all(path.read_bytes() == content for path, content in originals.items())
    assert not (fixture.root / "unwanted").exists()


def test_serial_prepare_only_retains_logs_and_exact_quoted_formula(multiple_launcher, formula_config):
    fixture = multiple_launcher
    experiment = formula_config.content["experiments"][0]
    experiment["formula"] = "cgi_change ~ E + age + C(sex, Treatment(reference='F'))"
    experiment["null_formula"] = "cgi_change ~ age + C(sex, Treatment(reference='F'))"
    formula_config.path.write_text(json.dumps(formula_config.content))
    completed = _launch(fixture, formula_config, "--prepare-only")
    assert completed.returncode == 0, completed.stdout + completed.stderr
    calls = _calls(fixture)
    assert len(calls) == 6
    assert not fixture.srun_capture.exists()
    batch = Path(calls[0]["results_dir"])
    for call in calls:
        assert "--prepare-only" in call["flags"]
        name = call["options"]["--analysis-name"]
        assert (batch / "logs" / f"{name}.out").is_file()
        if name.endswith("_baseline"):
            assert call["options"]["--formula"] == experiment["formula"]
            assert call["options"]["--null-formula"] == experiment["null_formula"]


def test_dry_run_is_json_without_writes_workers_or_slurm_allocation(multiple_launcher, formula_config):
    fixture = multiple_launcher
    completed = _launch(fixture, formula_config, "--dry-run", overrides={
        "SLURM_JOB_ID": None, "SLURM_NTASKS": "8", "LINK_FUNCTIONS": "identity log",
    })
    assert completed.returncode == 0, completed.stdout + completed.stderr
    plan = json.loads(completed.stdout)
    assert plan["n_analyses"] == 12
    assert all(item["master_path"] != formula_config.content["master_path"] for item in plan["analyses"])
    assert all(item["atlas"] != "unused_atlas" for item in plan["analyses"])
    assert not fixture.capture.exists() and not fixture.srun_capture.exists()
    assert not Path(fixture.environment["RESULTS_ROOT"]).exists()


def test_registry_and_config_environment_fallbacks_work(multiple_launcher, formula_config):
    fixture = multiple_launcher
    completed = subprocess.run(
        ["bash", str(SCRIPT), "--dry-run"], cwd=fixture.root,
        env=_environment(fixture, {"FORMULA_CONFIG": formula_config.path}),
        text=True, capture_output=True, timeout=120,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert json.loads(completed.stdout)["n_analyses"] == 6
    assert not Path(fixture.environment["RESULTS_ROOT"]).exists()


def test_script_stops_on_invalid_formula_before_staging_or_launching(multiple_launcher, formula_config):
    formula_config.content["experiments"][0]["formula"] = "cgi_change ~ E + ("
    formula_config.path.write_text(json.dumps(formula_config.content))
    completed = _launch(multiple_launcher, formula_config)
    assert completed.returncode != 0
    assert not multiple_launcher.capture.exists()
    assert not Path(multiple_launcher.environment["RESULTS_ROOT"]).exists()


@pytest.mark.parametrize("tasks", ["0", "many", "2"])
def test_invalid_or_unallocated_parallel_execution_fails_before_outputs(multiple_launcher, formula_config, tasks):
    completed = _launch(multiple_launcher, formula_config, overrides={
        "SLURM_JOB_ID": None, "SLURM_NTASKS": tasks,
    })
    assert completed.returncode != 0
    assert not multiple_launcher.capture.exists()
    assert not Path(multiple_launcher.environment["RESULTS_ROOT"]).exists()


def test_entry_overrides_and_shared_defaults_resolve_before_launch(batch_driver, multiple_launcher, formula_config):
    fixture = multiple_launcher
    content = formula_config.content
    content["link_function"] = "log"
    content["experiments"][1]["link_function"] = "identity"
    formula_config.path.write_text(json.dumps(content))
    plan = _plan(batch_driver, fixture, formula_config, {"LINK_FUNCTIONS": None, "SEX_EFFECT": "random"})
    assert plan["n_analyses"] == 6
    for item in plan["analyses"]:
        assert item["sex_effect"] == ("fixed" if item["formula_name"] == "placement" else "random")
        assert item["link_function"] == ("identity" if item["formula_name"] == "placement" else "log")
    explicit = _plan(batch_driver, fixture, formula_config, {"LINK_FUNCTIONS": "identity log"})
    assert explicit["n_analyses"] == 9
    assert not Path(fixture.environment["RESULTS_ROOT"]).exists()


def test_preset_formulas_and_features_inherit_without_forcing_explicit_pairs(batch_driver, multiple_launcher, formula_config):
    content = formula_config.content
    content["features"] = ["lh.V1"]
    content["experiments"] = [{"name": "preset", "sex_effect": "fixed", "include_baseline": False,
                               "include_ef_interaction": False, "age_sex_interaction": True}]
    formula_config.path.write_text(json.dumps(content))
    plan = _plan(batch_driver, multiple_launcher, formula_config)
    for item in plan["analyses"]:
        arguments = item["arguments"]
        assert "--formula" not in arguments and "--null-formula" not in arguments
        assert {"--no-baseline", "--no-ef-interaction", "--age-sex-interaction"}.issubset(arguments)
        assert arguments[arguments.index("--features") + 1] == "lh.V1"


@pytest.mark.parametrize("change", [
    lambda c: c.update(experiments=[]),
    lambda c: c.update(all_datasets=False),
    lambda c: c["experiments"][1].update(name="baseline"),
    lambda c: c["experiments"][0].update(name="../unsafe"),
    lambda c: c["experiments"][0].pop("null_formula"),
    lambda c: c["experiments"][0].update(formula="cgi_change ~ E + ("),
    lambda c: c["experiments"][0].update(sex_effect="invalid"),
    lambda c: c["experiments"][0].update(link_function="logit"),
    lambda c: c["experiments"][0].update(include_baseline=False),
    lambda c: c.update(features=["lh.V1", "lh.V1"]),
])
def test_invalid_experiments_fail_before_outputs_or_workers(batch_driver, multiple_launcher, formula_config, change):
    change(formula_config.content)
    formula_config.path.write_text(json.dumps(formula_config.content))
    with pytest.raises((ValueError, FileExistsError)):
        _plan(batch_driver, multiple_launcher, formula_config)
    assert not Path(multiple_launcher.environment["RESULTS_ROOT"]).exists()
    assert not multiple_launcher.capture.exists()


def test_duplicate_normalized_models_and_expanded_name_collisions_fail(batch_driver, multiple_launcher, formula_config):
    original = deepcopy(formula_config.content)
    duplicate = deepcopy(original["experiments"][0])
    duplicate.update(name="copied", sex_effect="both")
    formula_config.content["experiments"] = [original["experiments"][0], duplicate]
    formula_config.path.write_text(json.dumps(formula_config.content))
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        _plan(batch_driver, multiple_launcher, formula_config)
    original["experiments"][1]["name"] = "baseline_log"
    formula_config.path.write_text(json.dumps(original))
    with pytest.raises(ValueError, match="collision|[Dd]uplicate"):
        _plan(batch_driver, multiple_launcher, formula_config, {"LINK_FUNCTIONS": "identity log"})
    assert not Path(multiple_launcher.environment["RESULTS_ROOT"]).exists()


@pytest.mark.parametrize("links", ["", "identity identity", "logit"])
def test_invalid_link_lists_are_rejected_before_outputs(batch_driver, multiple_launcher, formula_config, links):
    with pytest.raises(ValueError):
        _plan(batch_driver, multiple_launcher, formula_config, {"LINK_FUNCTIONS": links})
    assert not Path(multiple_launcher.environment["RESULTS_ROOT"]).exists()


def test_worker_failure_propagates_after_waiting_for_active_outer_steps(multiple_launcher, formula_config):
    fixture = multiple_launcher
    state_path = fixture.root / "failure_pool.json"
    completed = _launch(fixture, formula_config, overrides={
        "SLURM_NTASKS": "2", "LMM_POOL_STATE": state_path,
        "LMM_RUNNER_FAIL": "mni_yeo2011_mean_baseline",
    })
    assert completed.returncode != 0
    state = json.loads(state_path.read_text())
    assert state["peak"] <= 2 and state["active"] == 0
    assert "mni_yeo2011_mean_baseline" in state["finished"]
    assert "complete:" not in completed.stdout.lower()


@pytest.mark.parametrize("normalization", ["as-is", "normalized"])
def test_real_single_master_formula_uses_frozen_fixed_fit_and_report(tmp_path, normalization):
    master = tmp_path / "saved master.csv"
    clinical_master(all_configurations=False).assign(roi_statistic="mean", magnE_mean_brain_mean=10.0).to_csv(master, index=False)
    registry = tmp_path / "masters.tsv"
    registry.write_text(f"atlas\troi_statistic\tmaster_path\nhcp_parcel\tmean\t{master}\n")
    config = tmp_path / "formulas.json"
    config.write_text(json.dumps({"experiments": [{
        "name": "tiny", "sex_effect": "fixed",
        "formula": "cgi_change ~ 1 + cgi_start + ef_sf + E + age + C(sex)",
        "null_formula": "cgi_change ~ 1 + cgi_start + ef_sf + age + C(sex)",
    }]}))
    results = tmp_path / "results"
    environment = {**os.environ, "ECT_WORKFLOW_ROOT": str(ROOT), "SIMNIBS_PYTHON": sys.executable,
                   "RESULTS_ROOT": str(results), "SEX_EFFECT": "both", "LINK_FUNCTIONS": "identity",
                   "FIELD_NAME": "magnE_mean", "GLOBAL_FIELD_NORMALIZATION": normalization,
                   "SLURM_NTASKS": "1", "SLURM_JOB_ID": "tiny_test", "PYTHONDONTWRITEBYTECODE": "1",
                   "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MPLBACKEND": "Agg"}
    completed = subprocess.run(["bash", str(SCRIPT), str(registry), "--config", str(config)],
                               cwd=tmp_path, env=environment, text=True, capture_output=True, timeout=120)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    batches = list(results.glob("lmm_multiple_*"))
    assert len(batches) == 1
    batch = batches[0]
    suffix = "" if normalization == "as-is" else "_normalized"
    run = batch / f"lmm/hcp_parcel_mean_tiny{suffix}"
    manifest = json.loads((run / "run.json").read_text())
    assert len(manifest["tasks"]) == 1 and manifest["sex_effects"] == ["fixed"]
    assert json.loads((run / "summary.json").read_text())["status"] == "complete"
    statuses = pd.read_csv(run / "fit_status.csv")
    assert statuses.status.eq("ok").all()
    assert statuses.normed_global_field.eq(normalization == "normalized").all()
    assert (run / "runtime/cli/hcp/lmm.py").is_file()
    report = tmp_path / "report"
    rendered = subprocess.run([sys.executable, "-B", str(ROOT / "cli/postprocessing/report.py"),
                               "--lmm-run", str(batch), "--output-dir", str(report)],
                              cwd=tmp_path, env=environment, text=True, capture_output=True, timeout=120)
    assert rendered.returncode == 0, rendered.stdout + rendered.stderr
    report_manifest = json.loads((report / "manifest.json").read_text())
    assert report_manifest["counts"]["lmm_fit_rows"] == 2
    assert (report / "index.html").is_file()


def test_global_field_mode_precedence_and_batch_product(batch_driver, multiple_launcher, formula_config):
    fixture = multiple_launcher
    for path in fixture.masters.values():
        table = pd.read_csv(path)
        table["magnE_mean_brain_mean"] = 10.0
        table.to_csv(path, index=False)
    content = formula_config.content
    content["global_field_normalization"] = "normalized"
    content["experiments"][1]["global_field_normalization"] = "as-is"
    formula_config.path.write_text(json.dumps(content))
    shared = _plan(batch_driver, fixture, formula_config, {"GLOBAL_FIELD_NORMALIZATION": None})
    assert [item["global_field_normalization"] for item in shared["analyses"]] == ["normalized", "as-is"] * 3
    result = _plan(batch_driver, fixture, formula_config, {
        "GLOBAL_FIELD_NORMALIZATION": "both", "LINK_FUNCTIONS": "identity log",
    })
    assert result["n_masters"] == 3 and result["n_analyses"] == 18
    for item in result["analyses"]:
        mode = item["global_field_normalization"]
        arguments = item["arguments"]
        assert arguments[arguments.index("--global-field-normalization") + 1] == mode
        prefix = f"{item['atlas']}_mean_{item['formula_name']}"
        expected = prefix + ("" if mode == "as-is" else f"_{mode}")
        if item["link_function"] == "log":
            expected += "_log"
        assert item["analysis"] == expected


def test_same_formula_can_compare_distinct_global_field_representations(batch_driver, multiple_launcher, formula_config):
    content = formula_config.content
    original = deepcopy(content["experiments"][0])
    original.update(sex_effect="fixed", global_field_normalization="raw")
    normalized = {**original, "name": "relative", "global_field_normalization": "normalized"}
    content["experiments"] = [original, normalized]
    for path in multiple_launcher.masters.values():
        table = pd.read_csv(path).assign(magnE_mean_brain_mean=10.0)
        table.to_csv(path, index=False)
    formula_config.path.write_text(json.dumps(content))
    result = _plan(batch_driver, multiple_launcher, formula_config)
    assert result["n_analyses"] == 6
    assert {item["global_field_normalization"] for item in result["analyses"]} == {"raw", "normalized"}


@pytest.mark.parametrize("where", ["shared", "experiment", "environment"])
def test_invalid_global_field_normalization_rejected_before_batch(batch_driver, multiple_launcher, formula_config, where):
    environment = {}
    if where == "environment":
        environment["GLOBAL_FIELD_NORMALIZATION"] = "unsupported"
    else:
        target = formula_config.content if where == "shared" else formula_config.content["experiments"][0]
        target["global_field_normalization"] = "unsupported"
    formula_config.path.write_text(json.dumps(formula_config.content))
    with pytest.raises(ValueError, match="global_field_normalization"):
        _plan(batch_driver, multiple_launcher, formula_config, environment)
    assert not Path(multiple_launcher.environment["RESULTS_ROOT"]).exists()
