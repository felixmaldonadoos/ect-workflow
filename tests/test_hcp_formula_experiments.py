"""Plan multiple formula pairs with temporary inputs and mocked execution."""

from __future__ import annotations

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


REPO = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("hcp_formula_experiments", REPO / "cli/hcp/formula_experiments.py")
driver = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(driver)


@pytest.fixture
def config(tmp_path, monkeypatch):
    master = tmp_path / "saved master.csv"
    master.write_text("synthetic fixture\n")
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "results"))
    return {"master_path": str(master), "field_name": "magnE_mean", "all_datasets": True,
            "experiments": [
                {"name": "first", "sex_effect": "fixed",
                 "formula": "cgi_change ~ cgi_baseline + ef_sf + E + age + C(sex)",
                 "null_formula": "cgi_change ~ cgi_baseline + ef_sf + age + C(sex)"},
                {"name": "second", "sex_effect": "fixed",
                 "formula": "cgi_change ~ ef_sf + E + E:ef_sf + age * C(sex)",
                 "null_formula": "cgi_change ~ ef_sf + age * C(sex)"},
            ]}


def plan(config, **kwargs):
    return driver.build_experiment_plan(config, "experiment_test", **kwargs)


def test_editable_checked_in_config_accepts_explicit_formula_pairs(config):
    source = REPO / "resources/config/hcp_lmm_formula_experiments.json"
    examples = json.loads(source.read_text())
    examples["master_path"] = config["master_path"]
    result = plan(examples)
    assert result["n_experiments"] == len(examples["experiments"])
    for original, experiment in zip(examples["experiments"], result["experiments"]):
        assert experiment["formula"] == original["formula"]
        assert experiment["null_formula"] == original["null_formula"]
        assert experiment["sex_effect"] == original.get("sex_effect", "fixed")
        assert "--dry-run" in experiment["command"]


def test_arbitrary_formula_pair_is_not_limited_to_presets(config):
    formula = "cgi_change ~ ef_sf + E + E:age + age + C(sex)"
    null = "cgi_change ~ ef_sf + age + C(sex)"
    config["experiments"] = [{"name": "custom", "sex_effect": "fixed", "formula": formula,
                              "null_formula": null}]
    experiment = plan(config)["experiments"][0]
    assert experiment["formula"] == formula and experiment["null_formula"] == null
    command = experiment["command"]
    assert command[command.index("--formula") + 1] == formula
    assert command[command.index("--null-formula") + 1] == null
    assert "--baseline" not in command and "--ef-interaction" not in command


def test_preset_options_remain_an_optional_shorthand(config):
    config["experiments"] = [{"name": "preset", "sex_effect": "fixed", "include_baseline": False,
                              "include_ef_interaction": False, "age_sex_interaction": True}]
    experiment = plan(config)["experiments"][0]
    assert "--no-baseline" in experiment["command"]
    assert "--no-ef-interaction" in experiment["command"]
    assert "--age-sex-interaction" in experiment["command"]
    assert "E:ef_sf" not in experiment["formula"]


def test_load_resolves_master_relative_to_config_without_writes(config, tmp_path):
    config["master_path"] = "saved master.csv"
    path = tmp_path / "experiments.json"
    path.write_text(json.dumps(config))
    loaded = driver.load_experiment_config(path)
    assert loaded["master_path"] == str(tmp_path / "saved master.csv")
    assert not (tmp_path / "results").exists()


@pytest.mark.parametrize("mode", ["dry-run", "prepare-only", "submit"])
def test_requested_mode_executes_directly_without_implicit_preflights(config, mode):
    prepared = plan(config, mode=mode)
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        assert kwargs == {"capture_output": True, "text": True}
        return SimpleNamespace(returncode=0, stdout="stub result\n", stderr="")

    result = driver.execute_experiment_plan(prepared, runner=fake_run)
    assert len(calls) == 2
    assert [command[2] for command in calls] == ["experiment_test_first", "experiment_test_second"]
    if mode == "dry-run":
        assert all("--dry-run" in command for command in calls)
        assert result["executions"] == [] and len(result["preflights"]) == 2
    else:
        assert all("--dry-run" not in command for command in calls)
        assert all(("--prepare-only" in command) == (mode == "prepare-only") for command in calls)
        assert result["preflights"] == [] and len(result["executions"]) == 2


def test_explicit_failed_preview_never_executes_mutating_commands(config):
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=1 if len(calls) == 2 else 0,
                               stdout="", stderr="bad model design")

    with pytest.raises(RuntimeError, match="second dry-run failed"):
        driver.execute_experiment_plan(plan(config, mode="dry-run"), runner=fake_run)
    assert len(calls) == 2 and all("--dry-run" in command for command in calls)


def test_submission_is_immediate_and_prints_job_receipts(config):
    calls, messages = [], []

    def fake_run(command, **kwargs):
        calls.append(command)
        assert "--dry-run" not in command
        return SimpleNamespace(returncode=0, stdout=f"Submitted preparation job {100 + len(calls)}\n", stderr="")

    result = driver.execute_experiment_plan(plan(config, mode="submit"), runner=fake_run,
                                            progress=messages.append)
    assert len(calls) == 2 and result["preflights"] == []
    assert messages == ["submit: first", "Submitted preparation job 101",
                        "submit: second", "Submitted preparation job 102"]


def test_invalid_patsy_syntax_fails_before_execution(config):
    config["experiments"][0]["formula"] = "cgi_change ~ E + ("
    with pytest.raises(ValueError):
        plan(config)


@pytest.mark.parametrize("change", [
    lambda c: c.update(all_datasets=False),
    lambda c: c.update(unknown=True),
    lambda c: c.update(experiments=[]),
    lambda c: c["experiments"][0].update(name="../unsafe"),
    lambda c: c["experiments"][1].update(name="first"),
    lambda c: c["experiments"][0].pop("null_formula"),
    lambda c: c["experiments"][0].update(include_baseline=False),
    lambda c: c["experiments"][0].update(sex_effect=["fixed"]),
    lambda c: c.update(features=["lh.V1", "lh.V1"]),
])
def test_invalid_configs_are_rejected_without_output(config, change):
    change(config)
    with pytest.raises(ValueError):
        plan(config)


def test_duplicate_json_keys_are_rejected(tmp_path):
    source = tmp_path / "bad.json"
    source.write_text('{"master_path":"a", "master_path":"b", "experiments":[]}')
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        driver.load_experiment_config(source)


def test_existing_experiment_run_is_rejected(config):
    directory = driver.lmm_run_dir("experiment_test_second")
    directory.mkdir(parents=True)
    with pytest.raises(FileExistsError):
        plan(config)


def test_default_mode_is_preview_and_execution_modes_are_exclusive():
    args = driver.parse_args(["--config", "experiments.json", "--analysis-prefix", "trial"])
    assert args.mode == "dry-run"
    with pytest.raises(SystemExit):
        driver.parse_args(["--config", "experiments.json", "--analysis-prefix", "trial",
                           "--prepare-only", "--submit"])


def test_link_defaults_inheritance_and_experiment_override_reach_commands(config):
    defaults = plan(config)
    assert all(item["link_function"] == "identity" for item in defaults["experiments"])
    config.update(link_function="log", atlas="hcp_parcel")
    config["experiments"][1]["link_function"] = "identity"
    result = plan(config)
    assert [item["link_function"] for item in result["experiments"]] == ["log", "identity"]
    for item in result["experiments"]:
        command = item["command"]
        assert command[command.index("--link-function") + 1] == item["link_function"]
        assert command[command.index("--atlas") + 1] == "hcp_parcel"
        for pair in item["model_specifications"].values():
            assert pair["full"]["link_function"] == pair["null"]["link_function"] == item["link_function"]


@pytest.mark.parametrize("where", ["shared", "experiment"])
def test_invalid_link_is_rejected_before_output(config, where):
    target = config if where == "shared" else config["experiments"][0]
    target["link_function"] = "logit"
    with pytest.raises(ValueError, match="link_function"):
        plan(config)


def test_main_uses_only_mocked_preflights_by_default(config, tmp_path, monkeypatch, capsys):
    source = tmp_path / "config.json"
    source.write_text(json.dumps(config))
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout="validated", stderr="")

    monkeypatch.setattr(driver.subprocess, "run", fake_run)
    assert driver.main(["--config", str(source), "--analysis-prefix", "trial"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["mode"] == "dry-run" and len(calls) == 2
    assert all("--dry-run" in command for command in calls)
    assert not (tmp_path / "results").exists()


def test_global_field_modes_inherit_override_and_expand_before_link_suffix(config):
    config.update(global_field_normalization="normalized", link_function="log")
    config["experiments"][1]["global_field_normalization"] = "as-is"
    shared = plan(config, environment={})
    assert [item["analysis_name"] for item in shared["experiments"]] == [
        "experiment_test_first_normalized_log", "experiment_test_second"]
    result = plan(config, environment={"GLOBAL_FIELD_NORMALIZATION": "both"})
    assert result["n_experiments"] == 3
    assert [item["analysis_name"] for item in result["experiments"]] == [
        "experiment_test_first_raw_log", "experiment_test_first_normalized_log", "experiment_test_second"]
    assert [item["global_field_normalization"] for item in result["experiments"]] == ["raw", "normalized", "as-is"]
    for item in result["experiments"]:
        command = item["command"]
        assert command[command.index("--global-field-normalization") + 1] == item["global_field_normalization"]


@pytest.mark.parametrize("where", ["shared", "experiment", "environment"])
def test_invalid_global_field_mode_is_rejected_before_execution(config, where):
    environment = {}
    if where == "environment":
        environment["GLOBAL_FIELD_NORMALIZATION"] = "unsupported"
    else:
        target = config if where == "shared" else config["experiments"][0]
        target["global_field_normalization"] = "unsupported"
    with pytest.raises(ValueError, match="global_field_normalization"):
        plan(config, environment=environment)


def test_global_field_expansion_detects_colliding_experiment_names(config):
    config["experiments"][0]["global_field_normalization"] = "normalized"
    config["experiments"][1]["name"] = "first_normalized"
    with pytest.raises(ValueError, match="collision"):
        plan(config, environment={})


def test_loaded_config_retains_environment_override_of_inherited_mode(config, tmp_path):
    config["global_field_normalization"] = "normalized"
    config["experiments"][1]["global_field_normalization"] = "as-is"
    source = tmp_path / "experiments.json"
    source.write_text(json.dumps(config))
    loaded = driver.load_experiment_config(source, environment={})
    result = plan(loaded, environment={"GLOBAL_FIELD_NORMALIZATION": "both"})
    assert [item["global_field_normalization"] for item in result["experiments"]] == [
        "raw", "normalized", "as-is"]
    loaded_with_environment = driver.load_experiment_config(
        source, environment={"GLOBAL_FIELD_NORMALIZATION": "both"})
    restored_shared = plan(loaded_with_environment, environment={})
    assert [item["global_field_normalization"] for item in restored_shared["experiments"]] == [
        "normalized", "as-is"]
