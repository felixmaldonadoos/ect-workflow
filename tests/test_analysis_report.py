"""Saved-result reports preserve inference validity and every configuration."""

from __future__ import annotations

import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "cli/postprocessing/report.py"


def write_csv(path, rows, *, delimiter=","):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter=delimiter)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def report_data(output):
    html = (output / "index.html").read_text(encoding="utf-8")
    match = re.search(
        r'<script\b(?=[^>]*\bid=["\']report-data["\'])[^>]*>(.*?)</script\s*>',
        html, re.S | re.I,
    )
    assert match, "The offline report must embed its complete review data"
    return json.loads(match.group(1))


@pytest.fixture
def saved_runs(tmp_path):
    spearman = tmp_path / "saved Spearman"
    lmm = tmp_path / "saved LMM"
    name = "atlas_with_underscores_percentile_95"
    source = str(tmp_path / "unavailable source masters" / "clinical.csv")
    master_hash = "a" * 64
    registration = {
        "analysis": name, "atlas": "atlas_with_underscores",
        "roi_statistic": "percentile_95", "master_path": source,
    }
    write_csv(spearman / "masters.tsv", [registration], delimiter="\t")
    write_csv(lmm / "masters.tsv", [registration], delimiter="\t")
    configuration = {
        "asf": "asf_5", "dataset_root": "all_datasets", "roi_level": "parcel",
        "roi_statistic": "percentile_95", "normalization_method": "none",
        "model_type_dir": "skin_single", "step": "step_9", "threshold": "80",
        "field_name": "magnE_mean",
    }
    correlations = []
    for roi, value_type, rho, p_value, p_permutation in [
        ("lh.ROI_A", "raw", .4, .01, .08),
        ("rh.ROI_B", "raw", -.2, .20, .90),
        ("lh.ROI_A", "scaled", .3, .04, .02),
        ("rh.ROI_B", "scaled", .35, .03, .04),
    ]:
        correlations.append({
            **configuration, "x": f"magnE_mean_{'scaled_' if value_type == 'scaled' else ''}{roi}",
            "y": "cgi_change", "feature_roi_org": roi, "feature_roi_name": f"Name of {roi}",
            "feature_hemi": "LH" if roi.startswith("lh.") else "RH",
            "value_type": value_type, "n": "35", "n_people": "26",
            "rho": str(rho), "p_value": str(p_value), "p_permutation": str(p_permutation),
            "group_id": "group_0001", "permutation_seed": "42",
            "source_master_path": source, "source_master_sha256": master_hash,
        })
    spear_dir = spearman / name
    write_csv(spear_dir / "spearman.csv", correlations)
    # These are copies of the same results and must never be ingested again.
    write_csv(spear_dir / "spearman_raw.csv", correlations[:2])
    write_csv(spear_dir / "spearman_scaled.csv", correlations[2:])
    write_json(spear_dir / "manifest.json", {
        "status": "complete", "source_master_path": source,
        "source_master_sha256": master_hash, "n_hypotheses": 4,
        "settings": {"outcome": "cgi_change"},
    })
    lmm_dir = lmm / "lmm" / name
    fits = []
    for roi, sex_model, valid in [
        ("lh.ROI_A", "fixed", True), ("rh.ROI_B", "fixed", True),
        ("lh.ROI_A", "random", False),
    ]:
        fits.append({
            **configuration, "configuration_id": "configuration_0001",
            "feature_id": roi, "roi_name": roi, "model_id": f"model_{sex_model}",
            "sex_effect_choice": sex_model, "n_series": "35", "n_people": "26",
            "n_observations": "35", "status": "ok" if valid else "failed",
            "converged": "True", "fit_backend": "ols" if valid else "mixedlm",
            "warnings": "", "error": "" if valid else "Invalid fixed-effect covariance",
            "error_type": "" if valid else "RuntimeError", "aic": "100",
            "full_formula": "cgi_change ~ E + E:ef_sf + age",
        })
    coefficients = []
    for fit in fits[:2]:
        for term, estimate, p_value in [("E", .1, .04), ("E:ef_sf", -.002, .20)]:
            if fit["feature_id"] == "rh.ROI_B":
                estimate *= 3
            coefficients.append({
                **{key: fit[key] for key in [
                    "configuration_id", "asf", "dataset_root", "model_type_dir", "step",
                    "threshold", "field_name", "roi_statistic", "feature_id", "roi_name",
                    "sex_effect_choice", "model_id", "n_series", "n_people",
                ]},
                "term": term, "estimate": str(estimate), "std_error": ".01",
                "wald_z": "2", "p_value": str(p_value), "ci_low": "-.1", "ci_high": ".3",
            })
    comparisons = [{
        **fit, "is_null": "False", "aic_eligible": "True",
        "aic_provisional": str(fit["sex_effect_choice"] == "random"),
        "aic_comparison_available": "True", "delta_aic_vs_null": "-2",
        "delta_aic": "0", "aic_weight": ".6", "aic_rank_within_configuration": "1",
        "ineligible_reasons": "[]", "caveats": "[]",
    } for fit in fits]
    comparisons.extend({
        **comparisons[index], "feature_id": "__null__", "roi_name": "__null__",
        "is_null": "True", "delta_aic_vs_null": "0", "aic": "102",
    } for index in [0, 2])
    write_csv(lmm_dir / "fit_status.csv", fits)
    write_csv(lmm_dir / "coefficients.csv", coefficients)
    write_csv(lmm_dir / "aic/comparisons.csv", comparisons)
    # Intermediate fits duplicate aggregate rows and must be ignored by reporting.
    write_csv(lmm_dir / "fits/fixed/configuration_0001/fit_status.csv", fits[:2])
    write_csv(lmm_dir / "fits/fixed/configuration_0001/coefficients.csv", coefficients)
    write_json(lmm_dir / "run.json", {
        "analysis_name": name, "roi_statistic": "percentile_95", "status": "prepared",
        "inputs": {"master_path": {"path": source, "sha256": master_hash}},
        "outcome": "cgi_change", "planned_feature_fits": 3,
        "arguments": {"field_name": "magnE_mean", "all_datasets": True},
        "configurations": [{**configuration, "configuration_id": "configuration_0001"}],
    })
    write_json(lmm_dir / "summary.json", {
        "status": "complete", "roi_statistic": "percentile_95", "attempted_feature_fits": 3,
    })
    return SimpleNamespace(spearman=spearman, lmm=lmm, name=name, source=source,
                           spear_dir=spear_dir, lmm_dir=lmm_dir,
                           output=tmp_path / "review report", correlations=correlations,
                           fits=fits, coefficients=coefficients, comparisons=comparisons)


def build(saved_runs, **options):
    from simnibs_parcel_analysis.analysis_report import build_report
    return build_report(saved_runs.spearman, saved_runs.lmm, saved_runs.output, **options)


def test_consolidates_only_final_tables_and_keeps_every_hypothesis(saved_runs):
    manifest = build(saved_runs)
    assert manifest["counts"]["spearman_rows"] == 4
    assert manifest["counts"]["lmm_fit_rows"] == 3
    assert manifest["counts"]["lmm_coefficient_rows"] == 4
    assert len(read_csv(saved_runs.output / "spearman.csv")) == 4
    assert len(read_csv(saved_runs.output / "lmm_fits.csv")) == 3
    assert len(read_csv(saved_runs.output / "lmm_coefficients.csv")) == 4
    correlations = read_csv(saved_runs.output / "spearman.csv")
    assert {row["permutation_seed"] for row in correlations} == {"42"}
    assert any(float(row["p_value"]) > .05 for row in correlations)
    assert all(row["source_table"].endswith("spearman.csv") for row in correlations)
    assert all(int(row["source_row"]) > 0 for row in correlations)
    for filename in ["overview.csv", "roi_stability.csv", "provenance.csv", "manifest.json", "index.html"]:
        assert (saved_runs.output / filename).is_file()
    data = report_data(saved_runs.output)
    assert {row["atlas"] for row in data["spearman"]} == {"atlas_with_underscores"}
    assert {row["roi_statistic"] for row in data["lmm"]} == {"percentile_95"}


def test_failed_converged_fits_remain_visible_without_coefficient_inference(saved_runs):
    build(saved_runs)
    data = report_data(saved_runs.output)
    failed = [row for row in data["lmm"] if row["status"] == "failed"]
    assert len(failed) == 1
    assert failed[0]["converged"] is True
    assert not failed[0]["terms"]
    assert failed[0]["aic_eligible"] is True
    assert failed[0]["aic_provisional"] is True
    assert failed[0]["delta_aic_vs_null"] == -2
    assert len(data["lmm"]) == 3, "Null references must not become ROI results"
    valid = [row for row in data["lmm"] if row["status"] == "ok"]
    assert all(set(row["terms"]) == {"E", "E:ef_sf"} for row in valid)
    estimates = {row["roi"]: row["terms"]["E"]["estimate"] for row in valid}
    assert estimates == pytest.approx({"lh.ROI_A": .1, "rh.ROI_B": .3})


def test_default_significance_uses_ordinary_p_values_not_permutations(saved_runs):
    build(saved_runs)
    data = report_data(saved_runs.output)
    assert data["summary"]["alpha"] == .05
    assert data["summary"]["fdr_method"] == "none"
    spear = [row for row in data["overview"] if row["kind"] == "spearman"]
    assert sum(row["n_significant"] for row in spear) == 3
    assert sum(row["n_permutation_significant"] for row in spear) == 2


def test_master_hash_mismatch_is_explicit_in_provenance(saved_runs):
    path = saved_runs.lmm_dir / "run.json"
    run = json.loads(path.read_text())
    run["inputs"]["master_path"]["sha256"] = "b" * 64
    write_json(path, run)
    manifest = build(saved_runs)
    assert "mismatch" in str(manifest["warnings"]).lower()
    provenance = read_csv(saved_runs.output / "provenance.csv")
    assert any("mismatch" in str(row).lower() or "false" in str(row).lower() for row in provenance)


@pytest.mark.parametrize("table", ["spearman", "fit_status", "coefficients"])
def test_duplicate_hypotheses_or_join_keys_are_rejected(saved_runs, table):
    path = {
        "spearman": saved_runs.spear_dir / "spearman.csv",
        "fit_status": saved_runs.lmm_dir / "fit_status.csv",
        "coefficients": saved_runs.lmm_dir / "coefficients.csv",
    }[table]
    rows = read_csv(path)
    write_csv(path, [*rows, rows[0]])
    with pytest.raises(ValueError, match="(?i)duplicate"):
        build(saved_runs)


def test_existing_output_directory_is_never_overwritten(saved_runs):
    saved_runs.output.mkdir()
    marker = saved_runs.output / "index.html"
    marker.write_text("prior report")
    with pytest.raises(FileExistsError):
        build(saved_runs)
    assert marker.read_text() == "prior report"


@pytest.mark.parametrize("options", [
    {"alpha": -.1}, {"alpha": 1.1}, {"fdr_method": "unsupported"},
])
def test_invalid_report_settings_are_rejected(saved_runs, options):
    with pytest.raises(ValueError):
        build(saved_runs, **options)


def test_at_least_one_saved_analysis_is_required(saved_runs):
    from simnibs_parcel_analysis.analysis_report import build_report
    with pytest.raises(ValueError):
        build_report(None, None, saved_runs.output)


def test_report_generation_preserves_all_source_files(saved_runs):
    def snapshot():
        return {str(path): sha256(path.read_bytes()).hexdigest()
                for root in [saved_runs.spearman, saved_runs.lmm]
                for path in root.rglob("*") if path.is_file()}
    before = snapshot()
    build(saved_runs)
    assert snapshot() == before


def test_html_escapes_embedded_script_terminators_and_titles(saved_runs):
    attack = '</script><script>alert("unsafe")</script>'
    rows = read_csv(saved_runs.spear_dir / "spearman.csv")
    rows[0]["feature_roi_name"] = attack
    write_csv(saved_runs.spear_dir / "spearman.csv", rows)
    build(saved_runs, title=attack)
    html = (saved_runs.output / "index.html").read_text()
    assert attack not in html
    data = report_data(saved_runs.output)
    assert data["summary"]["title"] == attack
    assert any(row["roi_name"] == attack for row in data["spearman"])


@pytest.mark.parametrize("method", ["bh", "by"])
def test_optional_fdr_uses_complete_family_and_matches_known_adjustment(saved_runs, method):
    build(saved_runs, fdr_method=method)
    rows = read_csv(saved_runs.output / "spearman.csv")
    multiplier = 1 if method == "bh" else sum(1 / number for number in range(1, 5))
    expected = {.01: .04, .03: .04 * 4 / 3, .04: .04 * 4 / 3, .20: .20}
    for row in rows:
        assert float(row["q_value"]) == pytest.approx(min(1, expected[float(row["p_value"])] * multiplier))
    data = report_data(saved_runs.output)
    assert data["summary"]["fdr_method"] == method
    metadata = json.loads((saved_runs.output / "manifest.json").read_text())
    assert "family" in json.dumps(metadata).lower()


@pytest.mark.parametrize("kind", ["spearman", "lmm"])
def test_each_analysis_type_can_be_reviewed_independently(saved_runs, kind):
    from simnibs_parcel_analysis.analysis_report import build_report
    manifest = build_report(saved_runs.spearman if kind == "spearman" else None,
                            saved_runs.lmm if kind == "lmm" else None, saved_runs.output)
    assert manifest["counts"]["spearman_rows"] == (4 if kind == "spearman" else 0)
    assert manifest["counts"]["lmm_fit_rows"] == (3 if kind == "lmm" else 0)
    assert (saved_runs.output / "index.html").is_file()


def test_cli_runs_from_an_unrelated_directory_with_unicode_output(saved_runs, tmp_path):
    destination = tmp_path / "résultats with spaces"
    environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    completed = subprocess.run([
        sys.executable, "-B", str(CLI), "--spearman-run", str(saved_runs.spearman),
        "--lmm-run", str(saved_runs.lmm), "--output-dir", str(destination),
    ], cwd=tmp_path, env=environment, text=True, capture_output=True, timeout=60)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert (destination / "index.html").is_file()
    assert len(report_data(destination)["spearman"]) == 4


def test_normalization_columns_distinguish_otherwise_identical_hypotheses(saved_runs):
    rows = read_csv(saved_runs.spear_dir / "spearman.csv")
    rows[0].update(normalization_method="brain_mean", normalization_column="mean_all")
    rows.append({**rows[0], "normalization_column": "mean_gm_wm"})
    write_csv(saved_runs.spear_dir / "spearman.csv", rows)
    manifest_path = saved_runs.spear_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["n_hypotheses"] = len(rows)
    write_json(manifest_path, manifest)
    build(saved_runs)
    data = report_data(saved_runs.output)
    normalized = [row for row in data["spearman"] if row["normalization_method"] == "brain_mean"]
    assert len(normalized) == 2
    assert {row["normalization_column"] for row in normalized} == {"mean_all", "mean_gm_wm"}
    assert len(read_csv(saved_runs.output / "spearman.csv")) == 5


def test_single_analysis_directories_infer_provenance_without_registries(saved_runs):
    from simnibs_parcel_analysis.analysis_report import build_report
    build_report(saved_runs.spear_dir, saved_runs.lmm_dir, saved_runs.output)
    data = report_data(saved_runs.output)
    assert len(data["provenance"]) == 2
    for row in data["provenance"]:
        assert row["atlas"] == "atlas_with_underscores"
        assert row["roi_statistic"] == "percentile_95"
        assert row["source_master_match"] == "matched"
    assert {row["atlas"] for row in data["spearman"] + data["lmm"]} == {"atlas_with_underscores"}


@pytest.mark.parametrize("kind", ["spearman", "lmm"])
def test_alias_analyses_cannot_duplicate_the_same_roi_hypotheses(saved_runs, kind):
    root = saved_runs.spearman if kind == "spearman" else saved_runs.lmm
    original = saved_runs.spear_dir if kind == "spearman" else saved_runs.lmm_dir
    alias = original.parent / "alternative_analysis_alias"
    shutil.copytree(original, alias)
    registry = root / "masters.tsv"
    with registry.open(newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    rows.append({**rows[0], "analysis": alias.name})
    write_csv(registry, rows, delimiter="\t")
    with pytest.raises(ValueError, match="(?i)duplicate"):
        build(saved_runs)


def test_regression_formula_lhs_resolves_the_saved_outcome_expression(saved_runs):
    path = saved_runs.lmm_dir / "run.json"
    manifest = json.loads(path.read_text())
    manifest["outcome"] = "cgi_start - cgi_end"
    write_json(path, manifest)
    build(saved_runs)
    data = report_data(saved_runs.output)
    assert {row["outcome"] for row in data["lmm"]} == {"cgi_change"}
    assert {row["outcome"] for row in read_csv(saved_runs.output / "lmm_coefficients.csv")} == {"cgi_change"}
