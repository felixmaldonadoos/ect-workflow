"""Saved-result reports preserve inference validity and every configuration."""

from __future__ import annotations

import csv
from hashlib import sha256
import io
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


def second_atlas_runs(saved_runs, tmp_path, *, atlas="second_atlas", name=None, source_hash="b" * 64):
    """A disjoint second batch with the same outcome/field FDR families."""
    name = name or f"{atlas}_percentile_95"
    source = str(tmp_path / "unavailable second masters" / "clinical.csv")
    spear_root, lmm_root = tmp_path / "second Spearman", tmp_path / "second LMM"
    shutil.copytree(saved_runs.spearman, spear_root)
    shutil.copytree(saved_runs.lmm, lmm_root)
    for root, base in ((spear_root, spear_root), (lmm_root, lmm_root / "lmm")):
        original, renamed = base / saved_runs.name, base / name
        if original != renamed:
            original.rename(renamed)
        with (root / "masters.tsv").open(newline="") as stream:
            registration = list(csv.DictReader(stream, delimiter="\t"))
        registration[0].update(analysis=name, atlas=atlas, master_path=source)
        write_csv(root / "masters.tsv", registration, delimiter="\t")
    spear_dir, lmm_dir = spear_root / name, lmm_root / "lmm" / name
    correlations = read_csv(spear_dir / "spearman.csv")
    for row, p in zip(correlations, (.001, .8, .6, .7)):
        row.update(p_value=str(p), p_permutation=str(p), source_master_path=source, source_master_sha256=source_hash)
    write_csv(spear_dir / "spearman.csv", correlations)
    manifest_path = spear_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.update(atlas=atlas, source_master_path=source, source_master_sha256=source_hash)
    write_json(manifest_path, manifest)
    manifest_path = lmm_dir / "run.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.update(analysis_name=name, atlas=atlas)
    manifest["inputs"]["master_path"] = {"path": source, "sha256": source_hash}
    write_json(manifest_path, manifest)
    coefficients = read_csv(lmm_dir / "coefficients.csv")
    for row in coefficients:
        left = row["feature_id"] == "lh.ROI_A"
        row["p_value"] = str((.001 if left else .8) if row["term"] == "E" else (.9 if left else .6))
    write_csv(lmm_dir / "coefficients.csv", coefficients)
    return SimpleNamespace(spearman=spear_root, lmm=lmm_root, name=name,
                           spear_dir=spear_dir, lmm_dir=lmm_dir)


def add_normalized_variant(saved_runs):
    """Two effective field scales from one immutable source master."""
    normalization = dict(normalization_method="divide", normalization_column="magnE_mean_brain_mean",
                         normed_global_field=True)
    name = saved_runs.name + "_normalized"
    folders = {}
    for kind in ("spearman", "lmm"):
        root = getattr(saved_runs, kind)
        original = getattr(saved_runs, "spear_dir" if kind == "spearman" else "lmm_dir")
        folder = original.with_name(name)
        shutil.copytree(original, folder)
        tables = ("spearman.csv",) if kind == "spearman" else (
            "fit_status.csv", "coefficients.csv", "aic/comparisons.csv")
        for table in tables:
            rows = read_csv(folder / table)
            for row in rows:
                row.update(normalization)
            write_csv(folder / table, rows)
        manifest_path = folder / ("manifest.json" if kind == "spearman" else "run.json")
        manifest = json.loads(manifest_path.read_text())
        manifest.update(normalization, analysis_name=name, atlas="atlas_with_underscores")
        for configuration in manifest.get("configurations", []):
            configuration.update(normalization)
        write_json(manifest_path, manifest)
        with (root / "masters.tsv").open(newline="") as stream:
            source_registry = list(csv.DictReader(stream, delimiter="\t"))
        write_csv(root / "analyses.tsv", [
            source_registry[0], {**source_registry[0], "analysis": name, **normalization},
        ], delimiter="\t")
        folders[kind] = folder
    return SimpleNamespace(name=name, **folders)


def add_log_variant(saved_runs):
    """One source master, two independent link runs, both sex treatments."""
    folder = saved_runs.lmm_dir.with_name(saved_runs.name + "_log")
    shutil.copytree(saved_runs.lmm_dir, folder)
    common = dict(link_function="log", distribution_family="gaussian", fit_backend="scipy_gaussian_log_ml",
                  backend_version="1", coefficient_scale="log_mean_cgi_change",
                  inference_method="asymptotic_normal_wald_observed_information")
    def metadata(row):
        return {**common, "estimation_convention": "marginal_ml_adaptive_quadrature" if row["sex_effect_choice"] == "random" else "gaussian_ml"}
    fits = read_csv(folder / "fit_status.csv")
    for row in fits:
        row.update(metadata(row), model_id=row["model_id"] + "_log", status="ok", error="",
                   prediction_mean_basis="posterior_average_sex_effect" if row["sex_effect_choice"] == "random" else "conditional_mean",
                   fitted_mean_min=".1", fitted_mean_max="6.2", residual_mean=".01", residual_rmse=".7", residual_min="-.5", residual_max="1",
                   prediction_bounds_available="True", prediction_below_bound_count="0", prediction_above_bound_count="1",
                   prediction_outside_bounds_count="1", likelihood_valid="True", inference_valid="True")
    write_csv(folder / "fit_status.csv", fits)
    coefficients = read_csv(folder / "coefficients.csv")
    coefficients.extend({**row, "sex_effect_choice": "random", "model_id": "model_random"}
                        for row in list(coefficients) if row["feature_id"] == "lh.ROI_A")
    for row in coefficients:
        row.update(metadata(row), model_id=row["model_id"] + "_log", estimate=".005", ci_low=".001", ci_high=".009", p_value=".01")
    write_csv(folder / "coefficients.csv", coefficients)
    comparisons = read_csv(folder / "aic/comparisons.csv")
    for row in comparisons:
        row.update(metadata(row), model_id=row["model_id"] + "_log")
    write_csv(folder / "aic/comparisons.csv", comparisons)
    manifest = json.loads((folder / "run.json").read_text())
    manifest.update(analysis_name=folder.name, atlas="atlas_with_underscores", link_function="log", distribution_family="gaussian")
    manifest["models"] = {sex: {kind: metadata({"sex_effect_choice": sex}) for kind in ("full", "null")} for sex in ("fixed", "random")}
    write_json(folder / "run.json", manifest)
    with (saved_runs.lmm / "masters.tsv").open(newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    write_csv(saved_runs.lmm / "analyses.tsv", [
        {**rows[0], "link_function": "identity", "distribution_family": "gaussian"},
        {**rows[0], "analysis": folder.name, "link_function": "log", "distribution_family": "gaussian"},
    ], delimiter="\t")
    return folder


def add_formula_variants(saved_runs):
    """Add a second fitted full/null pair to every existing link variant."""
    path = saved_runs.lmm / "analyses.tsv"
    with (path if path.is_file() else saved_runs.lmm / "masters.tsv").open(newline="") as stream:
        registrations = list(csv.DictReader(stream, delimiter="\t"))
    updated = []
    for registry in registrations:
        folder = saved_runs.lmm / "lmm" / registry["analysis"]
        link = registry.get("link_function", "identity")
        registry.update(formula_name="baseline", link_function=link, distribution_family="gaussian")
        updated.append(registry)
        fits = read_csv(folder / "fit_status.csv")
        for row in fits:
            row.setdefault("null_formula", "cgi_change ~ age")
        write_csv(folder / "fit_status.csv", fits)
        alternative = folder.with_name(saved_runs.name + "_adjusted" + ("_log" if link == "log" else ""))
        shutil.copytree(folder, alternative)
        full, null = "cgi_change ~ E + E:ef_sf + age + cgi_start", "cgi_change ~ age + cgi_start"
        for relative in ("fit_status.csv", "coefficients.csv", "aic/comparisons.csv"):
            rows = read_csv(alternative / relative)
            for row in rows:
                row.update(model_id=row["model_id"] + "_adjusted", full_formula=full, null_formula=null)
                if relative == "coefficients.csv":
                    row.update(estimate=".8", p_value=".02")
            write_csv(alternative / relative, rows)
        manifest_path = alternative / "run.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["analysis_name"] = alternative.name
        for sex in ("fixed", "random"):
            models = manifest.setdefault("models", {}).setdefault(sex, {})
            models.setdefault("full", {}).update(fixed_formula=full, full_formula=full, null_formula=null)
            models.setdefault("null", {}).update(fixed_formula=null, full_formula=full, null_formula=null)
        write_json(manifest_path, manifest)
        updated.append({**registry, "analysis": alternative.name, "formula_name": "adjusted"})
    write_csv(path, updated, delimiter="\t")
    return updated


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


def test_per_feature_missing_results_and_subset_nulls_remain_reportable(saved_runs):
    correlations = saved_runs.correlations
    correlations[0].update(status="skipped", reason="all_missing_predictor", n="0", n_input="35",
                           n_dropped="35", sample_cohort_id="empty", rho="NaN", p_value="NaN", p_permutation="NaN")
    write_csv(saved_runs.spear_dir / "spearman.csv", correlations)
    fits = saved_runs.fits
    for row in fits:
        row.update(cohort_sha256="complete", n_input="35", n_missing="0", n_dropped="0")
    fits[1].update(cohort_sha256="subset", n_series="34", n_observations="34", n_missing="1", n_dropped="1")
    write_csv(saved_runs.lmm_dir / "fit_status.csv", fits)
    comparisons = saved_runs.comparisons
    for row in comparisons:
        row["cohort_sha256"] = "subset" if row["feature_id"] == "rh.ROI_B" else "complete"
    reference = next(row for row in comparisons if row["is_null"] == "True" and row["sex_effect_choice"] == "fixed")
    comparisons.append({**reference, "cohort_sha256": "subset", "n_series": "34", "n_observations": "34"})
    write_csv(saved_runs.lmm_dir / "aic/comparisons.csv", comparisons)

    manifest = build(saved_runs, fdr_method="bh")
    assert manifest["counts"]["spearman_rows"] == 4
    assert manifest["counts"]["lmm_aic_rows"] == 6
    data = report_data(saved_runs.output)
    skipped = next(row for row in data["spearman"] if row["status"] == "skipped")
    assert skipped["reason"] == "all_missing_predictor"
    assert skipped["rho"] is None and skipped["p_value"] is None and skipped["q_value"] is None
    assert skipped["n"] == 0 and skipped["n_dropped"] == 35
    partial = next(row for row in data["lmm"] if row["roi"] == "rh.ROI_B")
    assert partial["n"] == 34 and partial["n_input"] == 35 and partial["n_missing"] == 1
    assert partial["cohort_sha256"] == "subset"
    assert len(read_csv(saved_runs.output / "lmm_aic.csv")) == 6


def test_duplicate_subset_null_references_are_rejected(saved_runs):
    rows = saved_runs.comparisons
    reference = next(row for row in rows if row["is_null"] == "True")
    write_csv(saved_runs.lmm_dir / "aic/comparisons.csv", [*rows, reference])
    with pytest.raises(ValueError, match="Duplicate"):
        build(saved_runs)


def add_roi_dependent_null_references(saved_runs):
    """Distinct reduced E inputs may share the same clinical cohort."""
    identities = {}
    for row in saved_runs.fits:
        key = (row["sex_effect_choice"], row["feature_id"])
        identities[key] = "reference_" + "_".join(key)
        row.update(cohort_sha256="same_clinical_cohort", null_reference_id=identities[key])
    for row in saved_runs.coefficients:
        row["null_reference_id"] = identities[row["sex_effect_choice"], row["feature_id"]]
    for row in saved_runs.comparisons:
        key = (row["sex_effect_choice"], row["feature_id"] if row["is_null"] == "False" else "lh.ROI_A")
        row.update(cohort_sha256="same_clinical_cohort", null_reference_id=identities[key])
    reference = next(row for row in saved_runs.comparisons
                     if row["is_null"] == "True" and row["sex_effect_choice"] == "fixed")
    saved_runs.comparisons.append({**reference, "null_reference_id": identities["fixed", "rh.ROI_B"]})
    write_csv(saved_runs.lmm_dir / "fit_status.csv", saved_runs.fits)
    write_csv(saved_runs.lmm_dir / "coefficients.csv", saved_runs.coefficients)
    write_csv(saved_runs.lmm_dir / "aic/comparisons.csv", saved_runs.comparisons)


def test_roi_dependent_nulls_with_same_cohort_remain_distinct(saved_runs):
    add_roi_dependent_null_references(saved_runs)
    build(saved_runs)
    rows = read_csv(saved_runs.output / "lmm_aic.csv")
    references = [row for row in rows if row["is_null"] == "True"]
    assert len(references) == 3
    assert len({row["null_reference_id"] for row in references}) == 3
    assert {row["cohort_sha256"] for row in references} == {"same_clinical_cohort"}
    fits = read_csv(saved_runs.output / "lmm_fits.csv")
    assert len({row["null_reference_id"] for row in fits}) == 3


@pytest.mark.parametrize("table", ["candidate", "null", "coefficient"])
@pytest.mark.parametrize("reference_id", ["another_ROI_reference", ""])
def test_mismatched_roi_dependent_reference_is_rejected(saved_runs, table, reference_id):
    add_roi_dependent_null_references(saved_runs)
    if table == "coefficient":
        rows = saved_runs.coefficients
        path = saved_runs.lmm_dir / "coefficients.csv"
        row = rows[0]
    else:
        rows = saved_runs.comparisons
        path = saved_runs.lmm_dir / "aic/comparisons.csv"
        row = next(row for row in rows if row["is_null"] == ("True" if table == "null" else "False"))
    row["null_reference_id"] = reference_id
    write_csv(path, rows)
    with pytest.raises(ValueError, match="null reference"):
        build(saved_runs)


def test_unavailable_coefficient_nan_metadata_uses_saved_model_descriptors(saved_runs):
    fits = saved_runs.fits
    fits[2].update(full_formula="NaN", inference_method="asymptotic_normal_wald",
                   null_formula="cgi_change ~ age")
    write_csv(saved_runs.lmm_dir / "fit_status.csv", fits)
    coefficients = saved_runs.coefficients
    template = next(row for row in coefficients if row["feature_id"] == "lh.ROI_A")
    coefficients.append({**template, "sex_effect_choice": "random", "model_id": "model_random",
                         "status": "unavailable", "inference_method": "NaN",
                         "estimate": "NaN", "p_value": "NaN", "std_error": "NaN",
                         "ci_low": "NaN", "ci_high": "NaN"})
    write_csv(saved_runs.lmm_dir / "coefficients.csv", coefficients)
    build(saved_runs)
    data = report_data(saved_runs.output)
    failed = next(row for row in data["lmm"] if row["status"] == "failed")
    assert failed["inference_method"] == "asymptotic_normal_wald"
    assert failed["full_formula"] != "NaN"
    assert not failed["terms"]
    exported = read_csv(saved_runs.output / "lmm_coefficients.csv")
    unavailable = next(row for row in exported if row["fit_status"] == "failed")
    assert unavailable["estimate"] == "" and unavailable["p_value"] == ""


def test_aic_candidate_with_another_sample_cohort_is_rejected(saved_runs):
    fits = saved_runs.fits
    fits[0]["cohort_sha256"] = "actual"
    write_csv(saved_runs.lmm_dir / "fit_status.csv", fits)
    comparisons = saved_runs.comparisons
    comparisons[0]["cohort_sha256"] = "different"
    write_csv(saved_runs.lmm_dir / "aic/comparisons.csv", comparisons)
    with pytest.raises(ValueError, match="cohort differs"):
        build(saved_runs)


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


def test_chunked_html_round_trips_through_offline_browser_and_exports(saved_runs, monkeypatch):
    from simnibs_parcel_analysis import analysis_report

    limit = 173  # Split inside records, Unicode escapes and JSON field names.
    monkeypatch.setattr(analysis_report, "HTML_CHUNK_BYTES", limit)
    label = 'prefix</script> "&,\n\u2028🧠'
    rows = read_csv(saved_runs.spear_dir / "spearman.csv")
    rows[0]["feature_roi_name"] = label
    write_csv(saved_runs.spear_dir / "spearman.csv", rows)
    build(saved_runs, title=label, fdr_method="bh")
    output = saved_runs.output / "index.html"
    html = output.read_text()
    assert label not in html
    assert report_data(saved_runs.output) == {"format": "report-json-lines-v1"}
    chunks = re.findall(r'<script class="report-chunk" type="text/plain">(.*?)</script>', html, re.S)
    assert len(chunks) > 2 and all(0 < len(chunk.encode("ascii")) <= limit for chunk in chunks)
    records = [json.loads(line) for line in "".join(chunks).splitlines()]
    assert [record["title"] for table, record in records if table == "summary"] == [label]
    assert {table for table, record in records} == {"summary", "overview", "provenance", "spearman", "lmm"}

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is unavailable for the offline browser check")
    completed = subprocess.run([node, str(ROOT / "tests/test_report_filters.js"),
                                str(ROOT / "src/simnibs_parcel_analysis/report_template.html"), str(output)],
                               text=True, capture_output=True, timeout=60)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    browser = {item["name"]: list(csv.DictReader(io.StringIO(item["csv"].lstrip("\ufeff"))))
               for item in json.loads(completed.stdout)}
    spear = browser["spearman_filtered.csv"]
    full = read_csv(saved_runs.output / "spearman.csv")
    assert len(spear) == len(full) == 4
    assert label in {row["roi_name"] for row in spear}
    assert sorted(float(row["q_value"]) for row in spear) == sorted(float(row["q_value"]) for row in full)
    assert len(browser["lmm_filtered.csv"]) == len(read_csv(saved_runs.output / "lmm_fits.csv")) == 3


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


@pytest.mark.parametrize("existing_column", [False, True])
def test_spearman_r_squared_is_derived_from_saved_rho_without_mutating_inputs(saved_runs, existing_column):
    path = saved_runs.spear_dir / "spearman.csv"
    rows = read_csv(path)
    for row, rho in zip(rows, (".4", "-.2", "0", "")):
        row["rho"] = rho
        if existing_column:
            row["r_squared"] = ".99"  # A stale copied column is not authoritative.
    write_csv(path, rows)
    before = path.read_bytes()
    manifest = build(saved_runs, fdr_method="bh")
    data = report_data(saved_runs.output)
    expected = [.4 * .4, -.2 * -.2, 0.0, None]
    assert [row["r_squared"] for row in data["spearman"]] == expected
    exported = read_csv(saved_runs.output / "spearman.csv")
    assert [float(row["r_squared"]) if row["r_squared"] else None for row in exported] == expected
    assert [row["p_value"] for row in data["spearman"]] == [.01, .20, .04, .03]
    assert [row["p_permutation"] for row in data["spearman"]] == [.08, .90, .02, .04]
    assert all("r_squared" not in row for row in data["lmm"])
    assert path.read_bytes() == before
    source = next(row for row in manifest["inputs"] if row["path"] == str(path.resolve()))
    assert source["sha256"] == sha256(before).hexdigest()


def test_links_coexist_with_legacy_results_and_one_matching_spearman_source(saved_runs):
    add_log_variant(saved_runs)
    build(saved_runs, fdr_method="bh")
    data = report_data(saved_runs.output)
    assert len(data["spearman"]) == 4
    assert len(data["lmm"]) == 6
    assert {(row["link_function"], row["sex_effect_choice"]) for row in data["lmm"]} == {
        (link, sex) for link in ("identity", "log") for sex in ("fixed", "random")}
    assert {row["distribution_family"] for row in data["lmm"]} == {"gaussian"}
    assert all("link_function" not in row for row in data["spearman"])
    assert len(data["provenance"]) == 3
    assert {row["source_master_match"] for row in data["provenance"]} == {"matched"}
    assert data["provenance"][0]["paired_analysis"] == saved_runs.name + ", " + saved_runs.name + "_log"
    for filename in ("lmm_fits.csv", "lmm_coefficients.csv", "lmm_aic.csv"):
        rows = read_csv(saved_runs.output / filename)
        assert {row["link_function"] for row in rows} == {"identity", "log"}
        assert {row["distribution_family"] for row in rows} == {"gaussian"}
    legacy = next(row for row in data["lmm"] if row["fit_backend"] == "ols")
    assert legacy["link_function"] == "identity"
    assert legacy["backend_version"] == "legacy"
    log = next(row for row in data["lmm"] if row["link_function"] == "log")
    assert log["coefficient_scale"] == "log_mean_cgi_change"
    assert log["prediction_outside_bounds_count"] == 1
    assert log["prediction_bounds_available"] is True
    assert log["residual_rmse"] == .7
    assert log["inference_valid"] is True
    # FDR includes both links; adjusting the log subset alone would give .01.
    assert log["terms"]["E"]["q_value"] == pytest.approx(.01 * 5 / 3)
    stability = [row for row in read_csv(saved_runs.output / "roi_stability.csv") if row["kind"] == "lmm" and row["term"] == "E"]
    assert {row["link_function"] for row in stability} == {"identity", "log"}
    assert all(float(row["effect_max"]) == .005 for row in stability if row["link_function"] == "log")
    assert len([row for row in data["overview"] if row["kind"] == "lmm"]) == 4


def test_standalone_log_analysis_uses_explicit_atlas_provenance(saved_runs):
    from simnibs_parcel_analysis.analysis_report import build_report
    folder = add_log_variant(saved_runs)
    build_report(saved_runs.spear_dir, folder, saved_runs.output)
    data = report_data(saved_runs.output)
    assert {row["atlas"] for row in data["lmm"]} == {"atlas_with_underscores"}
    assert {row["source_master_match"] for row in data["provenance"]} == {"matched"}


@pytest.mark.parametrize("location", ["registry", "manifest", "fit", "coefficient", "aic", "null_aic"])
def test_conflicting_explicit_link_metadata_fails_before_creating_report(saved_runs, location):
    folder = add_log_variant(saved_runs)
    if location == "registry":
        path = saved_runs.lmm / "analyses.tsv"
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        rows[1]["link_function"] = "identity"
        write_csv(path, rows, delimiter="\t")
    elif location == "manifest":
        path = folder / "run.json"
        manifest = json.loads(path.read_text())
        manifest["link_function"] = "identity"
        write_json(path, manifest)
    else:
        path = folder / {"fit": "fit_status.csv", "coefficient": "coefficients.csv", "aic": "aic/comparisons.csv", "null_aic": "aic/comparisons.csv"}[location]
        rows = read_csv(path)
        index = next(i for i, row in enumerate(rows) if row.get("is_null") == "True") if location == "null_aic" else 0
        rows[index]["link_function"] = "identity"
        write_csv(path, rows)
    with pytest.raises(ValueError, match="(?i)conflict"):
        build(saved_runs)
    assert not saved_runs.output.exists()


def test_same_link_analysis_alias_is_still_rejected_when_links_coexist(saved_runs):
    folder = add_log_variant(saved_runs)
    alias = folder.with_name(folder.name + "_alias")
    shutil.copytree(folder, alias)
    path = saved_runs.lmm / "analyses.tsv"
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    rows.append({**rows[1], "analysis": alias.name})
    write_csv(path, rows, delimiter="\t")
    with pytest.raises(ValueError, match="(?i)duplicate"):
        build(saved_runs)


def test_unknown_legacy_backend_cannot_silently_infer_identity(saved_runs):
    path = saved_runs.lmm_dir / "fit_status.csv"
    rows = read_csv(path)
    rows[0]["fit_backend"] = "unrecognized_model"
    write_csv(path, rows)
    with pytest.raises(ValueError, match="Missing link_function"):
        build(saved_runs)


def test_numeric_backend_versions_from_csv_match_the_saved_specification(saved_runs):
    folder = add_log_variant(saved_runs)
    path = folder / "fit_status.csv"
    rows = read_csv(path)
    for row in rows:
        row["backend_version"] = "1.0"
    write_csv(path, rows)
    build(saved_runs)
    assert {row["backend_version"] for row in report_data(saved_runs.output)["lmm"] if row["link_function"] == "log"} == {"1"}


def test_standalone_log_suffix_infers_atlas_when_explicit_label_is_absent(saved_runs):
    from simnibs_parcel_analysis.analysis_report import build_report
    folder = add_log_variant(saved_runs)
    path = folder / "run.json"
    manifest = json.loads(path.read_text())
    manifest.pop("atlas")
    write_json(path, manifest)
    build_report(saved_runs.spear_dir, folder, saved_runs.output)
    data = report_data(saved_runs.output)
    assert {row["atlas"] for row in data["lmm"]} == {"atlas_with_underscores"}
    assert {row["source_master_match"] for row in data["provenance"]} == {"matched"}


def test_legacy_reml_is_inferred_from_explicit_saved_fit_method(saved_runs):
    path = saved_runs.lmm_dir / "fit_status.csv"
    rows = read_csv(path)
    random = next(row for row in rows if row["sex_effect_choice"] == "random")
    random.update(fit_method="REML", reml="True")
    write_csv(path, rows)
    build(saved_runs)
    data = report_data(saved_runs.output)
    random = next(row for row in data["lmm"] if row["sex_effect_choice"] == "random")
    assert random["estimation_convention"] == "gaussian_reml"
    # A missing estimation method remains unknown instead of being called ML.
    assert {row["estimation_convention"] for row in data["lmm"] if row["sex_effect_choice"] == "fixed"} == {"unknown"}


@pytest.mark.parametrize("conflict", [{"reml": "False"}, {"estimation_convention": "gaussian_ml"}])
def test_conflicting_legacy_reml_metadata_is_rejected(saved_runs, conflict):
    path = saved_runs.lmm_dir / "fit_status.csv"
    rows = read_csv(path)
    random = next(row for row in rows if row["sex_effect_choice"] == "random")
    random.update({"fit_method": "REML", "reml": "True", **conflict})
    write_csv(path, rows)
    with pytest.raises(ValueError, match="(?i)conflict"):
        build(saved_runs)


@pytest.mark.parametrize("blank", ["", "\n", "\ufeff\n\n"])
def test_all_failed_runs_with_blank_coefficients_remain_visible_and_hashed(saved_runs, blank):
    path = saved_runs.lmm_dir / "fit_status.csv"
    fits = read_csv(path)
    for row in fits:
        row.update(status="failed", error="Coefficient inference unavailable", converged="True")
    write_csv(path, fits)
    coefficients = saved_runs.lmm_dir / "coefficients.csv"
    coefficients.write_text(blank, encoding="utf-8")
    manifest = build(saved_runs)
    data = report_data(saved_runs.output)
    assert len(data["lmm"]) == 3
    assert all(row["status"] == "failed" and row["converged"] is True and not row["terms"] for row in data["lmm"])
    assert manifest["counts"]["lmm_coefficient_rows"] == 0
    assert sum(row["n_failed"] for row in data["overview"] if row["kind"] == "lmm") == 3
    source = next(row for row in manifest["inputs"] if row["path"] == str(coefficients.resolve()))
    assert source["sha256"] == sha256(coefficients.read_bytes()).hexdigest()
    assert source["bytes"] == coefficients.stat().st_size


@pytest.mark.parametrize("malformed", ["term,term\n", " \n", "term,estimate\nE,.2,extra\n", "junk\n"])
def test_nonempty_malformed_coefficient_tables_are_still_rejected(saved_runs, malformed):
    (saved_runs.lmm_dir / "coefficients.csv").write_text(malformed, encoding="utf-8")
    with pytest.raises(ValueError, match="(?i)CSV"):
        build(saved_runs)
    assert not saved_runs.output.exists()


def test_named_formulas_coexist_across_links_and_sex_without_pooling_stability(saved_runs):
    add_log_variant(saved_runs)
    add_formula_variants(saved_runs)
    build(saved_runs, fdr_method="bh")
    data = report_data(saved_runs.output)
    assert len(data["spearman"]) == 4
    assert len(data["lmm"]) == 12
    assert {(row["formula_name"], row["link_function"], row["sex_effect_choice"]) for row in data["lmm"]} == {
        (formula, link, sex) for formula in ("baseline", "adjusted") for link in ("identity", "log") for sex in ("fixed", "random")}
    assert {row["source_master_match"] for row in data["provenance"]} == {"matched"}
    assert all(row["full_formula"] and row["null_formula"] for row in data["lmm"])
    for name in ("lmm_fits.csv", "lmm_coefficients.csv", "lmm_aic.csv", "overview.csv", "roi_stability.csv"):
        rows = read_csv(saved_runs.output / name)
        assert {row["formula_name"] for row in rows if row.get("kind") != "spearman"} == {"baseline", "adjusted"}
    stability = [row for row in read_csv(saved_runs.output / "roi_stability.csv") if row["kind"] == "lmm" and row["term"] == "E"]
    assert len(stability) == 12
    assert all(row["n_configurations"] == "1" for row in stability)
    assert {float(row["effect_max"]) for row in stability if row["formula_name"] == "adjusted" and row["n_valid"] != "0"} == {.8}
    baseline_log = next(row for row in data["lmm"] if row["formula_name"] == "baseline" and row["link_function"] == "log")
    assert baseline_log["terms"]["E"]["q_value"] == pytest.approx(.025)  # Complete family includes both formulas.
    provenance = [row for row in data["provenance"] if row["kind"] == "lmm"]
    assert {row["formula_name"] for row in provenance} == {"baseline", "adjusted"}
    assert all(row["model_formulas"] for row in provenance)


def test_formula_metadata_uses_actual_saved_specs_before_requested_cli_text(saved_runs):
    manifest_path = saved_runs.lmm_dir / "run.json"
    manifest = json.loads(manifest_path.read_text())
    full, null = "cgi_change ~ E + age + cgi_start", "cgi_change ~ age + cgi_start"
    manifest["arguments"].update(formula="cgi_change~E+age+cgi_baseline", null_formula="cgi_change~age+cgi_baseline")
    manifest["models"] = {sex: {"full": {"fixed_formula": full}, "null": {"fixed_formula": null}} for sex in ("fixed", "random")}
    write_json(manifest_path, manifest)
    path = saved_runs.lmm_dir / "fit_status.csv"
    rows = read_csv(path)
    for row in rows:
        row.pop("full_formula", None)
    write_csv(path, rows)
    build(saved_runs)
    assert {row["full_formula"] for row in report_data(saved_runs.output)["lmm"]} == {full}
    assert {row["null_formula"] for row in report_data(saved_runs.output)["lmm"]} == {null}


def test_conflicting_formula_names_are_rejected(saved_runs):
    add_formula_variants(saved_runs)
    path = saved_runs.lmm_dir / "run.json"
    manifest = json.loads(path.read_text())
    manifest["formula_name"] = "different_label"
    write_json(path, manifest)
    with pytest.raises(ValueError, match="Conflicting regression formula_name"):
        build(saved_runs)


@pytest.mark.parametrize("encoded,expected", [("1.0", True), ("0.0", False), (1.0, True), (0.0, False),
                                             ("", None), ("nan", None), (".5", None), ("1.0000000000000000001", None)])
def test_optional_boolean_csv_flags_accept_exact_zero_one_only(encoded, expected):
    from simnibs_parcel_analysis.analysis_report import boolean
    assert boolean(encoded) is expected


def test_unavailable_inference_is_split_by_convergence_without_publishing_invalid_coefficients(saved_runs):
    folder = add_log_variant(saved_runs)
    path = folder / "fit_status.csv"
    rows = read_csv(path)
    rows[0].update(status="failed", converged="0.0", likelihood_valid="0.0", inference_valid="0.0",
                   sex_variance_boundary="1.0", error_type="NumericalFitError", error="Optimizer score tolerance not met",
                   optimizer_success="1.0", validated_convergence="0.0", optimizer_polish_attempts="3",
                   optimizer_polish_iterations="2", optimizer_polish_total_iterations="5", projected_score=".001",
                   optimizer_method="L-BFGS-B", optimizer_polish_message="Projected score remains too large")
    rows[1].update(status="failed", converged="", likelihood_valid="", inference_valid="0.0",
                   sex_variance_boundary="", error_type="LegacyUnknown", error="Saved convergence unavailable")
    rows[2].update(status="failed", converged="1.0", likelihood_valid="1.0", inference_valid="0.0",
                   sex_variance="0", sex_variance_boundary="1.0", any_variance_boundary="1.0",
                   random_effects_covariance_singular="1.0", error_type="InferenceUnavailable", error="Variance boundary",
                   optimizer_success="1.0", validated_convergence="1.0", boundary_candidate_selected="1.0",
                   boundary_kkt_valid="1.0", boundary_variance_score="-2.5")
    write_csv(path, rows)
    manifest = build(saved_runs, fdr_method="bh")
    data = report_data(saved_runs.output)
    expected = {"n_converged_without_wald": 2, "n_not_converged": 1, "n_convergence_unknown": 1}
    assert data["summary"]["inference_diagnostics"] == expected
    assert manifest["inference_diagnostics"] == expected
    assert any("2 converged, 1 did not converge, 1 have unknown convergence" in warning for warning in manifest["warnings"])
    assert sum(row["n_fits"] for row in manifest["inference_failure_reasons"]) == 4
    assert any(row["error_type"] == "InferenceUnavailable" and row["error"] == "Variance boundary"
               for row in manifest["inference_failure_reasons"])
    logarithmic = [row for row in data["lmm"] if row["link_function"] == "log"]
    assert all(row["status"] == "failed" and row["terms"] == {} for row in logarithmic)
    boundary = next(row for row in logarithmic if row["sex_effect_choice"] == "random")
    assert boundary["converged"] and boundary["likelihood_valid"] and not boundary["inference_valid"]
    assert boundary["sex_variance_boundary"] and boundary["boundary_kkt_valid"]
    assert boundary["boundary_variance_score"] == -2.5
    optimizer = next(row for row in logarithmic if row["error_type"] == "NumericalFitError")
    assert optimizer["optimizer_success"] is True and optimizer["validated_convergence"] is False
    assert optimizer["optimizer_polish_attempts"] == 3
    assert optimizer["optimizer_polish_iterations"] == 2 and optimizer["optimizer_polish_total_iterations"] == 5
    assert optimizer["projected_score"] == .001
    assert optimizer["optimizer_method"] == "L-BFGS-B"
    assert optimizer["optimizer_polish_message"] == "Projected score remains too large"
    # Invalid saved coefficient rows remain inspectable in full exports but
    # never enter the embedded inference or FDR families.
    coefficients = read_csv(saved_runs.output / "lmm_coefficients.csv")
    assert all(row["q_value"] == "" for row in coefficients if row["link_function"] == "log")
    overview = [row for row in data["overview"] if row["kind"] == "lmm"]
    assert {name: sum(row[name] for row in overview) for name in expected} == expected
    assert sum(row["n_failed"] for row in overview) == 4


def test_log_backend_versions_one_and_two_coexist_without_metadata_conflicts(saved_runs):
    original = add_log_variant(saved_runs)
    newer = original.with_name(original.name + "_v2")
    shutil.copytree(original, newer)
    for relative in ("fit_status.csv", "coefficients.csv", "aic/comparisons.csv"):
        rows = read_csv(newer / relative)
        for row in rows:
            row.update(backend_version="2.0", model_id=row["model_id"] + "_v2")
        write_csv(newer / relative, rows)
    path = newer / "run.json"
    manifest = json.loads(path.read_text())
    manifest.update(analysis_name=newer.name, backend_version="2")
    for models in manifest["models"].values():
        for spec in models.values():
            spec["backend_version"] = "2"
    write_json(path, manifest)
    path = saved_runs.lmm / "analyses.tsv"
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    rows.append({**rows[1], "analysis": newer.name})
    write_csv(path, rows, delimiter="\t")
    build(saved_runs)
    data = report_data(saved_runs.output)
    assert {row["backend_version"] for row in data["lmm"] if row["link_function"] == "log"} == {"1", "2"}
    assert {row["source_master_match"] for row in data["provenance"]} == {"matched"}


def test_conflicting_log_backend_versions_still_fail(saved_runs):
    folder = add_log_variant(saved_runs)
    path = folder / "fit_status.csv"
    rows = read_csv(path)
    rows[0]["backend_version"] = "2.0"
    write_csv(path, rows)
    with pytest.raises(ValueError, match="Conflicting regression backend_version"):
        build(saved_runs)


@pytest.mark.parametrize("random_formula", ["cgi_change ~ E + age", None])
def test_sex_specific_formula_fallback_takes_precedence_over_shared_legacy_text(saved_runs, random_formula):
    path = saved_runs.lmm_dir / "fit_status.csv"
    rows = read_csv(path)
    for row in rows:
        row.pop("full_formula", None)
    write_csv(path, rows)
    path = saved_runs.lmm_dir / "run.json"
    manifest = json.loads(path.read_text())
    manifest["formula_options"] = {"formula": "cgi_change ~ shared_wrong_formula", "null_formula": "cgi_change ~ shared_wrong_null"}
    manifest["arguments"].update(formula="cgi_change ~ legacy_wrong_formula", null_formula="cgi_change ~ legacy_wrong_null")
    manifest["formula_options_by_sex"] = {
        "fixed": {"formula": "cgi_change ~ E + age + C(sex)", "null_formula": "cgi_change ~ age + C(sex)"},
        "random": {"formula": random_formula, "null_formula": "cgi_change ~ age" if random_formula else None},
    }
    write_json(path, manifest)
    build(saved_runs)
    data = report_data(saved_runs.output)
    fixed = next(row for row in data["lmm"] if row["sex_effect_choice"] == "fixed")
    random = next(row for row in data["lmm"] if row["sex_effect_choice"] == "random")
    assert fixed["full_formula"] == "cgi_change ~ E + age + C(sex)"
    assert fixed["null_formula"] == "cgi_change ~ age + C(sex)"
    assert random["full_formula"] == (random_formula or "")
    assert random["null_formula"] == ("cgi_change ~ age" if random_formula else "")


@pytest.mark.parametrize("method", ["bh", "by"])
def test_multiple_saved_runs_combine_counts_sources_and_global_fdr(saved_runs, tmp_path, method):
    from simnibs_parcel_analysis.analysis_report import build_report
    second = second_atlas_runs(saved_runs, tmp_path)
    manifest = build_report([str(saved_runs.spearman), second.spearman],
                            (saved_runs.lmm, str(second.lmm)), saved_runs.output, fdr_method=method)
    assert manifest["counts"]["spearman_rows"] == 8
    assert manifest["counts"]["lmm_fit_rows"] == 6
    assert manifest["counts"]["lmm_coefficient_rows"] == 8
    assert manifest["counts"]["lmm_aic_rows"] == 10
    assert manifest["spearman_runs"] == [str(saved_runs.spearman.resolve()), str(second.spearman.resolve())]
    assert manifest["lmm_runs"] == [str(saved_runs.lmm.resolve()), str(second.lmm.resolve())]
    assert manifest["spearman_run"] == "; ".join(manifest["spearman_runs"])
    assert manifest["lmm_run"] == "; ".join(manifest["lmm_runs"])
    data = report_data(saved_runs.output)
    assert data["summary"]["spearman_runs"] == manifest["spearman_runs"]
    assert data["summary"]["lmm_runs"] == manifest["lmm_runs"]
    assert {row["atlas"] for row in data["spearman"]} == {"atlas_with_underscores", "second_atlas"}
    assert {row["atlas"] for row in data["lmm"]} == {"atlas_with_underscores", "second_atlas"}
    assert len(data["provenance"]) == 4
    assert {row["source_master_match"] for row in data["provenance"]} == {"matched"}
    for root in (saved_runs.spearman, second.spearman, saved_runs.lmm, second.lmm):
        assert any(Path(record["path"]).is_relative_to(root) for record in manifest["inputs"])
    # Across both atlases, the Spearman family is [.001,.01,.03,.04,.2,.6,.7,.8].
    # These are manually calculated step-up BH values, with BY's harmonic factor.
    spear_factor = 1 if method == "bh" else sum(1 / i for i in range(1, 9))
    expected = {.001: .008, .01: .04, .03: .08, .04: .08, .2: .32, .6: .8, .7: .8, .8: .8}
    for row in read_csv(saved_runs.output / "spearman.csv"):
        assert float(row["q_value"]) == pytest.approx(min(1, expected[float(row["p_value"])] * spear_factor))
    # E's regression family is [.001,.04,.04,.8], regardless of atlas/run root.
    coefficient_factor = 1 if method == "bh" else sum(1 / i for i in range(1, 5))
    coefficients = read_csv(saved_runs.output / "lmm_coefficients.csv")
    original_E = [row for row in coefficients if row["analysis"] == saved_runs.name and row["term"] == "E"]
    assert len(original_E) == 2
    assert all(float(row["q_value"]) == pytest.approx((.04 * 4 / 3) * coefficient_factor) for row in original_E)


def test_multiple_runs_preserve_per_atlas_master_mismatches_as_warnings(saved_runs, tmp_path):
    from simnibs_parcel_analysis.analysis_report import build_report
    second = second_atlas_runs(saved_runs, tmp_path)
    path = second.lmm_dir / "run.json"
    manifest = json.loads(path.read_text())
    manifest["inputs"]["master_path"].update(path="/unavailable/binned_age/clinical.csv", sha256="c" * 64)
    write_json(path, manifest)
    result = build_report([saved_runs.spearman, second.spearman], [saved_runs.lmm, second.lmm], saved_runs.output)
    provenance = result["master_provenance"]
    assert {row["source_master_match"] for row in provenance if row["atlas"] == "atlas_with_underscores"} == {"matched"}
    assert {row["source_master_match"] for row in provenance if row["atlas"] == "second_atlas"} == {"mismatch"}
    assert any("Source master mismatch for second_atlas" in warning for warning in result["warnings"])
    assert result["counts"]["spearman_rows"] == 8
    assert result["counts"]["lmm_fit_rows"] == 6


@pytest.mark.parametrize("kind", ["spearman", "lmm"])
@pytest.mark.parametrize("alias", ["parent_segments", "symlink"])
def test_repeated_canonical_run_roots_fail_before_report_creation(saved_runs, tmp_path, kind, alias):
    from simnibs_parcel_analysis.analysis_report import build_report
    root = getattr(saved_runs, kind)
    if alias == "symlink":
        alternative = tmp_path / "alias directory"
        alternative.symlink_to(root, target_is_directory=True)
    else:
        alternative = root / ".." / root.name
    with pytest.raises(ValueError, match=f"Duplicate {kind} run directory"):
        build_report([root, alternative] if kind == "spearman" else None,
                     [root, alternative] if kind == "lmm" else None, saved_runs.output)
    assert not saved_runs.output.exists()


@pytest.mark.parametrize("kind", ["spearman", "lmm"])
def test_distinct_run_roots_cannot_reuse_an_analysis_name(saved_runs, tmp_path, kind):
    from simnibs_parcel_analysis.analysis_report import build_report
    second = second_atlas_runs(saved_runs, tmp_path, name=saved_runs.name)
    roots = [getattr(saved_runs, kind), getattr(second, kind)]
    with pytest.raises(ValueError, match=f"Duplicate {kind} analysis name across run directories"):
        build_report(roots if kind == "spearman" else None, roots if kind == "lmm" else None, saved_runs.output)
    assert not saved_runs.output.exists()


@pytest.mark.parametrize("kind", ["spearman", "lmm"])
def test_cross_root_hypothesis_aliases_remain_rejected(saved_runs, tmp_path, kind):
    from simnibs_parcel_analysis.analysis_report import build_report
    second = second_atlas_runs(saved_runs, tmp_path, atlas="atlas_with_underscores",
                               name="renamed_same_hypotheses", source_hash="a" * 64)
    roots = [getattr(saved_runs, kind), getattr(second, kind)]
    with pytest.raises(ValueError, match="Duplicate cross-analysis"):
        build_report(roots if kind == "spearman" else None, roots if kind == "lmm" else None, saved_runs.output)
    assert not saved_runs.output.exists()


@pytest.mark.parametrize("sequences", [False, True])
def test_single_run_provenance_fields_remain_compatible(saved_runs, sequences):
    from simnibs_parcel_analysis.analysis_report import build_report
    spear = [saved_runs.spearman] if sequences else str(saved_runs.spearman)
    lmm = (str(saved_runs.lmm),) if sequences else saved_runs.lmm
    result = build_report(spear, lmm, saved_runs.output)
    assert result["spearman_run"] == str(saved_runs.spearman.resolve())
    assert result["lmm_run"] == str(saved_runs.lmm.resolve())
    assert result["spearman_runs"] == [result["spearman_run"]]
    assert result["lmm_runs"] == [result["lmm_run"]]
    assert result["counts"]["spearman_rows"] == 4
    assert result["counts"]["lmm_fit_rows"] == 3


@pytest.mark.parametrize("metadata,expected", [
    ({"normalization_method": "none"}, False),
    ({"normalization_method": "divide", "normalization_column": "magnE_mean_brain_mean"}, True),
    ({"normalization_method": "divide", "normalization_column": "other_mean"}, False),
    ({"normalization_method": "divide"}, None),
    ({"normalization_method": "brain_mean", "normalization_column": "magnE_mean_brain_mean"}, None),
    ({}, None),
    ({"normed_global_field": "1.0"}, True),
    ({"normed_global_field": "0.0"}, False),
])
def test_report_resolves_effective_global_normalization_from_saved_metadata(metadata, expected):
    from simnibs_parcel_analysis.analysis_report import _normalization_metadata
    resolved = _normalization_metadata({"field_name": "magnE_mean", **metadata}, {}, {})
    assert resolved["normed_global_field"] is expected


@pytest.mark.parametrize("settings_key", ["settings", "arguments"])
def test_custom_feature_normalization_uses_requested_analysis_field(settings_key):
    from simnibs_parcel_analysis.analysis_report import _normalization_metadata
    raw = dict(field_name="source_field", normalization_method="divide",
               normalization_column="magnE_mean_brain_mean", normed_global_field=True)
    resolved = _normalization_metadata(raw, {}, {settings_key: {"field_name": "magnE_mean"}})
    assert resolved["normed_global_field"] is True


def test_raw_and_normalized_variants_share_source_without_colliding_or_pooling_stability(saved_runs):
    add_normalized_variant(saved_runs)
    build(saved_runs, fdr_method="bh")
    payload = report_data(saved_runs.output)
    assert len(payload["spearman"]) == 8
    assert len(payload["lmm"]) == 6
    for kind in ("spearman", "lmm"):
        assert {row["normed_global_field"] for row in payload[kind]} == {False, True}
        assert all(row["normalization_column"] == "magnE_mean_brain_mean"
                   for row in payload[kind] if row["normed_global_field"])
    assert all(row["source_master_match"] == "matched" for row in payload["provenance"])
    for table in ("spearman", "lmm_fits", "lmm_coefficients", "lmm_aic", "overview", "provenance"):
        assert {row["normed_global_field"] for row in read_csv(saved_runs.output / f"{table}.csv")} == {"False", "True"}
    stability = read_csv(saved_runs.output / "roi_stability.csv")
    assert {row["normed_global_field"] for row in stability} == {"False", "True"}
    assert all(row["n_configurations"] == "1" for row in stability)
    assert all(row["q_value"] is not None for row in payload["spearman"])
    # The source-only registry remains one master; discovery uses both analyses.
    assert len(read_csv(saved_runs.spearman / "masters.tsv")) == 1


def test_custom_predictor_report_retains_source_field_groups_and_requested_normalization(saved_runs):
    variant = add_normalized_variant(saved_runs)
    path = variant.spearman / "spearman.csv"
    rows = read_csv(path)
    for row in rows:
        row["field_name"] = "source_field"
    write_csv(path, rows)
    manifest_path = variant.spearman / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["settings"]["field_name"] = "magnE_mean"
    write_json(manifest_path, manifest)
    build(saved_runs)
    normalized = [row for row in report_data(saved_runs.output)["spearman"]
                  if row["analysis"] == variant.name]
    assert len(normalized) == 4
    assert all(row["field_name"] == "source_field" and row["normed_global_field"] is True for row in normalized)


def test_mixed_as_is_normalization_provenance_keeps_boolean_scalar_blank_and_descriptors(saved_runs):
    path = saved_runs.spear_dir / "spearman.csv"
    rows = read_csv(path)
    rows.extend({**row, "normalization_method": "divide", "normalization_column": "magnE_mean_brain_mean",
                 "normed_global_field": True} for row in list(rows))
    write_csv(path, rows)
    manifest_path = saved_runs.spear_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["n_hypotheses"] = len(rows)
    write_json(manifest_path, manifest)
    build(saved_runs)
    payload = report_data(saved_runs.output)
    source = next(row for row in payload["provenance"] if row["kind"] == "spearman")
    assert source["normed_global_field"] is None
    assert {item["normed_global_field"] for item in source["normalization_descriptors"]} == {False, True}
    source_csv = next(row for row in read_csv(saved_runs.output / "provenance.csv") if row["kind"] == "spearman")
    assert source_csv["normed_global_field"] == ""
    assert {row["normed_global_field"] for row in payload["overview"] if row["kind"] == "spearman"} == {False, True}


@pytest.mark.parametrize("location", ["fit", "configuration", "coefficient", "aic", "registry"])
def test_conflicting_saved_global_normalization_flags_fail_before_output_creation(saved_runs, location):
    variant = add_normalized_variant(saved_runs)
    if location == "configuration":
        path = variant.lmm / "run.json"
        manifest = json.loads(path.read_text())
        manifest["configurations"][0]["normed_global_field"] = False
        write_json(path, manifest)
    elif location == "registry":
        path = saved_runs.lmm / "analyses.tsv"
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        rows[1]["normed_global_field"] = False
        write_csv(path, rows, delimiter="\t")
    else:
        path = variant.lmm / {"fit": "fit_status.csv", "coefficient": "coefficients.csv", "aic": "aic/comparisons.csv"}[location]
        rows = read_csv(path)
        rows[0]["normed_global_field"] = False
        write_csv(path, rows)
    with pytest.raises(ValueError, match="(?i)normed_global_field"):
        build(saved_runs)
    assert not saved_runs.output.exists()


@pytest.mark.parametrize("include_spearman", [False, True])
def test_report_retains_ambiguous_legacy_normalization_as_unknown(saved_runs, include_spearman):
    for table in ("fit_status.csv", "aic/comparisons.csv"):
        path = saved_runs.lmm_dir / table
        rows = read_csv(path)
        for row in rows:
            row.pop("normalization_method", None)
        write_csv(path, rows)
    manifest_path = saved_runs.lmm_dir / "run.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["configurations"][0].pop("normalization_method")
    write_json(manifest_path, manifest)
    from simnibs_parcel_analysis.analysis_report import build_report
    build_report(saved_runs.spearman if include_spearman else None, saved_runs.lmm, saved_runs.output)
    assert all(row["normed_global_field"] is None for row in report_data(saved_runs.output)["lmm"])
    assert all(row["normed_global_field"] == "" for row in read_csv(saved_runs.output / "lmm_fits.csv"))
    assert all(row["normed_global_field"] == "" for row in read_csv(saved_runs.output / "roi_stability.csv")
               if row["kind"] == "lmm")


def test_source_hash_match_does_not_backfill_raw_normalization_into_normalized_regression(saved_runs):
    path = saved_runs.lmm_dir / "fit_status.csv"
    rows = read_csv(path)
    for row in rows:
        row.update(normalization_method="divide", normalization_column="magnE_mean_brain_mean", normed_global_field=True)
    write_csv(path, rows)
    manifest_path = saved_runs.lmm_dir / "run.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["configurations"][0].update(normalization_method="divide", normalization_column="magnE_mean_brain_mean",
                                          normed_global_field=True)
    write_json(manifest_path, manifest)
    path = saved_runs.lmm_dir / "aic/comparisons.csv"
    rows = read_csv(path)
    for row in rows:
        row.update(normalization_method="divide", normalization_column="magnE_mean_brain_mean", normed_global_field=True)
    write_csv(path, rows)
    build(saved_runs)
    payload = report_data(saved_runs.output)
    assert all(row["source_master_match"] == "matched" for row in payload["provenance"])
    assert all(row["normed_global_field"] is False for row in payload["spearman"])
    assert all(row["normed_global_field"] is True for row in payload["lmm"])
    assert all(row["normalization_method"] == "divide" for row in payload["lmm"])
