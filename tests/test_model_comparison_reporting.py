"""Optional model comparisons preserve the existing coefficient review contract."""

from __future__ import annotations

import csv
from hashlib import sha256
from pathlib import Path

import pytest

from simnibs_parcel_analysis.analysis_report import FIT_KEY, build_report
from test_analysis_report import (
    add_log_variant,
    read_csv,
    report_data,
    saved_runs,
    write_csv,
)


def _header(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return next(csv.reader(stream))


def _source_hashes(saved):
    return {
        str(path): sha256(path.read_bytes()).hexdigest()
        for root in (saved.spearman, saved.lmm)
        for path in root.rglob("*") if path.is_file()
    }


def _add_comparisons(folder):
    """Represent additive workflow artifacts; reporting does not interpret them yet."""
    fits = read_csv(folder / "fit_status.csv")
    for index, row in enumerate(fits):
        eligible = row["sex_effect_choice"] == "fixed" and row["fit_backend"] == "ols"
        row.update(
            comparison_requested_method="auto",
            comparison_status="ok" if eligible else "unavailable",
            comparison_method=("partial_f" if index == 0 else "davidson_mackinnon_j") if eligible else "none",
            comparison_relation="null_nested_in_full" if index == 0 else "nonnested",
            comparison_partial="False",
            comparison_full_model_id=row["model_id"],
            comparison_null_model_id="null_" + row["model_id"],
            comparison_f_statistic="22" if eligible and index == 0 else "",
            comparison_f_p_value=".0000000001" if eligible and index == 0 else "",
            comparison_f_df_num="2" if eligible and index == 0 else "",
            comparison_f_df_den="29" if eligible and index == 0 else "",
            comparison_cohens_f_squared=str(22 * 2 / 29) if eligible and index == 0 else "NaN",
            comparison_j_full_into_null_statistic="-8" if eligible and index == 1 else "",
            comparison_j_full_into_null_p_value=".00000002" if eligible and index == 1 else "",
            comparison_j_full_into_null_status="ok" if eligible and index == 1 else "not_applicable",
            comparison_j_null_into_full_statistic=".25" if eligible and index == 1 else "",
            comparison_j_null_into_full_p_value=".8" if eligible and index == 1 else "",
            comparison_j_null_into_full_status="ok" if eligible and index == 1 else "not_applicable",
            comparison_future_diagnostic="unknown fields remain available in full CSV",
        )
    write_csv(folder / "fit_status.csv", fits)
    sidecar = folder / "model_comparisons.csv"
    write_csv(sidecar, [
        {**{key: row[key] for key in FIT_KEY},
         **{key: value for key, value in row.items() if key.startswith("comparison_")}}
        for row in fits
    ])
    # Reports must continue to ingest only final primary aggregates.
    write_csv(folder / "fits/fixed/configuration_0001/model_comparisons.csv", read_csv(sidecar))
    return fits, sidecar


@pytest.mark.parametrize("fdr_method", ["none", "bh", "by"])
def test_comparison_artifacts_preserve_existing_reports_across_all_four_models(saved_runs, tmp_path, fdr_method):
    log_folder = add_log_variant(saved_runs)
    baseline = tmp_path / "without comparisons"
    baseline_manifest = build_report(saved_runs.spearman, saved_runs.lmm, baseline, fdr_method=fdr_method)
    baseline_data = report_data(baseline)
    primary = {
        str(path): path.read_bytes()
        for folder in (saved_runs.lmm_dir, log_folder)
        for path in (folder / "coefficients.csv", folder / "aic/comparisons.csv")
    }
    sidecars = []
    expected_comparisons = {}
    for folder in (saved_runs.lmm_dir, log_folder):
        fits, sidecar = _add_comparisons(folder)
        expected_comparisons.update({
            tuple(row[key] for key in FIT_KEY): {key: value for key, value in row.items() if key.startswith("comparison_")}
            for row in fits
        })
        sidecars.append(sidecar)
    before = _source_hashes(saved_runs)

    manifest = build_report(saved_runs.spearman, saved_runs.lmm, saved_runs.output, fdr_method=fdr_method)
    data = report_data(saved_runs.output)

    assert manifest["counts"] == baseline_manifest["counts"]
    assert manifest["fdr_family_definition"] == baseline_manifest["fdr_family_definition"]
    assert manifest["warnings"] == baseline_manifest["warnings"]
    assert {(row["link_function"], row["sex_effect_choice"]) for row in data["lmm"]} == {
        ("identity", "fixed"), ("identity", "random"), ("log", "fixed"), ("log", "random"),
    }
    for key in ("lmm", "spearman", "overview", "provenance"):
        assert data[key] == baseline_data[key]
    assert all(not any(key.startswith("comparison_") for key in row) for row in data["lmm"])

    # Comparison tests do not acquire coefficient q-values or alter AIC joins,
    # existing export headers, significance counts, or coefficient families.
    for filename in ("spearman.csv", "lmm_coefficients.csv", "lmm_aic.csv", "overview.csv", "roi_stability.csv", "provenance.csv"):
        assert _header(saved_runs.output / filename) == _header(baseline / filename)
        assert (saved_runs.output / filename).read_bytes() == (baseline / filename).read_bytes()
    exported = read_csv(saved_runs.output / "lmm_fits.csv")
    original = read_csv(baseline / "lmm_fits.csv")
    assert [{key: value for key, value in row.items() if not key.startswith("comparison_")} for row in exported] == original
    assert {row["comparison_method"] for row in exported} == {"partial_f", "davidson_mackinnon_j", "none"}
    assert all(row["comparison_full_model_id"] == row["model_id"] for row in exported)
    assert all("comparison_q_value" not in row for row in exported)
    assert {
        tuple(row[key] for key in FIT_KEY): {key: value for key, value in row.items() if key.startswith("comparison_")}
        for row in exported
    } == expected_comparisons

    inputs = {item["path"] for item in manifest["inputs"]}
    assert all(str(path) not in inputs for path in sidecars)
    assert not (saved_runs.output / "model_comparisons.csv").exists()
    assert _source_hashes(saved_runs) == before
    assert all(Path(path).read_bytes() == content for path, content in primary.items())


@pytest.mark.parametrize("coefficient_format", ["legacy_blank", "header_only"])
def test_available_model_comparisons_do_not_promote_failed_wald_fits(saved_runs, coefficient_format):
    fits = read_csv(saved_runs.lmm_dir / "fit_status.csv")
    for row in fits:
        row.update(status="failed", converged="True", error="Invalid fixed-effect covariance")
    write_csv(saved_runs.lmm_dir / "fit_status.csv", fits)
    coefficient_path = saved_runs.lmm_dir / "coefficients.csv"
    header = _header(coefficient_path)
    if coefficient_format == "legacy_blank":
        coefficient_path.write_text("\n", encoding="utf-8")
    else:
        with coefficient_path.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(header)
    _, sidecar = _add_comparisons(saved_runs.lmm_dir)
    before = _source_hashes(saved_runs)

    manifest = build_report(None, saved_runs.lmm, saved_runs.output, fdr_method="bh")
    data = report_data(saved_runs.output)

    assert manifest["counts"]["lmm_fit_rows"] == 3
    assert manifest["counts"]["lmm_coefficient_rows"] == 0
    assert {row["status"] for row in data["lmm"]} == {"failed"}
    assert all(row["terms"] == {} for row in data["lmm"])
    assert sum(row["n_failed"] for row in data["overview"]) == 3
    exported = read_csv(saved_runs.output / "lmm_fits.csv")
    assert sum(row["comparison_status"] == "ok" for row in exported) == 2
    assert {row["status"] for row in exported} == {"failed"}
    inputs = {item["path"]: item for item in manifest["inputs"]}
    assert inputs[str(coefficient_path)]["sha256"] == before[str(coefficient_path)]
    assert str(sidecar) not in inputs
    assert _source_hashes(saved_runs) == before


def test_legacy_report_without_comparison_settings_or_artifacts_still_loads(saved_runs):
    assert not list(saved_runs.lmm.rglob("model_comparisons.csv"))
    before = _source_hashes(saved_runs)

    manifest = build_report(saved_runs.spearman, saved_runs.lmm, saved_runs.output, fdr_method="bh")
    data = report_data(saved_runs.output)

    assert manifest["counts"]["lmm_fit_rows"] == 3
    assert manifest["counts"]["lmm_coefficient_rows"] == 4
    assert {row["status"] for row in data["lmm"]} == {"ok", "failed"}
    assert {row["link_function"] for row in data["lmm"]} == {"identity"}
    assert not any(name.startswith("comparison_") for name in _header(saved_runs.output / "lmm_fits.csv"))
    coefficients = read_csv(saved_runs.output / "lmm_coefficients.csv")
    assert sorted(float(row["q_value"]) for row in coefficients) == pytest.approx([.04, .04, .2, .2])
    assert _source_hashes(saved_runs) == before
