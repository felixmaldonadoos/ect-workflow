"""The PDF companion preserves the saved-report scope and output provenance."""

from __future__ import annotations

import builtins
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

from test_analysis_report import CLI, add_formula_variants, add_log_variant, add_normalized_variant, read_csv, saved_runs, report_data, write_csv


def build(fixture, **options):
    from simnibs_parcel_analysis.analysis_report import build_report
    return build_report(fixture.spearman, fixture.lmm, fixture.output, **options)


def test_html_default_does_not_import_pdf_or_plotting_modules(saved_runs, monkeypatch):
    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        if "analysis_report_pdf" in name or name == "matplotlib" or name.startswith("matplotlib."):
            raise AssertionError("HTML-only reporting must not import PDF dependencies")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    manifest = build(saved_runs)
    assert (saved_runs.output / "index.html").is_file()
    assert not (saved_runs.output / "report.pdf").exists()
    assert "report.pdf" not in manifest["artifacts"]


def test_pdf_dependency_failure_is_clear_and_precedes_output_creation(saved_runs, monkeypatch):
    original = importlib.util.find_spec

    def unavailable(name, *args, **kwargs):
        return None if name == "matplotlib" else original(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", unavailable)
    with pytest.raises((ValueError, RuntimeError, ImportError), match="(?i)matplotlib"):
        build(saved_runs, pdf=True)
    assert not saved_runs.output.exists()


def test_pdf_receives_complete_unfiltered_results_and_selected_terms(saved_runs, monkeypatch):
    pytest.importorskip("matplotlib")
    from simnibs_parcel_analysis import analysis_report_pdf
    observed = []

    def render(payload, path, terms=("E", "E:ef_sf")):
        observed.append((payload, Path(path), tuple(terms)))
        Path(path).write_bytes(b"%PDF-1.4\n%%EOF\n")
        return {"pages": 1}

    monkeypatch.setattr(analysis_report_pdf, "write_pdf", render)
    manifest = build(saved_runs, pdf=True, pdf_terms=("E:ef_sf",))
    assert len(observed) == 1
    payload, path, terms = observed[0]
    assert terms == ("E:ef_sf",)
    assert path == saved_runs.output / "report.pdf"
    assert len(payload["spearman"]) == 4
    assert any(row["p_value"] > .05 for row in payload["spearman"])
    assert len(payload["lmm"]) == 3
    failed = [row for row in payload["lmm"] if row["status"] == "failed"]
    assert len(failed) == 1 and failed[0]["converged"] is True
    assert not failed[0]["terms"]
    assert manifest["pdf"]["pages"] == 1
    assert "report.pdf" in manifest["artifacts"]


def test_real_pdf_is_complete_hashed_and_does_not_leave_figures_open(saved_runs):
    pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt

    before = plt.get_fignums()
    manifest = build(saved_runs, pdf=True)
    path = saved_runs.output / "report.pdf"
    raw = path.read_bytes()
    assert raw.startswith(b"%PDF-")
    assert raw.rstrip().endswith(b"%%EOF")
    pages = len(re.findall(rb"/Type\s*/Page\b", raw))
    assert pages > 0
    assert manifest["pdf"]["pages"] == pages
    assert manifest["artifacts"]["report.pdf"]["sha256"] == sha256(raw).hexdigest()
    stored = json.loads((saved_runs.output / "manifest.json").read_text())
    assert stored["artifacts"]["report.pdf"] == manifest["artifacts"]["report.pdf"]
    assert plt.get_fignums() == before
    # Both forms retain the same original rows and failed inference.
    data = report_data(saved_runs.output)
    assert len(data["spearman"]) == 4 and len(data["lmm"]) == 3


def test_pdf_cli_runs_from_unrelated_directory(saved_runs, tmp_path):
    pytest.importorskip("matplotlib")
    environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "MPLBACKEND": "Agg",
                   "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    completed = subprocess.run([
        sys.executable, "-B", str(CLI),
        "--spearman-run", str(saved_runs.spearman), "--lmm-run", str(saved_runs.lmm),
        "--output-dir", str(saved_runs.output), "--pdf", "--pdf-terms", "E",
    ], cwd=tmp_path, env=environment, text=True, capture_output=True, timeout=120)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert str(saved_runs.output / "report.pdf") in completed.stdout
    assert (saved_runs.output / "index.html").is_file()
    assert (saved_runs.output / "report.pdf").read_bytes().startswith(b"%PDF-")


def test_renderer_refuses_existing_pdf_without_overwriting(tmp_path):
    pytest.importorskip("matplotlib")
    from simnibs_parcel_analysis.analysis_report_pdf import write_pdf

    path = tmp_path / "existing.pdf"
    path.write_bytes(b"prior PDF")
    with pytest.raises(FileExistsError):
        write_pdf({"summary": {}, "overview": [], "provenance": [], "spearman": [], "lmm": []}, path)
    assert path.read_bytes() == b"prior PDF"


def test_pdf_paginates_all_significant_rows_and_keeps_nonsignificant_matrix_cells(saved_runs):
    pytest.importorskip("matplotlib")
    from simnibs_parcel_analysis.analysis_report_pdf import write_pdf

    build(saved_runs)
    payload = report_data(saved_runs.output)
    base = payload["spearman"][0]
    payload["spearman"] = [
        {**base, "roi": f"lh.ROI_{index:03d}", "roi_name": f"Region {index}",
         "p_value": .01 if index < 100 else .20}
        for index in range(101)
    ]
    for row in payload["overview"]:
        if row["kind"] == "spearman":
            row.update(n_results=101, n_valid=101, n_significant=100)
    path = saved_runs.output / "paginated.pdf"
    metadata = write_pdf(payload, path)
    assert metadata["spearman_significant_rows"] == 100
    assert metadata["lmm_significant_rows"] == 2
    assert metadata["spearman_matrix_rows"] == 101
    assert metadata["lmm_matrix_rows"] == 6
    assert metadata["matrix_pages"] >= 3
    pages = len(re.findall(rb"/Type\s*/Page\b", path.read_bytes()))
    assert metadata["pages"] == pages
    assert pages > metadata["matrix_pages"]


def test_pdf_separates_regression_links_and_labels_coefficient_scales(saved_runs, monkeypatch):
    pytest.importorskip("matplotlib")
    from simnibs_parcel_analysis import analysis_report_pdf

    add_log_variant(saved_runs)
    observed = []
    original = analysis_report_pdf._Writer.figure

    def figure(writer, title, context=""):
        observed.append((title, context))
        return original(writer, title, context)

    monkeypatch.setattr(analysis_report_pdf._Writer, "figure", figure)
    manifest = build(saved_runs, pdf=True)
    matrices = [context for title, context in observed if title.startswith("Regression ROI matrix")]
    assert len(matrices) == 8  # Two links × two sex treatments × two selected terms.
    assert sum("link_function: log" in context for context in matrices) == 4
    assert sum("link_function: identity" in context for context in matrices) == 4
    assert all("distribution_family: gaussian" in context for context in matrices)
    assert all("coefficient_scale: log_mean_cgi_change" in context for context in matrices if "link_function: log" in context)
    assert manifest["pdf"]["lmm_significant_rows"] == 8
    assert manifest["pdf"]["lmm_matrix_rows"] == 12


def test_pdf_retains_all_failed_fits_with_a_blank_coefficient_export(saved_runs):
    pytest.importorskip("matplotlib")
    path = saved_runs.lmm_dir / "fit_status.csv"
    rows = read_csv(path)
    for row in rows:
        row.update(status="failed", error="Wald inference unavailable")
    write_csv(path, rows)
    (saved_runs.lmm_dir / "coefficients.csv").write_text("\n", encoding="utf-8")
    manifest = build(saved_runs, pdf=True, pdf_terms=("E",))
    assert manifest["pdf"]["lmm_significant_rows"] == 0
    assert manifest["pdf"]["lmm_matrix_rows"] == 3
    assert manifest["inference_diagnostics"] == {
        "n_converged_without_wald": 3, "n_not_converged": 0, "n_convergence_unknown": 0,
    }
    assert (saved_runs.output / "report.pdf").read_bytes().startswith(b"%PDF-")
    assert all(row["status"] == "failed" and not row["terms"] for row in report_data(saved_runs.output)["lmm"])


def test_pdf_spearman_table_includes_r_squared_and_retains_signed_rho(saved_runs, monkeypatch):
    pytest.importorskip("matplotlib")
    from simnibs_parcel_analysis import analysis_report_pdf
    from simnibs_parcel_analysis.analysis_report import build_report

    source = saved_runs.spear_dir / "spearman.csv"
    rows = read_csv(source)
    rows[1]["p_value"] = ".01"  # Include the negative association in the PDF table.
    write_csv(source, rows)
    observed = []
    original = analysis_report_pdf._Writer.table

    def table(writer, title, columns, values, context="", widths=None):
        if title == "Significant Spearman results":
            observed.extend(dict(zip(columns, row)) for row in values)
        return original(writer, title, columns, values, context, widths)

    monkeypatch.setattr(analysis_report_pdf._Writer, "table", table)
    build_report(saved_runs.spearman, None, saved_runs.output, pdf=True)
    assert len(observed) == 4
    assert any(float(row["rho"]) < 0 for row in observed)
    for row in observed:
        assert float(row["r_squared"]) == pytest.approx(float(row["rho"]) ** 2)


def test_pdf_formula_variants_use_separate_labeled_regression_facets(saved_runs, monkeypatch):
    pytest.importorskip("matplotlib")
    from simnibs_parcel_analysis import analysis_report_pdf

    add_formula_variants(saved_runs)
    contexts = []
    original = analysis_report_pdf._Writer.figure

    def figure(writer, title, context=""):
        if title.startswith("Regression ROI matrix"):
            contexts.append(context)
        return original(writer, title, context)

    monkeypatch.setattr(analysis_report_pdf._Writer, "figure", figure)
    manifest = build(saved_runs, pdf=True, pdf_terms=("E",))
    assert len(contexts) == 4  # Two full/null pairs × two sex treatments.
    assert sum("formula_name: baseline" in context for context in contexts) == 2
    assert sum("formula_name: adjusted" in context for context in contexts) == 2
    assert all("full_formula:" in context and "null_formula:" in context for context in contexts)
    assert manifest["pdf"]["lmm_matrix_rows"] == 6


def test_pdf_global_normalization_has_visible_inventory_and_separate_regression_facets(saved_runs, monkeypatch):
    pytest.importorskip("matplotlib")
    from simnibs_parcel_analysis import analysis_report_pdf

    add_normalized_variant(saved_runs)
    inventories, contexts = [], []
    original_table, original_figure = analysis_report_pdf._Writer.table, analysis_report_pdf._Writer.figure

    def table(writer, title, columns, values, context="", widths=None):
        if title == "Analysis inventory":
            inventories.extend(dict(zip(columns, row)) for row in values)
        return original_table(writer, title, columns, values, context, widths)

    def figure(writer, title, context=""):
        if title.startswith("Regression ROI matrix"):
            contexts.append(context)
        return original_figure(writer, title, context)

    monkeypatch.setattr(analysis_report_pdf._Writer, "table", table)
    monkeypatch.setattr(analysis_report_pdf._Writer, "figure", figure)
    manifest = build(saved_runs, pdf=True, pdf_terms=("E",))
    assert {row["normed_global_field"] for row in inventories} == {False, True}
    assert len(contexts) == 4  # Two normalization variants by two sex treatments.
    assert sum("normed_global_field: True" in context for context in contexts) == 2
    assert sum("normed_global_field: False" in context for context in contexts) == 2
    assert all("normalization_column: magnE_mean_brain_mean" in context
               for context in contexts if "normed_global_field: True" in context)
    assert manifest["pdf"]["lmm_matrix_rows"] == 6
