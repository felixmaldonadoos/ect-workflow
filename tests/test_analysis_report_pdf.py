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

from test_analysis_report import CLI, saved_runs, report_data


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
