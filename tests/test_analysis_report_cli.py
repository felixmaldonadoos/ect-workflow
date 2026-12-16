"""Report arguments combine batches without changing the single-run interface."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from simnibs_parcel_analysis import analysis_report


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def report_cli(monkeypatch):
    spec = importlib.util.spec_from_file_location("report_cli_multiple_runs", ROOT / "cli/postprocessing/report.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    captured = []

    def build(spearman, lmm, output, **options):
        captured.append((spearman, lmm, output, options))
        return {"output_directory": str(output), "counts": {"spearman_rows": 12,
                "lmm_fit_rows": 24, "lmm_coefficient_rows": 168}, "warnings": []}

    monkeypatch.setattr(analysis_report, "build_report", build)
    return SimpleNamespace(module=module, captured=captured)


def test_repeated_runs_forward_both_ordered_lists(report_cli, tmp_path):
    spear = [tmp_path / "spearman_old", tmp_path / "spearman_cabnp"]
    lmm = [tmp_path / "lmm_old", tmp_path / "lmm_cabnp"]
    output = tmp_path / "combined"
    arguments = [item for path in spear for item in ("--spearman-run", str(path))]
    arguments += [item for path in lmm for item in ("--lmm-run", str(path))]
    arguments += ["--output-dir", str(output), "--title", "All atlases", "--fdr-method", "bh"]
    assert report_cli.module.main(arguments) == 0
    first, second, actual_output, options = report_cli.captured[0]
    assert first == spear and second == lmm and actual_output == output
    assert options["title"] == "All atlases" and options["fdr_method"] == "bh"


def test_single_run_preserves_path_argument(report_cli, tmp_path):
    lmm = tmp_path / "lmm_one"
    assert report_cli.module.main(["--lmm-run", str(lmm), "--output-dir", str(tmp_path / "report")]) == 0
    spear, actual_lmm, _, _ = report_cli.captured[0]
    assert spear is None and actual_lmm == lmm


def test_default_destination_uses_first_batch(report_cli, tmp_path):
    base = tmp_path / "analysis"
    first = base / "spearman" / "spearman_old"
    second = tmp_path / "other" / "spearman_new"
    assert report_cli.module.main(["--spearman-run", str(first), "--spearman-run", str(second)]) == 0
    spear, lmm, output, _ = report_cli.captured[0]
    assert spear == [first, second] and lmm is None
    assert output.parent == base / "reports"


def test_no_run_is_rejected(report_cli):
    with pytest.raises(SystemExit):
        report_cli.module.main([])
    assert not report_cli.captured
