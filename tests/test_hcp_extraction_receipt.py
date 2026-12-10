"""CLI receipt handoff coverage using a stub extraction function only."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import Mock

import pytest


RUNNER = Path(__file__).resolve().parents[1] / "cli/postprocessing/hcp/extract_roi_values.py"


@pytest.fixture
def receipt_cli(monkeypatch):
    fake = ModuleType("simnibs_parcel_analysis.hcp_extraction")
    fake.run_hcp_extraction = Mock()
    monkeypatch.setitem(sys.modules, fake.__name__, fake)
    specification = importlib.util.spec_from_file_location("hcp_extraction_receipt_cli", RUNNER)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module, fake.run_hcp_extraction


def completed_run(path):
    path.mkdir()
    (path / "manifest.json").write_text(json.dumps({"status": "complete"}) + "\n")
    return path


def test_receipt_flag_parses_as_optional_path(receipt_cli, tmp_path):
    module, _ = receipt_cli
    assert module.parse_args([]).result_path_file is None
    target = tmp_path / "new receipt.txt"
    assert module.parse_args(["--result-path-file", str(target)]).result_path_file == target


def test_success_writes_actual_absolute_path_and_preserves_cli_arguments(receipt_cli, tmp_path, capsys):
    module, extraction = receipt_cli
    directory = completed_run(tmp_path / "actual extraction run")
    target = tmp_path / "new receipt.txt"
    query = tmp_path / "query.csv"
    labels = tmp_path / "labels.csv"
    results = tmp_path / "results"

    def extract(*args, **kwargs):
        assert not target.exists()
        return directory

    extraction.side_effect = extract
    status = module.main([
        "--query-path", str(query), "--results-root", str(results),
        "--field-name", "magnJ", "--roi-level", "cortex", "--cpus", "3",
        "--region-labels", str(labels), "--result-path-file", str(target),
    ])

    assert status == 0
    assert target.read_text() == str(directory.resolve()) + "\n"
    assert capsys.readouterr().out == f"HCP extraction results: {directory}\n"
    extraction.assert_called_once_with(
        query, field_name="magnJ", cpus=3, roi_level="cortex",
        region_labels_path=labels, results_root=results,
    )


def test_receipt_resolves_relative_return_path(receipt_cli, tmp_path, monkeypatch):
    module, extraction = receipt_cli
    directory = completed_run(tmp_path / "completed run")
    monkeypatch.chdir(tmp_path)
    extraction.return_value = Path("completed run")

    assert module.main(["--result-path-file", "receipt.txt"]) == 0

    assert (tmp_path / "receipt.txt").read_text() == str(directory.resolve()) + "\n"


def test_without_receipt_existing_main_behavior_is_unchanged(receipt_cli, tmp_path, capsys):
    module, extraction = receipt_cli
    directory = tmp_path / "stub output"
    extraction.return_value = directory

    assert module.main([]) == 0

    assert capsys.readouterr().out == f"HCP extraction results: {directory}\n"
    assert not directory.exists()


@pytest.mark.parametrize("kind", ["file", "directory", "symlink", "dangling_symlink"])
def test_existing_receipt_or_symlink_fails_before_extraction(receipt_cli, tmp_path, kind):
    module, extraction = receipt_cli
    target = tmp_path / "receipt"
    if kind == "file":
        target.write_text("keep")
    elif kind == "directory":
        target.mkdir()
    else:
        destination = tmp_path / "linked target"
        if kind == "symlink":
            destination.write_text("keep")
        target.symlink_to(destination)

    with pytest.raises(FileExistsError, match="receipt already exists"):
        module.main(["--result-path-file", str(target)])

    extraction.assert_not_called()
    if kind == "file":
        assert target.read_text() == "keep"
    elif kind in ("symlink", "dangling_symlink"):
        assert target.is_symlink()


def test_missing_receipt_parent_fails_before_extraction(receipt_cli, tmp_path):
    module, extraction = receipt_cli
    target = tmp_path / "missing parent" / "receipt.txt"

    with pytest.raises(FileNotFoundError, match="parent must be an existing directory"):
        module.main(["--result-path-file", str(target)])

    extraction.assert_not_called()
    assert not target.parent.exists()


def test_failed_extraction_does_not_publish_receipt(receipt_cli, tmp_path):
    module, extraction = receipt_cli
    target = tmp_path / "receipt.txt"
    extraction.side_effect = RuntimeError("extraction failed")

    with pytest.raises(RuntimeError, match="extraction failed"):
        module.main(["--result-path-file", str(target)])

    assert not target.exists()


@pytest.mark.parametrize("manifest", [None, "not json", {"status": "running"}, []])
def test_missing_or_incomplete_manifest_does_not_publish_receipt(receipt_cli, tmp_path, manifest):
    module, extraction = receipt_cli
    directory = tmp_path / "partial run"
    directory.mkdir()
    if manifest is not None:
        (directory / "manifest.json").write_text(manifest if isinstance(manifest, str) else json.dumps(manifest))
    extraction.return_value = directory
    target = tmp_path / "receipt.txt"

    with pytest.raises((ValueError, FileNotFoundError)):
        module.main(["--result-path-file", str(target)])

    assert not target.exists()


def test_receipt_created_during_extraction_is_not_overwritten(receipt_cli, tmp_path):
    module, extraction = receipt_cli
    directory = completed_run(tmp_path / "completed run")
    target = tmp_path / "receipt.txt"

    def extract(*args, **kwargs):
        target.write_text("another process owns this receipt\n")
        return directory

    extraction.side_effect = extract
    with pytest.raises(FileExistsError):
        module.main(["--result-path-file", str(target)])
    assert target.read_text() == "another process owns this receipt\n"
