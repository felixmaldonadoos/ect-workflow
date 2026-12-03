"""Exact atlas-name lookup and annotation of prepared, saved correlation runs."""

import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from simnibs_parcel_analysis.hcp_labels import (
    HCPRegionLabels,
    annotate_hcp_regions,
    label_saved_hcp_run,
    load_hcp_region_labels,
)


LABEL_ROWS = [
    {"region": "V1", "LR": "L", "regionLongName": "Left V1  exact name "},
    {"region": "V1", "LR": "R", "regionLongName": "Right V1, exact name"},
    {"region": "7Pl", "LR": "L", "regionLongName": "Left 7Pl exact name"},
    {"region": "7Pl", "LR": "R", "regionLongName": "Right 7Pl exact name"},
]
MINIMAL_METADATA_COLUMNS = ["region", "LR", "regionLongName"]
ATLAS_METADATA_COLUMNS = ["regionName", "regionLongName", "regionIdLabel", "LR", "region",
                          "Lobe", "cortex", "regionID", "Cortex_ID"]


def write_labels(path, rows=None, fields=("region", "LR", "regionLongName")):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(LABEL_ROWS if rows is None else rows)
    return path


def write_expanded_labels(path):
    source_rows = [*LABEL_ROWS,
                   {"region": "V1_extra", "LR": "L", "regionLongName": "Left V1 extra"},
                   {"region": "V1_extra", "LR": "R", "regionLongName": "Right V1 extra"}]
    rows = []
    for index, row in enumerate(source_rows, start=1):
        rows.append({
            **row, "regionName": f"{row['LR']}_{row['region']}",
            "regionIdLabel": f"{row['LR']}_{row['region']}_ROI",
            "Lobe": "Occipital" if row["region"].startswith("V1") else "Parietal",
            "cortex": "Visual cortex" if row["region"].startswith("V1") else "Parietal cortex",
            "regionID": f"{index:03d}", "Cortex_ID": "07" if row["LR"] == "L" else "08",
            "x-cog": "1.25", "y-cog": "-2.5", "z-cog": "3.75", "volmm": "123.50",
        })
    return write_labels(path, rows,
                        [*ATLAS_METADATA_COLUMNS, "x-cog", "y-cog", "z-cog", "volmm"])


def read_csv_strings(path):
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)


def tree_bytes(directory):
    return {path.relative_to(directory): path.read_bytes()
            for path in directory.rglob("*") if path.is_file()}


def saved_run_fixture(path, *, with_significant=True):
    """Write already computed results; no correlation workflow is involved."""
    path.mkdir()
    (path / "audit").mkdir()
    if with_significant:
        (path / "significant/audit").mkdir(parents=True)
    manifests = {}
    for name, row_count in (("root", 2), ("significant", 1)):
        if name == "significant" and not with_significant:
            continue
        directory = path if name == "root" else path / name
        manifest = {
            "schema_version": 1, "status": "complete", "n_configurations": 1,
            "n_hypotheses": 2 * row_count, "results": {}, "groups": [],
            "source_master_path": "/synthetic/master-never-reopened.csv",
            "source_master_sha256": "0" * 64,
            "settings": {"skip_permutations": True}, "custom_metadata": "keep me",
        }
        for family in ("raw", "scaled"):
            prefix = "magnE_mean_" + ("scaled_" if family == "scaled" else "")
            audit_path = f"audit/configuration_0001_{family}.npz"
            if name == "root":
                np.savez_compressed(
                    directory / audit_path,
                    feature_names=np.asarray([prefix + "lh.V1", prefix + "rh.V1"]),
                    null_distributions=np.empty((2, 0)),
                    x_ranks=np.zeros((16, 2)), y_ranks=np.zeros(16),
                )
            else:
                (directory / audit_path).write_bytes((path / audit_path).read_bytes())
            columns = ["x", "y", "n", "rho", "r_squared", "p_value", "p_permutation",
                       "field_name", "roi_org", "roi", "hemi", "value_type",
                       "permutation_audit_path", "permutation_feature_index"]
            rows = []
            for index, side in enumerate(("lh", "rh")[:row_count]):
                rows.append({
                    "x": prefix + side + ".V1", "y": "cgi_change", "n": "016",
                    "rho": "-0.500000" if index == 0 else "0.10000000000000001",
                    "r_squared": "0.250000" if index == 0 else "0.010000000000000002",
                    "p_value": "1.0e-03" if index == 0 else "0.200000",
                    "p_permutation": "", "field_name": "magnE_mean",
                    "roi_org": side + ".V1", "roi": "V1", "hemi": side.upper(),
                    "value_type": family, "permutation_audit_path": audit_path,
                    "permutation_feature_index": str(index),
                })
            csv_path = directory / f"spearman_{family}.csv"
            with csv_path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)
            manifest["results"][family] = {
                "path": csv_path.name, "sha256": sha256(csv_path.read_bytes()).hexdigest(),
                "n_hypotheses": row_count,
            }
            manifest["groups"].append({
                "configuration": {"asf": "asf_5", "dataset_root": "original",
                                  "model_type_dir": "skin_single", "step": "step_0",
                                  "threshold": 80, "field_name": "magnE_mean"},
                "value_type": family, "n_features": row_count,
                "n_series": 16, "n_people": 11, "audit_path": audit_path,
                "audit_sha256": sha256((directory / audit_path).read_bytes()).hexdigest(),
                **({"audit_n_features": 2} if name == "significant" else {}),
            })
        if name == "significant":
            manifest["source_run"] = ".."
            manifest["source_n_hypotheses"] = 4
        elif with_significant:
            manifest["significant"] = {"path": "significant", "n_hypotheses": 2}
        manifests[name] = manifest
        (directory / "manifest.json").write_text(json.dumps(manifest) + "\n")
    (path / "notes.txt").write_text("Retain custom run metadata unchanged.\n")
    return path


def test_loader_preserves_exact_names_and_records_lookup_provenance(tmp_path, monkeypatch):
    path = write_labels(tmp_path / "labels.csv")
    monkeypatch.setenv("HCP_REGION_LABELS_PATH", str(path))

    labels = load_hcp_region_labels()

    assert labels.labels[("V1", "L")] == "Left V1  exact name "
    assert labels.labels[("V1", "R")] == "Right V1, exact name"
    assert labels.provenance == {
        "source_path": str(path.resolve()), "sha256": sha256(path.read_bytes()).hexdigest(),
        "key_columns": ["region", "LR"], "source_column": "regionLongName",
        "output_column": "roi_name", "aliases": {"7PL": "7Pl"},
        "retained_columns": MINIMAL_METADATA_COLUMNS,
        "output_columns": ["roi_name", *MINIMAL_METADATA_COLUMNS],
    }
    assert labels.metadata_columns == tuple(MINIMAL_METADATA_COLUMNS)
    assert labels.metadata[("V1", "L")] == LABEL_ROWS[0]
    monkeypatch.setenv("HCP_REGION_LABELS_PATH", str(tmp_path / "missing.csv"))
    assert load_hcp_region_labels(path).labels == labels.labels


@pytest.mark.parametrize("duplicate_name", ["Left V1  exact name ", "Conflicting name"])
def test_loader_rejects_duplicate_region_and_side_keys(tmp_path, duplicate_name):
    rows = [*LABEL_ROWS, {"region": "V1", "LR": "L", "regionLongName": duplicate_name}]
    path = write_labels(tmp_path / "duplicate labels.csv", rows)

    with pytest.raises(ValueError, match="[Dd]uplicate"):
        load_hcp_region_labels(path)


@pytest.mark.parametrize("missing", ["region", "LR", "regionLongName"])
def test_loader_requires_region_side_and_long_name_columns(tmp_path, missing):
    fields = [name for name in ("region", "LR", "regionLongName") if name != missing]
    path = write_labels(tmp_path / "missing column.csv", fields=fields)

    with pytest.raises(ValueError, match="missing"):
        load_hcp_region_labels(path)


def test_annotation_keeps_types_original_columns_and_repeated_left_right_rows(tmp_path):
    labels = load_hcp_region_labels(write_labels(tmp_path / "labels.csv"))
    table = pd.DataFrame({
        "x": ["field.with_many_underscores_lh.V1", "field.with_many_underscores_scaled_rh.V1",
              "field.with_many_underscores_lh.V1"],
        "roi": ["V1", "V1", "V1"], "hemi": ["LH", "RH", "LH"],
        "rho": [-0.5, 0.7, 0.1], "n": [16, 19, 16], "p_value": [0.01, 0.02, 0.8],
    }, index=pd.Index([19, 3, 19], name="source_row"))
    original = table.copy(deep=True)

    annotated = annotate_hcp_regions(table, labels)

    assert len(annotated) == len(table)
    assert annotated.columns.tolist() == ["x", "roi", "roi_name", *MINIMAL_METADATA_COLUMNS,
                                          "hemi", "rho", "n", "p_value"]
    assert annotated["roi_name"].tolist() == ["Left V1  exact name ", "Right V1, exact name",
                                             "Left V1  exact name "]
    pd.testing.assert_frame_equal(annotated[table.columns], original)
    pd.testing.assert_frame_equal(table, original)


def test_annotation_uses_exact_alias_only_and_preserves_original_identifiers(tmp_path):
    labels = load_hcp_region_labels(write_labels(tmp_path / "labels.csv"))
    table = pd.DataFrame({"x": ["magnE_mean_lh.7PL"], "roi": ["7PL"],
                          "roi_org": ["lh.7PL"], "hemi": ["LH"], "rho": [-0.5]})

    annotated = annotate_hcp_regions(table, labels)

    assert annotated["roi_name"].tolist() == ["Left 7Pl exact name"]
    assert annotated["region"].tolist() == ["7Pl"]
    assert annotated["LR"].tolist() == ["L"]
    pd.testing.assert_frame_equal(annotated[table.columns], table)
    exact = write_labels(tmp_path / "exact first.csv", [
        *LABEL_ROWS, {"region": "7PL", "LR": "L", "regionLongName": "Exact 7PL wins"},
    ])
    assert annotate_hcp_regions(table, load_hcp_region_labels(exact))["roi_name"].tolist() == ["Exact 7PL wins"]
    for unmapped in ("v1", "7pl", "7pL"):
        with pytest.raises(ValueError, match="lookup|matches|region"):
            annotate_hcp_regions(pd.DataFrame({"x": [f"magnE_mean_lh.{unmapped}"]}), labels)


@pytest.mark.parametrize("column,value", [("roi", "V2"), ("roi_org", "rh.V1"), ("hemi", "RH")])
def test_annotation_rejects_metadata_conflicting_with_feature_suffix(tmp_path, column, value):
    labels = load_hcp_region_labels(write_labels(tmp_path / "labels.csv"))
    table = pd.DataFrame({"x": ["magnE_mean_lh.V1"], column: [value]})

    with pytest.raises(ValueError, match="conflict"):
        annotate_hcp_regions(table, labels)


def test_empty_annotation_retains_schema_and_fallback_position(tmp_path):
    labels = load_hcp_region_labels(write_labels(tmp_path / "labels.csv"))
    table = pd.DataFrame({"x": pd.Series(dtype="string"), "n": pd.Series(dtype="int64"),
                          "rho": pd.Series(dtype="float64")})

    annotated = annotate_hcp_regions(table, labels)

    assert annotated.empty
    assert annotated.columns.tolist() == ["x", "roi_name", *MINIMAL_METADATA_COLUMNS, "n", "rho"]
    pd.testing.assert_frame_equal(annotated[table.columns], table)
    with pytest.raises(ValueError, match="missing|feature"):
        annotate_hcp_regions(pd.DataFrame({"rho": [0.5]}), labels)


def test_two_argument_labels_object_remains_compatible_without_atlas_metadata():
    labels = HCPRegionLabels({("V1", "L"): "Manual V1 name"}, {})
    table = pd.DataFrame({"x": ["magnE_mean_lh.V1"], "rho": [-0.5]})

    annotated = annotate_hcp_regions(table, labels)

    assert annotated.columns.tolist() == ["x", "roi_name", "rho"]
    assert annotated["roi_name"].tolist() == ["Manual V1 name"]
    pd.testing.assert_frame_equal(annotated[table.columns], table)


def test_expanded_atlas_columns_refresh_from_source_without_changing_identifiers_or_numbers(tmp_path):
    path = write_expanded_labels(tmp_path / "expanded labels.csv")
    labels = load_hcp_region_labels(path)
    table = pd.DataFrame({
        "x": ["magnE_mean_lh.V1", "magnE_mean_scaled_rh.V1", "magnE_mean_lh.7PL"],
        "roi": ["V1", "V1", "7PL"], "roi_org": ["lh.V1", "rh.V1", "lh.7PL"],
        "hemi": ["LH", "RH", "LH"], "rho": [-0.5, 0.6, -0.7], "n": [16, 19, 16],
        "p_value": [0.01, 0.02, 0.03], "Lobe": ["stale"] * 3,
        "region": ["stale"] * 3, "LR": ["stale"] * 3, "regionID": [999] * 3,
    }, index=[9, 4, 9])
    original = table.copy(deep=True)

    annotated = annotate_hcp_regions(table, labels)

    assert labels.metadata_columns == tuple(ATLAS_METADATA_COLUMNS)
    assert labels.provenance["retained_columns"] == ATLAS_METADATA_COLUMNS
    assert labels.provenance["output_columns"] == ["roi_name", *ATLAS_METADATA_COLUMNS]
    assert annotated.columns.tolist() == ["x", "roi", "roi_name", *ATLAS_METADATA_COLUMNS,
                                          "roi_org", "hemi", "rho", "n", "p_value"]
    assert len(annotated) == len(table)
    preserved = ["x", "roi", "roi_org", "hemi", "rho", "n", "p_value"]
    pd.testing.assert_frame_equal(annotated[preserved], original[preserved])
    pd.testing.assert_frame_equal(table, original)
    assert annotated["region"].tolist() == ["V1", "V1", "7Pl"]
    assert annotated["LR"].tolist() == ["L", "R", "L"]
    assert annotated["regionID"].tolist() == ["001", "002", "003"]
    assert annotated["Cortex_ID"].tolist() == ["07", "08", "07"]
    assert annotated["Lobe"].tolist() == ["Occipital", "Occipital", "Parietal"]
    assert annotated["regionIdLabel"].tolist() == ["L_V1_ROI", "R_V1_ROI", "L_7Pl_ROI"]
    assert set(annotated.columns).isdisjoint({"x-cog", "y-cog", "z-cog", "volmm"})
    assert all(set(record) == set(ATLAS_METADATA_COLUMNS) for record in labels.metadata.values())
    empty = annotate_hcp_regions(table.iloc[:0], labels)
    assert empty.empty
    assert empty.columns.tolist() == annotated.columns.tolist()
    pd.testing.assert_frame_equal(empty[preserved], table.iloc[:0][preserved])


@pytest.mark.parametrize("with_significant", [True, False])
@pytest.mark.parametrize("expanded", [False, True])
def test_saved_run_annotation_preserves_original_values_and_all_audit_bytes(tmp_path, with_significant,
                                                                         expanded):
    source = saved_run_fixture(tmp_path / "saved run", with_significant=with_significant)
    labels_path = (write_expanded_labels if expanded else write_labels)(tmp_path / "labels.csv")
    metadata_columns = ATLAS_METADATA_COLUMNS if expanded else MINIMAL_METADATA_COLUMNS
    _, source_label_rows = read_csv_strings(labels_path)
    lookup = {(row["region"], row["LR"]): row for row in source_label_rows}
    original = tree_bytes(source)
    destination = label_saved_hcp_run(source, region_labels_path=labels_path,
                                      output_dir=tmp_path / "labeled run")

    assert destination == tmp_path / "labeled run"
    assert tree_bytes(source) == original
    directories = [Path("."), *([Path("significant")] if with_significant else [])]
    for relative in directories:
        old_manifest_bytes = (source / relative / "manifest.json").read_bytes()
        manifest = json.loads((destination / relative / "manifest.json").read_text())
        assert manifest["status"] == "complete"
        assert manifest["custom_metadata"] == "keep me"
        assert manifest["region_labels"]["sha256"] == sha256(labels_path.read_bytes()).hexdigest()
        assert manifest["region_labels"]["retained_columns"] == metadata_columns
        assert manifest["label_annotation"]["source_run"] == str(source.resolve())
        assert manifest["label_annotation"]["source_manifest_sha256"] == sha256(old_manifest_bytes).hexdigest()
        for family in ("raw", "scaled"):
            name = f"spearman_{family}.csv"
            old_columns, old_rows = read_csv_strings(source / relative / name)
            columns, rows = read_csv_strings(destination / relative / name)
            assert columns == [*old_columns[:old_columns.index("roi") + 1], "roi_name", *metadata_columns,
                               *old_columns[old_columns.index("roi") + 1:]]
            assert [{key: row[key] for key in old_columns} for row in rows] == old_rows
            assert [row["roi_name"] for row in rows] == [
                "Left V1  exact name " if row["hemi"] == "LH" else "Right V1, exact name"
                for row in old_rows
            ]
            for row in rows:
                atlas_row = lookup[(row["roi"], row["hemi"][0])]
                assert {column: row[column] for column in metadata_columns} == {
                    column: atlas_row[column] for column in metadata_columns
                }
            assert set(columns).isdisjoint({"x-cog", "y-cog", "z-cog", "volmm"})
            assert manifest["results"][family]["sha256"] == sha256((destination / relative / name).read_bytes()).hexdigest()
            assert manifest["results"][family]["n_hypotheses"] == len(old_rows)
    for relative, contents in original.items():
        if relative.suffix == ".npz" or relative.name == "notes.txt":
            assert (destination / relative).read_bytes() == contents
    if not with_significant:
        assert not (destination / "significant").exists()


def test_saved_run_unmapped_regions_fail_before_creating_destination(tmp_path):
    source = saved_run_fixture(tmp_path / "run")
    labels = write_labels(tmp_path / "left only.csv", LABEL_ROWS[:1])
    output = tmp_path / "unmapped output"

    with pytest.raises(ValueError, match="lookup|matches|region"):
        label_saved_hcp_run(source, region_labels_path=labels, output_dir=output)

    assert not output.exists()


@pytest.mark.parametrize("problem", ["status", "hash", "count", "result_path"])
def test_saved_run_bad_manifest_fails_before_creating_destination(tmp_path, problem):
    source = saved_run_fixture(tmp_path / "run")
    labels = write_labels(tmp_path / "labels.csv")
    manifest_path = source / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if problem == "status":
        manifest["status"] = "running"
    elif problem == "hash":
        manifest["results"]["raw"]["sha256"] = "0" * 64
    elif problem == "count":
        manifest["results"]["raw"]["n_hypotheses"] = 3
    else:
        manifest["results"]["raw"]["path"] = "../spearman_raw.csv"
    manifest_path.write_text(json.dumps(manifest))
    output = tmp_path / "invalid output"

    with pytest.raises(ValueError):
        label_saved_hcp_run(source, region_labels_path=labels, output_dir=output)

    assert not output.exists()


def test_saved_run_rejects_escaping_audit_paths_before_creating_destination(tmp_path):
    source = saved_run_fixture(tmp_path / "run")
    labels = write_labels(tmp_path / "labels.csv")
    csv_path = source / "spearman_raw.csv"
    columns, rows = read_csv_strings(csv_path)
    rows[0]["permutation_audit_path"] = "../outside.npz"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    manifest_path = source / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["results"]["raw"]["sha256"] = sha256(csv_path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    output = tmp_path / "escaping output"

    with pytest.raises(ValueError):
        label_saved_hcp_run(source, region_labels_path=labels, output_dir=output)

    assert not output.exists()


@pytest.mark.parametrize("symlink_kind", ["input", "audit"])
def test_saved_run_refuses_symlinks_before_creating_destination(tmp_path, symlink_kind):
    source = saved_run_fixture(tmp_path / "run")
    labels = write_labels(tmp_path / "labels.csv")
    if symlink_kind == "input":
        link = tmp_path / "linked run"
        link.symlink_to(source, target_is_directory=True)
        source = link
    else:
        audit = source / "audit/configuration_0001_raw.npz"
        outside = tmp_path / "outside.npz"
        audit.rename(outside)
        audit.symlink_to(outside)
    output = tmp_path / "symlink output"

    with pytest.raises(ValueError, match="symlink"):
        label_saved_hcp_run(source, region_labels_path=labels, output_dir=output)

    assert not output.exists()


def test_saved_run_output_must_be_new_and_outside_source_tree(tmp_path):
    source = saved_run_fixture(tmp_path / "run")
    labels = write_labels(tmp_path / "labels.csv")
    before = tree_bytes(source)
    for target in (source, source / "new child"):
        with pytest.raises((ValueError, FileExistsError)):
            label_saved_hcp_run(source, region_labels_path=labels, output_dir=target)
    existing = tmp_path / "existing output"
    existing.mkdir()
    sentinel = existing / "keep.txt"
    sentinel.write_text("keep")
    with pytest.raises((ValueError, FileExistsError)):
        label_saved_hcp_run(source, region_labels_path=labels, output_dir=existing)
    assert tree_bytes(source) == before
    assert sentinel.read_text() == "keep"


def test_annotation_cli_uses_saved_csvs_without_importing_numerical_workflows(tmp_path):
    source = saved_run_fixture(tmp_path / "legacy root run", with_significant=False)
    labels = write_labels(tmp_path / "labels.csv")
    output = tmp_path / "CLI labeled copy"
    root = Path(__file__).resolve().parents[1]
    entrypoint = root / "cli/hcp/annotate_correlations.py"
    arguments = [str(entrypoint), "--run-dir", str(source), "--region-labels", str(labels),
                 "--output-dir", str(output)]
    script = """
import runpy
import sys

blocked = ('simnibs_parcel_analysis.correlations',
           'simnibs_parcel_analysis.hcp_correlations', 'scipy.stats')

class BlockNumericalWorkflows:
    def find_spec(self, fullname, path=None, target=None):
        if any(fullname == name or fullname.startswith(name + '.') for name in blocked):
            raise AssertionError('Backfill imported numerical workflow: ' + fullname)

sys.meta_path.insert(0, BlockNumericalWorkflows())
""" + f"sys.argv = {arguments!r}\nrunpy.run_path({str(entrypoint)!r}, run_name='__main__')\n"
    before = tree_bytes(source)

    completed = subprocess.run([sys.executable, "-B", "-c", script],
                               capture_output=True, text=True, timeout=60)

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert tree_bytes(source) == before
    columns, rows = read_csv_strings(output / "spearman_raw.csv")
    assert "roi_name" in columns
    assert [row["roi_name"] for row in rows] == ["Left V1  exact name ", "Right V1, exact name"]


def test_annotation_bash_forwards_paths_without_running_correlations(tmp_path):
    capture = tmp_path / "arguments.txt"
    interpreter = tmp_path / "stub interpreter"
    interpreter.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" > "$HCP_TEST_CAPTURE"\n')
    interpreter.chmod(0o755)
    root = Path(__file__).resolve().parents[1]
    launcher = root / "cli/postprocessing/hcp/annotate_correlations.sh"
    arguments = ["--run-dir", str(tmp_path / "saved run"), "--region-labels",
                 str(tmp_path / "label names.csv"), "--output-dir", str(tmp_path / "new copy")]
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith("HCP_")}
    environment.update(SIMNIBS_PYTHON=str(interpreter),
                       CONDA_INIT_SCRIPT=str(tmp_path / "missing conda.sh"),
                       HCP_TEST_CAPTURE=str(capture))

    completed = subprocess.run(["bash", str(launcher), *arguments], cwd=tmp_path,
                               env=environment, capture_output=True, text=True, timeout=60)

    assert completed.returncode == 0, completed.stdout + completed.stderr
    forwarded = capture.read_text().splitlines()
    index = next(index for index, value in enumerate(forwarded)
                 if value.endswith("annotate_correlations.py"))
    assert forwarded[index + 1:] == arguments
