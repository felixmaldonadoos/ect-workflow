"""Course-weighted population maps using small meshes and injected I/O."""

from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from simnibs_parcel_analysis.fsaverage_population import (
    average_course_meshes,
    prepare_population_master,
    run_population_average,
)


class Surface:
    """Two hemisphere triangles with enough SimNIBS shape for public helpers."""

    def __init__(self, values=None):
        self.nodes = SimpleNamespace(
            nr=6,
            node_coord=np.array([
                [-2., 0., 0.], [-1., 1., 0.], [-1., 0., 1.],
                [2., 0., 0.], [1., 1., 0.], [1., 0., 1.],
            ]),
        )
        self.elm = SimpleNamespace(
            nr=2,
            elm_type=np.array([2, 2]),
            node_number_list=np.array([[1, 2, 3, -1], [4, 5, 6, -1]]),
            tag1=np.array([5003, 6003]),
            tag2=np.array([5003, 6003]),
        )
        self.nodedata = []
        self.elmdata = []
        if values is not None:
            self.add_node_field(values, "magnE_mean")

    def add_node_field(self, values, name):
        item = SimpleNamespace(field_name=name, value=np.asarray(values))
        self.nodedata.append(item)
        return item


@pytest.fixture
def template():
    return Surface()


def row(path, *, person="person-A", series="1.0", **metadata):
    return {
        "asf": "asf_5", "dataset_root": "original", "model_type_dir": "skin_double",
        "step": "step_0", "threshold": "80", "field_name": "magnE_mean",
        "person_id": person, "series_num": series, "full_file_path": str(path),
        **metadata,
    }


def mesh_file(tmp_path, name="first"):
    path = tmp_path / f"{name}.msh"
    path.touch()
    return path


def save_master(tmp_path, rows, name="clinical master.csv"):
    path = tmp_path / name
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_course_weighting_retains_shared_paths_and_reads_each_once(template):
    first = np.array([1., 3., 9., 5., 0., 2.], dtype=np.float32)
    second = np.array([7., 9., 3., 11., 6., 2.], dtype=np.float32)
    meshes = {"first.msh": Surface(first), "second.msh": Surface(second)}
    courses = pd.DataFrame([
        row("first.msh", series=1),
        row("first.msh", series=2),
        row("second.msh", person="person-B", series=1),
    ])
    reads = []

    def load(path):
        reads.append(str(path))
        return meshes[str(path)]

    actual = average_course_meshes(courses, template=template, mesh_loader=load)
    expected = np.stack([first, first, second]).astype(np.float64)
    np.testing.assert_allclose(actual.mean, expected.mean(axis=0))
    np.testing.assert_allclose(actual.std, expected.std(axis=0, ddof=0))
    assert actual.n_courses == 3
    assert actual.n_unique_meshes == 2
    assert sorted(reads) == ["first.msh", "second.msh"]
    assert actual.mean.dtype == np.float64
    assert actual.std.dtype == np.float64
    assert not np.allclose(actual.mean, np.stack([first, second]).mean(axis=0))


def test_single_course_has_zero_population_sd(template):
    values = np.array([0., 1., 3., 5., 6., 9.])
    result = average_course_meshes(
        pd.DataFrame([row("only.msh")]), template=template,
        mesh_loader=lambda _: Surface(values),
    )
    np.testing.assert_array_equal(result.mean, values)
    np.testing.assert_array_equal(result.std, np.zeros(6))
    assert result.n_courses == result.n_unique_meshes == 1


def test_known_vertexwise_sd_uses_population_denominator(template):
    values = [np.arange(6, dtype=float), np.arange(6, dtype=float) + 4]
    meshes = {f"{i}.msh": Surface(v) for i, v in enumerate(values)}
    result = average_course_meshes(
        pd.DataFrame([row("0.msh"), row("1.msh", person="person-B")]),
        template=template, mesh_loader=lambda p: meshes[str(p)],
    )
    np.testing.assert_allclose(result.mean, np.arange(6) + 2)
    np.testing.assert_allclose(result.std, np.full(6, 2.))


def test_small_spread_on_large_baseline_does_not_cancel_variance(template):
    meshes = {
        "first.msh": Surface(np.full(6, 1e12)),
        "second.msh": Surface(np.full(6, 1e12 + 2)),
    }
    result = average_course_meshes(
        pd.DataFrame([row("first.msh"), row("second.msh", person="person-B")]),
        template=template, mesh_loader=lambda p: meshes[str(p)],
    )
    np.testing.assert_allclose(result.mean, np.full(6, 1e12 + 1), rtol=0, atol=0)
    np.testing.assert_allclose(result.std, np.ones(6), rtol=0, atol=1e-12)


def test_prepare_normalizes_course_keys_and_keeps_electrodes_as_provenance(tmp_path):
    first, second = mesh_file(tmp_path), mesh_file(tmp_path, "second")
    source = save_master(tmp_path, [
        row(first, series="1.0", simulation_electrode_placement="BL", needs_review=True,
            ef_sf=100, session_num=2),
        row(first, series="2.0", simulation_electrode_placement="BT", needs_review=False,
            ef_sf=200, session_num=2),
        row(second, person="person-B", series="1", simulation_electrode_placement="RUL",
            ef_sf=300, session_num=2),
        row(first, person="person-C", step="step_9", session_num=3),
        row(first, person="person-D", dataset_root="synthsr"),
    ])
    prepared = prepare_population_master(source)
    assert prepared.source_path == source.resolve()
    assert prepared.source_sha256 == sha256(source.read_bytes()).hexdigest()
    assert prepared.field_name == "magnE_mean"
    assert len(prepared.courses) == 5
    assert prepared.courses.series_num.tolist()[:3] == [1, 2, 1]
    assert len(prepared.summary) == 2
    assert set(prepared.summary.mesh_path) == {"population_fsavg.msh"}
    assert set(prepared.summary.dataset_root) == {"all_datasets"}
    assert set(prepared.summary.dataset_mode) == {"pooled"}
    main = prepared.summary.loc[prepared.summary.step.eq("step_0")].iloc[0]
    assert main.mean_field == "asf_5_skin_double_step_0_80_mean"
    assert main.std_field == "asf_5_skin_double_step_0_80_std"
    assert (main.n_courses, main.n_patients, main.n_unique_meshes) == (4, 3, 2)
    assert json.loads(main.source_dataset_roots) == ["original", "synthsr"]
    assert json.loads(main.source_dataset_counts) == {
        "original": {"n_courses": 3, "n_patients": 2, "n_unique_meshes": 2},
        "synthsr": {"n_courses": 1, "n_patients": 1, "n_unique_meshes": 1},
    }
    members = prepared.courses.loc[prepared.courses.group_id.eq(main.group_id)]
    original_members = members.loc[members.dataset_root.eq("original")]
    assert set(original_members.simulation_electrode_placement) == {"BL", "BT", "RUL"}
    assert set(members.dataset_root) == {"original", "synthsr"}
    assert len(members) == 4
    assert pd.to_numeric(original_members.session_num).tolist() == [2, 2, 2]
    representative = prepared.courses.loc[prepared.courses.person_id.eq("person-C")]
    assert pd.to_numeric(representative.session_num).tolist() == [3]


@pytest.mark.parametrize("series", ["0", "-1", "1.5", "nan", "inf", "", "abc"])
def test_nonacute_or_invalid_course_numbers_fail(tmp_path, series):
    source = save_master(tmp_path, [row(mesh_file(tmp_path), series=series)])
    with pytest.raises(ValueError):
        prepare_population_master(source)


def test_duplicate_course_configuration_fails_after_series_normalization(tmp_path):
    path = mesh_file(tmp_path)
    source = save_master(tmp_path, [row(path, series="1"), row(path, series="1.0")])
    with pytest.raises(ValueError):
        prepare_population_master(source)


def test_same_course_in_different_datasets_fails_after_pooling(tmp_path):
    first, second = mesh_file(tmp_path), mesh_file(tmp_path, "second")
    source = save_master(tmp_path, [
        row(first, series="1", dataset_root="original"),
        row(second, series="1.0", dataset_root="synthsr"),
    ])
    with pytest.raises(ValueError, match="Duplicate acute course"):
        prepare_population_master(source)


def test_same_course_in_different_configurations_is_valid(tmp_path):
    path = mesh_file(tmp_path)
    source = save_master(tmp_path, [
        row(path), row(path, threshold="90"), row(path, model_type_dir="skin_single"),
        row(path, asf="asf_10"), row(path, step="step_9"),
    ])
    prepared = prepare_population_master(source)
    assert len(prepared.summary) == 5
    assert prepared.summary.n_courses.tolist() == [1, 1, 1, 1, 1]
    assert set(prepared.summary.dataset_root) == {"all_datasets"}
    assert all(json.loads(value) == ["original"]
               for value in prepared.summary.source_dataset_roots)
    assert set(prepared.summary.mesh_path) == {"population_fsavg.msh"}
    assert prepared.summary.mean_field.nunique() == prepared.summary.std_field.nunique() == 5


def test_configuration_names_that_collide_fail_during_preparation(tmp_path):
    path = mesh_file(tmp_path)
    source = save_master(tmp_path, [
        row(path, asf="asf_5", model_type_dir="skin_double"),
        row(path, asf="asf", model_type_dir="5_skin_double"),
    ])
    with pytest.raises(ValueError, match=r"(?i)(colli|duplicate.*field)"):
        prepare_population_master(source)


def test_missing_mesh_and_no_requested_field_fail(tmp_path):
    source = save_master(tmp_path, [row(tmp_path / "missing.msh")])
    with pytest.raises(FileNotFoundError):
        prepare_population_master(source)
    source = save_master(tmp_path, [row(mesh_file(tmp_path), field_name="other")])
    with pytest.raises(ValueError):
        prepare_population_master(source)


@pytest.mark.parametrize("column", ["person_id", "asf", "full_file_path", "step", "dataset_root"])
def test_missing_required_identifiers_fail(tmp_path, column):
    record = row(mesh_file(tmp_path))
    record.pop(column)
    source = save_master(tmp_path, [record])
    with pytest.raises((KeyError, ValueError)):
        prepare_population_master(source)


@pytest.mark.parametrize("dataset_root", ["", " original", "original "])
def test_missing_or_padded_dataset_root_fails_even_when_pooled(tmp_path, dataset_root):
    source = save_master(tmp_path, [row(mesh_file(tmp_path), dataset_root=dataset_root)])
    with pytest.raises(ValueError, match="dataset_root"):
        prepare_population_master(source)


def test_duplicate_headers_and_malformed_csv_rows_fail(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("person_id,person_id,full_file_path\na,a,a.msh\n")
    with pytest.raises(ValueError):
        prepare_population_master(path)
    record = row(mesh_file(tmp_path))
    source = save_master(tmp_path, [record])
    with source.open("a") as handle:
        handle.write("one,two\n")
    with pytest.raises(ValueError):
        prepare_population_master(source)


@pytest.mark.parametrize("bad_values", [
    np.array([0., 1., np.nan, 3., 4., 5.]),
    np.array([0., 1., np.inf, 3., 4., 5.]),
    np.ones((6, 3)),
    np.ones(5),
    np.ones(6, dtype=complex) * (1 + 1j),
])
def test_nonfinite_nonscalar_or_wrong_length_fields_fail(template, bad_values):
    with pytest.raises(ValueError):
        average_course_meshes(
            pd.DataFrame([row("bad.msh")]), template=template,
            mesh_loader=lambda _: Surface(bad_values),
        )


@pytest.mark.parametrize("location", ["missing", "duplicate", "element"])
def test_requested_field_must_be_unique_nodal_data(template, location):
    mesh = Surface(np.arange(6, dtype=float))
    if location == "missing":
        mesh.nodedata.clear()
    elif location == "duplicate":
        mesh.add_node_field(np.ones(6), "magnE_mean")
    else:
        mesh.elmdata.append(SimpleNamespace(field_name="magnE_mean", value=np.ones(2)))
    with pytest.raises((KeyError, ValueError)):
        average_course_meshes(
            pd.DataFrame([row("bad.msh")]), template=template, mesh_loader=lambda _: mesh,
        )


@pytest.mark.parametrize("change", ["coordinates", "vertex_order", "connectivity", "tags", "element_type"])
def test_incompatible_fsaverage_geometry_fails(template, change):
    mesh = Surface(np.arange(6, dtype=float))
    if change == "coordinates":
        mesh.nodes.node_coord[0, 0] += 1
    elif change == "vertex_order":
        mesh.nodes.node_coord[[0, 3]] = mesh.nodes.node_coord[[3, 0]]
    elif change == "connectivity":
        mesh.elm.node_number_list[0, :3] = [1, 3, 2]
    elif change == "tags":
        mesh.elm.tag1[:] = [6003, 5003]
    else:
        mesh.elm.elm_type[0] = 4
    with pytest.raises(ValueError):
        average_course_meshes(
            pd.DataFrame([row("bad.msh")]), template=template, mesh_loader=lambda _: mesh,
        )


def test_run_writes_course_membership_both_maps_and_complete_manifest(tmp_path, template):
    first, second = mesh_file(tmp_path), mesh_file(tmp_path, "second")
    source = save_master(tmp_path, [
        row(first, series=1, simulation_electrode_placement="BL", ef_sf=100),
        row(first, series=2, simulation_electrode_placement="BT", ef_sf=500),
        row(second, person="person-B", series=1, dataset_root="synthsr",
            simulation_electrode_placement="RUL", ef_sf=200),
    ])
    prepared = prepare_population_master(source)
    values = {str(first): np.arange(6, dtype=float), str(second): np.arange(6, dtype=float) + 6}
    reads, written = [], {}

    def loader(path):
        reads.append(str(path))
        return Surface(values[str(path)])

    def writer(mesh, path):
        written[str(path)] = deepcopy(mesh)
        Path(path).write_text("synthetic mesh output\n")

    root = tmp_path / "outputs"
    destination = run_population_average(
        prepared, results_root=root, template=template, mesh_loader=loader, mesh_writer=writer,
    )
    assert destination.is_dir() and destination.parent == root
    summary = pd.read_csv(destination / "group_summary.csv")
    membership = pd.read_csv(destination / "membership.csv")
    manifest = json.loads((destination / "manifest.json").read_text())
    assert len(summary) == 1 and len(membership) == 3
    assert summary.n_courses.tolist() == [3]
    assert summary.n_patients.tolist() == [2]
    assert summary.n_unique_meshes.tolist() == [2]
    assert summary.mesh_path.tolist() == ["population_fsavg.msh"]
    assert summary.mean_field.tolist() == ["asf_5_skin_double_step_0_80_mean"]
    assert summary.std_field.tolist() == ["asf_5_skin_double_step_0_80_std"]
    assert summary.dataset_root.tolist() == ["all_datasets"]
    assert summary.dataset_mode.tolist() == ["pooled"]
    source_counts = {
        "original": {"n_courses": 2, "n_patients": 1, "n_unique_meshes": 1},
        "synthsr": {"n_courses": 1, "n_patients": 1, "n_unique_meshes": 1},
    }
    assert json.loads(summary.source_dataset_roots.iloc[0]) == ["original", "synthsr"]
    assert json.loads(summary.source_dataset_counts.iloc[0]) == source_counts
    assert membership.series_num.tolist() == [1, 2, 1]
    assert membership.dataset_root.tolist() == ["original", "original", "synthsr"]
    assert set(membership.simulation_electrode_placement) == {"BL", "BT", "RUL"}
    assert manifest["status"] == "complete"
    assert manifest["settings"]["dataset_mode"] == "pooled"
    assert manifest["settings"]["output_layout"] == "single_mesh"
    assert "mean_field" not in manifest["settings"]
    assert "std_field" not in manifest["settings"]
    assert manifest["settings"]["group_columns"] == ["asf", "model_type_dir", "step", "threshold"]
    assert manifest["outputs"]["mesh"] == "population_fsavg.msh"
    assert "meshes" not in manifest["outputs"]
    assert manifest["groups"][0]["dataset_root"] == "all_datasets"
    assert manifest["groups"][0]["dataset_mode"] == "pooled"
    assert manifest["groups"][0]["source_dataset_roots"] == ["original", "synthsr"]
    assert manifest["groups"][0]["source_dataset_counts"] == source_counts
    assert manifest["groups"][0]["mesh_path"] == "population_fsavg.msh"
    assert manifest["groups"][0]["mean_field"] == "asf_5_skin_double_step_0_80_mean"
    assert manifest["groups"][0]["std_field"] == "asf_5_skin_double_step_0_80_std"
    assert prepared.source_sha256 in json.dumps(manifest)
    assert len(reads) == 2 and len(written) == 1
    assert set(written) == {str(destination / "population_fsavg.msh")}
    assert not (destination / "groups").exists()
    output = next(iter(written.values()))
    fields = {item.field_name: item.value for item in output.nodedata}
    assert set(fields) == {"asf_5_skin_double_step_0_80_mean", "asf_5_skin_double_step_0_80_std"}
    expected = np.stack([values[str(first)], values[str(first)], values[str(second)]])
    np.testing.assert_allclose(fields["asf_5_skin_double_step_0_80_mean"], expected.mean(axis=0))
    np.testing.assert_allclose(fields["asf_5_skin_double_step_0_80_std"], expected.std(axis=0, ddof=0))
    # Two original courses and one SynthSR course each carry one observation.
    # Equally weighting the two dataset means would instead give a +3 offset.
    np.testing.assert_allclose(fields["asf_5_skin_double_step_0_80_mean"], np.arange(6) + 2)
    np.testing.assert_allclose(fields["asf_5_skin_double_step_0_80_std"], np.full(6, np.sqrt(8)))
    np.testing.assert_array_equal(output.nodes.node_coord, template.nodes.node_coord)
    assert not template.nodedata


def test_multiple_configurations_share_one_mesh_with_distinct_mean_and_std_fields(tmp_path, template):
    first, second = mesh_file(tmp_path), mesh_file(tmp_path, "second")
    third = mesh_file(tmp_path, "third")
    source = save_master(tmp_path, [
        row(first),
        row(second, person="person-B", dataset_root="synthsr"),
        row(second, threshold="90"),
        row(third, person="person-B", dataset_root="synthsr", threshold="90"),
    ])
    prepared = prepare_population_master(source)
    values = {
        str(first): np.arange(6, dtype=float),
        str(second): np.arange(6, dtype=float) + 4,
        str(third): np.arange(6, dtype=float) + 10,
    }
    writes = []

    def writer(mesh, path):
        writes.append((str(path), deepcopy(mesh)))
        Path(path).write_text("synthetic mesh output\n")

    destination = run_population_average(
        prepared, results_root=tmp_path / "outputs", template=template,
        mesh_loader=lambda path: Surface(values[str(path)]), mesh_writer=writer,
    )
    assert len(writes) == 1
    path, output = writes[0]
    assert path == str(destination / "population_fsavg.msh")
    assert list(destination.rglob("*.msh")) == [destination / "population_fsavg.msh"]
    assert not (destination / "groups").exists()
    fields = {item.field_name: item.value for item in output.nodedata}
    assert len(output.nodedata) == len(fields) == 4
    assert set(fields) == {
        "asf_5_skin_double_step_0_80_mean", "asf_5_skin_double_step_0_80_std",
        "asf_5_skin_double_step_0_90_mean", "asf_5_skin_double_step_0_90_std",
    }
    np.testing.assert_allclose(fields["asf_5_skin_double_step_0_80_mean"], np.arange(6) + 2)
    np.testing.assert_allclose(fields["asf_5_skin_double_step_0_80_std"], np.full(6, 2))
    np.testing.assert_allclose(fields["asf_5_skin_double_step_0_90_mean"], np.arange(6) + 7)
    np.testing.assert_allclose(fields["asf_5_skin_double_step_0_90_std"], np.full(6, 3))
    np.testing.assert_array_equal(output.nodes.node_coord, template.nodes.node_coord)
    for name in ("elm_type", "node_number_list", "tag1", "tag2"):
        np.testing.assert_array_equal(getattr(output.elm, name), getattr(template.elm, name))
    assert not output.elmdata
    assert not template.nodedata
    summary = pd.read_csv(destination / "group_summary.csv")
    assert len(summary) == 2
    assert set(summary.mesh_path) == {"population_fsavg.msh"}
    assert set(summary.mean_field) | set(summary.std_field) == set(fields)
    manifest = json.loads((destination / "manifest.json").read_text())
    assert manifest["n_groups"] == 2
    assert manifest["outputs"]["mesh"] == "population_fsavg.msh"
    assert {record["mean_field"] for record in manifest["groups"]} == set(summary.mean_field)
    assert {record["std_field"] for record in manifest["groups"]} == set(summary.std_field)


def test_failed_mesh_does_not_leave_a_complete_manifest(tmp_path, template):
    first, second = mesh_file(tmp_path), mesh_file(tmp_path, "second")
    prepared = prepare_population_master(save_master(tmp_path, [
        row(first), row(second, threshold="90"),
    ]))
    writes = []

    def bad_loader(path):
        if str(path) == str(first):
            return Surface(np.arange(6, dtype=float))
        raise ValueError("cannot load selected mesh")

    with pytest.raises(ValueError):
        run_population_average(
            prepared, results_root=tmp_path / "outputs", template=template,
            mesh_loader=bad_loader, mesh_writer=lambda *args: writes.append(args),
        )
    assert not writes
    assert not list((tmp_path / "outputs").rglob("population_fsavg.msh"))
    for manifest_path in (tmp_path / "outputs").rglob("manifest.json"):
        assert json.loads(manifest_path.read_text()).get("status") != "complete"


def test_cli_dry_run_validates_counts_without_simnibs_or_output(tmp_path):
    mesh = mesh_file(tmp_path)
    source = save_master(tmp_path, [
        row(mesh, series=1), row(mesh, series=2, dataset_root="synthsr"),
    ])
    output = tmp_path / "must not be created"
    cli = Path(__file__).resolve().parents[1] / "cli/postprocessing/fsaverage/build_group_msh.py"
    # A deliberate import failure makes accidental heavy I/O in dry-run visible.
    runner = (
        "import runpy,sys; sys.modules['simnibs']=None; "
        "sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name='__main__')"
    )
    completed = subprocess.run(
        [sys.executable, "-B", "-c", runner, str(cli), "--master-path", str(source),
         "--results-root", str(output), "--dry-run"],
        cwd=tmp_path, text=True, capture_output=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert "n_courses" in completed.stdout
    assert "n_unique_meshes" in completed.stdout
    assert "Dataset mode: pooled" in completed.stdout
    assert '["original", "synthsr"]' in completed.stdout
    assert "Configurations: 1;" in completed.stdout
    assert not output.exists()
