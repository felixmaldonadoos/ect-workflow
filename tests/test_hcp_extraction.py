"""Synthetic nodal extraction contracts; these fixtures never open meshes."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from simnibs_parcel_analysis.hcp_extraction import extract_hcp_roi_values, run_hcp_extraction
from simnibs_parcel_analysis.hcp_labels import HCPRegionLabels


@pytest.fixture
def labels():
    metadata = {}
    names = {}
    columns = ("region", "LR", "regionLongName", "Cortex_ID", "cortex", "Lobe")
    for side in ("L", "R"):
        for code in ("A", "B"):
            key = (code, side)
            names[key] = f"Area_{code}_{side}"
            metadata[key] = {
                "region": code, "LR": side, "regionLongName": names[key],
                "Cortex_ID": "1", "cortex": "Primary cortex", "Lobe": "Frontal",
            }
    return HCPRegionLabels(names, {"source_path": "synthetic_labels.csv", "sha256": "fixture"},
                           metadata, columns)


@pytest.fixture
def atlas():
    indices = {"lh.A": [0, 1], "lh.B": [2], "rh.A": [3, 4], "rh.B": [5],
               "lh.???": [6], "rh.???": [7]}
    return {name: np.isin(np.arange(8), members) for name, members in indices.items()}


@pytest.fixture
def mesh():
    values = np.array([0., 2., 10., 3., 5., 9., -4., -8.])
    areas = np.array([1., 1., 8., 1., 1., 3., 1., 1.])
    return SimpleNamespace(
        nodedata=[SimpleNamespace(field_name="magnE_mean", value=values)],
        elmdata=[], nodes=SimpleNamespace(nr=8),
        elm=SimpleNamespace(elm_type=np.array([2, 2, 2])),
        nodes_areas=lambda: SimpleNamespace(value=areas),
    )


def extract(mesh, atlas, labels, **kwargs):
    return extract_hcp_roi_values("synthetic.msh", atlas=atlas, region_labels=labels,
                                  mesh_loader=lambda path: mesh, **kwargs)


def test_cortex_uses_node_area_union_and_both_reads_once(mesh, atlas, labels):
    reads = []
    result = extract_hcp_roi_values(
        "synthetic.msh", atlas=atlas, region_labels=labels,
        mesh_loader=lambda path: reads.append(path) or mesh,
    )
    assert reads == ["synthetic.msh"]
    assert result.parcel_values["lh.A"] == 1.0
    assert result.parcel_values["lh.B"] == 10.0
    assert result.cortex_values["lh.cortex_1"] == pytest.approx(8.2)
    assert result.cortex_values["lh.cortex_1"] != 5.5  # Equal parcel weights give a different value.
    assert result.cortex_values["rh.cortex_1"] == pytest.approx(7.0)
    assert list(result.cortex_values) == ["lh.cortex_1", "rh.cortex_1"]
    left = result.group_metadata[0]
    assert (left["n_nodes"], left["total_node_area"], left["area_units"]) == (3, 10., "mm^2")
    assert left["member_regions"] == ["lh.A", "lh.B"]


@pytest.mark.parametrize("roi_level", ["parcel", "cortex", "both"])
def test_brain_mean_weights_all_nodes_including_unknown_and_unassigned(
    mesh, atlas, labels, roi_level,
):
    mesh.nodedata[0].value = np.append(mesh.nodedata[0].value, 100.)
    areas = np.append(mesh.nodes_areas().value, 5.)
    mesh.nodes_areas = lambda: SimpleNamespace(value=areas)
    mesh.nodes.nr = 9
    atlas = {name: np.append(mask, False) for name, mask in atlas.items()}
    result = extract(mesh, atlas, labels, roi_level=roi_level)

    # Existing nodes contribute 105 V/m * mm^2 over 17 mm^2, including
    # the two unknown parcels; the unassigned node contributes another 500.
    assert result.brain_mean == pytest.approx(605. / 22.)
    assert result.brain_mean != pytest.approx(mesh.nodedata[0].value.mean())
    atlas_union = np.logical_or.reduce(list(atlas.values()))
    assert result.brain_mean != pytest.approx(
        np.average(mesh.nodedata[0].value[atlas_union], weights=areas[atlas_union]),
    )
    if result.parcel_values:
        assert result.brain_mean != pytest.approx(np.mean(list(result.parcel_values.values())))


def test_unknown_parcels_preserved_and_excluded_from_cortex(mesh, atlas, labels):
    result = extract(mesh, atlas, labels)
    assert result.parcel_values["lh.???"] == -4.
    assert result.parcel_values["rh.???"] == -8.
    assert all("???" not in member for group in result.group_metadata
               for member in group["member_regions"])
    cortex = extract(mesh, atlas, labels, roi_level="cortex")
    parcel = extract(mesh, atlas, labels, roi_level="parcel")
    assert not cortex.parcel_values and not parcel.cortex_values


def test_cortex_ignores_empty_unknown_masks_but_parcel_output_requires_values(mesh, atlas, labels):
    atlas["lh.???"][:] = False
    assert extract(mesh, atlas, labels, roi_level="cortex").cortex_values
    with pytest.raises(ValueError, match="empty"):
        extract(mesh, atlas, labels, roi_level="both")


def test_signed_finite_fields_are_retained(mesh, atlas, labels):
    mesh.nodedata[0].value = -np.abs(mesh.nodedata[0].value)
    result = extract(mesh, atlas, labels)
    assert result.cortex_values["lh.cortex_1"] == pytest.approx(-8.2)
    assert result.parcel_values["lh.B"] == -10.
    assert result.brain_mean == pytest.approx(-129. / 17.)


def test_approved_parcel_alias_preserves_original_output_and_records_lookup_members(mesh, atlas, labels):
    for side, hemisphere in (("L", "lh"), ("R", "rh")):
        old_key, new_key = ("B", side), ("7Pl", side)
        labels.labels[new_key] = labels.labels.pop(old_key)
        labels.metadata[new_key] = labels.metadata.pop(old_key)
        labels.metadata[new_key]["region"] = "7Pl"
        atlas[f"{hemisphere}.7PL"] = atlas.pop(f"{hemisphere}.B")
    result = extract(mesh, atlas, labels)
    assert "lh.7PL" in result.parcel_values and "lh.7Pl" not in result.parcel_values
    assert result.cortex_values["lh.cortex_1"] == pytest.approx(8.2)
    left = result.group_metadata[0]
    assert "lh.7Pl" in left["member_regions"]
    assert "lh.7PL" in left["member_atlas_rois"]


def test_twenty_two_source_groups_produce_forty_four_ordered_cortex_columns():
    names, records, masks = {}, {}, {}
    count = 46
    for side_index, (side, hemisphere) in enumerate((("L", "lh"), ("R", "rh"))):
        for number in range(1, 23):
            key = (f"P{number}", side)
            names[key] = f"Parcel_{number}_{side}"
            records[key] = {"region": key[0], "LR": side, "regionLongName": names[key],
                            "Cortex_ID": str(number), "cortex": f"Cortex {number}", "Lobe": "Synthetic"}
            masks[f"{hemisphere}.{key[0]}"] = np.arange(count) == side_index * 22 + number - 1
    masks["lh.???"] = np.arange(count) == 44
    masks["rh.???"] = np.arange(count) == 45
    source = HCPRegionLabels(names, {"source_path": "synthetic.csv", "sha256": "fixture"},
                             records, tuple(next(iter(records.values()))))
    mesh = SimpleNamespace(
        nodedata=[SimpleNamespace(field_name="magnE_mean", value=np.arange(count, dtype=float))],
        elmdata=[], nodes=SimpleNamespace(nr=count), elm=SimpleNamespace(elm_type=np.array([2])),
        nodes_areas=lambda: SimpleNamespace(value=np.ones(count)),
    )
    result = extract(mesh, masks, source, roi_level="cortex")
    assert list(result.cortex_values) == [f"{side}.cortex_{number}"
                                           for side in ("lh", "rh") for number in range(1, 23)]
    assert len(result.group_metadata) == 44


@pytest.mark.parametrize("kind, message", [
    ("duplicate", "exactly one matching NodeData"),
    ("element", "no matching ElementData"),
    ("missing", "exactly one matching NodeData"),
    ("vector", "scalar nodal"),
    ("complex", "real scalar"),
    ("infinite", "nonfinite"),
    ("zero_area", "strictly positive"),
    ("negative_area", "strictly positive"),
    ("area_nan", "nonfinite"),
    ("tetrahedron", "triangle-only"),
    ("node_count", "node count"),
])
def test_invalid_mesh_inputs_raise_with_context(mesh, atlas, labels, kind, message):
    if kind == "duplicate":
        mesh.nodedata.append(mesh.nodedata[0])
    elif kind == "element":
        mesh.elmdata.append(mesh.nodedata[0])
    elif kind == "missing":
        mesh.nodedata.clear()
    elif kind == "vector":
        mesh.nodedata[0].value = np.ones((8, 3))
    elif kind == "complex":
        mesh.nodedata[0].value = np.ones(8, dtype=complex)
    elif kind == "infinite":
        mesh.nodedata[0].value[0] = np.inf
    elif kind in ("zero_area", "negative_area", "area_nan"):
        areas = np.ones(8)
        areas[0] = {"zero_area": 0., "negative_area": -1., "area_nan": np.nan}[kind]
        mesh.nodes_areas = lambda: SimpleNamespace(value=areas)
    elif kind == "tetrahedron":
        mesh.elm.elm_type = np.array([2, 4])
    elif kind == "node_count":
        mesh.nodes.nr = 9
    with pytest.raises(ValueError, match=message) as error:
        extract(mesh, atlas, labels)
    assert "synthetic.msh" in str(error.value) and "magnE_mean" in str(error.value)


@pytest.mark.parametrize("kind, message", [
    ("overlap", "overlaps"), ("empty", "empty"), ("integer", "Boolean"),
    ("length", "Boolean"), ("unmapped", "no region/LR"),
    ("missing", "missing atlas masks"),
])
def test_invalid_atlas_masks_and_missing_members_raise(mesh, atlas, labels, kind, message):
    if kind == "overlap":
        atlas["lh.B"][0] = True
    elif kind == "empty":
        atlas["lh.A"][:] = False
    elif kind == "integer":
        atlas["lh.A"] = atlas["lh.A"].astype(int)
    elif kind == "length":
        atlas["lh.A"] = np.ones(7, dtype=bool)
    elif kind == "unmapped":
        atlas["lh.Unmapped"] = atlas.pop("lh.A")
    elif kind == "missing":
        atlas.pop("lh.B")
    with pytest.raises(ValueError, match=message):
        extract(mesh, atlas, labels, roi_level="cortex")


def test_run_saves_two_levels_preserves_query_and_loads_unique_paths_once(
    tmp_path, mesh, atlas, labels,
):
    query_path = tmp_path / "query.csv"
    query = pd.DataFrame({"full_file_path": ["first.msh", "second.msh", "first.msh"],
                          "dataset_root": ["original", "synthsr", "original"],
                          "series_code": ["001", "002", "003"]})
    query.to_csv(query_path, index=False)
    reads = []
    second_mesh = SimpleNamespace(**vars(mesh))
    second_mesh.nodedata = [SimpleNamespace(
        field_name="magnE_mean", value=mesh.nodedata[0].value * 2,
    )]

    def load_mesh(path):
        reads.append(path)
        return mesh if path == "first.msh" else second_mesh

    destination = run_hcp_extraction(
        query_path, results_root=tmp_path / "results", atlas=atlas,
        region_labels=labels, mesh_loader=load_mesh,
    )
    assert reads == ["first.msh", "second.msh"]
    parcel = pd.read_csv(destination / "magnE_mean_all.csv", dtype=str, keep_default_na=False)
    cortex = pd.read_csv(destination / "magnE_mean_cortex_all.csv", dtype=str, keep_default_na=False)
    pd.testing.assert_frame_equal(parcel[query.columns], query)
    pd.testing.assert_frame_equal(cortex[query.columns], query)
    assert parcel["roi_level"].tolist() == ["parcel"] * 3
    assert cortex["roi_level"].tolist() == ["cortex"] * 3
    assert list(cortex.filter(regex=r"^(lh|rh)\.")) == ["lh.cortex_1", "rh.cortex_1"]
    pd.testing.assert_series_equal(parcel["brain_mean"], cortex["brain_mean"])
    assert pd.to_numeric(parcel["brain_mean"]).tolist() == pytest.approx([105. / 17., 210. / 17., 105. / 17.])
    manifest = json.loads((destination / "manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert manifest["query"]["n_unique_meshes"] == 2
    assert manifest["aliases"] == {"7PL": "7Pl"}
    assert manifest["global_features"]["brain_mean"] == {
        "field_name": "magnE_mean",
        "domain": "all fsaverage cortical surface nodes from both hemispheres",
        "weighting": "original nodal field weighted by node area",
        "includes_unknown_parcels": True,
        "includes_unassigned_nodes": True,
    }
    for level, record in manifest["results"].items():
        assert record["sha256"] == sha256((destination / record["path"]).read_bytes()).hexdigest()
        assert "brain_mean" in record["columns"]
        assert "brain_mean" not in record["roi_columns"]
        assert record["n_roi_columns"] == (6 if level == "parcel" else 2)
    assert manifest["meshes"][0]["cortex_groups"][0]["n_nodes"] == 3
    assert [record["brain_mean"] for record in manifest["meshes"]] == pytest.approx([105. / 17., 210. / 17.])


@pytest.mark.parametrize("column", ["roi_level", "brain_mean", "lh.A", "lh.cortex_1"])
def test_query_column_collisions_fail_before_mesh_load_and_output(tmp_path, mesh, atlas, labels, column):
    query_path = tmp_path / "query.csv"
    pd.DataFrame({"full_file_path": ["first.msh"], column: ["collision"]}).to_csv(query_path, index=False)
    reads = []
    with pytest.raises(ValueError, match="collides"):
        run_hcp_extraction(query_path, results_root=tmp_path / "results", atlas=atlas,
                           region_labels=labels, mesh_loader=lambda path: reads.append(path) or mesh)
    assert reads == []
    assert not (tmp_path / "results").exists()


def test_missing_or_duplicate_query_headers_fail_before_output(tmp_path, atlas, labels):
    for contents in ("full_file_path,full_file_path\na,b\n", "other\na\n"):
        query_path = tmp_path / "query.csv"
        query_path.write_text(contents)
        with pytest.raises(ValueError):
            run_hcp_extraction(query_path, results_root=tmp_path / "results", atlas=atlas,
                               region_labels=labels, mesh_loader=lambda path: pytest.fail("mesh read"))
        assert not (tmp_path / "results").exists()


def test_failed_extraction_has_no_completed_or_partial_run(tmp_path, mesh, atlas, labels):
    query_path = tmp_path / "query.csv"
    pd.DataFrame({"full_file_path": ["first.msh"]}).to_csv(query_path, index=False)
    mesh.nodedata[0].value[0] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        run_hcp_extraction(query_path, results_root=tmp_path / "results", atlas=atlas,
                           region_labels=labels, mesh_loader=lambda path: mesh)
    assert not (tmp_path / "results").exists()


def test_repeated_runs_get_distinct_directories(tmp_path, mesh, atlas, labels):
    query_path = tmp_path / "query.csv"
    pd.DataFrame({"full_file_path": ["first.msh"]}).to_csv(query_path, index=False)
    kwargs = dict(results_root=tmp_path / "results", atlas=atlas,
                  region_labels=labels, mesh_loader=lambda path: mesh, roi_level="parcel")
    first = run_hcp_extraction(query_path, **kwargs)
    original = (first / "magnE_mean_all.csv").read_bytes()
    second = run_hcp_extraction(query_path, **kwargs)
    assert first != second
    assert original == (first / "magnE_mean_all.csv").read_bytes()
    assert not (second / "magnE_mean_cortex_all.csv").exists()


def test_multiple_statistics_share_mesh_load_and_use_original_cortex_vertices(mesh, atlas, labels):
    reads = []
    result = extract_hcp_roi_values(
        "synthetic.msh", atlas=atlas, region_labels=labels,
        mesh_loader=lambda path: reads.append(path) or mesh,
        roi_methods=["mean", "trimmean", "percentile"],
    )
    assert reads == ["synthetic.msh"]
    assert result.statistic_values["mean"]["parcel"] == result.parcel_values
    assert result.statistic_values["mean"]["cortex"] == result.cortex_values
    assert result.brain_mean == pytest.approx(105 / 17)
    # Left cortex is the union [0, 2, 10], not any collection of parcel summaries.
    assert result.statistic_values["trimmean_5"]["cortex"]["lh.cortex_1"] == 2
    assert result.statistic_values["percentile_95"]["cortex"]["lh.cortex_1"] == pytest.approx(9.2)
    assert result.statistic_values["percentile_95"]["parcel"]["lh.A"] == pytest.approx(1.9)
    assert np.isnan(result.statistic_values["trimmean_5"]["parcel"]["lh.A"])
    assert result.statistic_diagnostics["trimmean_5"]["parcel"]["lh.A"] == {
        "n_input": 2, "n_retained": 0,
    }


def test_multi_statistic_output_paths_descriptors_manifests_and_empty_diagnostics(
    tmp_path, mesh, atlas, labels,
):
    query_path = tmp_path / "query.csv"
    pd.DataFrame({"full_file_path": ["first.msh", "first.msh"]}).to_csv(query_path, index=False)
    reads = []
    destination = run_hcp_extraction(
        query_path, results_root=tmp_path / "results", atlas=atlas,
        region_labels=labels, mesh_loader=lambda path: reads.append(path) or mesh,
        roi_methods=["mean", "trimmean", "percentile"],
    )
    assert reads == ["first.msh"]
    root_manifest = json.loads((destination / "manifest.json").read_text())
    assert set(root_manifest["statistics"]) == {"mean", "trimmean_5", "percentile_95"}
    for identifier in ("mean", "trimmean_5", "percentile_95"):
        folder = destination if identifier == "mean" else destination / "statistics" / identifier
        manifest = json.loads((folder / "manifest.json").read_text())
        assert manifest["roi_statistic"] == identifier
        assert manifest["roi_statistic_metadata"]["quantile_method"] == "linear"
        for level, filename in (("parcel", "magnE_mean_all.csv"),
                                ("cortex", "magnE_mean_cortex_all.csv")):
            table = pd.read_csv(folder / filename)
            assert len(table) == 2
            assert table["roi_statistic"].eq(identifier).all()
            assert table["brain_mean"].tolist() == pytest.approx([105 / 17] * 2)
            assert set(table.filter(regex=r"^(lh|rh)\.")) == set(root_manifest["results"][level]["roi_columns"])
    trim_manifest = json.loads((destination / "statistics/trimmean_5/manifest.json").read_text())
    assert trim_manifest["roi_statistic_metadata"]["empty_retained_count"] == 2
    assert {item["roi"] for item in trim_manifest["roi_statistic_metadata"]["empty_retained"]} == {"lh.A", "rh.A"}


def test_nonmean_only_output_still_publishes_root_completion_manifest(tmp_path, mesh, atlas, labels):
    query_path = tmp_path / "query.csv"
    pd.DataFrame({"full_file_path": ["first.msh"]}).to_csv(query_path, index=False)
    destination = run_hcp_extraction(
        query_path, results_root=tmp_path / "results", atlas=atlas,
        region_labels=labels, mesh_loader=lambda path: mesh,
        roi_methods=["percentile"], percentile=100,
    )
    assert not (destination / "magnE_mean_all.csv").exists()
    manifest = json.loads((destination / "manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert set(manifest["statistics"]) == {"percentile_100"}
    values = pd.read_csv(destination / "statistics/percentile_100/magnE_mean_cortex_all.csv")
    assert values["lh.cortex_1"].iloc[0] == 10
