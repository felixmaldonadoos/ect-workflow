"""Saved Spearman coefficients painted into small atlas volumes."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from simnibs_parcel_analysis import spearman_nifti
from simnibs_parcel_analysis.spearman_nifti import export_spearman_niftis


@pytest.fixture
def assets(tmp_path):
    affine = np.array([
        [-2., 0., 0., 15.], [0., 2., 0., -21.],
        [0., 0., 3., 8.], [0., 0., 0., 1.],
    ])
    yeo_labels = np.array([0, 2, 9, 2, 9, 0, 2, 9], dtype=np.int16).reshape(2, 2, 2)
    hcp_labels = np.array([0, 11, 42, 19, 77, 23, 88, 0], dtype=np.int16).reshape(2, 2, 2)
    paths = {}
    for name, labels in (("yeo", yeo_labels), ("hcp", hcp_labels)):
        image = nib.Nifti1Image(labels, affine)
        image.set_qform(affine, code=4)
        image.set_sform(affine, code=3)
        image.header.set_xyzt_units("mm", "sec")
        image.header.set_intent("label")
        image.header.extensions.append(
            nib.nifti1.Nifti1Extension(6, b"stale label metadata"),
        )
        path = tmp_path / f"{name}.nii.gz"
        nib.save(image, path)
        paths[name] = path
    lut = tmp_path / "hcp.xml"
    lut.write_text(
        '<atlas><data><label index="0">Background</label>'
        '<label index="11">L_V1</label><label index="42">R_V1</label>'
        '<label index="19">L_7PL</label><label index="77">R_7PL</label>'
        '<label index="23">L_V2</label><label index="88">R_V2</label>'
        '</data></atlas>'
    )
    return SimpleNamespace(
        kwargs={"yeo_atlas_path": paths["yeo"], "hcp_atlas_path": paths["hcp"],
                "hcp_lut_path": lut},
        yeo_labels=yeo_labels, hcp_labels=hcp_labels, affine=affine,
    )


def coefficient(roi, rho, *, atlas="mni_yeo2011", value_type="raw", **extra):
    prefix = "magnE_mean_" if value_type == "raw" else "magnE_mean_scaled_"
    return {
        "x": prefix + roi, "y": "cgi_change", "rho": rho,
        "asf": "asf_5", "model_type_dir": "skin_double", "step": "step_0",
        "threshold": "80", "value_type": value_type, "roi_statistic": "mean",
        "field_name": "magnE_mean", "dataset_root": "all_datasets",
        "normalization_method": "none", "normalization_column": "",
        "roi_level": "cortex" if atlas == "hcp_cortex" else "parcel",
        "feature_roi_org": roi,
        **extra,
    }


def make_run(tmp_path, analyses):
    """Analyses contain atlas, statistic, rows, and optional directory name."""
    root = tmp_path / "spearman_run"
    root.mkdir()
    registry = []
    for number, analysis in enumerate(analyses):
        atlas, statistic, rows, *name = analysis
        folder = name[0] if name else f"{atlas}_{statistic}"
        master = tmp_path / f"missing_original_master_{number}.csv"
        registry.append({"analysis": folder, "atlas": atlas,
                         "roi_statistic": statistic, "master_path": str(master)})
        child = root / folder
        child.mkdir()
        pd.DataFrame(rows).to_csv(child / "spearman.csv", index=False)
        (child / "manifest.json").write_text(json.dumps({"status": "complete"}))
    pd.DataFrame(registry).drop(columns="analysis").to_csv(
        root / "input_masters.tsv", index=False, sep="\t",
    )
    pd.DataFrame(registry).to_csv(root / "masters.tsv", index=False, sep="\t")
    return root


def output_image(root, manifest, **identity):
    records = [record for record in manifest["outputs"]
               if all(record[key] == value for key, value in identity.items())]
    assert len(records) == 1
    return nib.load(root / "mri" / records[0]["path"])


def test_yeo_labels_receive_signed_coefficients_and_keep_spatial_header(tmp_path, assets):
    root = make_run(tmp_path, [("mni_yeo2011", "mean", [
        coefficient("lh.example", -0.75, feature_atlas_label=2),
        coefficient("rh.example", 0., feature_atlas_label=9),
    ])])
    manifest = export_spearman_niftis(root, **assets.kwargs)
    assert manifest["status"] == "complete"
    assert manifest["n_outputs"] == 1
    assert Path(manifest["output_directory"]) == root / "mri"
    record = manifest["outputs"][0]
    assert record["path"] == "mni_yeo2011_mean_asf_5_skin_double_step_0_80_raw.nii.gz"
    assert record["n_rois"] == 2
    image = output_image(root, manifest, atlas="mni_yeo2011")
    expected = np.zeros((2, 2, 2), dtype=np.float32)
    expected[assets.yeo_labels == 2] = -0.75
    np.testing.assert_array_equal(image.get_fdata(), expected)
    np.testing.assert_allclose(image.affine, assets.affine)
    np.testing.assert_allclose(image.get_qform(), assets.affine)
    np.testing.assert_allclose(image.get_sform(), assets.affine)
    assert image.get_data_dtype() == np.dtype("float32")
    assert int(image.header["qform_code"]) == 4
    assert int(image.header["sform_code"]) == 3
    assert image.header.get_xyzt_units() == ("mm", "sec")
    assert image.header.get_intent()[0] == "estimate"
    assert image.header.get_intent()[2] == "Spearman rho"
    assert not image.header.extensions
    assert image.dataobj.slope == 1. and image.dataobj.inter == 0.
    saved = json.loads((root / "mri" / "manifest.json").read_text())
    assert saved["status"] == "complete"
    assert saved["n_outputs"] == 1
    # The clinical master paths deliberately do not exist: only saved results matter.
    assert not list(tmp_path.glob("missing_original_master_*.csv"))


def test_hcp_parcels_use_lut_ids_and_preserve_hemispheres_and_alias(tmp_path, assets):
    root = make_run(tmp_path, [("hcp_parcel", "mean", [
        coefficient("lh.V1", -.5, atlas="hcp_parcel"),
        coefficient("rh.V1", .75, atlas="hcp_parcel"),
        coefficient("lh.7Pl", .2, atlas="hcp_parcel"),
    ])])
    manifest = export_spearman_niftis(root, **assets.kwargs)
    data = output_image(root, manifest, atlas="hcp_parcel").get_fdata()
    expected = np.zeros((2, 2, 2), dtype=np.float32)
    for label, rho in ((11, -.5), (42, .75), (19, .2)):
        expected[assets.hcp_labels == label] = rho
    np.testing.assert_allclose(data, expected)


def test_hcp_cortex_paints_union_of_member_parcels(tmp_path, assets):
    root = make_run(tmp_path, [("hcp_cortex", "mean", [
        coefficient("lh.cortex_1", -.3, atlas="hcp_cortex",
                    feature_member_regions=json.dumps(["lh.V1", "lh.V2"])),
        coefficient("rh.cortex_1", .6, atlas="hcp_cortex",
                    feature_member_regions=json.dumps(["rh.V1", "rh.V2"])),
    ])])
    manifest = export_spearman_niftis(root, **assets.kwargs)
    data = output_image(root, manifest, atlas="hcp_cortex").get_fdata()
    expected = np.zeros((2, 2, 2), dtype=np.float32)
    expected[np.isin(assets.hcp_labels, [11, 23])] = -.3
    expected[np.isin(assets.hcp_labels, [42, 88])] = .6
    np.testing.assert_allclose(data, expected)


def test_raw_scaled_statistics_and_configurations_get_distinct_files(tmp_path, assets):
    analyses = []
    for statistic in ("mean", "trimmean_5"):
        rows = []
        for step in ("step_0", "step_9"):
            for family, rho in (("raw", -.2), ("scaled", .4)):
                rows.append(coefficient(
                    "lh.example", rho, feature_atlas_label=2, value_type=family,
                    step=step, roi_statistic=statistic,
                ))
        analyses.append(("mni_yeo2011", statistic, rows))
    root = make_run(tmp_path, analyses)
    manifest = export_spearman_niftis(root, **assets.kwargs)
    assert manifest["n_outputs"] == 8
    assert len({record["path"] for record in manifest["outputs"]}) == 8
    assert len(list((root / "mri").glob("*.nii.gz"))) == 8
    for record in manifest["outputs"]:
        image = nib.load(root / "mri" / record["path"])
        rho = -.2 if record["value_type"] == "raw" else .4
        np.testing.assert_allclose(image.get_fdata()[assets.yeo_labels == 2], rho)


@pytest.mark.parametrize("dimension,value", [
    ("asf", "asf_10"), ("model_type_dir", "skin_single"),
    ("step", "step_9"), ("threshold", "95"),
])
def test_each_configuration_axis_separates_volumes(tmp_path, assets, dimension, value):
    first = coefficient("lh.example", -.5, feature_atlas_label=2)
    second = coefficient("lh.example", .3, feature_atlas_label=2, **{dimension: value})
    root = make_run(tmp_path, [("mni_yeo2011", "mean", [first, second])])
    manifest = export_spearman_niftis(root, **assets.kwargs)
    assert manifest["n_outputs"] == 2
    assert {record[dimension] for record in manifest["outputs"]} == {first[dimension], value}
    for record in manifest["outputs"]:
        expected = .3 if record[dimension] == value else -.5
        image = nib.load(root / "mri" / record["path"])
        np.testing.assert_allclose(image.get_fdata()[assets.yeo_labels == 2], expected)


def test_dry_run_validates_and_plans_without_creating_output(tmp_path, assets):
    root = make_run(tmp_path, [("mni_yeo2011", "mean", [
        coefficient("lh.example", -.5, feature_atlas_label=2),
    ])])
    manifest = export_spearman_niftis(root, dry_run=True, **assets.kwargs)
    assert manifest["status"] == "planned"
    assert manifest["n_outputs"] == 1
    assert manifest["outputs"][0]["atlas"] == "mni_yeo2011"
    assert not (root / "mri").exists()


def test_existing_output_requires_overwrite_and_keeps_source_results(tmp_path, assets):
    root = make_run(tmp_path, [("mni_yeo2011", "mean", [
        coefficient("lh.example", -.5, feature_atlas_label=2),
    ])])
    source = root / "mni_yeo2011_mean" / "spearman.csv"
    original = source.read_bytes()
    first = export_spearman_niftis(root, **assets.kwargs)
    with pytest.raises((FileExistsError, ValueError)):
        export_spearman_niftis(root, **assets.kwargs)
    second = export_spearman_niftis(root, overwrite=True, **assets.kwargs)
    assert second["n_outputs"] == first["n_outputs"] == 1
    assert source.read_bytes() == original


@pytest.mark.parametrize("overwrite", [False, True])
def test_failed_batch_never_leaves_a_complete_manifest(tmp_path, assets, monkeypatch, overwrite):
    root = make_run(tmp_path, [("mni_yeo2011", "mean", [
        coefficient("lh.example", -.5, feature_atlas_label=2),
        coefficient("lh.example", .3, feature_atlas_label=2, step="step_9"),
    ])])
    manifest_path = root / "mri" / "manifest.json"
    if overwrite:
        export_spearman_niftis(root, **assets.kwargs)
        assert json.loads(manifest_path.read_text())["status"] == "complete"
    original_writer = spearman_nifti._write_volume
    written = []

    def fail_after_first_volume(path, atlas, coefficients):
        if written:
            raise RuntimeError("injected volume write failure")
        original_writer(path, atlas, coefficients)
        written.append(path)

    monkeypatch.setattr(spearman_nifti, "_write_volume", fail_after_first_volume)
    with pytest.raises(RuntimeError, match="injected volume write failure"):
        export_spearman_niftis(root, overwrite=overwrite, **assets.kwargs)
    assert len(written) == 1 and written[0].is_file()
    assert not manifest_path.exists()


@pytest.mark.parametrize("bad_rho", [float("nan"), float("inf"), 1.01, -1.01])
def test_invalid_rho_fails_before_output_creation(tmp_path, assets, bad_rho):
    root = make_run(tmp_path, [("mni_yeo2011", "mean", [
        coefficient("lh.example", bad_rho, feature_atlas_label=2),
    ])])
    with pytest.raises(ValueError):
        export_spearman_niftis(root, **assets.kwargs)
    assert not (root / "mri").exists()


@pytest.mark.parametrize("problem", [
    "duplicate_roi", "same_label", "missing_label", "missing_member", "overlapping_cortex",
])
def test_duplicate_or_unmapped_features_fail_preflight(tmp_path, assets, problem):
    atlas = "hcp_cortex" if problem in {"missing_member", "overlapping_cortex"} else "mni_yeo2011"
    rows = [coefficient("lh.example", -.5, feature_atlas_label=2)]
    if problem == "duplicate_roi":
        rows.append(dict(rows[0]))
    elif problem == "same_label":
        rows.append(coefficient("rh.other", .3, feature_atlas_label=2))
    elif problem == "missing_label":
        rows[0]["feature_atlas_label"] = 123
    elif problem == "missing_member":
        rows = [coefficient("lh.cortex_1", .4, atlas=atlas,
                            feature_member_regions=json.dumps(["lh.unknown"]))]
    else:
        rows = [
            coefficient("lh.cortex_1", .4, atlas=atlas,
                        feature_member_regions=json.dumps(["lh.V1", "lh.V2"])),
            coefficient("lh.cortex_2", -.2, atlas=atlas,
                        feature_member_regions=json.dumps(["lh.V2"])),
        ]
    root = make_run(tmp_path, [(atlas, "mean", rows)])
    with pytest.raises(ValueError):
        export_spearman_niftis(root, **assets.kwargs)
    assert not (root / "mri").exists()


@pytest.mark.parametrize("dimension,value", [
    ("y", "other_outcome"), ("field_name", "magnE_std"),
    ("dataset_root", "original_only"), ("normalization_method", "brain_mean"),
])
def test_extra_hypothesis_dimensions_are_not_silently_merged(tmp_path, assets, dimension, value):
    first = coefficient("lh.example", -.5, feature_atlas_label=2)
    second = coefficient("rh.example", .3, feature_atlas_label=9)
    second[dimension] = value
    root = make_run(tmp_path, [("mni_yeo2011", "mean", [first, second])])
    with pytest.raises(ValueError):
        export_spearman_niftis(root, **assets.kwargs)
    assert not (root / "mri").exists()


def test_underscore_name_collision_fails_before_writing(tmp_path, assets):
    root = make_run(tmp_path, [("mni_yeo2011", "mean", [
        coefficient("lh.example", -.5, feature_atlas_label=2,
                    asf="asf_5_skin", model_type_dir="double"),
        coefficient("lh.example", .3, feature_atlas_label=2,
                    asf="asf_5", model_type_dir="skin_double"),
    ])])
    with pytest.raises(ValueError):
        export_spearman_niftis(root, **assets.kwargs)
    assert not (root / "mri").exists()


def test_registry_statistic_disagreement_fails_preflight(tmp_path, assets):
    root = make_run(tmp_path, [("mni_yeo2011", "mean", [
        coefficient("lh.example", -.5, feature_atlas_label=2,
                    roi_statistic="percentile_95"),
    ])])
    with pytest.raises(ValueError):
        export_spearman_niftis(root, **assets.kwargs)
    assert not (root / "mri").exists()


def expanded_run(tmp_path):
    rows = [coefficient("lh.example", -.75, feature_atlas_label=2),
            coefficient("lh.example", .5, value_type="scaled", feature_atlas_label=2)]
    root = make_run(tmp_path, [("mni_yeo2011", "mean", rows)])
    source = pd.read_csv(root / "masters.tsv", sep="\t").iloc[0].to_dict()
    original = root / source["analysis"]
    inventory = []
    for mode in ("raw", "normalized"):
        name = f"{source['analysis']}_{mode}"
        child = root / name
        child.mkdir()
        frame = pd.DataFrame(rows)
        frame["normed_global_field"] = mode == "normalized"
        if mode == "normalized":
            frame["normalization_method"] = "divide"
            frame["normalization_column"] = "magnE_mean_brain_mean"
            frame["rho"] = [.25, -.2]
        frame.to_csv(child / "spearman.csv", index=False)
        (child / "manifest.json").write_text(json.dumps({"status": "complete"}))
        inventory.append({**source, "analysis": name, "global_field_normalization": mode})
    # The source registry identifies inputs; it does not identify result folders.
    for path in original.iterdir():
        path.unlink()
    original.rmdir()
    pd.DataFrame(inventory).to_csv(root / "analyses.tsv", sep="\t", index=False)
    return root


def test_expanded_normalization_registry_exports_distinct_saved_maps(tmp_path, assets):
    root = expanded_run(tmp_path)
    manifest = export_spearman_niftis(root, **assets.kwargs)
    assert manifest["n_outputs"] == 4
    assert "analyses.tsv" in manifest["registry_sha256"]
    assert len({row["path"] for row in manifest["outputs"]}) == 4
    expected = {("raw", "raw"): -.75, ("raw", "scaled"): .5,
                ("normalized", "raw"): .25, ("normalized", "scaled"): -.2}
    for (mode, family), rho in expected.items():
        image = output_image(root, manifest, global_field_normalization=mode, value_type=family)
        np.testing.assert_allclose(image.get_fdata()[assets.yeo_labels == 2], rho)
        record = next(row for row in manifest["outputs"]
                      if row["global_field_normalization"] == mode and row["value_type"] == family)
        assert record["path"] == f"mni_yeo2011_mean_{mode}_asf_5_skin_double_step_0_80_{family}.nii.gz"


def test_as_is_analysis_inventory_preserves_legacy_export_names(tmp_path, assets):
    root = make_run(tmp_path, [("mni_yeo2011", "mean", [
        coefficient("lh.example", -.75, feature_atlas_label=2),
    ])])
    saved = pd.read_csv(root / "masters.tsv", sep="\t")
    saved.assign(global_field_normalization="as-is").to_csv(root / "analyses.tsv", sep="\t", index=False)
    manifest = export_spearman_niftis(root, dry_run=True, **assets.kwargs)
    assert manifest["outputs"][0]["path"] == "mni_yeo2011_mean_asf_5_skin_double_step_0_80_raw.nii.gz"
    assert not (root / "mri").exists()


@pytest.mark.parametrize("problem", ["source", "mode", "duplicate", "result_metadata", "result_flag"])
def test_invalid_expanded_normalization_inventory_fails_before_outputs(tmp_path, assets, problem):
    root = expanded_run(tmp_path)
    path = root / "analyses.tsv"
    inventory = pd.read_csv(path, sep="\t")
    if problem == "source":
        inventory.loc[0, "master_path"] = "/wrong/source.csv"
    elif problem == "mode":
        inventory.loc[0, "global_field_normalization"] = "both"
    elif problem == "duplicate":
        inventory = pd.concat([inventory, inventory.iloc[:1]], ignore_index=True)
    else:
        result = root / inventory.loc[1, "analysis"] / "spearman.csv"
        rows = pd.read_csv(result, keep_default_na=False)
        if problem == "result_metadata":
            rows["normalization_method"] = "none"
            rows["normalization_column"] = ""
        else:
            rows["normed_global_field"] = False
        rows.to_csv(result, index=False)
    inventory.to_csv(path, sep="\t", index=False)
    with pytest.raises(ValueError):
        export_spearman_niftis(root, **assets.kwargs)
    assert not (root / "mri").exists()
