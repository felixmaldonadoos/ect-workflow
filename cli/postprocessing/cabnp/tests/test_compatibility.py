"""CAB-NP parcels keep their identities through existing model/report interfaces."""

from argparse import Namespace
import csv
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
import pytest

from series_models import hcp_workflow
from series_models.adapters import _read_csv
from series_models.hcp_adapter import adapt_hcp_master, feature_frame, load_hcp_inputs
from simnibs_parcel_analysis.hcp_correlations import _prepare_master
from simnibs_parcel_analysis.hcp_rois import validate_roi_identifiers


REPO = Path(__file__).resolve().parents[4]


def master_table(rois=("lh.cabnp_1", "rh.cabnp_181", "lr.cabnp_11001")):
    rng = np.random.default_rng(57391)
    n = 30
    baseline, change = rng.uniform(4, 7, n), rng.uniform(.2, 3, n)
    frame = pd.DataFrame({
        "person_id": [f"person_{i:03d}" for i in range(n)], "series_num": 1,
        "asf": "asf_5", "dataset_root": "original", "model_type_dir": "skin_double",
        "step": "step_0", "threshold": 80, "field_name": "magnE_mean",
        "roi_level": "parcel", "roi_statistic": "mean", "atlas": "cabnp",
        "normalization_method": "none", "normalization_column": "",
        "cgi_start": baseline, "cgi_end": baseline - change, "cgi_change": change,
        "age": rng.uniform(20, 80, n), "sex": np.tile(["F", "M"], n // 2),
        "ef_sf": rng.uniform(100, 1000, n),
        "full_file_path": [f"/recorded/run_{i}.msh" for i in range(n)],
    })
    values = {f"magnE_mean_{roi}": rng.uniform(.01, 1, n) for roi in rois}
    values.update({f"magnE_mean_scaled_{roi}": values[f"magnE_mean_{roi}"] * frame.ef_sf for roi in rois})
    return pd.concat([frame, pd.DataFrame(values)], axis=1)


def label_table(frame):
    records = []
    for column in frame:
        if not column.startswith(("magnE_mean_lh.", "magnE_mean_rh.", "magnE_mean_lr.")):
            continue
        roi = column[len("magnE_mean_"):]
        hemi, code = roi.split(".")
        key = int(code.removeprefix("cabnp_"))
        records.append({
            "x": column, "roi_org": roi, "roi": code, "roi_name": f"Parcel {key}",
            "hemi": hemi.upper(), "HEMISPHERE": {"lh": "L", "rh": "R", "lr": "LR"}[hemi],
            "atlas_label": key, "KEYVALUE": key, "network": "Visual1", "network_id": 1,
            "sampling_domain": "volume" if hemi == "lr" else "surface",
        })
    return pd.DataFrame(records)


def install_inputs(tmp_path, monkeypatch, *, prepare_only=False):
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setattr(hcp_workflow, "_code_files", lambda: {})
    monkeypatch.setattr(hcp_workflow, "_snapshot_runtime", lambda root, manifest: None)
    master = master_table()
    path = tmp_path / "clinical_master.csv"
    master.to_csv(path, index=False)
    label_table(master).to_csv(tmp_path / "roi_labels.csv", index=False)
    args = Namespace(
        master_path=path, field_name="magnE_mean", all_datasets=False, features=None,
        sex_effect="fixed", analysis_name="cabnp_compatibility", atlas="cabnp",
        prepare_only=prepare_only, command="prepare", dry_run=False,
    )
    return args, master


def test_all_358_volume_parcels_including_bilateral_features_are_selected():
    key_path = REPO / "atlases/ColeAnticevicNetPartition-master/CortexSubcortex_ColeAnticevic_NetPartition_wSubcorGSR_parcels_LR_LabelKey.txt"
    with key_path.open() as stream:
        records = [row for row in csv.DictReader(stream, delimiter="\t") if not row["LABEL"].endswith("-Ctx")]
    rois = [f"{ {'L': 'lh', 'R': 'rh', 'LR': 'lr'}[row['HEMISPHERE']] }.cabnp_{row['KEYVALUE']}" for row in records]
    master = master_table(rois)
    prepared = adapt_hcp_master(master)
    assert len(prepared.features) == 358
    assert sum(roi.startswith("lr.") for roi in prepared.features) == 11
    _, selections = _prepare_master(master, "magnE_mean", "cgi_change", "both")
    assert set(selections["raw"]) == set(selections["scaled"]) == set(rois)
    data = feature_frame(prepared.master, rois[0], prepared.features[rois[0]])
    assert not any(name.startswith("magnE_mean_") for name in data)
    np.testing.assert_array_equal(data.E, master[prepared.features[rois[0]]])
    np.testing.assert_array_equal(data.E_x_ef_sf, data.E * master.ef_sf)


def test_bilateral_scaled_coverage_cannot_be_silently_omitted():
    master = master_table().drop(columns="magnE_mean_scaled_lr.cabnp_11001")
    with pytest.raises(ValueError, match="coverage differs"):
        _prepare_master(master, "magnE_mean", "cgi_change", "both")


@pytest.mark.parametrize("level,roi", [("cortex", "lr.cortex_1"), ("parcel", "lr.cortex_1")])
def test_bilateral_parcels_do_not_expand_reserved_cortex_namespace(level, roi):
    with pytest.raises(ValueError):
        validate_roi_identifiers([roi], level)


def test_adjacent_labels_preserve_names_networks_and_cohort_identity(tmp_path, monkeypatch):
    args, _ = install_inputs(tmp_path, monkeypatch)
    expected = adapt_hcp_master(_read_csv(args.master_path))
    actual = load_hcp_inputs(args.master_path)
    assert actual.configurations[0].cohort_sha256 == expected.configurations[0].cohort_sha256
    metadata = actual.feature_metadata["lr.cabnp_11001"]
    assert metadata["roi_name"] == "Parcel 11001"
    assert metadata["hemi"] == metadata["HEMISPHERE"] == "LR"
    assert metadata["network"] == "Visual1"
    assert metadata["sampling_domain"] == "volume"
    labels = tmp_path / "roi_labels.csv"
    assert actual.region_labels_provenance["sha256"] == sha256(labels.read_bytes()).hexdigest()


@pytest.mark.parametrize("problem", ["duplicate", "missing", "blank_name", "wrong_identity", "wrong_hemi", "duplicate_header"])
def test_invalid_x_keyed_sidecar_fails_before_preparation(tmp_path, monkeypatch, problem):
    args, master = install_inputs(tmp_path, monkeypatch)
    labels = label_table(master)
    if problem == "duplicate":
        labels = pd.concat([labels, labels.iloc[:1]], ignore_index=True)
    elif problem == "missing":
        labels = labels.iloc[:-1]
    elif problem == "blank_name":
        labels.loc[0, "roi_name"] = " "
    elif problem == "wrong_identity":
        labels.loc[0, "roi_org"] = "rh.cabnp_1"
    elif problem == "wrong_hemi":
        labels.loc[0, "HEMISPHERE"] = "R"
    labels.to_csv(tmp_path / "roi_labels.csv", index=False)
    if problem == "duplicate_header":
        path = tmp_path / "roi_labels.csv"
        text = path.read_text().replace("roi_name,hemi", "roi_name,roi_name", 1)
        path.write_text(text)
    with pytest.raises(ValueError, match="roi_labels"):
        hcp_workflow.build_plan(args)
    assert not hcp_workflow.run_root(args.analysis_name).exists()


@pytest.mark.parametrize("location", ["source", "snapshot"])
def test_labels_are_snapshotted_and_changes_rejected(tmp_path, monkeypatch, location):
    args, _ = install_inputs(tmp_path, monkeypatch, prepare_only=True)
    manifest = hcp_workflow.prepare_run(args)
    root = Path(manifest["output_root"])
    source = tmp_path / "roi_labels.csv"
    snapshot = root / "clinical/roi_labels.csv"
    assert snapshot.read_bytes() == source.read_bytes()
    assert manifest["inputs"]["roi_labels.csv"]["sha256"] == manifest["region_labels"]["snapshot_sha256"]
    assert manifest["feature_metadata"]["lr.cabnp_11001"]["roi_name"] == "Parcel 11001"
    path = source if location == "source" else snapshot
    path.write_text(path.read_text().replace("Parcel 11001", "Changed parcel"))
    with pytest.raises(ValueError, match="changed"):
        hcp_workflow._validate_sources(manifest)


def test_fixed_model_outputs_and_standalone_html_pdf_keep_atlas_metadata(tmp_path, monkeypatch):
    from simnibs_parcel_analysis.analysis_report import build_report
    from simnibs_parcel_analysis.analysis_report_pdf import _roi_label

    args, _ = install_inputs(tmp_path, monkeypatch)
    manifest = hcp_workflow.prepare_run(args)
    for task in manifest["tasks"]:
        hcp_workflow.fit_task(args.analysis_name, task["task_id"])
    hcp_workflow.finalize_run(args.analysis_name)
    root = Path(manifest["output_root"])
    for relative in ("fit_status.csv", "coefficients.csv", "aic/comparisons.csv"):
        table = pd.read_csv(root / relative)
        row = table.loc[table.feature_id.eq("lr.cabnp_11001")].iloc[0]
        assert row.roi_name == "Parcel 11001"
        assert row.hemi == "LR"
        assert row.network == "Visual1"
    args.master_path.unlink()
    (tmp_path / "roi_labels.csv").unlink()
    report = tmp_path / "standalone_report"
    build_report(None, root, report, pdf=True)
    html = (report / "index.html").read_text()
    payload = json.loads(re.search(r'<script\b(?=[^>]*\bid=["\']report-data["\'])[^>]*>(.*?)</script\s*>', html, re.S).group(1))
    row = next(row for row in payload["lmm"] if row["roi"] == "lr.cabnp_11001")
    assert (row["roi_name"], row["hemi"], row["network"]) == ("Parcel 11001", "LR", "Visual1")
    assert row["sampling_domain"] == "volume"
    assert "Parcel 11001" in _roi_label(row) and "LR / Visual1" in _roi_label(row)
    assert (report / "report.pdf").stat().st_size > 1000


def test_standalone_report_infers_bilateral_hemisphere_from_identifier():
    from simnibs_parcel_analysis.analysis_report import _canonical
    row = _canonical({"feature_id": "lr.cabnp_11001", "fit_backend": "ols", "sex_effect_choice": "fixed"},
                     {"analysis": "cabnp_mean"}, {}, "lmm")
    assert row["hemi"] == "LR"
