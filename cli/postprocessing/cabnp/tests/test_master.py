"""Master publication preserves saved courses and makes missingness explicit."""
import sys
import json
import csv
import subprocess
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _master import append_measurements, assemble_master, assemble_masters, load_labels, model_readiness
from _common import digest, read_csv, write_csv
from test_compatibility import master_table
from _volume import load_atlas
from _master_registry import load_master_registry
from series_models.hcp_adapter import load_hcp_inputs


@lru_cache()
def atlas():
    base = Path(__file__).resolve().parents[4] / "atlases/ColeAnticevicNetPartition-master"
    stem = "CortexSubcortex_ColeAnticevic_NetPartition_wSubcorGSR_parcels_LR"
    return load_atlas(base / (stem + ".dlabel.nii"), base / (stem + "_LabelKey.txt"))


def fixtures():
    labels = atlas().labels.copy()
    full = master_table(tuple(labels.roi_org))
    descriptors = ["field_name", "roi_level", "roi_statistic", "atlas", "normalization_method", "normalization_column"]
    clinical = full.drop(columns=[name for name in full if name.startswith("magnE_mean_")] + descriptors)
    clinical["simulation_id"] = [f"simulation_{i}" for i in range(len(full))]
    qoi = clinical[["simulation_id", "full_file_path", "asf", "dataset_root", "model_type_dir", "step", "threshold"]].copy()
    values = full[labels.x].rename(columns=dict(zip(labels.x, labels.roi_org)))
    qoi = pd.concat([qoi, values], axis=1)
    return clinical, qoi, labels


def save_inputs(tmp_path, *, invalid=None):
    clinical, qoi, labels = fixtures()
    if invalid == "missing":
        qoi.loc[0, "lr.cabnp_1100"] = np.nan
    if invalid == "negative":
        qoi.loc[0, "lr.cabnp_1100"] = -.1
    inputs, extraction = tmp_path / "inputs", tmp_path / "extraction"
    inputs.mkdir(); extraction.mkdir()
    clinical.to_csv(inputs / "clinical_master.csv", index=False)
    qoi.to_csv(extraction / "magnE_mean_all.csv", index=False)
    labels.to_csv(extraction / "roi_labels.csv", index=False)
    manifest = {"status": "complete", "analysis": "cabnp_volume_extraction",
                "field_name": "magnE_mean", "n_roi_columns": 358,
                "output_sha256": {name: digest(extraction / name) for name in ("magnE_mean_all.csv", "roi_labels.csv")}}
    (extraction / "manifest.json").write_text(json.dumps(manifest))
    return inputs / "clinical_master.csv", extraction / "magnE_mean_all.csv"


def test_append_reuses_simulation_for_another_course_without_changing_rows():
    clinical, qoi, labels = fixtures()
    repeat = clinical.iloc[:1].assign(person_id="another_person", series_num=2)
    clinical = pd.concat([clinical, repeat], ignore_index=True)
    actual = append_measurements(clinical, qoi, labels)
    assert len(actual) == len(clinical)
    assert actual.simulation_id.tolist() == clinical.simulation_id.tolist()
    assert actual.iloc[0][labels.x.iloc[0]] == actual.iloc[-1][labels.x.iloc[0]]
    for label in labels.itertuples():
        np.testing.assert_array_equal(actual[f"magnE_mean_scaled_{label.roi_org}"], actual[label.x] * actual.ef_sf)
    assert "magnE_mean_brain_mean" not in actual


def test_inconsistent_recorded_path_or_duplicate_simulation_is_rejected():
    clinical, qoi, labels = fixtures()
    changed = qoi.copy(); changed.loc[0, "full_file_path"] = "/another/run.msh"
    with pytest.raises(ValueError, match="assignment disagrees"):
        append_measurements(clinical, changed, labels)
    with pytest.raises(ValueError, match="unique"):
        append_measurements(clinical, pd.concat([qoi, qoi.iloc[:1]]), labels)


def test_global_mean_follows_exact_simulation_and_reused_course_without_changing_rois():
    clinical, qoi, labels = fixtures()
    qoi["volume_mean"] = np.arange(len(qoi), dtype=float) + 10
    clinical = pd.concat([clinical, clinical.iloc[:1].assign(person_id="another_person", series_num=2)], ignore_index=True)
    expected = append_measurements(clinical, qoi.drop(columns="volume_mean"), labels)
    actual = append_measurements(clinical, qoi.iloc[::-1], labels)
    np.testing.assert_allclose(actual.magnE_mean_brain_mean, list(qoi.volume_mean) + [qoi.volume_mean.iloc[0]])
    pd.testing.assert_frame_equal(actual.drop(columns="magnE_mean_brain_mean"), expected)


def test_published_master_uses_existing_registry_contract(tmp_path):
    clinical, qoi = save_inputs(tmp_path)
    path = assemble_master(clinical, qoi, results_root=tmp_path / "results")
    records = load_master_registry(path.parent / "masters.tsv")
    assert records[0]["atlas"] == "cabnp_volume"
    assert records[0]["master_path"] == str(path)
    assert len(read_csv(path)) == 30
    assert len(load_labels(path.parent / "roi_labels.csv", "magnE_mean")) == 358
    assert (path.parent / "raw" / path.name).is_file()


@pytest.mark.parametrize("invalid", ["missing", "negative"])
def test_all_parcels_publish_missing_and_signed_values_with_nonfatal_model_readiness(tmp_path, invalid):
    clinical, qoi = save_inputs(tmp_path, invalid=invalid)
    target = tmp_path / "published"
    path = assemble_master(clinical, qoi, results_root=tmp_path, output_dir=target)
    master = read_csv(path)
    raw_columns = [name for name in master if name.startswith(("magnE_mean_lh.", "magnE_mean_rh.", "magnE_mean_lr."))]
    scaled_columns = [name for name in master if name.startswith(("magnE_mean_scaled_lh.", "magnE_mean_scaled_rh.", "magnE_mean_scaled_lr."))]
    assert len(raw_columns) == len(scaled_columns) == 358
    assert (target / "masters.tsv").is_file()
    assert len(load_master_registry(target / "masters.tsv")) == 1
    assert len(read_csv(target / "roi_labels.csv")) == 358
    assert len(read_csv(target / "excluded_rois.csv")) == 0
    value = master.loc[0, "magnE_mean_lr.cabnp_1100"]
    scaled = master.loc[0, "magnE_mean_scaled_lr.cabnp_1100"]
    if invalid == "missing":
        assert np.isnan(value) and np.isnan(scaled)
    else:
        assert value == -.1 and scaled == pytest.approx(value * master.ef_sf.iloc[0])
    manifest = json.loads((target / "manifest.json").read_text())
    readiness = json.loads((target / "readiness.json").read_text())
    assert manifest["status"] == "complete" and manifest["n_features"] == 358
    assert manifest["excluded_roi_keys"] == []
    assert manifest["model_validation"] == readiness
    assert readiness["status"] == ("passed" if invalid == "missing" else "failed")
    assert bool(readiness["error"]) == (invalid == "negative")
    assert readiness["missing_policy"] == "per-feature"
    assert readiness["n_missing_roi_cells"] == (1 if invalid == "missing" else 0)
    assert readiness["n_negative_roi_cells"] == (1 if invalid == "negative" else 0)
    # Strict analysis remains the default; per-feature handling is explicit.
    with pytest.raises(ValueError, match="raw E must be finite and nonnegative"):
        load_hcp_inputs(path)
    if invalid == "missing":
        prepared = load_hcp_inputs(path, missing="per-feature")
        assert len(prepared.features) == 358 and len(prepared.master) == len(master)
        assert readiness["roi_availability"][0]["status"] == "partial"
        for saved in (path, target / "raw" / path.name,
                      next((target / "configurations").glob("*.csv"))):
            with saved.open(newline="") as stream:
                row = next(csv.DictReader(stream))
            assert row["magnE_mean_lr.cabnp_1100"] == "NaN"
            assert row["magnE_mean_scaled_lr.cabnp_1100"] == "NaN"
        with (target / "magnE_mean_all.csv").open(newline="") as stream:
            assert next(csv.DictReader(stream))["lr.cabnp_1100"] == "NaN"


def test_nan_csv_roundtrip_preserves_numeric_missingness_zero_and_text_ids(tmp_path):
    path = tmp_path / "measurements.csv"
    write_csv(path, pd.DataFrame({"person_id": ["NA", "001", "other"], "E": [np.nan, 0., 4.25]}))
    with path.open(newline="") as stream:
        assert next(csv.DictReader(stream))["E"] == "NaN"
    restored = read_csv(path)
    assert restored.person_id.tolist() == ["NA", "001", "other"]
    np.testing.assert_array_equal(restored.E, [np.nan, 0., 4.25])


@pytest.mark.parametrize("marker", ["", "nan", "NaN"])
def test_csv_reader_accepts_old_blanks_and_explicit_nan(tmp_path, marker):
    path = tmp_path / "measurements.csv"
    path.write_text(f"person_id,E\nNA,{marker}\n001,0\n")
    restored = read_csv(path)
    assert restored.person_id.tolist() == ["NA", "001"]
    assert np.isnan(restored.E.iloc[0]) and restored.E.iloc[1] == 0


def test_readiness_retains_all_missing_and_too_few_roi_diagnostics():
    clinical, qoi, labels = fixtures()
    qoi[labels.roi_org.iloc[0]] = np.nan
    qoi.loc[2:, labels.roi_org.iloc[1]] = np.nan
    master = append_measurements(clinical, qoi, labels)
    readiness = model_readiness(master, labels)
    assert readiness["status"] == "passed"
    availability = {row["roi_org"]: row for row in readiness["roi_availability"]}
    assert availability[labels.roi_org.iloc[0]]["status"] == "all_missing"
    assert availability[labels.roi_org.iloc[0]]["n_available"] == 0
    assert availability[labels.roi_org.iloc[1]]["status"] == "too_few"
    assert availability[labels.roi_org.iloc[1]]["n_available"] == 2
    assert len(master[labels.x.tolist()].columns) == 358 and len(master) == len(clinical)
    strict = model_readiness(master, labels, missing="error")
    assert strict["status"] == "failed" and "raw E" in strict["error"]


@pytest.mark.parametrize("value", [np.inf, -.1])
def test_per_feature_readiness_still_rejects_infinite_and_negative_fields(value):
    clinical, qoi, labels = fixtures()
    master = append_measurements(clinical, qoi, labels)
    master.loc[0, labels.x.iloc[0]] = value
    readiness = model_readiness(master, labels)
    assert readiness["status"] == "failed" and readiness["error"]


@pytest.mark.parametrize("invalid", ["missing", "negative"])
def test_explicit_parcel_exclusion_is_audited_and_keeps_all_raw_measurements(tmp_path, invalid):
    clinical, qoi = save_inputs(tmp_path, invalid=invalid)
    fixed = assemble_master(clinical, qoi, results_root=tmp_path,
                            output_dir=tmp_path / "resolved", exclude_rois=[1100])
    assert "magnE_mean_lr.cabnp_1100" not in read_csv(fixed)
    assert "magnE_mean_lr.cabnp_1100" in read_csv(fixed.parent / "raw" / fixed.name)
    assert len(read_csv(fixed)) == 30
    assert len(read_csv(fixed.parent / "roi_labels.csv")) == 357
    assert read_csv(fixed.parent / "excluded_rois.csv").KEYVALUE.tolist() == [1100]
    manifest = json.loads((fixed.parent / "manifest.json").read_text())
    assert manifest["excluded_roi_keys"] == [1100] and manifest["model_validation"]["status"] == "passed"
    assert len(load_hcp_inputs(fixed).features) == 357


@pytest.mark.parametrize("problem", ["incomplete", "checksum", "truncated"])
def test_unfinished_or_modified_extraction_cannot_publish(tmp_path, problem):
    clinical, qoi = save_inputs(tmp_path)
    manifest_path = qoi.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if problem == "incomplete":
        manifest["status"] = "running"
    else:
        labels_path = qoi.parent / "roi_labels.csv"
        labels = read_csv(labels_path)
        if problem == "checksum":
            labels.loc[0, "roi_name"] = "Changed after extraction"
        else:
            labels = labels.iloc[:-1]
            frame = read_csv(qoi).drop(columns=atlas().labels.roi_org.iloc[-1])
            frame.to_csv(qoi, index=False)
        labels.to_csv(labels_path, index=False)
        if problem == "truncated":
            manifest["output_sha256"] = {name: digest(qoi.parent / name)
                                         for name in (qoi.name, "roi_labels.csv")}
    manifest_path.write_text(json.dumps(manifest))
    target = tmp_path / "bad_extraction"
    with pytest.raises(ValueError):
        assemble_master(clinical, qoi, results_root=tmp_path, output_dir=target)
    assert not (target / "masters.tsv").exists()


@pytest.mark.parametrize("invalid", [None, "missing"])
def test_source_change_during_validation_blocks_publication(tmp_path, monkeypatch, invalid):
    import _master
    clinical, qoi = save_inputs(tmp_path, invalid=invalid)
    original = _master.adapt_hcp_master
    def concurrent_change(frame, **options):
        try:
            return original(frame, **options)
        finally:
            with clinical.open("a") as stream:
                stream.write("\n")
    monkeypatch.setattr(_master, "adapt_hcp_master", concurrent_change)
    with pytest.raises(ValueError, match="input changed"):
        assemble_master(clinical, qoi, results_root=tmp_path, output_dir=tmp_path / "changed")
    assert not (tmp_path / "changed/masters.tsv").exists()
    assert not (tmp_path / "changed").exists()


def test_missing_covariate_is_reported_without_suppressing_master_export(tmp_path):
    clinical, qoi = save_inputs(tmp_path)
    frame = read_csv(clinical)
    frame.loc[0, "age"] = np.nan
    frame.to_csv(clinical, index=False)
    path = assemble_master(clinical, qoi, results_root=tmp_path)
    readiness = json.loads((path.parent / "readiness.json").read_text())
    assert readiness["status"] == "failed"
    assert readiness["covariate_diagnostics"]["age"]["n_missing_or_invalid"] == 1
    assert pd.isna(read_csv(path).age.iloc[0])
    assert (path.parent / "masters.tsv").is_file()


@pytest.mark.parametrize("invalid", ["missing", "negative"])
def test_master_cli_dry_run_reports_measurement_counts_without_writes(tmp_path, invalid):
    clinical, qoi = save_inputs(tmp_path, invalid=invalid)
    output = tmp_path / "dry_run_output"
    script = Path(__file__).resolve().parents[1] / "prep_clinical_table.py"
    completed = subprocess.run([sys.executable, "-B", str(script), "--clinical-master", str(clinical),
                                "--qoi-path", str(qoi), "--output-dir", str(output), "--dry-run"],
                               capture_output=True, text=True, cwd=tmp_path)
    assert completed.returncode == 0, completed.stderr
    expected = "1 missing ROI values" if invalid == "missing" else "1 signed negative values"
    status = "passed" if invalid == "missing" else "failed"
    assert expected in completed.stdout and f"Model preflight: {status}" in completed.stdout
    assert not output.exists()


def test_missing_configuration_identity_remains_a_hard_integrity_failure():
    clinical, qoi, labels = fixtures()
    clinical.loc[0, "dataset_root"] = pd.NA
    with pytest.raises(ValueError, match="identifiers must be complete"):
        append_measurements(clinical, qoi, labels)


def save_statistic_inputs(tmp_path, *, include_global_mean=False):
    clinical, base_qoi = save_inputs(tmp_path)
    original = read_csv(base_qoi)
    if include_global_mean:
        original = original.copy()
        original["volume_mean"] = np.arange(len(original), dtype=float) + 20
    labels = read_csv(base_qoi.parent / "roi_labels.csv")
    for number, statistic in enumerate(("mean", "trimmean_5", "percentile_95"), 1):
        destination = base_qoi.parent if statistic == "mean" else base_qoi.parent / "statistics" / statistic
        destination.mkdir(parents=True, exist_ok=True)
        qoi = original.copy()
        qoi["roi_statistic"] = statistic
        qoi[labels.roi_org] = qoi[labels.roi_org] * number
        qoi.to_csv(destination / base_qoi.name, index=False)
        labels.assign(roi_statistic=statistic).to_csv(destination / "roi_labels.csv", index=False)
        manifest = {"status": "complete", "analysis": "cabnp_volume_extraction",
                    "field_name": "magnE_mean", "n_roi_columns": 358,
                    "roi_statistic": statistic, "roi_statistic_metadata": {"roi_statistic": statistic},
                    "output_sha256": {name: digest(destination / name)
                                      for name in (base_qoi.name, "roi_labels.csv")}}
        (destination / "manifest.json").write_text(json.dumps(manifest))
    return clinical, base_qoi


@pytest.mark.parametrize("statistic", ["trimmean_5", "percentile_95"])
def test_master_infers_nonmean_statistic_preserves_values_and_registry(tmp_path, statistic):
    clinical, qoi = save_statistic_inputs(tmp_path)
    qoi = qoi.parent / "statistics" / statistic / qoi.name
    source_frame = read_csv(qoi)
    path = assemble_master(clinical, qoi, results_root=tmp_path / "results")
    actual = read_csv(path)
    assert actual.roi_statistic.eq(statistic).all()
    assert actual.person_id.tolist() == read_csv(clinical).person_id.tolist()
    for row in atlas().labels.itertuples():
        np.testing.assert_array_equal(actual[row.x], source_frame[row.roi_org])
        np.testing.assert_array_equal(actual[f"magnE_mean_scaled_{row.roi_org}"], actual[row.x] * actual.ef_sf)
    manifest = json.loads((path.parent / "manifest.json").read_text())
    assert manifest["roi_statistic"] == manifest["roi_statistic_metadata"]["roi_statistic"] == statistic
    assert load_master_registry(path.parent / "masters.tsv")[0]["roi_statistic"] == statistic
    assert len(load_hcp_inputs(path).features) == 358


def test_append_rejects_mixed_roi_statistics():
    clinical, qoi, labels = fixtures()
    qoi["roi_statistic"] = ["mean"] * len(qoi)
    qoi.loc[0, "roi_statistic"] = "percentile_95"
    with pytest.raises(ValueError, match="mixed ROI statistics"):
        append_measurements(clinical, qoi, labels)


@pytest.mark.parametrize("statistic", ["percentile_101", "trimmean_50", "percentile_095", "median"])
def test_append_rejects_invalid_statistic_descriptors(statistic):
    clinical, qoi, labels = fixtures()
    qoi["roi_statistic"] = statistic
    with pytest.raises(ValueError):
        append_measurements(clinical, qoi, labels)


@pytest.mark.parametrize("changed", ["manifest", "labels", "statistic_metadata"])
def test_extraction_statistic_metadata_must_agree(tmp_path, changed):
    clinical, qoi = save_statistic_inputs(tmp_path)
    if changed in ("manifest", "statistic_metadata"):
        path = qoi.parent / "manifest.json"
        manifest = json.loads(path.read_text())
        if changed == "manifest":
            manifest["roi_statistic"] = "percentile_95"
        else:
            manifest["roi_statistic_metadata"]["roi_statistic"] = "percentile_95"
        path.write_text(json.dumps(manifest))
    else:
        path = qoi.parent / "roi_labels.csv"
        read_csv(path).assign(roi_statistic="percentile_95").to_csv(path, index=False)
        manifest_path = qoi.parent / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["output_sha256"][path.name] = digest(path)
        manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="disagree on roi_statistic"):
        assemble_master(clinical, qoi, results_root=tmp_path / "results")


@pytest.mark.parametrize("methods", [("mean", "trimmean", "percentile"), ("trimmean", "percentile")])
def test_cli_publishes_statistic_masters_and_combined_registry(tmp_path, methods):
    clinical, qoi = save_statistic_inputs(tmp_path)
    if "mean" not in methods:
        qoi.unlink()  # The base QOI is a locator when only extra methods are selected.
    output = tmp_path / "published"
    script = Path(__file__).resolve().parents[1] / "prep_clinical_table.py"
    completed = subprocess.run([sys.executable, "-B", str(script), "--clinical-master", str(clinical),
                                "--qoi-path", str(qoi), "--output-dir", str(output),
                                "--roi-methods", *methods, "--trim-percent", "5", "--percentile", "95"],
                               capture_output=True, text=True, cwd=tmp_path)
    assert completed.returncode == 0, completed.stderr
    identifiers = {"mean": "mean", "trimmean": "trimmean_5", "percentile": "percentile_95"}
    records = load_master_registry(output / "masters.tsv")
    assert [row["roi_statistic"] for row in records] == [identifiers[method] for method in methods]
    for record in records:
        statistic = record["roi_statistic"]
        expected = output if statistic == "mean" else output / "statistics" / statistic
        path = Path(record["master_path"])
        assert path == expected / "magnE_mean_clinical_master.csv"
        assert read_csv(path).roi_statistic.eq(statistic).all()
        assert len(list((expected / "configurations").glob("*.csv"))) == 1
    if "mean" not in methods:
        assert not (output / "magnE_mean_clinical_master.csv").exists()


def test_multi_statistic_dry_run_is_read_only(tmp_path):
    clinical, qoi = save_statistic_inputs(tmp_path)
    output = tmp_path / "dry-run"
    plans = assemble_masters(clinical, qoi, results_root=tmp_path, output_dir=output,
                             roi_methods=("mean", "trimmean", "percentile"), dry_run=True)
    assert [plan["roi_statistic"] for plan in plans] == ["mean", "trimmean_5", "percentile_95"]
    assert all(plan["n_features"] == 358 for plan in plans)
    assert not output.exists()


def test_all_roi_statistics_publish_same_simulation_global_mean(tmp_path):
    clinical, qoi = save_statistic_inputs(tmp_path, include_global_mean=True)
    paths = assemble_masters(clinical, qoi, results_root=tmp_path, output_dir=tmp_path / "published",
                             roi_methods=("mean", "trimmean", "percentile"))
    reference = None
    for statistic, path in paths:
        master = read_csv(path)
        observed = master.set_index("simulation_id")["magnE_mean_brain_mean"]
        if reference is None:
            reference = observed
        pd.testing.assert_series_equal(observed, reference)
        assert master.normalization_method.eq("none").all()
        manifest = json.loads((path.parent / "manifest.json").read_text())
        assert manifest["global_field"]["source_column"] == "volume_mean"
        assert manifest["roi_statistic"] == statistic


def test_all_requested_extractions_are_validated_before_creating_output(tmp_path):
    clinical, qoi = save_statistic_inputs(tmp_path)
    extra = qoi.parent / "statistics/percentile_95/manifest.json"
    manifest = json.loads(extra.read_text()); manifest["roi_statistic"] = "mean"
    extra.write_text(json.dumps(manifest))
    output = tmp_path / "bad-statistic"
    with pytest.raises(ValueError, match="disagree on roi_statistic"):
        assemble_masters(clinical, qoi, results_root=tmp_path, output_dir=output,
                         roi_methods=("mean", "trimmean", "percentile"))
    assert not output.exists()


def test_combined_registry_waits_for_all_statistic_publications(tmp_path, monkeypatch):
    import _master
    clinical, qoi = save_statistic_inputs(tmp_path)
    output = tmp_path / "interrupted"
    original = _master._write_prepared
    def fail_extra(prepared, destination, **options):
        if prepared[0].roi_statistic.iloc[0] != "mean":
            raise OSError("Simulated later publication failure")
        return original(prepared, destination, **options)
    monkeypatch.setattr(_master, "_write_prepared", fail_extra)
    with pytest.raises(OSError, match="later publication failure"):
        assemble_masters(clinical, qoi, results_root=tmp_path, output_dir=output,
                         roi_methods=("mean", "trimmean", "percentile"))
    assert (output / "magnE_mean_clinical_master.csv").exists()
    assert not (output / "masters.tsv").exists()
