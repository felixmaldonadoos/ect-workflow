"""Atlas-neutral wide-master inference, grouping, and saved-run contracts."""

from hashlib import sha256
from itertools import permutations
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.stats import permutation_test, rankdata, spearmanr

from simnibs_parcel_analysis.correlations import correlate_predictors
from simnibs_parcel_analysis.master_correlations import (
    iter_master_correlations,
    run_master_correlations,
)


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "cli/postprocessing/correlations.py"
NUMERICAL = {"n_permutations": 25, "seed": 42, "batch_size": 7}


def master_frame(n=4, **configuration):
    rows = pd.DataFrame({
        "person_id": ["person-a", "person-a", "person-b", "person-c", "person-d", "person-e"][:n],
        "series_num": [1, 2, 1, 1, 1, 1][:n],
        "cgi_change": [1, 1, 3, 2, 5, 4][:n],
        "magnE_mean_lh.network_component": [2, 4, 4, 9, 11, 15][:n],
        "magnE_mean_rh.different_component": [9, 7, 6, 2, 4, 3][:n],
        "magnE_mean_scaled_lh.network_component": [4, 4, 12, 9, 33, 30][:n],
        "magnE_mean_scaled_rh.different_component": [18, 7, 18, 2, 12, 6][:n],
        # A global summary must not be auto-selected as an ROI.
        "magnE_mean_brain_mean": [3, 5, 7, 8, 9, 10][:n],
    })
    defaults = {
        "asf": "asf_5", "dataset_root": "cohort_a", "model_type_dir": "skin_single",
        "step": "step_0", "threshold": 95, "field_name": "magnE_mean",
        "atlas": "arbitrary_atlas", "roi_level": "parcel",
        "normalization_method": "none", "normalization_column": "",
    }
    for column, value in {**defaults, **configuration}.items():
        rows[column] = value
    return rows


def run(tmp_path, frame=None, *, name="run", **options):
    frame = master_frame() if frame is None else frame
    source = tmp_path / f"{name}_master.csv"
    frame.to_csv(source, index=False)
    destination = tmp_path / name
    result = run_master_correlations(source, output_dir=destination, **{**NUMERICAL, **options})
    assert Path(result) == destination
    return destination, source, pd.read_csv(destination / "spearman.csv")


def test_automatic_roi_features_and_independent_exact_permutation_oracle(tmp_path):
    directory, source, results = run(tmp_path)
    assert len(results) == 4
    assert set(results["value_type"]) == {"raw", "scaled"}
    assert not results["x"].str.contains("brain_mean").any()
    assert results["n"].eq(4).all()
    assert results["roi_statistic"].eq("mean").all()
    assert results["permutation_exact"].eq(True).all()
    assert results["permutation_n_resamples_actual"].eq(24).all()
    row = results.loc[results["x"].eq("magnE_mean_lh.network_component")].iloc[0]
    # Twice centered tied ranks, calculated directly from the fixture's values.
    xr = (-3, 0, 0, 3)
    yr = (-2, -2, 3, 1)
    denominator = math.sqrt(sum(v * v for v in xr) * sum(v * v for v in yr))
    observed = sum(a * b for a, b in zip(xr, yr))
    dots = [sum(a * b for a, b in zip(xr, order)) for order in permutations(yr)]
    exact_p = min(1, 2 * min(sum(v <= observed for v in dots) / 24,
                             sum(v >= observed for v in dots) / 24))
    assert row["rho"] == pytest.approx(observed / denominator)
    assert row["r_squared"] == pytest.approx(0.25)
    assert row["p_permutation"] == pytest.approx(exact_p)
    assert (directory / "spearman_raw.csv").is_file()
    assert (directory / "spearman_scaled.csv").is_file()
    for filename in ("spearman.csv", "spearman_raw.csv", "spearman_scaled.csv"):
        exported = pd.read_csv(directory / filename)
        assert "r_squared" in exported
        assert exported.r_squared.between(0, 1).all()
    negative = results.loc[(results.x == "magnE_mean_rh.different_component") & (results.value_type == "raw")].iloc[0]
    assert negative.rho < 0
    assert negative.r_squared == pytest.approx(49 / 90)
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert manifest["roi_statistics"] == ["mean"]
    assert sha256(source.read_bytes()).hexdigest() in json.dumps(manifest)
    audits = sorted((directory / "audits").glob("*.npz"))
    assert len(audits) == 2
    for path in audits:
        with np.load(path, allow_pickle=False) as audit:
            assert audit["x_ranks"].shape == (4, 2)
            assert audit["y_ranks"].shape == (4,)
            assert audit["null_distributions"].shape == (2, 24)


def test_opaque_explicit_features_custom_groups_and_sample_keys(tmp_path):
    frame = pd.DataFrame({
        "record": ["r3", "r1", "r4", "r2"] * 2,
        "cohort": ["a"] * 4 + ["b"] * 4,
        "response": [1, 1, 3, 2] * 2,
        "arbitrary feature with spaces": [2, 4, 4, 9, 5, 3, 1, 2],
        "non_feature": [90] * 8,
    })
    directory, _, results = run(
        tmp_path, frame, outcome="response", features=["arbitrary feature with spaces"],
        group_columns=["cohort"], sample_columns=["record"],
    )
    assert len(results) == 2
    assert set(results["cohort"]) == {"a", "b"}
    assert results["value_type"].eq("custom").all()
    assert results["x"].eq("arbitrary feature with spaces").all()
    assert results["n"].eq(4).all()
    assert (directory / "spearman_custom.csv").is_file()


def test_global_normalization_divides_saved_raw_scaled_fields_and_audits(tmp_path):
    frame = master_frame()
    original = frame.copy(deep=True)
    directory, source, results = run(tmp_path, frame, global_field_normalization="normalized")
    pd.testing.assert_frame_equal(frame, original)
    assert results.normed_global_field.eq(True).all()
    for row in results.itertuples():
        expected = spearmanr(frame[row.x] / frame.magnE_mean_brain_mean, frame.cgi_change)
        assert row.rho == pytest.approx(expected.statistic)
    samples = pd.read_csv(directory / "samples.csv")
    np.testing.assert_allclose(samples["magnE_mean_scaled_lh.network_component"],
                               frame["magnE_mean_scaled_lh.network_component"] / frame.magnE_mean_brain_mean)
    assert json.loads((directory / "manifest.json").read_text())["settings"]["global_field_normalization"] == "normalized"
    assert pd.read_csv(source).normalization_method.eq("none").all()


@pytest.mark.parametrize("selection", [{"features": ["opaque name"]}, {"feature_prefixes": ["opaque"]}])
def test_normalized_opaque_features_keep_custom_family_and_grouping(tmp_path, selection):
    frame = pd.DataFrame({"sample_id": list("abcd"), "cgi_change": [1, 4, 2, 3],
                          "opaque name": [20., 3., 6., 4.], "magnE_mean_brain_mean": [10., 1., 2., 4.],
                          "field_name": "another_field", "age": [40, 50, 60, 70]})
    _, _, results = run(tmp_path, frame, global_field_normalization="normalized", group_columns=[], **selection)
    assert results.value_type.eq("custom").all()
    assert results.rho.iloc[0] == pytest.approx(spearmanr([2, 3, 3, 1], frame.cgi_change).statistic)


def test_normalization_dry_run_writes_nothing_and_validates_divisor(tmp_path):
    source = tmp_path / "master.csv"
    frame = master_frame()
    frame.to_csv(source, index=False)
    destination = tmp_path / "outputs"
    plan = run_master_correlations(source, output_dir=destination, dry_run=True,
                                   global_field_normalization="normalized")
    assert plan["configurations"][0]["normed_global_field"] is True
    assert not destination.exists()
    frame.loc[0, "magnE_mean_brain_mean"] = 0
    frame.to_csv(source, index=False)
    with pytest.raises(ValueError, match="real, finite and positive"):
        run_master_correlations(source, output_dir=destination, dry_run=True,
                                global_field_normalization="normalized", missing="per-feature")
    assert not destination.exists()


def test_as_is_preserves_incomplete_historical_normalization_without_inventing_flag():
    frame = pd.DataFrame({"sample_id": list("abc"), "cgi_change": [1, 3, 2],
                          "roi": [3, 2, 1], "normalization_method": "divide"})
    result = list(iter_master_correlations(frame, features=["roi"], skip_permutations=True))[0]
    assert result.configuration["normed_global_field"] is None
    assert result.results.rho.iloc[0] == pytest.approx(spearmanr(frame.roi, frame.cgi_change).statistic)


def test_prefix_selection_uses_opaque_names_and_excludes_other_columns(tmp_path):
    frame = pd.DataFrame({
        "sample_id": ["a", "b", "c", "d"], "cgi_change": [1, 1, 3, 2],
        "network_A": [2, 4, 4, 9], "network_B": [9, 7, 6, 2],
        "parcel_single": [1, 3, 2, 4], "age": [60, 61, 62, 63],
    })
    _, _, results = run(tmp_path, frame, feature_prefixes=["network_", "parcel_"])
    assert set(results["x"]) == {"network_A", "network_B", "parcel_single"}
    assert results["value_type"].eq("custom").all()


def test_atlas_level_normalization_and_configuration_are_not_silently_pooled(tmp_path):
    frame = pd.concat([
        master_frame(),
        master_frame(atlas="second_atlas"),
        master_frame(roi_level="another_level"),
        master_frame(normalization_method="divide", normalization_column="source_mean"),
        master_frame(step="step_9"),
    ], ignore_index=True)
    _, _, results = run(tmp_path, frame)
    assert len(results) == 20
    assert results["n"].eq(4).all()
    assert len(results[["atlas", "roi_level", "normalization_method", "step"]].drop_duplicates()) == 5


def test_roi_statistics_remain_separate_while_datasets_are_pooled(tmp_path):
    first = master_frame()
    second = master_frame(dataset_root="cohort_b")
    second["person_id"] = "other_" + second["person_id"]
    pooled_sources = pd.concat([first, second], ignore_index=True)
    master = pd.concat([
        pooled_sources.assign(roi_statistic="mean"),
        pooled_sources.assign(roi_statistic="trimmean_5"),
        pooled_sources.assign(roi_statistic="percentile_95"),
    ], ignore_index=True)
    # ROI statistics stay protected even when an explicit empty grouping is used.
    directory, _, results = run(tmp_path, master, group_columns=[])
    assert len(results) == 12
    assert results["n"].eq(8).all()
    assert results["dataset_root"].eq("all_datasets").all()
    assert results.groupby("roi_statistic")["group_id"].nunique().eq(1).all()
    assert results["group_id"].nunique() == 3
    assert set(results["roi_statistic"]) == {"mean", "trimmean_5", "percentile_95"}
    manifest = json.loads((directory / "manifest.json").read_text())
    assert set(manifest["roi_statistics"]) == set(results["roi_statistic"])
    assert "roi_statistic" in manifest["settings"]["group_columns"]
    assert pd.read_csv(directory / "samples.csv")["roi_statistic"].nunique() == 3


@pytest.mark.parametrize("bad", [None, "", " mean "])
def test_roi_statistic_descriptors_must_be_complete_before_writes(tmp_path, bad):
    frame = master_frame(roi_statistic="mean")
    frame.loc[0, "roi_statistic"] = bad
    source = tmp_path / "invalid_statistic.csv"
    frame.to_csv(source, index=False)
    destination = tmp_path / "invalid_statistic_output"
    with pytest.raises(ValueError, match="roi_statistic"):
        run_master_correlations(source, output_dir=destination, **NUMERICAL)
    assert not destination.exists()


def test_drop_missing_uses_one_shared_cohort_for_both_feature_families(tmp_path):
    frame = master_frame(6)
    frame.loc[4, "magnE_mean_lh.network_component"] = np.nan
    frame.loc[5, "magnE_mean_scaled_rh.different_component"] = np.nan
    directory, _, results = run(tmp_path, frame, missing="drop")
    assert results["n"].eq(4).all()
    dropped = pd.read_csv(directory / "dropped_samples.csv")
    assert set(dropped["person_id"]) == {"person-d", "person-e"}
    assert len(dropped) == 2
    samples = pd.read_csv(directory / "samples.csv")
    assert set(samples["person_id"]) == {"person-a", "person-b", "person-c"}
    for path in (directory / "audits").glob("*.npz"):
        with np.load(path, allow_pickle=False) as audit:
            assert audit["x_ranks"].shape[0] == 4


def test_per_feature_missing_uses_independent_pairs_and_scipy_oracle(tmp_path):
    frame = master_frame(6)
    frame.loc[5, "cgi_change"] = np.nan
    frame.loc[4, "magnE_mean_lh.network_component"] = np.nan
    frame.loc[3, "magnE_mean_rh.different_component"] = np.nan
    frame.loc[2, "magnE_mean_scaled_lh.network_component"] = np.nan
    directory, _, results = run(tmp_path, frame, missing="per-feature")
    assert len(results) == 4
    assert results.status.eq("ok").all()
    assert results.n_input.eq(6).all()
    samples = pd.read_csv(directory / "samples.csv", dtype={"series_num": str})
    dropped = pd.read_csv(directory / "dropped_samples.csv", dtype={"series_num": str})
    selected_predictors = set(results.x)
    assert {"person_id", "series_num", "cgi_change", "atlas", "dataset_root"}.issubset(samples.columns)
    indexed = frame.assign(series_num=frame.series_num.astype(str)).set_index(["person_id", "series_num"]).sort_index()
    for row in results.itertuples():
        complete = indexed.loc[indexed[[row.x, "cgi_change"]].notna().all(axis=1)]
        x, y = complete[row.x].to_numpy(), complete.cgi_change.to_numpy()
        expected = spearmanr(x, y)
        oracle = permutation_test(
            (y,), lambda permuted: spearmanr(x, permuted).statistic,
            permutation_type="pairings", vectorized=False, alternative="two-sided",
            n_resamples=NUMERICAL["n_permutations"], batch=NUMERICAL["batch_size"],
            rng=np.random.default_rng(NUMERICAL["seed"]),
        )
        assert row.n == len(complete)
        assert row.n_dropped == len(frame) - len(complete)
        assert row.rho == pytest.approx(expected.statistic)
        assert row.p_value == pytest.approx(expected.pvalue)
        assert row.p_permutation == pytest.approx(oracle.pvalue)
        with np.load(directory / row.permutation_audit_path, allow_pickle=False) as audit:
            feature_index = row.permutation_feature_index
            assert audit["feature_names"][feature_index] == row.x
            np.testing.assert_allclose(audit["null_distributions"][feature_index], oracle.null_distribution)
            centered_x = rankdata(x) - rankdata(x).mean()
            np.testing.assert_allclose(audit["x_ranks"][:, feature_index], centered_x / np.linalg.norm(centered_x))
            keys = json.loads(str(audit["sample_keys_json"]))
            assert [(key["person_id"], key["series_num"]) for key in keys] == complete.index.tolist()
            sample_metadata = json.loads(str(audit["sample_metadata_json"]))
            cohort_features = set(audit["feature_names"])
            assert selected_predictors.intersection(sample_metadata[0]) == cohort_features
            assert [record["cgi_change"] for record in sample_metadata] == complete.cgi_change.tolist()
            assert [record[row.x] for record in sample_metadata] == pytest.approx(complete[row.x].tolist())
        selected = samples.loc[samples.sample_cohort_id.eq(row.sample_cohort_id)]
        excluded = dropped.loc[dropped.sample_cohort_id.eq(row.sample_cohort_id)]
        assert list(zip(selected.person_id, selected.series_num)) == complete.index.tolist()
        assert len(excluded) == row.n_dropped
        assert selected.analysis_features.map(json.loads).map(lambda names: row.x in names).all()
        unrelated = list(selected_predictors - set(json.loads(selected.analysis_features.iloc[0])))
        assert selected[unrelated].isna().all().all()
    assert sorted(results.n.tolist()) == [4, 4, 4, 5]
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["settings"]["missing"] == "per-feature"
    assert manifest["n_groups"] == 1
    assert "finite-pair cohort" in manifest["permutation_scheme"]


def test_per_feature_retains_untestable_rows_and_serializes_empty_audits(tmp_path):
    frame = pd.DataFrame({
        "sample_id": list("abcdef"), "cgi_change": [1, 1, 1, 2, 3, 4],
        "valid": [6, 1, 3, 2, 5, 4], "allmissing": [np.nan] * 6,
        "constant": [2] * 6, "small": [1, 2, np.nan, np.nan, np.nan, np.nan],
        "constant_response": [1, 2, 3, np.nan, np.nan, np.nan],
    })
    features = [name for name in frame if name not in ("sample_id", "cgi_change")]
    directory, _, results = run(tmp_path, frame, features=features, missing="per-feature")
    by_feature = results.set_index("x")
    assert set(by_feature.index) == set(features)
    assert by_feature.loc["valid", "status"] == "ok"
    assert by_feature.reason.dropna().to_dict() == {
        "allmissing": "all_missing_predictor", "constant": "constant_predictor",
        "small": "insufficient_observations", "constant_response": "constant_outcome",
    }
    assert by_feature.n.to_dict() == {"valid": 6, "allmissing": 0, "constant": 6, "small": 2, "constant_response": 3}
    skipped = results.loc[results.status.eq("skipped")]
    assert skipped[["rho", "rho_abs", "r_squared", "p_value", "p_permutation", "permutation_statistic"]].isna().all().all()
    literal_results = pd.read_csv(directory / "spearman.csv", dtype=str, keep_default_na=False)
    assert literal_results.loc[literal_results.status.eq("skipped"), ["rho", "p_value", "p_permutation"]].eq("NaN").all().all()
    assert skipped.permutation_n_resamples_actual.eq(0).all()
    assert skipped.permutation_exact.isna().all()
    assert (results.n + results.n_dropped).eq(6).all()
    dropped = pd.read_csv(directory / "dropped_samples.csv")
    for row in skipped.itertuples():
        with np.load(directory / row.permutation_audit_path, allow_pickle=False) as audit:
            assert audit["null_distributions"].shape == (1, 0)
            assert audit["x_ranks"].shape == (row.n, 1)
            assert np.isnan(audit["x_ranks"]).all()
            metadata = json.loads(str(audit["audit_metadata_json"]))
            assert metadata["status"] == ["skipped"]
            assert metadata["reason"] == [row.reason]
        excluded = dropped.loc[dropped.sample_cohort_id.eq(row.sample_cohort_id)]
        assert len(excluded) == row.n_dropped
    assert len(pd.read_csv(directory / "feature_metadata.csv")) == len(features)


def test_per_feature_shared_masks_share_audit_and_keep_feature_indices(tmp_path):
    frame = master_frame(6)
    for feature in ("magnE_mean_lh.network_component", "magnE_mean_rh.different_component"):
        frame.loc[5, feature] = np.nan
    directory, _, results = run(tmp_path, frame, missing="per-feature")
    assert len(list((directory / "audits").glob("*.npz"))) == 2
    for family, rows in results.groupby("value_type"):
        assert rows.permutation_audit_path.nunique() == 1
        assert set(rows.permutation_feature_index) == {0, 1}
        with np.load(directory / rows.permutation_audit_path.iloc[0], allow_pickle=False) as audit:
            assert audit["x_ranks"].shape == (5 if family == "raw" else 6, 2)
    samples = pd.read_csv(directory / "samples.csv")
    assert len(samples) == 11
    assert samples.analysis_features.map(json.loads).map(len).eq(2).all()


def test_per_feature_all_missing_outcome_keeps_every_predictor(tmp_path):
    frame = master_frame().assign(cgi_change=np.nan)
    directory, _, results = run(tmp_path, frame, missing="per-feature")
    assert len(results) == 4
    assert results.reason.eq("all_missing_outcome").all()
    assert results.status.eq("skipped").all()
    assert results.n.eq(0).all()
    assert results.n_dropped.eq(4).all()
    assert pd.read_csv(directory / "samples.csv").empty
    assert len(pd.read_csv(directory / "dropped_samples.csv")) == 8


@pytest.mark.parametrize("bad", [np.inf, -np.inf, "invalid"])
@pytest.mark.parametrize("column", ["cgi_change", "magnE_mean_lh.network_component"])
def test_per_feature_rejects_infinite_and_malformed_data_before_writes(tmp_path, bad, column):
    frame = master_frame()
    frame[column] = frame[column].astype(object)
    frame.loc[0, column] = bad
    source = tmp_path / "invalid_pairs.csv"
    frame.to_csv(source, index=False)
    destination = tmp_path / "invalid_pairs_output"
    with pytest.raises(ValueError, match="infinite|numeric"):
        run_master_correlations(source, missing="per-feature", output_dir=destination, **NUMERICAL)
    assert not destination.exists()


def test_cli_per_feature_missing_preserves_all_nan_predictor(tmp_path):
    frame = master_frame()
    frame["magnE_mean_lh.network_component"] = np.nan
    source = tmp_path / "with_missing.csv"
    frame.to_csv(source, index=False)
    output = tmp_path / "pairwise_output"
    environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    completed = subprocess.run(
        [sys.executable, "-B", str(RUNNER), "--master-path", str(source), "--missing", "per-feature",
         "--skip-permutations", "--output-dir", str(output)],
        cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=60,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    results = pd.read_csv(output / "spearman.csv")
    assert len(results) == 4
    assert results.loc[results.x.eq("magnE_mean_lh.network_component"), "reason"].iloc[0] == "all_missing_predictor"


@pytest.mark.parametrize("problem", ["missing", "constant_feature", "constant_outcome", "too_small"])
def test_invalid_group_fails_before_creating_output(tmp_path, problem):
    frame = master_frame()
    if problem == "missing":
        frame.loc[0, "magnE_mean_lh.network_component"] = np.nan
    elif problem == "constant_feature":
        frame["magnE_mean_lh.network_component"] = 1
    elif problem == "constant_outcome":
        frame["cgi_change"] = 1
    else:
        frame = frame.head(2)
    source = tmp_path / "invalid.csv"
    frame.to_csv(source, index=False)
    destination = tmp_path / "invalid_output"
    with pytest.raises((ValueError, KeyError)):
        run_master_correlations(source, output_dir=destination, **NUMERICAL)
    assert not destination.exists()


def test_dataset_pooling_requires_unique_observations_and_keeps_source_keys(tmp_path):
    first = master_frame()
    second = master_frame(dataset_root="cohort_b")
    source = tmp_path / "overlap.csv"
    pd.concat([first, second], ignore_index=True).to_csv(source, index=False)
    with pytest.raises(ValueError, match="[Dd]uplicate|overlap|[Uu]nique"):
        run_master_correlations(source, all_datasets=True,
                                output_dir=tmp_path / "invalid_pool", **NUMERICAL)
    assert not (tmp_path / "invalid_pool").exists()
    second["person_id"] = "other_" + second["person_id"]
    _, _, results = run(tmp_path, pd.concat([first, second], ignore_index=True),
                        name="valid_pool", all_datasets=True)
    assert len(results) == 4
    assert results["n"].eq(8).all()


@pytest.mark.parametrize("atlas,roi_level", [
    ("mni_yeo2011", "parcel"), ("hcp", "parcel"), ("hcp", "cortex"),
])
def test_default_pools_datasets_and_computes_inference_on_combined_samples(tmp_path, atlas, roi_level):
    cohorts = []
    for dataset, count, offset in (("original", 16, 0), ("synthsr", 19, 16)):
        frame = master_frame(atlas=atlas, roi_level=roi_level).iloc[[0] * count].reset_index(drop=True)
        frame["person_id"] = [f"{dataset}_{number:02d}" for number in range(count)]
        frame["dataset_root"] = dataset
        values = np.arange(count) + offset
        frame["cgi_change"] = values % 7
        frame["magnE_mean_lh.network_component"] = values + 1
        frame["magnE_mean_rh.different_component"] = (values * 3) % 11
        frame["magnE_mean_scaled_lh.network_component"] = (values + 1) * (values % 3 + 1)
        frame["magnE_mean_scaled_rh.different_component"] = ((values * 3) % 11) * (values % 3 + 1)
        cohorts.append(frame)
    combined = pd.concat(cohorts, ignore_index=True)
    directory, _, results = run(tmp_path, combined)

    assert len(results) == 4
    assert results["n"].eq(35).all()
    assert results["dataset_root"].eq("all_datasets").all()
    assert results["group_id"].nunique() == 1
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["settings"]["all_datasets"] is True
    samples = pd.read_csv(directory / "samples.csv")
    assert samples["dataset_root"].value_counts().to_dict() == {"synthsr": 19, "original": 16}

    indexed = combined.assign(series_num=combined["series_num"].astype(str)).set_index(
        ["person_id", "series_num"],
    )
    feature = "magnE_mean_lh.network_component"
    expected = correlate_predictors(indexed[[feature]], indexed["cgi_change"], **NUMERICAL)
    actual = results.loc[results["x"].eq(feature)].iloc[0]
    assert actual["rho"] == pytest.approx(expected.results["rho"].iloc[0])
    assert actual["p_permutation"] == pytest.approx(expected.results["p_permutation"].iloc[0])


def test_explicit_separate_datasets_keeps_independent_results(tmp_path):
    first = master_frame()
    second = master_frame(dataset_root="cohort_b")
    second["person_id"] = "other_" + second["person_id"]
    _, _, results = run(tmp_path, pd.concat([first, second], ignore_index=True), all_datasets=False)
    assert len(results) == 8
    assert results["n"].eq(4).all()
    assert set(results["dataset_root"]) == {"cohort_a", "cohort_b"}


def test_in_memory_iterator_pools_by_default_and_rejects_overlapping_samples():
    first = master_frame()
    second = master_frame(dataset_root="cohort_b")
    with pytest.raises(ValueError, match="[Dd]uplicate|overlap|[Uu]nique"):
        list(iter_master_correlations(pd.concat([first, second], ignore_index=True), **NUMERICAL))
    second["person_id"] = "other_" + second["person_id"]
    results = list(iter_master_correlations(pd.concat([first, second], ignore_index=True), **NUMERICAL))
    assert len(results) == 2
    assert all(result.results["n"].eq(8).all() for result in results)
    assert all(result.configuration["dataset_root"] == "all_datasets" for result in results)


@pytest.mark.parametrize("arguments,expected_n,expected_groups", [
    ([], 8, 1), (["--all-datasets"], 8, 1), (["--separate-datasets"], 4, 2),
])
def test_cli_dataset_pooling_defaults_and_override(tmp_path, arguments, expected_n, expected_groups):
    first = master_frame()
    second = master_frame(dataset_root="cohort_b")
    second["person_id"] = "other_" + second["person_id"]
    source = tmp_path / "master.csv"
    pd.concat([first, second], ignore_index=True).to_csv(source, index=False)
    output = tmp_path / "results"
    environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "OPENBLAS_NUM_THREADS": "1",
                   "OMP_NUM_THREADS": "1"}
    completed = subprocess.run(
        [sys.executable, "-B", str(RUNNER), "--master-path", str(source),
         "--n-permutations", "7", "--output-dir", str(output), *arguments],
        cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=60,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    results = pd.read_csv(output / "spearman.csv")
    assert results["n"].eq(expected_n).all()
    assert results["group_id"].nunique() == expected_groups
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["settings"]["all_datasets"] is ("--separate-datasets" not in arguments)


def test_inconsistent_outcomes_across_configurations_are_rejected(tmp_path):
    first = master_frame()
    second = master_frame(step="step_9")
    second.loc[0, "cgi_change"] = 99
    source = tmp_path / "inconsistent.csv"
    pd.concat([first, second], ignore_index=True).to_csv(source, index=False)
    with pytest.raises(ValueError, match="[Ii]nconsistent|outcome"):
        run_master_correlations(source, output_dir=tmp_path / "inconsistent_output", **NUMERICAL)


def test_optional_feature_lookup_is_generic_and_duplicate_keys_are_rejected(tmp_path):
    labels = pd.DataFrame({
        "x": ["magnE_mean_lh.network_component", "magnE_mean_rh.different_component"],
        "display_name": ["Any atlas label", "Another label"],
        "custom_annotation": ["group one", "group two"],
    })
    lookup = tmp_path / "labels.csv"
    labels.to_csv(lookup, index=False)
    directory, _, results = run(tmp_path, feature_metadata_path=lookup)
    saved_labels = pd.read_csv(directory / "feature_metadata.csv")
    assert set(saved_labels["display_name"]) == set(labels["display_name"])
    assert set(saved_labels["x"]) == set(results["x"])
    duplicate_lookup = tmp_path / "duplicate_labels.csv"
    pd.concat([labels, labels.iloc[[0]]], ignore_index=True).to_csv(duplicate_lookup, index=False)
    source = tmp_path / "duplicate_master.csv"
    master_frame().to_csv(source, index=False)
    with pytest.raises(ValueError, match="[Dd]uplicate|[Uu]nique"):
        run_master_correlations(source, feature_metadata_path=duplicate_lookup,
                                output_dir=tmp_path / "duplicate_output", **NUMERICAL)


def test_partial_optional_lookup_does_not_drop_unannotated_roi_features(tmp_path):
    labels = pd.DataFrame({
        "x": ["magnE_mean_lh.network_component"], "display_name": ["One annotated region"],
    })
    lookup = tmp_path / "partial_labels.csv"
    labels.to_csv(lookup, index=False)
    _, _, results = run(tmp_path, feature_metadata_path=lookup)
    assert len(results) == 4
    assert set(results["x"]) == {
        "magnE_mean_lh.network_component", "magnE_mean_rh.different_component",
        "magnE_mean_scaled_lh.network_component", "magnE_mean_scaled_rh.different_component",
    }


@pytest.mark.parametrize("column,selection", [
    ("value_type", "group_columns"), ("group_id", "sample_columns"),
    ("missing_columns", "sample_columns"),
])
def test_reserved_group_or_sample_audit_names_fail_before_output(tmp_path, column, selection):
    frame = master_frame()
    frame[column] = "one_group" if selection == "group_columns" else ["a", "b", "c", "d"]
    source = tmp_path / "reserved.csv"
    frame.to_csv(source, index=False)
    destination = tmp_path / "reserved_output"
    with pytest.raises(ValueError):
        run_master_correlations(source, output_dir=destination, **{selection: [column]}, **NUMERICAL)
    assert not destination.exists()


def test_explicit_metadata_directory_is_rejected_before_output(tmp_path):
    source = tmp_path / "source.csv"
    master_frame().to_csv(source, index=False)
    metadata = tmp_path / "not a metadata file"
    metadata.mkdir()
    destination = tmp_path / "metadata_error_output"
    with pytest.raises((ValueError, OSError)):
        run_master_correlations(source, feature_metadata_path=metadata,
                                output_dir=destination, **NUMERICAL)
    assert not destination.exists()


def test_seeded_inference_is_stable_under_row_reordering_and_runs_never_overwrite(tmp_path):
    frame = master_frame()
    first, source, first_results = run(tmp_path, frame, name="original", n_permutations=7)
    _, _, second_results = run(tmp_path, frame.iloc[[2, 0, 3, 1]], name="reordered", n_permutations=7)
    columns = ["x", "rho", "p_value", "p_permutation", "permutation_n_resamples_actual"]
    pd.testing.assert_frame_equal(first_results[columns], second_results[columns])
    original_bytes = (first / "spearman.csv").read_bytes()
    with pytest.raises((FileExistsError, ValueError)):
        run_master_correlations(source, output_dir=first, **NUMERICAL)
    assert (first / "spearman.csv").read_bytes() == original_bytes


def test_csv_sample_ids_preserve_leading_zero_distinctions(tmp_path):
    frame = pd.DataFrame({
        "record_id": ["1", "01", "001", "2"], "response": [1, 1, 3, 2],
        "feature": [2, 4, 4, 9],
    })
    directory, _, results = run(tmp_path, frame, outcome="response", features=["feature"],
                                 sample_columns=["record_id"])
    assert results["n"].eq(4).all()
    samples = pd.read_csv(directory / "samples.csv", dtype=str)
    assert set(samples["record_id"]) == {"1", "01", "001", "2"}


def test_csv_nan_markers_preserve_literal_na_sample_ids(tmp_path):
    frame = pd.DataFrame({
        "record_id": ["NA", "N/A", "01", "001", "other"],
        "response": [1, 3, 2, 4, 5], "predictor": ["NaN", "nan", 3, 2, 1],
    })
    directory, _, results = run(tmp_path, frame, outcome="response", features=["predictor"],
                                 sample_columns=["record_id"], missing="per-feature")
    assert results.n.iloc[0] == 3
    dropped = pd.read_csv(directory / "dropped_samples.csv", keep_default_na=False, dtype=str)
    assert set(dropped.record_id) == {"NA", "N/A"}
    assert dropped.missing_columns.map(json.loads).tolist() == [["predictor"], ["predictor"]]
    assert set(pd.read_csv(directory / "samples.csv", keep_default_na=False, dtype=str).record_id) == {"01", "001", "other"}


def test_ordinary_only_runs_keep_rank_audits_with_empty_permutation_nulls(tmp_path):
    directory, _, results = run(tmp_path, skip_permutations=True)
    assert results["rho"].notna().all()
    assert results["p_value"].notna().all()
    assert results["p_permutation"].isna().all()
    assert results["permutation_enabled"].eq(False).all()
    assert results["permutation_n_resamples_actual"].eq(0).all()
    for path in (directory / "audits").glob("*.npz"):
        with np.load(path, allow_pickle=False) as audit:
            assert audit["null_distributions"].shape == (2, 0)
            assert audit["x_ranks"].shape == (4, 2)


def test_cli_runs_from_another_directory_without_an_atlas_lookup(tmp_path):
    source = tmp_path / "master with spaces.csv"
    master_frame().to_csv(source, index=False)
    output = tmp_path / "generic output"
    environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "OPENBLAS_NUM_THREADS": "1",
                   "OMP_NUM_THREADS": "1", "MPLBACKEND": "Agg"}
    completed = subprocess.run(
        [sys.executable, "-B", str(RUNNER), "--master-path", str(source),
         "--n-permutations", "7", "--batch-size", "3", "--output-dir", str(output)],
        cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=60,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    results = pd.read_csv(output / "spearman.csv")
    assert results["permutation_n_resamples_actual"].eq(7).all()
    assert json.loads((output / "manifest.json").read_text())["status"] == "complete"
