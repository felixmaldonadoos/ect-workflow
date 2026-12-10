"""Synthetic contracts for configuration-isolated HCP outcome correlations."""

from itertools import product
from hashlib import sha256
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.stats import rankdata, spearmanr

from networks import mni_yeo2011_correlations_perm as yeo
from simnibs_parcel_analysis import hcp_correlations
from simnibs_parcel_analysis.correlations import CorrelationResult, correlate_predictors
from simnibs_parcel_analysis.hcp_correlations import (
    iter_hcp_correlations,
    run_hcp_correlations,
)


CONFIG = {
    "asf": "asf_5",
    "dataset_root": "original",
    "model_type_dir": "skin_single",
    "step": "step_0",
    "threshold": 80,
    "field_name": "magnE_mean",
}
OPTIONS = {"n_permutations": 7, "seed": 42, "batch_size": 3}
PARCELS = ("lh.V1", "rh.V1", "lh.V1_extra")


@pytest.fixture(autouse=True)
def synthetic_hcp_region_labels(tmp_path, monkeypatch):
    """Keep synthetic parcel tests independent of the real atlas labels CSV."""
    path = tmp_path / "synthetic HCP region labels.csv"
    regions = ["V1", "V1_extra", *[f"parcel{number}" for number in range(180)]]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["region", "LR", "regionLongName"])
        writer.writeheader()
        for region in regions:
            for hemisphere in ("L", "R"):
                writer.writerow({"region": region, "LR": hemisphere,
                                 "regionLongName": f"Synthetic {hemisphere}:{region}"})
    monkeypatch.setenv("HCP_REGION_LABELS_PATH", str(path))
    return path


@pytest.fixture
def cortex_region_labels(tmp_path):
    """A complete 22-group-per-side lookup, including multilobe and ID15 cases."""
    path = tmp_path / "synthetic cortex labels.csv"
    fields = ["region", "LR", "regionLongName", "cortex", "Cortex_ID", "Lobe"]
    rows = []
    for side in ("L", "R"):
        for cortex_id in range(1, 23):
            name = ("Primary_Visual" if cortex_id == 1 else
                    "Temporo-Parieto-Occipital_Junction" if cortex_id == 15 else
                    f"Synthetic_Cortex_{cortex_id}")
            row = {"region": f"member_{cortex_id}", "LR": side,
                   "regionLongName": f"Member {cortex_id} {side}", "cortex": name,
                   "Cortex_ID": str(cortex_id),
                   "Lobe": "Occipital" if cortex_id == 2 else "Synthetic lobe"}
            rows.append(row)
            if cortex_id == 2:
                rows.append({**row, "region": "member_2_extra", "Lobe": "Parietal"})
            if cortex_id == 15 and side == "L":
                rows.append({**row, "region": "member_15_alias",
                             "cortex": "Temporo-Parieto_Occipital_Junction"})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def master_fixture(field_name="magnE_mean", **configuration):
    """Four series, including two people-series sharing a recorded mesh path."""
    config = {**CONFIG, **configuration, "field_name": field_name}
    records = []
    for index, (person, series, outcome, left, right, extra, scale) in enumerate([
        ("person-a", 1, 1, 2, 8, 5, 100),
        ("person-a", 2, 1, 4, 5, 2, 1),
        ("person-b", 1, 3, 4, 3, 1, 10),
        ("person-c", 1, 2, 9, 1, 8, 2),
    ]):
        # Pre-existing scaled values deliberately have different ranks from
        # raw*ef_sf. This detects accidentally applying stimulation scaling again.
        records.append({
            **config,
            "person_id": person,
            "series_num": series,
            "cgi_change": outcome,
            "ef_sf": scale,
            "needs_review": index == 3,
            "full_file_path": "/synthetic/shared.msh",
            "query_m2m_dir": "/synthetic/m2m_full-modeled-scan-001",
            "modeled_subjid": f"{person}-001",
            f"{field_name}_lh.V1": left,
            f"{field_name}_rh.V1": right,
            f"{field_name}_lh.V1_extra": extra,
            f"{field_name}_scaled_lh.V1": [4, 1, 9, 2][index],
            f"{field_name}_scaled_rh.V1": [5, 3, 7, 1][index],
            f"{field_name}_scaled_lh.V1_extra": [2, 3, 1, 9][index],
            f"{field_name}_lh.???": "excluded nonnumeric",
            f"{field_name}_rh.???": np.inf,
            f"{field_name}_scaled_lh.???": np.nan,
            f"{field_name}_scaled_rh.???": "excluded nonnumeric",
        })
    return pd.DataFrame(records)


def disjoint_dataset_master_fixture(field_name="magnE_mean", **configuration):
    original = master_fixture(field_name=field_name, **configuration)
    synthsr = master_fixture(field_name=field_name, **{**configuration, "dataset_root": "synthsr"})
    synthsr["person_id"] = "synth-" + synthsr["person_id"]
    synthsr["modeled_subjid"] = "synth-" + synthsr["modeled_subjid"]
    synthsr["cgi_change"] += 3
    for parcel in PARCELS:
        synthsr[f"{field_name}_{parcel}"] += 11
        synthsr[f"{field_name}_scaled_{parcel}"] += 17
    return pd.concat([original, synthsr], ignore_index=True)


def cortex_master_fixture(field_name="magnE_mean", *, disjoint=False, **configuration):
    builder = disjoint_dataset_master_fixture if disjoint else master_fixture
    table = builder(field_name=field_name, **configuration)
    parcel_columns = [column for column in table if column.startswith((
        f"{field_name}_lh.", f"{field_name}_rh.",
        f"{field_name}_scaled_lh.", f"{field_name}_scaled_rh.",
    ))]
    values = {}
    for hemisphere in ("lh", "rh"):
        for cortex_id in range(1, 23):
            for family in ("", "scaled_"):
                values[f"{field_name}_{family}{hemisphere}.cortex_{cortex_id}"] = (
                    table[f"{field_name}_{family}{hemisphere}.V1"] + cortex_id
                )
    return pd.concat([table.drop(columns=parcel_columns).assign(roi_level="cortex"),
                      pd.DataFrame(values, index=table.index)], axis=1)


def collect(master, **options):
    return list(iter_hcp_correlations(master, **{**OPTIONS, **options}))


def normalized_ranks(values):
    ranks = rankdata(values, method="average")
    ranks -= ranks.mean()
    return ranks / np.linalg.norm(ranks)


def test_every_configuration_dimension_is_filtered_before_key_validation():
    frames = [master_fixture()]
    changes = {
        "asf": "asf_7",
        "dataset_root": "synthsr",
        "model_type_dir": "skin_double",
        "step": "step_12",
        "threshold": 97,
    }
    frames.extend(master_fixture(**{key: value}) for key, value in changes.items())
    master = pd.concat(frames, ignore_index=True)
    outputs = collect(master)
    assert len(outputs) == 12
    for output in outputs:
        assert set(output.configuration) == {*CONFIG, "roi_statistic"}
        assert output.configuration["roi_statistic"] == "mean"
        assert output.results["n"].eq(4).all()
        assert output.results["n_series"].eq(4).all()
        assert output.results["n_people"].eq(3).all()
        assert output.audit.sample_keys.is_unique
        assert len(output.audit.sample_keys) == 4
        for key, value in output.configuration.items():
            assert output.results[key].eq(value).all()
    assert sum(len(output.results) for output in outputs) == 36


def test_full_observed_configuration_product_is_not_pooled_or_hard_coded():
    master = pd.concat([
        master_fixture(dataset_root=dataset, model_type_dir=model, step=step,
                       threshold=threshold)
        for dataset, model, step, threshold in product(
            ("original", "synthsr"), ("skin_single", "skin_double"),
            ("step_0", "step_9"), (80, 90, 95)
        )
    ], ignore_index=True)
    outputs = collect(master)
    assert len(outputs) == 48
    assert sum(len(output.results) for output in outputs) == 24 * 3 * 2
    assert all(output.results["n_series"].eq(4).all() for output in outputs)


def test_360_parcels_and_24_configurations_produce_exact_hypothesis_counts(monkeypatch):
    """Exercise full atlas selection and grouping without 17,280 numerical tests."""
    fixture = master_fixture()
    fixture = fixture.drop(columns=[f"magnE_mean_{family}{parcel}"
                                    for family in ("", "scaled_") for parcel in PARCELS])
    parcels = [f"{hemi}.parcel{number}" for hemi in ("lh", "rh") for number in range(180)]
    features = pd.DataFrame({f"magnE_mean_{family}{parcel}": [1, 2, 3, 4]
                             for family in ("", "scaled_") for parcel in parcels})
    fixture = pd.concat([fixture, features], axis=1)
    master = pd.concat([
        fixture.assign(dataset_root=dataset, model_type_dir=model, step=step, threshold=threshold)
        for dataset, model, step, threshold in product(
            ("original", "synthsr"), ("skin_single", "skin_double"),
            ("step_0", "step_9"), (80, 90, 95)
        )
    ], ignore_index=True)
    calls = []

    def capture_core(predictors, outcome, **options):
        calls.append((predictors.shape, outcome.index.copy()))
        result = pd.DataFrame({
            "x": predictors.columns, "y": outcome.name, "n": len(outcome),
            "rho": 0.0, "p_value": 1.0, "p_permutation": 1.0,
        })
        return CorrelationResult(result, np.zeros((len(result), 1)),
                                 np.zeros(predictors.shape), np.zeros(len(outcome)), predictors.index)

    monkeypatch.setattr(hcp_correlations, "correlate_predictors", capture_core)
    outputs = collect(master)
    assert len(calls) == 48
    assert all(shape == (4, 360) and keys.is_unique for shape, keys in calls)
    assert {family: sum(len(output.results) for output in outputs if output.value_type == family)
            for family in ("raw", "scaled")} == {"raw": 8640, "scaled": 8640}
    assert sum(len(output.results) for output in outputs) == 17280


def test_default_dataset_mode_keeps_disjoint_cohorts_separate():
    outputs = collect(disjoint_dataset_master_fixture())

    assert len(outputs) == 4
    assert {output.configuration["dataset_root"] for output in outputs} == {"original", "synthsr"}
    for output in outputs:
        root = output.configuration["dataset_root"]
        assert output.results["dataset_mode"].eq("separate").all()
        assert output.results["n_series"].eq(4).all()
        assert output.results["n_people"].eq(3).all()
        assert all(json.loads(value) == [root] for value in output.results["source_dataset_roots"])
        assert all(json.loads(value) == {root: {"n_series": 4, "n_people": 3}}
                   for value in output.results["source_dataset_counts"])


@pytest.mark.parametrize("field_name", ["magnE_mean", "magnJ"])
def test_all_datasets_matches_explicit_concatenation_with_shared_permutations(field_name):
    selected = disjoint_dataset_master_fixture(field_name=field_name)
    other_field = disjoint_dataset_master_fixture(field_name="unselected_field")
    other_field["unselected_field_lh.V1"] = np.nan
    master = pd.concat([selected, other_field], ignore_index=True)

    outputs = collect(master, field_name=field_name, all_datasets=True)
    shuffled = collect(master.iloc[::-1], field_name=field_name, all_datasets=True)

    assert len(outputs) == len(shuffled) == 2
    source_counts = {root: {"n_series": 4, "n_people": 3} for root in ("original", "synthsr")}
    indexed = selected.set_index(["person_id", "series_num"])
    for output, reordered in zip(outputs, shuffled):
        assert output.configuration["dataset_root"] == "all_datasets"
        assert output.results["dataset_mode"].eq("pooled").all()
        assert output.results["n_series"].eq(8).all()
        assert output.results["n_people"].eq(6).all()
        assert all(json.loads(value) == ["original", "synthsr"]
                   for value in output.results["source_dataset_roots"])
        assert all(json.loads(value) == source_counts
                   for value in output.results["source_dataset_counts"])
        features = output.audit.results["x"].tolist()
        family_prefix = f"{field_name}_" + ("scaled_" if output.value_type == "scaled" else "")
        assert set(features) == {family_prefix + parcel for parcel in PARCELS}
        reference = correlate_predictors(indexed[features], indexed["cgi_change"], **OPTIONS)
        columns = ["x", "y", "n", "rho", "p_value", "permutation_statistic", "p_permutation"]
        pd.testing.assert_frame_equal(output.results[columns], reference.results[columns])
        pd.testing.assert_index_equal(output.audit.sample_keys, reference.sample_keys)
        pd.testing.assert_frame_equal(output.results, reordered.results)
        for name in ("null_distributions", "x_ranks", "y_ranks"):
            np.testing.assert_array_equal(getattr(output.audit, name), getattr(reference, name))
            np.testing.assert_array_equal(getattr(output.audit, name), getattr(reordered.audit, name))
        assert output.audit.null_distributions.shape == (3, 7)
        assert output.audit.x_ranks.shape == (8, 3)


def test_all_datasets_allows_one_person_with_distinct_series_and_counts_people_once():
    master = disjoint_dataset_master_fixture()
    master.loc[4, ["person_id", "series_num"]] = ["person-a", 3]
    master.loc[5, ["person_id", "series_num"]] = ["person-a", 4]

    outputs = collect(master, all_datasets=True)

    assert len(outputs) == 2
    for output in outputs:
        assert output.results["n_series"].eq(8).all()
        assert output.results["n_people"].eq(5).all()
        assert ("person-a", 1) in output.audit.sample_keys
        assert ("person-a", 2) in output.audit.sample_keys
        assert ("person-a", 3) in output.audit.sample_keys
        assert ("person-a", 4) in output.audit.sample_keys


def test_all_datasets_keeps_different_asf_configurations_separate():
    master = pd.concat([disjoint_dataset_master_fixture(asf="asf_5"),
                        disjoint_dataset_master_fixture(asf="asf_7")], ignore_index=True)

    outputs = collect(master, all_datasets=True)

    assert len(outputs) == 4
    assert {output.configuration["asf"] for output in outputs} == {"asf_5", "asf_7"}
    assert all(output.results["n_series"].eq(8).all() for output in outputs)


def test_all_datasets_rejects_cross_dataset_series_overlap_before_output(tmp_path):
    table = disjoint_dataset_master_fixture()
    table.loc[4, ["person_id", "series_num", "cgi_change"]] = ["person-a", 1, 1]
    master = tmp_path / "overlapping master.csv"
    table.to_csv(master, index=False)
    output = tmp_path / "pooled run"

    with pytest.raises(ValueError, match="[Oo]verlap|[Dd]uplicate|multiple datasets"):
        run_hcp_correlations(master, all_datasets=True, output_dir=output, **OPTIONS)

    assert not output.exists()


def test_all_datasets_rejects_series_overlap_even_across_different_configurations(tmp_path):
    original = master_fixture(threshold=80)
    synthsr = master_fixture(dataset_root="synthsr", threshold=95)
    master = tmp_path / "globally overlapping master.csv"
    pd.concat([original, synthsr], ignore_index=True).to_csv(master, index=False)
    output = tmp_path / "invalid pooled run"

    with pytest.raises(ValueError, match="[Oo]verlap|[Dd]uplicate|multiple datasets"):
        run_hcp_correlations(master, all_datasets=True, output_dir=output, **OPTIONS)

    assert not output.exists()


def test_all_datasets_requires_every_source_dataset_for_each_observed_configuration(tmp_path):
    table = pd.concat([disjoint_dataset_master_fixture(threshold=80),
                       disjoint_dataset_master_fixture(threshold=95)], ignore_index=True)
    table = table.loc[~(table["dataset_root"].eq("synthsr") & table["threshold"].eq(95))]
    master = tmp_path / "incomplete master.csv"
    table.to_csv(master, index=False)
    output = tmp_path / "incomplete pooled run"

    with pytest.raises(ValueError, match="configuration|coverage|dataset"):
        run_hcp_correlations(master, all_datasets=True, output_dir=output, **OPTIONS)

    assert not output.exists()


@pytest.mark.parametrize("invalid_mode", ["true", 1, None])
def test_all_datasets_requires_a_boolean_before_creating_output(tmp_path, invalid_mode):
    master = tmp_path / "master.csv"
    disjoint_dataset_master_fixture().to_csv(master, index=False)
    output = tmp_path / "invalid mode"

    with pytest.raises((TypeError, ValueError), match="all_datasets|bool"):
        run_hcp_correlations(master, all_datasets=invalid_mode, output_dir=output, **OPTIONS)

    assert not output.exists()


@pytest.mark.parametrize("roi_level,n_features,expected_per_family", [
    ("parcel", 360, 4320), ("cortex", 44, 528),
])
def test_pooled_current_cohort_shape_and_level_hypothesis_counts(monkeypatch, cortex_region_labels,
                                                               roi_level, n_features,
                                                               expected_per_family):
    """Validate full grouping/counts with a numerical stub, not a full analysis."""
    records = []
    for root, n_series, n_people in (("original", 16, 11), ("synthsr", 19, 15)):
        for series_index in range(n_series):
            records.append({
                **CONFIG, "dataset_root": root,
                "person_id": f"{root}-person-{series_index % n_people:02d}",
                "series_num": 1 + series_index // n_people,
                "cgi_change": 1 + series_index % 5,
            })
    base = pd.DataFrame(records).assign(roi_level=roi_level)
    parcels = ([f"{hemi}.parcel{number}" for hemi in ("lh", "rh") for number in range(180)]
               if roi_level == "parcel" else
               [f"{hemi}.cortex_{number}" for hemi in ("lh", "rh") for number in range(1, 23)])
    values = pd.DataFrame({f"magnE_mean_{family}{parcel}": np.arange(35) + 1
                           for family in ("", "scaled_") for parcel in parcels})
    base = pd.concat([base, values], axis=1)
    master = pd.concat([
        base.assign(model_type_dir=model, step=step, threshold=threshold)
        for model, step, threshold in product(("skin_single", "skin_double"),
                                              ("step_0", "step_9"), (80, 90, 95))
    ], ignore_index=True)
    calls = []

    def capture_core(predictors, outcome, **options):
        calls.append((predictors.shape, outcome.index.copy()))
        result = pd.DataFrame({
            "x": predictors.columns, "y": outcome.name, "n": len(outcome),
            "rho": 0.0, "r_squared": 0.0, "p_value": 1.0, "p_permutation": 1.0,
        })
        return CorrelationResult(result, np.zeros((len(result), 1)),
                                 np.zeros(predictors.shape), np.zeros(len(outcome)), predictors.index)

    monkeypatch.setattr(hcp_correlations, "correlate_predictors", capture_core)

    outputs = collect(master, all_datasets=True,
                      region_labels_path=cortex_region_labels if roi_level == "cortex" else None)

    assert len(master) == 420
    assert len(outputs) == len(calls) == 24
    assert all(shape == (35, n_features) and keys.is_unique for shape, keys in calls)
    assert all(output.results["n_series"].eq(35).all() for output in outputs)
    assert all(output.results["n_people"].eq(26).all() for output in outputs)
    assert len({tuple(output.configuration.values()) for output in outputs}) == 12
    assert {family: sum(len(output.results) for output in outputs if output.value_type == family)
            for family in ("raw", "scaled")} == {"raw": expected_per_family, "scaled": expected_per_family}
    assert sum(len(output.results) for output in outputs) == 2 * expected_per_family


@pytest.mark.parametrize("all_datasets,n_series,n_people,n_outputs", [
    (False, 4, 3, 4), (True, 8, 6, 2),
])
def test_cortex_correlations_keep_all_44_groups_and_match_shared_statistics(
    cortex_region_labels, all_datasets, n_series, n_people, n_outputs,
):
    master = cortex_master_fixture(disjoint=True)

    outputs = collect(master, all_datasets=all_datasets, region_labels_path=cortex_region_labels)

    assert len(outputs) == n_outputs
    for output in outputs:
        assert len(output.results) == 44
        assert output.results["roi_level"].eq("cortex").all()
        assert output.results["n_series"].eq(n_series).all()
        assert output.results["n_people"].eq(n_people).all()
        root = output.configuration["dataset_root"]
        subset = master if all_datasets else master.loc[master["dataset_root"].eq(root)]
        indexed = subset.set_index(["person_id", "series_num"])
        features = output.results["x"].tolist()
        reference = correlate_predictors(indexed[features], indexed["cgi_change"], **OPTIONS)
        columns = ["x", "n", "rho", "p_value", "permutation_statistic", "p_permutation"]
        pd.testing.assert_frame_equal(output.results[columns], reference.results[columns])
        np.testing.assert_array_equal(output.audit.null_distributions, reference.null_distributions)
        np.testing.assert_array_equal(output.audit.x_ranks, reference.x_ranks)
        first = output.results.set_index("roi_org").loc["lh.cortex_1"]
        assert first["roi_name"] == "Primary_Visual_L"
        assert str(first["Cortex_ID"]) == "1"
        multilobe = output.results.set_index("roi_org").loc["lh.cortex_2"]
        assert multilobe["Lobe"] == ""
        assert json.loads(multilobe["member_lobes"]) == ["Occipital", "Parietal"]
        assert json.loads(multilobe["member_regions"]) == ["lh.member_2", "lh.member_2_extra"]
        alias = output.results.set_index("roi_org").loc["lh.cortex_15"]
        assert alias["roi_name"] == "Temporo-Parieto-Occipital_Junction_L"
        assert set(json.loads(alias["source_cortex_names"])) == {
            "Temporo-Parieto-Occipital_Junction", "Temporo-Parieto_Occipital_Junction",
        }


@pytest.mark.parametrize("problem", ["mixed_rows", "missing_level", "parcel_columns",
                                    "wrong_declared_level", "unselected_scaled_parcel"])
def test_cortex_level_or_identifier_mismatches_fail_before_output(tmp_path, cortex_region_labels, problem):
    master = cortex_master_fixture()
    values = "both"
    if problem == "mixed_rows":
        master.loc[0, "roi_level"] = "parcel"
    elif problem == "missing_level":
        master = master.drop(columns="roi_level")
    elif problem == "parcel_columns":
        master["magnE_mean_lh.V1"] = [1, 2, 3, 4]
        master["magnE_mean_scaled_lh.V1"] = [4, 3, 2, 1]
    elif problem == "unselected_scaled_parcel":
        master["magnE_mean_scaled_lh.V1"] = [4, 3, 2, 1]
        values = "raw"
    else:
        master["roi_level"] = "parcel"
    path = tmp_path / "mixed master.csv"
    master.to_csv(path, index=False)
    output = tmp_path / "invalid level output"

    with pytest.raises(ValueError, match="level|parcel|cortex"):
        run_hcp_correlations(path, output_dir=output, region_labels_path=cortex_region_labels,
                             values=values, skip_permutations=True, **OPTIONS)

    assert not output.exists()


def test_legacy_parcel_master_and_explicit_parcel_level_have_equal_statistics():
    legacy = master_fixture()

    inferred = collect(legacy)
    explicit = collect(legacy.assign(roi_level="parcel"))

    for old, new in zip(inferred, explicit):
        assert old.results["roi_level"].eq("parcel").all()
        pd.testing.assert_frame_equal(old.results, new.results)
        np.testing.assert_array_equal(old.audit.null_distributions, new.audit.null_distributions)


@pytest.mark.parametrize("field_name", ["magnE_mean", "magnJ", "field_with_many_underscores"])
def test_field_labels_raw_scaled_families_and_exact_exclusions(field_name):
    master = master_fixture(field_name=field_name)
    original = master.copy(deep=True)
    outputs = collect(master, field_name=field_name)
    assert [output.value_type for output in outputs] == ["raw", "scaled"]
    for output in outputs:
        prefix = f"{field_name}_" + ("scaled_" if output.value_type == "scaled" else "")
        assert set(output.results["x"]) == {prefix + parcel for parcel in PARCELS}
        assert set(output.results["roi_org"]) == set(PARCELS)
        assert set(output.results["roi"]) == {"V1", "V1_extra"}
        assert set(output.results["hemi"]) == {"LH", "RH"}
        assert output.results["field_name"].eq(field_name).all()
        assert output.results["value_type"].eq(output.value_type).all()
        assert "network" not in output.results
        for feature_index, row in enumerate(output.results.itertuples()):
            expected = spearmanr(master[row.x], master["cgi_change"])
            assert row.rho == pytest.approx(expected.statistic)
            assert row.p_value == pytest.approx(expected.pvalue)
            ordered = master.set_index(["person_id", "series_num"]).sort_index()
            np.testing.assert_allclose(
                output.audit.x_ranks[:, feature_index], normalized_ranks(ordered[row.x])
            )
    pd.testing.assert_frame_equal(master, original)


def test_other_field_rows_never_enter_selected_observations():
    master = pd.concat([master_fixture(), master_fixture(field_name="magnJ")],
                       ignore_index=True)
    for field_name in ("magnE_mean", "magnJ"):
        outputs = collect(master, field_name=field_name)
        assert len(outputs) == 2
        assert all(output.results["n_series"].eq(4).all() for output in outputs)
        assert all(output.configuration["field_name"] == field_name for output in outputs)


def test_normalized_prepared_values_are_used_once_and_brain_mean_remains_metadata():
    master = master_fixture()
    master["magnE_mean_brain_mean"] = [2.0, 4.0, 2.0, 3.0]
    master["normalization_method"] = "divide"
    master["normalization_column"] = "magnE_mean_brain_mean"
    for parcel in PARCELS:
        raw = f"magnE_mean_{parcel}"
        master[raw] = master[raw] / master["magnE_mean_brain_mean"]
        master[f"magnE_mean_scaled_{parcel}"] = master[raw] * master["ef_sf"]
    indexed = master.set_index(["person_id", "series_num"]).sort_index()

    outputs = collect(master)

    assert len(outputs) == 2
    metadata_columns = ["magnE_mean_brain_mean", "normalization_method", "normalization_column"]
    for output in outputs:
        prefix = "magnE_mean_" + ("scaled_" if output.value_type == "scaled" else "")
        features = [prefix + parcel for parcel in sorted(PARCELS)]
        assert output.results["x"].tolist() == features
        reference = correlate_predictors(indexed[features], indexed["cgi_change"], **OPTIONS)
        pd.testing.assert_frame_equal(output.audit.results, reference.results)
        np.testing.assert_allclose(output.audit.x_ranks, reference.x_ranks)
        pd.testing.assert_frame_equal(
            output.sample_metadata.set_index(["person_id", "series_num"])[metadata_columns],
            indexed[metadata_columns],
        )


@pytest.mark.parametrize("value_type", ["raw", "scaled"])
def test_single_family_analysis_does_not_require_unselected_family(value_type):
    master = master_fixture()
    unselected_prefix = "magnE_mean_scaled_" if value_type == "raw" else "magnE_mean_"
    drop = [column for column in master if column.startswith(unselected_prefix)
            and (value_type == "raw" or not column.startswith("magnE_mean_scaled_"))]
    master = master.drop(columns=drop)
    outputs = collect(master, values=value_type)
    assert len(outputs) == 1
    assert outputs[0].value_type == value_type


def test_both_families_require_same_labeled_parcels():
    master = master_fixture().drop(columns="magnE_mean_scaled_rh.V1")
    with pytest.raises((ValueError, KeyError)):
        collect(master)


def test_duplicate_series_raise_instead_of_averaging_or_global_deduplication():
    master = master_fixture()
    master = pd.concat([master, master.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        collect(master)


def test_shared_mesh_and_review_flag_do_not_remove_distinct_series():
    output = collect(master_fixture(), values="raw")[0]
    assert len(output.audit.sample_keys) == 4
    assert ("person-a", 1) in output.audit.sample_keys
    assert ("person-a", 2) in output.audit.sample_keys
    assert ("person-c", 1) in output.audit.sample_keys
    assert output.results["n_people"].eq(3).all()


def test_inconsistent_outcome_across_configurations_is_rejected():
    other = master_fixture(threshold=90)
    other.loc[0, "cgi_change"] = 99
    with pytest.raises(ValueError, match="[Ii]nconsistent"):
        collect(pd.concat([master_fixture(), other], ignore_index=True))


@pytest.mark.parametrize("column,value", [
    ("magnE_mean_lh.V1", np.nan),
    ("magnE_mean_lh.V1", np.inf),
    ("magnE_mean_lh.V1", "not-a-number"),
    ("cgi_change", np.nan),
    ("cgi_change", -np.inf),
    ("cgi_change", "not-a-number"),
])
def test_invalid_selected_values_raise_with_configuration_context(column, value):
    master = master_fixture()
    master[column] = master[column].astype(object)
    master.loc[1, column] = value
    with pytest.raises((ValueError, TypeError)) as error:
        collect(master, values="raw")
    assert "skin_single" in str(error.value)
    assert column in str(error.value)


@pytest.mark.parametrize("column", ["magnE_mean_lh.V1", "cgi_change"])
def test_constant_selected_inputs_are_rejected(column):
    master = master_fixture()
    master[column] = 1
    with pytest.raises(ValueError, match="[Cc]onstant"):
        collect(master, values="raw")


def test_insufficient_series_are_rejected_without_silent_feature_skipping():
    with pytest.raises(ValueError, match="three|3"):
        collect(master_fixture().iloc[:2], values="raw")


@pytest.mark.parametrize("column", ["person_id", "series_num", "asf", "threshold"])
def test_missing_observation_and_configuration_identifiers_are_rejected(column):
    master = master_fixture()
    master.loc[0, column] = None
    with pytest.raises((ValueError, TypeError)):
        collect(master)


def test_row_order_invariance_includes_complete_null_arrays_and_ranked_inputs():
    original = collect(master_fixture())
    shuffled = collect(master_fixture().iloc[[3, 1, 0, 2]])
    for left, right in zip(original, shuffled):
        pd.testing.assert_frame_equal(left.results, right.results)
        pd.testing.assert_index_equal(left.audit.sample_keys, right.audit.sample_keys)
        for name in ("null_distributions", "x_ranks", "y_ranks"):
            np.testing.assert_array_equal(getattr(left.audit, name), getattr(right.audit, name))


def test_hcp_wide_and_equivalent_yeo_long_have_identical_numerical_results():
    master = master_fixture()
    long_rows = []
    mappings = {"lh.V1": "7Networks_LH_Vis_1", "rh.V1": "7Networks_RH_Vis_1",
                "lh.V1_extra": "7Networks_LH_Vis_2"}
    for row in master.to_dict(orient="records"):
        for parcel, yeo_label in mappings.items():
            long_rows.append({
                "person_id": row["person_id"], "series_num": row["series_num"],
                "cgi_change": row["cgi_change"], "field_name": "magnE_mean",
                "model_type": row["model_type_dir"], "step": row["step"],
                "roi_org": yeo_label, "mean": row[f"magnE_mean_{parcel}"],
            })
    reference = yeo.run_master_spearman_permutation(
        pd.DataFrame(long_rows), include_network_means=False, **OPTIONS
    ).set_index("roi_org")
    output = collect(master, values="raw")[0]
    for feature_index, row in enumerate(output.results.itertuples()):
        expected = reference.loc[mappings[row.roi_org]]
        for name in ("n", "rho", "p_value", "permutation_statistic", "p_permutation"):
            assert getattr(row, name) == pytest.approx(expected[name])
        np.testing.assert_array_equal(
            output.audit.null_distributions[feature_index],
            json.loads(expected["permutation_null_distribution"]),
        )


def test_custom_outcome_uses_supplied_column():
    master = master_fixture().rename(columns={"cgi_change": "custom_outcome"})
    assert collect(master, outcome="custom_outcome")[0].results["y"].eq("custom_outcome").all()


def test_skip_permutations_preserves_ordinary_statistics_without_rng_or_resampling(monkeypatch):
    master = master_fixture()
    reference = collect(master)

    def forbidden(*args, **kwargs):
        raise AssertionError("Skipped permutation inference must not initialize an RNG or resample.")

    monkeypatch.setattr("simnibs_parcel_analysis.correlations.permutation_test", forbidden)
    monkeypatch.setattr("simnibs_parcel_analysis.correlations.np.random.default_rng", forbidden)
    skipped = collect(master, skip_permutations=True)
    assert len(reference) == len(skipped) == 2

    for expected, actual in zip(reference, skipped):
        columns = ["x", "y", "n", "rho", "p_value", "n_series", "n_people"]
        pd.testing.assert_frame_equal(expected.results[columns], actual.results[columns])
        assert actual.results["p_permutation"].isna().all()
        assert actual.results["permutation_enabled"].eq(False).all()
        assert actual.results["permutation_n_resamples_actual"].eq(0).all()
        assert actual.audit.null_distributions.shape == (3, 0)
        assert actual.audit.x_ranks.shape == (4, 3)
        assert actual.audit.y_ranks.shape == (4,)
        np.testing.assert_array_equal(expected.audit.x_ranks, actual.audit.x_ranks)
        np.testing.assert_array_equal(expected.audit.y_ranks, actual.audit.y_ranks)


def test_skip_permutations_saves_blank_p_values_and_empty_null_audits(tmp_path, monkeypatch):
    master = tmp_path / "master.csv"
    master_fixture().to_csv(master, index=False)

    def forbidden(*args, **kwargs):
        raise AssertionError("Skipped permutation inference must not initialize an RNG or resample.")

    monkeypatch.setattr("simnibs_parcel_analysis.correlations.permutation_test", forbidden)
    monkeypatch.setattr("simnibs_parcel_analysis.correlations.np.random.default_rng", forbidden)
    output = run_hcp_correlations(
        master, output_dir=tmp_path / "ordinary-only", skip_permutations=True, **OPTIONS,
    )

    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert manifest["settings"]["skip_permutations"] is True
    assert manifest["n_hypotheses"] == 6
    for family in ("raw", "scaled"):
        with (output / f"spearman_{family}.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 3
        assert all(row["p_permutation"] == "" for row in rows)
        assert all(row["permutation_n_resamples_actual"] == "0" for row in rows)
        for path in {row["permutation_audit_path"] for row in rows}:
            with np.load(output / path, allow_pickle=False) as audit:
                assert audit["null_distributions"].shape == (3, 0)
                assert audit["x_ranks"].shape == (4, 3)
                assert audit["y_ranks"].shape == (4,)
                metadata = json.loads(audit["audit_metadata_json"].item())
                assert metadata["settings"]["skip_permutations"] is True
                assert all(record["p_permutation"] is None
                           for record in metadata["result_metadata"])
                assert all(record["permutation_enabled"] is False
                           for record in metadata["result_metadata"])


def test_workflow_writes_separate_csvs_and_reconstructable_compressed_audits(tmp_path):
    master = tmp_path / "master.csv"
    master_fixture().to_csv(master, index=False)
    before = master.read_bytes()
    output_dir = run_hcp_correlations(master, output_dir=tmp_path / "output", **OPTIONS)
    assert isinstance(output_dir, Path)
    manifest = json.loads((output_dir / "manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert manifest["source_master_sha256"] == sha256(before).hexdigest()
    assert manifest["n_configurations"] == 1
    assert manifest["n_hypotheses"] == 6
    assert manifest["settings"]["n_permutations"] == 7
    assert manifest["settings"]["seed"] == 42
    assert manifest["settings"]["batch_size"] == 3
    assert manifest["repeated_person_adjustment"] == "none"
    assert manifest["covariate_adjustment"] == "none"
    assert manifest["multiple_testing_adjustment"] == "none"
    assert set(manifest["excluded_parcels"]) == {"lh.???", "rh.???"}
    assert set(manifest["software_versions"]) >= {"python", "numpy", "pandas", "scipy"}
    assert manifest["region_labels"]["source_column"] == "regionLongName"
    assert manifest["region_labels"]["output_column"] == "roi_name"
    assert manifest["region_labels"]["retained_columns"] == ["region", "LR", "regionLongName"]
    label_columns = ["roi_name", "region", "LR", "regionLongName"]
    assert manifest["region_labels"]["output_columns"] == label_columns
    significant_manifest = json.loads((output_dir / "significant/manifest.json").read_text())
    assert significant_manifest["region_labels"] == manifest["region_labels"]
    for value_type in ("raw", "scaled"):
        table = pd.read_csv(output_dir / f"spearman_{value_type}.csv")
        assert len(table) == 3
        assert table["source_master_path"].eq(str(master.resolve())).all()
        assert table["source_master_sha256"].eq(sha256(before).hexdigest()).all()
        assert table["value_type"].eq(value_type).all()
        assert table["permutation_audit_path"].nunique() == 1
        assert "permutation_null_distribution" not in table
        assert table.columns.get_loc("roi_name") == table.columns.get_loc("roi") + 1
        first_label = table.columns.get_loc("roi_name")
        assert table.columns[first_label:first_label + len(label_columns)].tolist() == label_columns
        assert table["roi_name"].tolist() == [f"Synthetic {row.hemi[0]}:{row.roi}"
                                             for row in table.itertuples()]
        assert table["region"].tolist() == table["roi"].tolist()
        assert table["LR"].tolist() == table["hemi"].str[0].tolist()
        assert table["regionLongName"].tolist() == table["roi_name"].tolist()
        significant = pd.read_csv(output_dir / "significant" / f"spearman_{value_type}.csv")
        assert significant.columns.tolist() == table.columns.tolist()
        sidecar = output_dir / table["permutation_audit_path"].iloc[0]
        assert sidecar.suffix == ".npz"
        with np.load(sidecar, allow_pickle=False) as audit:
            assert audit["null_distributions"].shape == (3, 7)
            assert audit["x_ranks"].shape == (4, 3)
            assert audit["y_ranks"].shape == (4,)
            assert audit["feature_roi_names"].tolist() == table["roi_name"].tolist()
            assert json.loads(audit["feature_atlas_metadata_json"].item()) == table[["roi_level", *label_columns]].to_dict(orient="records")
            samples = json.loads(audit["sample_keys_json"].item())
            assert len(samples) == 4
            metadata = json.loads(audit["sample_metadata_json"].item())
            assert len(metadata) == 4
            assert {record["full_file_path"] for record in metadata} == {"/synthetic/shared.msh"}
            assert {record["query_m2m_dir"] for record in metadata} == {
                "/synthetic/m2m_full-modeled-scan-001"
            }
            assert [record["person_id"] for record in metadata] == [
                record["person_id"] for record in samples
            ]
            assert set(json.loads(audit["excluded_parcels_json"].item())) == {"lh.???", "rh.???"}
            audit_metadata = json.loads(audit["audit_metadata_json"].item())
            assert audit_metadata["source_master_sha256"] == manifest["source_master_sha256"]
            assert audit_metadata["region_labels"] == manifest["region_labels"]
            assert audit_metadata["configuration"]["field_name"] == "magnE_mean"
            assert audit_metadata["value_type"] == value_type
            for record in audit_metadata["result_metadata"]:
                assert record["permutation_n_resamples_requested"] == 7
                assert record["permutation_n_resamples_actual"] == 7
                assert record["permutation_seed"] == 42
                assert record["permutation_exact"] is False
                assert record["permutation_add_one_correction"] is True
                assert record["numpy_version"] == manifest["software_versions"]["numpy"]
                assert record["scipy_version"] == manifest["software_versions"]["scipy"]
                assert json.loads(record["permutation_rng_initial_state"])["bit_generator"]
            for row in table.itertuples():
                assert audit["feature_names"][row.permutation_feature_index] == row.x
                assert len(audit["null_distributions"][row.permutation_feature_index]) == 7
    assert master.read_bytes() == before


def test_future_run_loads_region_labels_once_for_all_configurations(tmp_path, monkeypatch,
                                                                 synthetic_hcp_region_labels):
    from test_hcp_labels import ATLAS_METADATA_COLUMNS, write_expanded_labels

    write_expanded_labels(synthetic_hcp_region_labels)
    master = tmp_path / "master.csv"
    pd.concat([master_fixture(threshold=80), master_fixture(threshold=95)],
              ignore_index=True).to_csv(master, index=False)
    original_loader = hcp_correlations.load_hcp_region_labels
    calls = []

    def recording_loader(*args, **kwargs):
        calls.append((args, kwargs))
        return original_loader(*args, **kwargs)

    monkeypatch.setattr(hcp_correlations, "load_hcp_region_labels", recording_loader)
    output = run_hcp_correlations(
        master, region_labels_path=synthetic_hcp_region_labels,
        output_dir=tmp_path / "labeled run", skip_permutations=True, **OPTIONS,
    )

    assert len(calls) == 1
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["region_labels"]["source_path"] == str(synthetic_hcp_region_labels.resolve())
    assert manifest["region_labels"]["sha256"] == sha256(synthetic_hcp_region_labels.read_bytes()).hexdigest()
    assert manifest["n_configurations"] == 2
    assert manifest["region_labels"]["retained_columns"] == ATLAS_METADATA_COLUMNS
    label_columns = ["roi_name", *ATLAS_METADATA_COLUMNS]
    with synthetic_hcp_region_labels.open(newline="") as handle:
        lookup = {(row["region"], row["LR"]): row for row in csv.DictReader(handle)}
    for family in ("raw", "scaled"):
        for directory in (output, output / "significant"):
            with (directory / f"spearman_{family}.csv").open(newline="") as handle:
                reader = csv.DictReader(handle)
                columns = reader.fieldnames
                rows = list(reader)
            first_label = columns.index("roi") + 1
            assert columns[first_label:first_label + len(label_columns)] == label_columns
            assert set(columns).isdisjoint({"x-cog", "y-cog", "z-cog", "volmm"})
            for row in rows:
                atlas_row = lookup[(row["roi"], row["hemi"][0])]
                assert row["roi_name"] == atlas_row["regionLongName"]
                assert {column: row[column] for column in ATLAS_METADATA_COLUMNS} == {
                    column: atlas_row[column] for column in ATLAS_METADATA_COLUMNS
                }
        with (output / f"spearman_{family}.csv").open(newline="") as handle:
            all_rows = list(csv.DictReader(handle))
        for group in (group for group in manifest["groups"] if group["value_type"] == family):
            expected = [{column: row[column] for column in ["roi_level", *label_columns]} for row in all_rows
                        if row["permutation_audit_path"] == group["audit_path"]]
            with np.load(output / group["audit_path"], allow_pickle=False) as audit:
                assert json.loads(audit["feature_atlas_metadata_json"].item()) == expected
                assert audit["feature_roi_names"].tolist() == [row["roi_name"] for row in expected]


def test_cortex_workflow_preserves_level_and_feature_metadata_in_all_saved_outputs(
    tmp_path, cortex_region_labels,
):
    master = tmp_path / "cortex clinical master.csv"
    cortex_master_fixture(disjoint=True).to_csv(master, index=False)
    original = master.read_bytes()

    output = run_hcp_correlations(
        master, output_dir=tmp_path / "cortex run", region_labels_path=cortex_region_labels,
        all_datasets=True, skip_permutations=True, **OPTIONS,
    )

    manifest = json.loads((output / "manifest.json").read_text())
    child = output / "significant"
    child_manifest = json.loads((child / "manifest.json").read_text())
    assert manifest["roi_level"] == child_manifest["roi_level"] == "cortex"
    assert manifest["region_labels"]["roi_level"] == "cortex"
    assert manifest["n_configurations"] == 1
    assert manifest["n_hypotheses"] == 88
    assert manifest["dataset_mode"] == "pooled"
    label_columns = ["roi_level", "roi_name", *manifest["region_labels"]["retained_columns"]]
    for family in ("raw", "scaled"):
        path = output / f"spearman_{family}.csv"
        strings = pd.read_csv(path, dtype=str, keep_default_na=False)
        numeric = pd.read_csv(path)
        filtered = pd.read_csv(child / path.name, dtype=str, keep_default_na=False)
        assert len(strings) == 44
        assert strings["roi_level"].eq("cortex").all()
        assert set(strings["Cortex_ID"]) == {str(number) for number in range(1, 23)}
        assert strings.loc[strings["roi"].eq("cortex_2"), "Lobe"].eq("").all()
        expected = strings.loc[numeric["p_value"].le(0.05) | numeric["r_squared"].ge(0.1)]
        pd.testing.assert_frame_equal(filtered, expected.reset_index(drop=True))
        audit_path = strings["permutation_audit_path"].iloc[0]
        assert (child / audit_path).read_bytes() == (output / audit_path).read_bytes()
        with np.load(output / audit_path, allow_pickle=False) as audit:
            assert audit["null_distributions"].shape == (44, 0)
            assert audit["x_ranks"].shape == (8, 44)
            assert json.loads(audit["feature_atlas_metadata_json"].item()) == strings[label_columns].to_dict(orient="records")
            assert audit["feature_roi_names"].tolist() == strings["roi_name"].tolist()
            metadata = json.loads(audit["audit_metadata_json"].item())
            assert metadata["roi_level"] == "cortex"
            assert metadata["region_labels"] == manifest["region_labels"]
            for row in filtered.itertuples():
                assert audit["feature_names"][int(row.permutation_feature_index)] == row.x
        for group in (group for group in manifest["groups"] if group["value_type"] == family):
            assert group["roi_level"] == "cortex"
            assert group["n_features"] == 44
        assert manifest["results"][family]["sha256"] == sha256(path.read_bytes()).hexdigest()
    assert master.read_bytes() == original


def test_future_run_rejects_unmapped_parcels_before_creating_output(tmp_path):
    master = tmp_path / "master.csv"
    master_fixture().rename(columns={
        "magnE_mean_lh.V1_extra": "magnE_mean_lh.unmapped",
        "magnE_mean_scaled_lh.V1_extra": "magnE_mean_scaled_lh.unmapped",
    }).to_csv(master, index=False)
    output = tmp_path / "unmapped run"

    with pytest.raises((ValueError, KeyError), match="unmapped|label|region"):
        run_hcp_correlations(master, output_dir=output, skip_permutations=True, **OPTIONS)

    assert not output.exists()


def test_all_datasets_workflow_preserves_source_cohorts_in_csv_manifest_and_audits(tmp_path, capsys):
    master = tmp_path / "pooled master.csv"
    disjoint_dataset_master_fixture().to_csv(master, index=False)
    roots = ["original", "synthsr"]
    counts = {root: {"n_series": 4, "n_people": 3} for root in roots}

    output = run_hcp_correlations(
        master, all_datasets=True, output_dir=tmp_path / "pooled run", **OPTIONS,
    )

    assert "pooled" in capsys.readouterr().out.lower()
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["dataset_mode"] == "pooled"
    assert manifest["settings"]["all_datasets"] is True
    assert manifest["source_dataset_roots"] == roots
    assert manifest["source_dataset_counts"] == counts
    assert manifest["n_configurations"] == 1
    assert manifest["n_hypotheses"] == 6
    child = output / "significant"
    child_manifest = json.loads((child / "manifest.json").read_text())
    assert child_manifest["dataset_mode"] == "pooled"
    assert child_manifest["source_dataset_roots"] == roots
    assert child_manifest["source_dataset_counts"] == counts
    for family in ("raw", "scaled"):
        table = pd.read_csv(output / f"spearman_{family}.csv")
        significant = pd.read_csv(child / f"spearman_{family}.csv")
        assert len(table) == 3
        assert table["dataset_root"].eq("all_datasets").all()
        assert table["dataset_mode"].eq("pooled").all()
        assert table["n_series"].eq(8).all()
        assert table["n_people"].eq(6).all()
        assert all(json.loads(value) == roots for value in table["source_dataset_roots"])
        assert all(json.loads(value) == counts for value in table["source_dataset_counts"])
        expected = table.loc[table["p_value"].le(0.05) | table["r_squared"].ge(0.1)]
        pd.testing.assert_frame_equal(significant, expected.reset_index(drop=True))
        audit_path = table["permutation_audit_path"].iloc[0]
        group = next(group for group in manifest["groups"] if group["audit_path"] == audit_path)
        assert group["configuration"]["dataset_root"] == "all_datasets"
        assert group["dataset_mode"] == "pooled"
        assert group["source_dataset_roots"] == roots
        assert group["source_dataset_counts"] == counts
        assert group["n_series"] == 8
        assert group["n_people"] == 6
        assert (child / audit_path).read_bytes() == (output / audit_path).read_bytes()
        with np.load(output / audit_path, allow_pickle=False) as audit:
            assert audit["null_distributions"].shape == (3, 7)
            assert audit["x_ranks"].shape == (8, 3)
            assert audit["y_ranks"].shape == (8,)
            metadata = json.loads(audit["audit_metadata_json"].item())
            assert metadata["dataset_mode"] == "pooled"
            assert metadata["source_dataset_roots"] == roots
            assert metadata["source_dataset_counts"] == counts
            samples = json.loads(audit["sample_keys_json"].item())
            source_rows = json.loads(audit["sample_metadata_json"].item())
            assert [row["person_id"] for row in source_rows] == [row["person_id"] for row in samples]
            assert {root: sum(row["dataset_root"] == root for row in source_rows)
                    for root in roots} == {"original": 4, "synthsr": 4}
            for row in significant.itertuples():
                assert audit["feature_names"][row.permutation_feature_index] == row.x


def test_all_datasets_cli_flag_selects_only_pooled_results(tmp_path):
    master = tmp_path / "pooled master.csv"
    disjoint_dataset_master_fixture().to_csv(master, index=False)
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "pooled CLI run"

    completed = subprocess.run([
        sys.executable, str(root / "cli/hcp/correlations.py"),
        "--master-path", str(master), "--all-datasets", "--skip-permutations",
        "--values", "raw", "--output-dir", str(output),
    ], capture_output=True, text=True)

    assert completed.returncode == 0, completed.stdout + completed.stderr
    table = pd.read_csv(output / "spearman_raw.csv")
    assert len(table) == 3
    assert table["dataset_root"].eq("all_datasets").all()
    assert table["dataset_mode"].eq("pooled").all()
    assert table["n_series"].eq(8).all()
    assert table["n_people"].eq(6).all()
    assert not (output / "spearman_scaled.csv").exists()
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["settings"]["all_datasets"] is True
    assert manifest["settings"]["skip_permutations"] is True


def test_significance_filter_uses_inclusive_or_thresholds_and_preserves_rows():
    table = pd.DataFrame({
        "x": ["p_boundary", "r_squared_boundary", "p_only", "r_squared_only",
              "negative_rho", "neither", "both"],
        "p_value": [0.05, 0.7, 0.001, 0.9, 0.9, 0.0500000001, 0.01],
        "rho": [0.1, -0.31622776601683794, 0.2, 0.6, -0.5, 0.3, 0.8],
        "r_squared": [0.01, 0.1, 0.04, 0.36, 0.25, 0.09, 0.64],
        # Permutation significance alone does not meet the requested rule.
        "p_permutation": [0.9, 0.9, 0.9, 0.9, 0.9, 0.001, 0.9],
        "source_master_path": ["/synthetic/master.csv"] * 7,
    }, index=[11, 4, 19, 2, 31, 8, 22])
    original = table.copy(deep=True)

    filtered = hcp_correlations._filter_significant_results(table)

    pd.testing.assert_frame_equal(filtered, table.loc[[11, 4, 19, 2, 31, 22]])
    pd.testing.assert_frame_equal(table, original)
    all_excluded = table.loc[[8]]
    pd.testing.assert_frame_equal(
        hcp_correlations._filter_significant_results(all_excluded),
        all_excluded.iloc[:0],
    )


def test_workflow_mirrors_selected_rows_with_unchanged_audit_files(tmp_path):
    master = tmp_path / "master.csv"
    master_fixture().to_csv(master, index=False)
    original_master = master.read_bytes()
    output = run_hcp_correlations(
        master, output_dir=tmp_path / "run", skip_permutations=True, **OPTIONS,
    )
    parent_manifest = json.loads((output / "manifest.json").read_text())
    child = output / "significant"
    child_manifest = json.loads((child / "manifest.json").read_text())
    selection = {
        "expression": "p_value <= 0.05 OR r_squared >= 0.1",
        "p_value_max": 0.05,
        "r_squared_min": 0.1,
        "operator": "or",
    }
    assert child_manifest["selection"] == selection
    assert child_manifest["source_run"] == ".."
    assert child_manifest["source_n_hypotheses"] == parent_manifest["n_hypotheses"] == 6
    assert child_manifest["status"] == "complete"
    selected_total = 0
    for family in ("raw", "scaled"):
        parent_path = output / f"spearman_{family}.csv"
        child_path = child / f"spearman_{family}.csv"
        parent = pd.read_csv(parent_path)
        filtered = pd.read_csv(child_path)
        assert len(parent) == 3
        expected = parent.loc[parent["p_value"].le(0.05) | parent["r_squared"].ge(0.1)]
        pd.testing.assert_frame_equal(filtered, expected.reset_index(drop=True))
        selected_total += len(expected)
        result_metadata = child_manifest["results"][family]
        assert result_metadata["n_hypotheses"] == len(expected)
        assert result_metadata["sha256"] == sha256(child_path.read_bytes()).hexdigest()
        assert parent_manifest["results"][family]["sha256"] == sha256(parent_path.read_bytes()).hexdigest()
        for audit_path in parent["permutation_audit_path"].unique():
            assert (child / audit_path).read_bytes() == (output / audit_path).read_bytes()
            group = next(group for group in child_manifest["groups"]
                         if group["audit_path"] == audit_path)
            assert group["audit_n_features"] == 3
            assert group["n_features"] == len(expected.loc[expected["permutation_audit_path"].eq(audit_path)])
            assert group["audit_sha256"] == sha256((child / audit_path).read_bytes()).hexdigest()
        for row in filtered.itertuples():
            with np.load(child / row.permutation_audit_path, allow_pickle=False) as audit:
                assert audit["feature_names"][row.permutation_feature_index] == row.x
                assert len(audit["feature_names"]) == 3
    assert child_manifest["n_hypotheses"] == selected_total
    assert parent_manifest["significant"] == {
        "path": "significant", "selection": selection, "n_hypotheses": selected_total,
    }
    assert master.read_bytes() == original_master


def test_empty_significant_selection_retains_family_headers_and_all_audits(tmp_path, monkeypatch):
    master = tmp_path / "master.csv"
    master_fixture().to_csv(master, index=False)
    monkeypatch.setattr(hcp_correlations, "_filter_significant_results",
                        lambda table: table.iloc[:0].copy())

    output = run_hcp_correlations(
        master, output_dir=tmp_path / "run", skip_permutations=True, **OPTIONS,
    )

    child = output / "significant"
    parent_manifest = json.loads((output / "manifest.json").read_text())
    child_manifest = json.loads((child / "manifest.json").read_text())
    assert parent_manifest["n_hypotheses"] == child_manifest["source_n_hypotheses"] == 6
    assert parent_manifest["significant"]["n_hypotheses"] == child_manifest["n_hypotheses"] == 0
    assert child_manifest["status"] == "complete"
    assert set(child_manifest["results"]) == {"raw", "scaled"}
    for family in ("raw", "scaled"):
        parent = pd.read_csv(output / f"spearman_{family}.csv")
        child_path = child / f"spearman_{family}.csv"
        filtered = pd.read_csv(child_path)
        assert len(parent) == 3
        assert filtered.empty
        assert filtered.columns.tolist() == parent.columns.tolist()
        assert child_manifest["results"][family]["n_hypotheses"] == 0
        assert child_manifest["results"][family]["sha256"] == sha256(child_path.read_bytes()).hexdigest()
    assert len(child_manifest["groups"]) == len(parent_manifest["groups"]) == 2
    for group in child_manifest["groups"]:
        assert group["n_features"] == 0
        assert group["audit_n_features"] == 3
        audit_path = group["audit_path"]
        assert (child / audit_path).read_bytes() == (output / audit_path).read_bytes()
        assert group["audit_sha256"] == sha256((child / audit_path).read_bytes()).hexdigest()


def test_invalid_later_configuration_creates_no_output_directory(tmp_path):
    first = master_fixture(threshold=80)
    invalid = master_fixture(threshold=90)
    invalid.loc[0, "magnE_mean_scaled_lh.V1"] = np.nan
    master = tmp_path / "master.csv"
    pd.concat([first, invalid], ignore_index=True).to_csv(master, index=False)
    output = tmp_path / "invalid-run"
    with pytest.raises(ValueError, match="scaled_lh.V1"):
        run_hcp_correlations(master, output_dir=output, **OPTIONS)
    assert not output.exists()


@pytest.mark.parametrize("invalid_options", [
    {"n_permutations": 0}, {"n_permutations": True}, {"batch_size": 0},
    {"batch_size": 2.5}, {"seed": -1}, {"seed": True},
])
def test_invalid_inference_settings_create_no_output_directory(tmp_path, invalid_options):
    master = tmp_path / "master.csv"
    master_fixture().to_csv(master, index=False)
    output = tmp_path / "invalid-settings"
    with pytest.raises(ValueError):
        run_hcp_correlations(master, output_dir=output, **{**OPTIONS, **invalid_options})
    assert not output.exists()


def test_default_output_directories_are_unique_and_beside_master(tmp_path):
    master = tmp_path / "master.csv"
    master_fixture().to_csv(master, index=False)
    first = run_hcp_correlations(master, values="raw", **OPTIONS)
    second = run_hcp_correlations(master, values="raw", **OPTIONS)
    assert first != second
    assert first.parent == second.parent == tmp_path
    assert (first / "spearman_raw.csv").is_file()
    assert not (first / "spearman_scaled.csv").exists()


def test_existing_output_run_cannot_be_overwritten(tmp_path):
    master = tmp_path / "master.csv"
    master_fixture().to_csv(master, index=False)
    output = run_hcp_correlations(master, output_dir=tmp_path / "run", **OPTIONS)
    original = {path.relative_to(output): path.read_bytes()
                for path in output.rglob("*") if path.is_file()}
    with pytest.raises((FileExistsError, ValueError)):
        run_hcp_correlations(master, output_dir=output, **OPTIONS)
    assert original == {path.relative_to(output): path.read_bytes()
                        for path in output.rglob("*") if path.is_file()}


def test_master_cannot_be_selected_as_output(tmp_path):
    master = tmp_path / "master.csv"
    master_fixture().to_csv(master, index=False)
    original = master.read_bytes()
    with pytest.raises((FileExistsError, ValueError, NotADirectoryError)):
        run_hcp_correlations(master, output_dir=master, **OPTIONS)
    assert master.read_bytes() == original


def test_cli_runs_on_synthetic_master_without_result_environment(tmp_path):
    master = tmp_path / "master.csv"
    master_fixture(field_name="magnJ").to_csv(master, index=False)
    root = Path(__file__).resolve().parents[1]
    completed = subprocess.run([
        sys.executable, str(root / "cli/hcp/correlations.py"),
        "--master-path", str(master), "--field-name", "magnJ", "--values", "scaled",
        "--n-permutations", "7", "--batch-size", "3", "--seed", "17",
        "--output-dir", str(tmp_path / "cli-run"),
    ], capture_output=True, text=True)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    result = pd.read_csv(tmp_path / "cli-run/spearman_scaled.csv")
    assert result["field_name"].eq("magnJ").all()
    assert result["permutation_seed"].eq(17).all()
    assert not (tmp_path / "cli-run/spearman_raw.csv").exists()


@pytest.mark.parametrize("statistic", ["trimmean_5", "percentile_95"])
def test_roi_statistic_is_preserved_in_saved_legacy_correlation_outputs(tmp_path, statistic):
    master = tmp_path / "master.csv"
    master_fixture().assign(roi_statistic=statistic).to_csv(master, index=False)
    output = run_hcp_correlations(master, output_dir=tmp_path / "run", **OPTIONS)
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["roi_statistic"] == statistic
    assert manifest["settings"]["roi_statistic"] == statistic
    results = pd.read_csv(output / "spearman_raw.csv")
    assert results["roi_statistic"].eq(statistic).all()
    assert results["metric"].eq(statistic).all()
    with np.load(output / results["permutation_audit_path"].iloc[0], allow_pickle=False) as audit:
        metadata = json.loads(str(audit["audit_metadata_json"]))
        assert metadata["configuration"]["roi_statistic"] == statistic


def test_legacy_hcp_master_rejects_mixed_statistics_before_duplicate_keys():
    master = pd.concat([
        master_fixture().assign(roi_statistic="mean"),
        master_fixture().assign(roi_statistic="percentile_95"),
    ], ignore_index=True)
    with pytest.raises(ValueError, match="roi_statistic.*mixed|mixed.*ROI statistics"):
        collect(master)
