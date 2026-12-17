"""Field normalization changes predictors, never source measurements or cohorts."""

import numpy as np
import pandas as pd
import pytest

from simnibs_parcel_analysis.field_normalization import normalize_global_field, normalization_modes


def fields():
    return pd.DataFrame({"roi": [20., 21., np.nan], "scaled": [60., 42., np.nan],
                         "magnE_mean_brain_mean": [4., 7., np.nan], "age": [40, 50, 60],
                         "normalization_method": "none", "normalization_column": ""},
                        index=["simulation-b", "simulation-a", "unmatched"])


def test_normalizes_exact_selected_columns_and_preserves_source():
    source = fields()
    original = source.copy(deep=True)
    normalized = normalize_global_field(source, ["roi", "scaled"], mode="normalized")
    np.testing.assert_allclose(normalized.roi, [5, 3, np.nan], equal_nan=True)
    np.testing.assert_allclose(normalized.scaled, [15, 6, np.nan], equal_nan=True)
    pd.testing.assert_series_equal(normalized.age, source.age)
    pd.testing.assert_frame_equal(source, original)
    assert normalized.normed_global_field.eq(True).all()
    assert normalized.normalization_method.eq("divide").all()
    assert normalized.source_normalization_method.eq("none").all()
    pd.testing.assert_frame_equal(normalize_global_field(normalized, ["roi", "scaled"], mode="normalized"), normalized)


def test_mixed_saved_representations_keep_duplicate_index_alignment():
    source = fields().reset_index(drop=True)
    source.loc[1, ["roi", "scaled"]] = [3, 6]
    source.loc[1, ["normalization_method", "normalization_column"]] = ["divide", "magnE_mean_brain_mean"]
    source.index = ["same", "same", "same"]
    actual = normalize_global_field(source, ["roi", "scaled"], mode="normalized")
    np.testing.assert_allclose(actual.roi, [5, 3, np.nan], equal_nan=True)
    np.testing.assert_allclose(actual.scaled, [15, 6, np.nan], equal_nan=True)


def test_empty_optional_flags_are_resolved_from_saved_descriptors():
    source = fields().assign(normed_global_field=None)
    assert normalize_global_field(source, ["roi"]).normed_global_field.eq(False).all()


@pytest.mark.parametrize("invalid", [0, -1, np.nan, np.inf, "bad", True, 2 + 1j])
def test_invalid_divisor_at_present_predictor_is_rejected(invalid):
    source = fields().astype({"magnE_mean_brain_mean": object})
    source.loc["simulation-a", "magnE_mean_brain_mean"] = invalid
    with pytest.raises(ValueError, match="real, finite and positive"):
        normalize_global_field(source, ["roi"], mode="normalized")


def test_missing_divisor_column_fails_but_as_is_raw_do_not_need_it():
    source = fields().drop(columns="magnE_mean_brain_mean")
    with pytest.raises(ValueError, match="rebuild the master"):
        normalize_global_field(source, ["roi"], mode="normalized")
    for mode in ("as-is", "raw"):
        result = normalize_global_field(source, ["roi"], mode=mode)
        pd.testing.assert_series_equal(result.roi, source.roi)
        assert result.normed_global_field.eq(False).all()


def test_explicit_normalized_reuse_validates_reference_without_dividing_twice():
    source = normalize_global_field(fields(), ["roi"], mode="normalized")
    source.loc["simulation-a", "magnE_mean_brain_mean"] = 0
    with pytest.raises(ValueError, match="real, finite and positive"):
        normalize_global_field(source, ["roi"], mode="normalized")
    # Preserving the saved representation remains independent of its divisor.
    np.testing.assert_allclose(normalize_global_field(source, ["roi"]).roi,
                               [5, 3, np.nan], equal_nan=True)


def test_divisor_cannot_be_predictor_and_clinical_columns_not_selected_are_untouched():
    with pytest.raises(ValueError, match="cannot also"):
        normalize_global_field(fields(), ["magnE_mean_brain_mean"], mode="normalized")


def test_raw_and_incompatible_conversion_are_rejected_without_reconstructing_raw():
    normalized = normalize_global_field(fields(), ["roi"], mode="normalized")
    with pytest.raises(ValueError, match="unnormalized source"):
        normalize_global_field(normalized, ["roi"], mode="raw")
    normalized["normalization_column"] = "another_reference"
    normalized = normalized.drop(columns="normed_global_field")
    with pytest.raises(ValueError, match="another divisor"):
        normalize_global_field(normalized, ["roi"], mode="normalized")


def test_absent_source_descriptors_follow_raw_convention_partial_descriptors_reject_conversion():
    source = fields().drop(columns=["normalization_method", "normalization_column"])
    assert normalize_global_field(source, ["roi"], mode="raw").normed_global_field.eq(False).all()
    partial = source.assign(normalization_method="divide")
    for mode in ("raw", "normalized"):
        with pytest.raises(ValueError, match="complete, consistent"):
            normalize_global_field(partial, ["roi"], mode=mode)
    assert normalize_global_field(partial, ["roi"]).normed_global_field.isna().all()


@pytest.mark.parametrize("method", ["none", "divide"])
def test_partial_as_is_provenance_remains_unknown_on_repeated_use(method):
    source = fields().drop(columns="normalization_column").assign(normalization_method=method)
    first = normalize_global_field(source, ["roi"])
    assert first.normed_global_field.isna().all()
    assert first.source_normalization_method.eq(method).all()
    pd.testing.assert_frame_equal(normalize_global_field(first, ["roi"]), first)


@pytest.mark.parametrize("flag", [True, "true", 1])
def test_conflicting_effective_boolean_rejected(flag):
    with pytest.raises(ValueError, match="conflicts"):
        normalize_global_field(fields().assign(normed_global_field=flag), ["roi"])


def test_batch_modes_are_ordered_and_single_helper_rejects_both():
    assert normalization_modes("both") == ["raw", "normalized"]
    with pytest.raises(ValueError):
        normalization_modes("typo")
    with pytest.raises(ValueError, match="Single-analysis"):
        normalize_global_field(fields(), ["roi"], mode="both")
