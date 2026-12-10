"""Source-only regression coverage for HCP ROI-level contracts."""

import pandas as pd
import pytest

from simnibs_parcel_analysis.hcp_rois import resolve_roi_level, validate_roi_identifiers


def test_roi_level_defaults_support_legacy_and_empty_tables():
    assert resolve_roi_level(pd.DataFrame({"value": [1]})) == "parcel"
    assert resolve_roi_level(pd.DataFrame({"value": [1]}), default="cortex") == "cortex"
    assert resolve_roi_level(pd.DataFrame(columns=["roi_level"]), default="cortex") == "cortex"
    assert resolve_roi_level(pd.DataFrame({"roi_level": ["cortex", "cortex"]})) == "cortex"


@pytest.mark.parametrize("levels", [["parcel", "cortex"], [""], [None], ["Parcel"], ["parcel", " "]])
def test_roi_level_rejects_mixed_blank_missing_and_unknown_values(levels):
    with pytest.raises(ValueError, match="roi_level"):
        resolve_roi_level(pd.DataFrame({"roi_level": levels}))


def test_roi_level_rejects_invalid_default_and_duplicate_headers():
    with pytest.raises(ValueError, match="roi_level"):
        resolve_roi_level(pd.DataFrame(), default="both")
    with pytest.raises(ValueError, match="duplicate"):
        resolve_roi_level(pd.DataFrame([["parcel", "parcel"]], columns=["roi_level", "roi_level"]))


def test_identifiers_preserve_parcel_codes_and_reserve_cortex_namespace():
    validate_roi_identifiers(["lh.V1", "rh.7PL", "lh.???", "lh.V1"], "parcel")
    validate_roi_identifiers(["lh.cortex_1", "rh.cortex_22"], "cortex")
    validate_roi_identifiers([], "cortex")


@pytest.mark.parametrize("roi,level", [
    ("lh.cortex_1", "parcel"), ("rh.cortex_", "parcel"),
    ("lh.V1", "cortex"), ("lh.cortex_0", "cortex"), ("rh.cortex_01", "cortex"),
    ("lh.cortex_-1", "cortex"), ("rh.cortex_1.5", "cortex"),
    ("V1", "parcel"), ("LH.V1", "parcel"), ("lh.", "parcel"),
    ("lh.V1.extra", "parcel"), ("rh. V1", "parcel"), (None, "parcel"),
])
def test_invalid_identifiers_and_cross_level_names_raise(roi, level):
    with pytest.raises(ValueError):
        validate_roi_identifiers([roi], level)


def test_identifier_level_must_be_explicit_and_known():
    with pytest.raises(ValueError, match="roi_level"):
        validate_roi_identifiers(["lh.V1"], "both")
    with pytest.raises(TypeError):
        validate_roi_identifiers("lh.V1", "parcel")
