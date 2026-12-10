"""Independent small-array contracts for ROI summaries and descriptors."""

import numpy as np
import pandas as pd
import pytest

from simnibs_parcel_analysis.roi_statistics import (
    compute_roi_statistic, resolve_roi_statistic, resolve_roi_statistics,
    roi_retained_mask, statistic_directory,
)


def test_defaults_and_decimal_descriptors_do_not_collide():
    assert resolve_roi_statistics() == [
        {"roi_statistic": "mean", "method": "mean", "trim_percent": None, "percentile": None},
    ]
    specs = resolve_roi_statistics(["mean", "trimmean", "percentile"])
    assert [spec["roi_statistic"] for spec in specs] == ["mean", "trimmean_5", "percentile_95"]
    first = resolve_roi_statistics(["trimmean"], trim_percent=5.000001)[0]
    second = resolve_roi_statistics(["trimmean"], trim_percent=5.000002)[0]
    assert first["roi_statistic"] != second["roi_statistic"]
    assert resolve_roi_statistics(["percentile"], percentile=2.5)[0]["roi_statistic"] == "percentile_2.5"
    signed_zero = resolve_roi_statistics(["trimmean", "percentile"], trim_percent=-0.0, percentile=-0.0)
    assert [spec["roi_statistic"] for spec in signed_zero] == ["trimmean_0", "percentile_0"]


def test_unweighted_trim_removes_floor_count_from_each_tail():
    values = np.array([1000., -100., *range(1, 19)])
    # Twenty values, so a 5% trim removes precisely the two extreme observations.
    assert compute_roi_statistic(values, method="trimmean") == pytest.approx(9.5)
    assert compute_roi_statistic([1., 2., 100.], method="trimmean") == pytest.approx(103 / 3)
    assert compute_roi_statistic(values, method="trimmean", trim_percent=0) == np.mean(values)


def test_hcp_trim_selects_by_unweighted_percentiles_before_area_weighting():
    values = [0., 10., 20., 100.]
    areas = [1000., 1., 3., 1000.]
    # The 5th/95th cutoffs are 1.5 and88: retain10 and20 regardless of tail areas.
    assert compute_roi_statistic(values, method="trimmean", weights=areas) == 17.5
    np.testing.assert_array_equal(
        roi_retained_mask(values, method="trimmean", weights=areas), [False, True, True, False],
    )
    assert compute_roi_statistic(values, method="mean", weights=areas) == pytest.approx(100070 / 2004)


def test_hcp_boundary_ties_are_inclusive_and_empty_selection_is_missing():
    # Linear25th/75th cutoffs are both1, retaining every tied middle observation.
    values = [0., 1., 1., 1., 2.]
    assert compute_roi_statistic(values, method="trimmean", weights=[1] * 5,
                                  trim_percent=25) == 1
    assert np.isnan(compute_roi_statistic([0., 100.], method="trimmean", weights=[1, 100]))
    assert compute_roi_statistic([7.], method="trimmean", weights=[20]) == 7
    assert np.isnan(compute_roi_statistic([], method="trimmean"))


@pytest.mark.parametrize("weights", [None, [1000., 1., 1., 1.]])
def test_percentiles_are_linear_ordinary_value_quantiles_not_area_quantiles(weights):
    values = [0., 10., 20., 100.]
    assert compute_roi_statistic(values, method="percentile", weights=weights) == pytest.approx(88)
    assert compute_roi_statistic(values, method="percentile", weights=weights, percentile=0) == 0
    assert compute_roi_statistic(values, method="percentile", weights=weights, percentile=100) == 100


@pytest.mark.parametrize("keyword,value", [
    ("trim_percent", -1), ("trim_percent", 50), ("trim_percent", np.inf),
    ("trim_percent", True), ("trim_percent", "5"),
    ("percentile", -1), ("percentile", 101), ("percentile", np.nan), ("percentile", False),
])
def test_invalid_percentages_raise(keyword, value):
    with pytest.raises(ValueError):
        resolve_roi_statistics(**{keyword: value})


@pytest.mark.parametrize("methods", [[], ["mean", "mean"], ["median"], "mean"])
def test_invalid_methods_raise(methods):
    with pytest.raises(ValueError):
        resolve_roi_statistics(methods)


def test_statistic_paths_and_legacy_single_descriptor(tmp_path):
    assert statistic_directory(tmp_path, "mean") == tmp_path
    assert statistic_directory(tmp_path, "trimmean_5") == tmp_path / "statistics/trimmean_5"
    assert resolve_roi_statistic(pd.DataFrame({"x": [1]})) == "mean"
    assert resolve_roi_statistic(pd.DataFrame({"roi_statistic": ["percentile_95"] * 2})) == "percentile_95"
    for values in (["mean", "trimmean_5"], ["mean", None], [" mean"]):
        with pytest.raises(ValueError):
            resolve_roi_statistic(pd.DataFrame({"roi_statistic": values}))
    with pytest.raises(ValueError):
        statistic_directory(tmp_path, "../escape")
