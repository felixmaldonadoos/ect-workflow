"""Independent rank and exact-permutation checks for the Yeo correlation tables."""

from itertools import permutations
import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from networks import mni_yeo2011_correlations as regular
from networks import mni_yeo2011_correlations_perm as permutation


FIELD = "magnE_mean"
LEFT = "7Networks_LH_Vis_1"
RIGHT = "7Networks_RH_Vis_1"
# These are twice the centered average ranks, calculated by hand. Keeping
# integer contrasts makes permutation tail comparisons exact, including ties.
X_CONTRASTS = {LEFT: (-3, 0, 0, 3), RIGHT: (3, 1, -1, -3)}
Y_CONTRASTS = (-2, -2, 3, 1)


def master_fixture():
    rows = []
    for index, (outcome, left, right) in enumerate(
        [(1, 2, 8), (1, 4, 5), (3, 4, 3), (2, 9, 1)], start=1,
    ):
        for roi, value in [(LEFT, left), (RIGHT, right)]:
            rows.append({
                "person_id": f"person-{index}", "series_num": 1,
                "model_type": "skin_single", "step": "step_0", "field_name": FIELD,
                "roi_org": roi, "mean": value, "cgi_change": outcome,
            })
    return pd.DataFrame(rows)


def dot(left, right):
    return sum(a * b for a, b in zip(left, right))


def reference(roi):
    x = X_CONTRASTS[roi]
    denominator = math.sqrt(dot(x, x) * dot(Y_CONTRASTS, Y_CONTRASTS))
    observed = dot(x, Y_CONTRASTS)
    null_dots = [dot(x, ordering) for ordering in permutations(Y_CONTRASTS)]
    probability = min(1.0, 2 * min(
        sum(value <= observed for value in null_dots) / 24,
        sum(value >= observed for value in null_dots) / 24,
    ))
    return observed, denominator, null_dots, probability


class TestYeoCorrelationNumericalAccuracy(unittest.TestCase):
    def test_tied_spearman_and_all_24_permutations_match_an_integer_rank_oracle(self):
        ordinary = regular.run_master_spearman(master_fixture(), include_network_means=False)
        results = permutation.run_master_spearman_permutation(
            master_fixture(), include_network_means=False, n_permutations=24, batch_size=7,
        )
        for table in [ordinary, results]:
            for row in table.itertuples():
                observed, denominator, _, _ = reference(row.roi_org if hasattr(row, "roi_org") else row.x[len(FIELD) + 1:])
                expected_rho = observed / denominator
                self.assertEqual(row.n, 4)
                self.assertAlmostEqual(row.rho, expected_rho, delta=1e-12)
                # With n=4, the two-sided t approximation has df=2 and
                # reduces algebraically to p = 1 - abs(rho).
                self.assertAlmostEqual(row.p_value, 1 - abs(expected_rho), delta=1e-12)
        for row in results.itertuples():
            observed, denominator, null_dots, probability = reference(row.roi_org)
            self.assertTrue(row.permutation_exact)
            self.assertFalse(row.permutation_add_one_correction)
            self.assertEqual(row.permutation_n_resamples_actual, 24)
            self.assertAlmostEqual(row.permutation_statistic, observed / denominator, delta=1e-12)
            self.assertAlmostEqual(row.p_permutation, probability, delta=1e-12)
            np.testing.assert_allclose(sorted(json.loads(row.permutation_null_distribution)),
                                       sorted(value / denominator for value in null_dots),
                                       rtol=1e-12, atol=1e-12)

    def test_monte_carlo_tails_use_the_add_one_correction(self):
        results = permutation.run_master_spearman_permutation(
            master_fixture(), include_network_means=False, n_permutations=7, seed=42, batch_size=3,
        )
        for row in results.itertuples():
            observed, denominator, possible, _ = reference(row.roi_org)
            null_values = json.loads(row.permutation_null_distribution)
            null_dots = [round(value * denominator) for value in null_values]
            for value, integer_dot in zip(null_values, null_dots):
                self.assertIn(integer_dot, possible)
                self.assertAlmostEqual(value, integer_dot / denominator, delta=1e-12)
            expected = min(1.0, 2 * min(
                (sum(value <= observed for value in null_dots) + 1) / 8,
                (sum(value >= observed for value in null_dots) + 1) / 8,
            ))
            self.assertFalse(row.permutation_exact)
            self.assertTrue(row.permutation_add_one_correction)
            self.assertEqual(row.permutation_n_resamples_actual, 7)
            self.assertAlmostEqual(row.p_permutation, expected, delta=1e-12)

    def test_common_positive_scaling_and_row_reordering_preserve_ranks_and_permutations(self):
        original = master_fixture()
        transformed = original.iloc[[7, 2, 5, 0, 6, 1, 4, 3]].copy()
        transformed["mean"] *= 8
        outputs = [permutation.run_master_spearman_permutation(
            master, include_network_means=False, n_permutations=7, seed=42, batch_size=3,
        ).set_index("x").sort_index() for master in [original, transformed]]
        np.testing.assert_allclose(outputs[0][["rho", "p_value", "p_permutation"]],
                                   outputs[1][["rho", "p_value", "p_permutation"]],
                                   rtol=1e-12, atol=1e-12)
        for feature in outputs[0].index:
            for column in ["permutation_null_distribution", "permutation_fixed_x_ranks",
                           "permutation_data_y_ranks"]:
                np.testing.assert_allclose(json.loads(outputs[0].loc[feature, column]),
                                           json.loads(outputs[1].loc[feature, column]),
                                           rtol=1e-12, atol=1e-12)
            self.assertEqual(outputs[0].loc[feature, "permutation_sample_keys"],
                             outputs[1].loc[feature, "permutation_sample_keys"])

    def test_nearby_float64_values_remain_distinct_while_exact_ties_share_a_rank(self):
        values = [1.0, np.nextafter(1.0, 2.0), 1.0, 2.0]
        outcomes = [1, 1, 3, 2]
        # x average ranks are (1.5, 3, 1.5, 4), not ranks obtained by
        # grouping numbers merely because they are within an allclose tolerance.
        x = (-2, 1, -2, 3)
        expected = dot(x, Y_CONTRASTS) / math.sqrt(dot(x, x) * dot(Y_CONTRASTS, Y_CONTRASTS))
        for module in [regular, permutation]:
            result = module.run_spearman(pd.DataFrame({"x": values, "y": outcomes}), y="y", x="x")
            self.assertAlmostEqual(result["rho"].iloc[0], expected, delta=1e-12)

    def test_bilateral_network_means_weight_each_roi_equally(self):
        table = pd.DataFrame({
            f"{FIELD}_7Networks_LH_Vis_small": [2.0, 5.0],
            f"{FIELD}_7Networks_LH_Vis_large": [6.0, 11.0],
            f"{FIELD}_7Networks_RH_Vis": [20.0, 14.0],
        })
        for network in ["SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]:
            table[f"{FIELD}_7Networks_LH_{network}"] = [3.0, 7.0]
            table[f"{FIELD}_7Networks_RH_{network}"] = [9.0, 1.0]
        original = table.copy(deep=True)
        for module in [regular, permutation]:
            output = module.add_network_means_both_hemis(table, field_name=FIELD)
            np.testing.assert_allclose(output[f"{FIELD}_Vis_both_hemis"], [28 / 3, 10],
                                       rtol=1e-12, atol=1e-12)
            self.assertEqual(output[f"{FIELD}_SomMot_both_hemis"].tolist(), [6, 4])
            # Hypothetical ROI sizes 1,100,1 would produce a different pooled mean.
            self.assertNotAlmostEqual(output[f"{FIELD}_Vis_both_hemis"].iloc[0],
                                      (2 + 600 + 20) / 102)
        pd.testing.assert_frame_equal(table, original)


if __name__ == "__main__":
    unittest.main()
