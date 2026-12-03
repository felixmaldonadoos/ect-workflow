"""Atlas-neutral keyed inference, with independent tie/permutation oracles."""

from itertools import permutations
import json
import math
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from simnibs_parcel_analysis.correlations import correlate_predictors, run_spearman


def inputs():
    keys = pd.MultiIndex.from_tuples(
        [("person-a", 1), ("person-a", 2), ("person-b", 1), ("person-c", 1)],
        names=["person_id", "series_num"],
    )
    x = pd.DataFrame({"opaque_label.with_under_scores": [2, 4, 4, 9]}, index=keys)
    return x, pd.Series([1, 1, 3, 2], index=keys, name="cgi_change")


class TestSharedCorrelations(unittest.TestCase):
    def test_skip_permutations_keeps_ordinary_inference_without_rng_or_shuffles(self):
        x, y = inputs()
        x["second_feature"] = 10 * x.iloc[:, 0]
        with (
            patch("simnibs_parcel_analysis.correlations.permutation_test",
                  side_effect=AssertionError("Permutation inference must be skipped")) as permutation,
            patch("simnibs_parcel_analysis.correlations.np.random.default_rng",
                  side_effect=AssertionError("No RNG should be constructed")) as rng,
        ):
            audit = correlate_predictors(
                x.iloc[[2, 0, 3, 1]], y.iloc[[1, 3, 0, 2]],
                n_permutations=7, seed=42, batch_size=3, skip_permutations=True,
            )
        permutation.assert_not_called()
        rng.assert_not_called()
        self.assertEqual(audit.results.x.tolist(), x.columns.tolist())
        self.assertEqual(audit.results.n.tolist(), [4, 4])
        # The hand-calculated tied-rank contrast dot product is 9 / 18;
        # with n=4 the ordinary two-sided p-value is 1 - abs(rho).
        np.testing.assert_allclose(audit.results.rho, [0.5, 0.5], atol=1e-12)
        np.testing.assert_allclose(audit.results.p_value, [0.5, 0.5], atol=1e-12)
        self.assertFalse(audit.results.permutation_enabled.any())
        self.assertEqual(audit.results.permutation_n_resamples_requested.tolist(), [7, 7])
        self.assertEqual(audit.results.permutation_n_resamples_actual.tolist(), [0, 0])
        self.assertEqual(audit.results.permutation_batch_effective.tolist(), [0, 0])
        for column in (
            "p_permutation", "permutation_statistic", "permutation_exact",
            "permutation_add_one_correction", "permutation_rng_bit_generator",
            "permutation_rng_initial_state",
        ):
            self.assertEqual(audit.results[column].tolist(), [None, None])
        self.assertEqual(audit.null_distributions.shape, (2, 0))
        pd.testing.assert_index_equal(audit.sample_keys, x.index)
        np.testing.assert_allclose(audit.x_ranks[:, 0], np.asarray([-3, 0, 0, 3]) / math.sqrt(18))
        np.testing.assert_array_equal(audit.x_ranks[:, 0], audit.x_ranks[:, 1])
        np.testing.assert_allclose(audit.y_ranks, np.asarray([-2, -2, 3, 1]) / math.sqrt(18))
        # Sidecar metadata must retain JSON nulls, rather than nonstandard NaN.
        json.dumps(audit.results.to_dict(orient="records"), allow_nan=False)

    def test_composite_keys_and_independent_exact_tied_rank_oracle(self):
        x, y = inputs()
        audit = correlate_predictors(x, y, n_permutations=25, batch_size=7)
        # Twice the centered average ranks, computed independently by hand.
        xr = (-3, 0, 0, 3)
        yr = (-2, -2, 3, 1)
        denominator = math.sqrt(sum(a * a for a in xr) * sum(b * b for b in yr))
        observed = sum(a * b for a, b in zip(xr, yr))
        null_dots = [sum(a * b for a, b in zip(xr, order)) for order in permutations(yr)]
        expected_p = min(1, 2 * min(
            sum(value <= observed for value in null_dots) / 24,
            sum(value >= observed for value in null_dots) / 24,
        ))
        row = audit.results.iloc[0]
        self.assertEqual(row.x, x.columns[0])
        self.assertEqual(row.y, y.name)
        self.assertEqual(row.n, 4)
        self.assertAlmostEqual(row.rho, observed / denominator, delta=1e-12)
        self.assertAlmostEqual(row.p_value, 1 - abs(observed / denominator), delta=1e-12)
        self.assertAlmostEqual(row.p_permutation, expected_p, delta=1e-12)
        self.assertTrue(row.permutation_exact)
        self.assertFalse(row.permutation_add_one_correction)
        self.assertEqual(row.permutation_n_resamples_actual, 24)
        self.assertEqual(audit.null_distributions.shape, (1, 24))
        np.testing.assert_allclose(
            sorted(audit.null_distributions[0]), sorted(value / denominator for value in null_dots),
            atol=1e-12, rtol=1e-12,
        )
        pd.testing.assert_index_equal(audit.sample_keys, x.index)

    def test_key_alignment_and_row_order_preserve_seeded_nulls(self):
        x, y = inputs()
        before_x, before_y = x.copy(deep=True), y.copy(deep=True)
        baseline = correlate_predictors(x, y, n_permutations=7, seed=42, batch_size=3)
        shuffled = correlate_predictors(
            x.iloc[[2, 0, 3, 1]], y.iloc[[1, 3, 0, 2]],
            n_permutations=7, seed=42, batch_size=3,
        )
        pd.testing.assert_frame_equal(baseline.results, shuffled.results)
        np.testing.assert_array_equal(baseline.null_distributions, shuffled.null_distributions)
        np.testing.assert_array_equal(baseline.x_ranks, shuffled.x_ranks)
        np.testing.assert_array_equal(baseline.y_ranks, shuffled.y_ranks)
        pd.testing.assert_frame_equal(x, before_x)
        pd.testing.assert_series_equal(y, before_y)

    def test_shared_shuffles_and_monte_carlo_add_one(self):
        x, y = inputs()
        x["same_ranks"] = 10 * x.iloc[:, 0]
        audit = correlate_predictors(x, y, n_permutations=7, seed=9, batch_size=3)
        np.testing.assert_array_equal(audit.null_distributions[0], audit.null_distributions[1])
        observed = 9  # Integer rank contrast dot product in the fixture above.
        denominator = math.sqrt(18 * 18)
        draws = np.rint(audit.null_distributions[0] * denominator).astype(int)
        p = min(1, 2 * min(
            (sum(draws <= observed) + 1) / 8,
            (sum(draws >= observed) + 1) / 8,
        ))
        self.assertAlmostEqual(audit.results.p_permutation.iloc[0], p, delta=1e-12)
        self.assertFalse(audit.results.permutation_exact.any())
        self.assertTrue(audit.results.permutation_add_one_correction.all())

    def test_missing_extra_duplicate_and_missing_composite_keys_raise(self):
        x, y = inputs()
        variants = [
            (x, y.iloc[:-1]),
            (x.iloc[:-1], y),
            (pd.concat([x, x.iloc[[0]]]), pd.concat([y, y.iloc[[0]]])),
        ]
        bad_keys = x.copy()
        bad_keys.index = pd.MultiIndex.from_tuples(
            [(None, 1), *x.index.tolist()[1:]], names=x.index.names,
        )
        variants.append((bad_keys, y))
        for predictors, outcome in variants:
            with self.subTest(index=predictors.index):
                with self.assertRaisesRegex(ValueError, "keys"):
                    correlate_predictors(predictors, outcome, n_permutations=7)

    def test_invalid_feature_and_outcome_values_raise_with_labels(self):
        x, y = inputs()
        for values in ([2, None, 4, 9], [2, np.inf, 4, 9], [2, "bad", 4, 9],
                       [2, 2, 2, 2], [2, 1j, 4, 9]):
            bad = pd.DataFrame({x.columns[0]: values}, index=x.index)
            with self.subTest(values=values):
                with self.assertRaisesRegex(ValueError, "opaque_label"):
                    correlate_predictors(bad, y, n_permutations=7)
        for values in ([1, None, 3, 2], [1, np.inf, 3, 2], [1, "bad", 3, 2], [1] * 4):
            bad = pd.Series(values, index=y.index, name=y.name)
            with self.subTest(values=values):
                with self.assertRaisesRegex(ValueError, "cgi_change"):
                    correlate_predictors(x, bad, n_permutations=7)

    def test_insufficient_empty_and_duplicate_features_raise(self):
        x, y = inputs()
        for predictors, outcome in [
            (x.iloc[:2], y.iloc[:2]), (x.iloc[:, :0], y),
            (pd.concat([x, x], axis=1), y),
        ]:
            with self.subTest(shape=predictors.shape):
                with self.assertRaises(ValueError):
                    correlate_predictors(predictors, outcome, n_permutations=7)

    def test_invalid_integer_settings_raise(self):
        x, y = inputs()
        for parameter, values in [
            ("n_permutations", [0, -1, 7.5, True]),
            ("batch_size", [0, -1, 2.5, False]),
            ("seed", [-1, 2.5, True]),
        ]:
            for value in values:
                with self.subTest(parameter=parameter, value=value):
                    with self.assertRaisesRegex(ValueError, parameter):
                        correlate_predictors(x, y, **{parameter: value})

    def test_ordinary_api_uses_complete_observations_and_explicit_features(self):
        x, y = inputs()
        table = x.assign(cgi_change=y, unrelated="unused")
        result = run_spearman(table, y=y.name, x=x.columns.tolist())
        self.assertEqual(result.columns.tolist(), ["x", "y", "n", "rho", "rho_abs", "r_squared", "p_value"])
        pd.testing.assert_series_equal(result.rho_abs, result.rho.abs(), check_names=False)
        pd.testing.assert_series_equal(result.r_squared, result.rho ** 2, check_names=False)
        self.assertEqual(result.x.tolist(), x.columns.tolist())
        with self.assertRaises(ValueError):
            run_spearman(table, y=y.name)


if __name__ == "__main__":
    unittest.main()
