"""Numerical contracts for atlas ROIs intersected with nonzero GM/WM support.

These tests use synthetic images and do not load clinical datasets or submit jobs.
"""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import nibabel as nib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from networks import mni_yeo2011_normalize_brain as normalizer
from networks import mni_yeo2011_prep_data as prep


class TestYeo2011RoiSupport(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="yeo_roi_support_")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.names = [
            "7Networks_LH_Vis_1", "7Networks_RH_Vis_1", "7Networks_LH_Default_1",
        ]
        labels = np.zeros((3, 2, 2), dtype=np.int16)
        for plane in range(3):
            labels[plane] = plane + 1
        self.atlas_path = self.root / "atlas.nii.gz"
        self.lut_path = self.root / "atlas.txt"
        nib.save(nib.Nifti1Image(labels, np.eye(4)), self.atlas_path)
        self.lut_path.write_text("".join(
            f"{label} {name}\n" for label, name in enumerate(self.names, start=1)
        ))

    def save_field(self, name, values, affine=None):
        values = np.asarray(values, dtype=float)
        if values.ndim == 1:
            values = values.reshape((3, 2, 2))
        path = self.root / f"{name}.nii.gz"
        nib.save(nib.Nifti1Image(values, np.eye(4) if affine is None else affine), path)
        return path

    def extract(self, paths, index=None):
        frame = pd.DataFrame({"full_file_path": [str(path) for path in paths]}, index=index)
        return prep.extract_region_stats(frame, self.atlas_path, self.lut_path)

    def column(self, statistics, statistic, region):
        return statistics[statistic][f"E_{statistic}_{self.names[region]}"]

    def series(self, paths):
        return pd.DataFrame({
            "person_id": [f"person_{index}" for index in range(len(paths))],
            "series_num": list(range(1, len(paths) + 1)),
            "full_file_path": [str(path) for path in paths],
            "model_type": ["skin_single"] * len(paths),
            "step": ["step_0"] * len(paths),
            "field_name": ["magnE_mean"] * len(paths),
            "cgi_start": [4.0] * len(paths), "cgi_end": [2.0] * len(paths),
            "cgi_change": [2.0] * len(paths),
        })

    def master(self, series):
        with patch.object(prep, "load_series_tables", return_value={
            ("skin_single", "step_0"): series,
        }):
            master = prep.build_series_roi_master(
                fn_query="unused.csv", fn_cgi="unused.xlsx",
                atlas_path=self.atlas_path, lut_path=self.lut_path, subject_scan_map={},
            )
        return prep.parse_roi_metadata(master)

    def test_zeros_are_excluded_from_every_statistic_and_coverage_counts_them(self):
        path = self.save_field("partial", [0, 0, 2, 8, 0, 0, 4, 0, 0, 0, 0, 0])
        statistics = self.extract([path])
        expected = {
            "mean": 5.0, "mode": 2.0, "median": 5.0, "min": 2.0, "max": 8.0,
            "95th_percentile": 7.7, "99th_percentile": 7.94,
            "n_voxels": 2, "n_voxels_atlas": 4, "coverage_fraction": 0.5,
        }
        for statistic, value in expected.items():
            with self.subTest(statistic=statistic):
                np.testing.assert_allclose(self.column(statistics, statistic, 0).iloc[0],
                                           value, rtol=1e-12, atol=1e-12)
        self.assertEqual(self.column(statistics, "mean", 1).iloc[0], 4)
        self.assertEqual(self.column(statistics, "n_voxels", 1).iloc[0], 1)
        self.assertEqual(self.column(statistics, "coverage_fraction", 1).iloc[0], 0.25)
        # The third ROI remains present although this field has no support there.
        self.assertEqual(self.column(statistics, "n_voxels", 2).iloc[0], 0)
        self.assertEqual(self.column(statistics, "n_voxels_atlas", 2).iloc[0], 4)
        self.assertEqual(self.column(statistics, "coverage_fraction", 2).iloc[0], 0)
        self.assertTrue(np.isnan(self.column(statistics, "mean", 2).iloc[0]))

    def test_identical_grids_keep_foreground_and_roi_ids_specific_to_each_field(self):
        first = self.save_field("first", [2, 6, 0, 0, 0, 0, 10, 0, 4, 0, 0, 0])
        second = self.save_field("second", [0, 0, 9, 0, 3, 3, 0, 0, 0, 0, 0, 8])
        index = pd.Index([7, 7], name="simulation")
        statistics = self.extract([first, second], index=index)
        for statistic, frame in statistics.items():
            pd.testing.assert_index_equal(frame.index, index)
            self.assertEqual(frame.columns.tolist(), [
                f"E_{statistic}_{name}" for name in self.names
            ])
        for region, means, counts in [(0, [4, 9], [2, 1]),
                                       (1, [10, 3], [1, 2]), (2, [4, 8], [1, 1])]:
            np.testing.assert_allclose(self.column(statistics, "mean", region), means)
            self.assertEqual(self.column(statistics, "n_voxels", region).tolist(), counts)
            np.testing.assert_allclose(self.column(statistics, "n_voxels_atlas", region), [4, 4])
            np.testing.assert_allclose(self.column(statistics, "coverage_fraction", region),
                                       np.asarray(counts) / 4)

    def test_resampled_labels_and_returning_grid_have_hand_computed_counts(self):
        first = self.save_field("grid_a", [2, 6, 0, 0, 0, 0, 10, 0, 4, 0, 0, 0])
        # World x coordinates .1, .6, 1.1, 1.6 sample atlas planes 0, 1, 1, 2
        # by nearest neighbor, away from half-voxel ties. Label counts are 4, 8, 4.
        affine = np.diag([0.5, 1.0, 1.0, 1.0])
        affine[0, 3] = 0.1
        middle = self.save_field("grid_b", np.array([
            2, 0, 0, 0, 4, 4, 0, 0, 8, 0, 0, 0, 16, 0, 0, 0,
        ]).reshape((4, 2, 2)), affine=affine)
        last = self.save_field("grid_a_again", [0, 0, 9, 0, 3, 3, 0, 0, 0, 0, 0, 8])
        statistics = self.extract([first, middle, last])
        for region, means, counts, atlas_counts in [
            (0, [4, 2, 9], [2, 1, 1], [4, 4, 4]),
            (1, [10, 16 / 3, 3], [1, 3, 2], [4, 8, 4]),
            (2, [4, 16, 8], [1, 1, 1], [4, 4, 4]),
        ]:
            with self.subTest(region=region):
                np.testing.assert_allclose(self.column(statistics, "mean", region), means,
                                           rtol=1e-12, atol=1e-12)
                self.assertEqual(self.column(statistics, "n_voxels", region).tolist(), counts)
                self.assertEqual(self.column(statistics, "n_voxels_atlas", region).tolist(), atlas_counts)
                np.testing.assert_allclose(self.column(statistics, "coverage_fraction", region),
                                           np.asarray(counts) / atlas_counts, rtol=1e-12, atol=1e-12)

    def test_singleton_fourth_dimension_preserves_roi_statistics(self):
        values = np.array([0, 0, 2, 8, 0, 0, 4, 0, 0, 0, 0, 6]).reshape((3, 2, 2))
        plain = self.save_field("three_dimensional", values)
        singleton = self.save_field("singleton", values[..., None])
        plain_stats, singleton_stats = self.extract([plain]), self.extract([singleton])
        for statistic in plain_stats:
            pd.testing.assert_frame_equal(plain_stats[statistic], singleton_stats[statistic],
                                          check_exact=True)

    def test_power_of_two_scaling_and_extra_zero_background_preserve_normalized_means(self):
        values = np.array([0, 0, 2, 8, 0, 0, 4, 0, 0, 0, 0, 6, 0, 0, 0, 10])
        values = values.reshape((4, 2, 2))
        original = self.save_field("original", values)
        scaled = self.save_field("scaled", values * 8)
        padded = self.save_field("padded", np.pad(values, ((0, 2), (0, 0), (0, 0))))
        statistics = self.extract([original, scaled, padded])
        for statistic, table in statistics.items():
            with self.subTest(statistic=statistic):
                factor = 1 if statistic in {"n_voxels", "n_voxels_atlas", "coverage_fraction"} else 8
                np.testing.assert_allclose(table.iloc[1], table.iloc[0] * factor,
                                           rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(table.iloc[2], table.iloc[0], rtol=1e-12, atol=1e-12)
        raw = self.master(self.series([original, scaled, padded]))
        normalized = normalizer.normalize_master(raw)
        np.testing.assert_allclose(normalized["whole_brain_mean"], [6] * 3 + [48] * 3 + [6] * 3,
                                   rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(normalized["mean"], [5 / 6, 4 / 6, 1] * 3,
                                   rtol=1e-12, atol=1e-12)

    def test_all_zero_fields_and_regions_absent_from_the_grid_remain_distinguishable(self):
        for name, shape in [("all_zero", (3, 2, 2)), ("missing_last_roi", (2, 2, 2))]:
            with self.subTest(name=name):
                path = self.save_field(name, np.zeros(shape))
                statistics = self.extract([path])
                for region in range(3):
                    self.assertEqual(self.column(statistics, "n_voxels", region).iloc[0], 0)
                    for statistic in ["mean", "mode", "median", "min", "max",
                                      "95th_percentile", "99th_percentile"]:
                        self.assertTrue(np.isnan(self.column(statistics, statistic, region).iloc[0]))
                    absent = name == "missing_last_roi" and region == 2
                    self.assertEqual(self.column(statistics, "n_voxels_atlas", region).iloc[0],
                                     0 if absent else 4)
                    coverage = self.column(statistics, "coverage_fraction", region).iloc[0]
                    self.assertTrue(np.isnan(coverage) if absent else coverage == 0)

    def test_nonfinite_values_are_rejected_before_foreground_filtering(self):
        for value in [np.nan, np.inf, -np.inf]:
            with self.subTest(value=value):
                values = np.zeros((3, 2, 2))
                values[0, 0, 0] = 2
                values[2, 1, 1] = value
                path = self.save_field("nonfinite", values)
                with self.assertRaises(ValueError):
                    self.extract([path])

    def test_master_preserves_series_order_clinical_metadata_and_roi_names(self):
        first = self.save_field("first", [2, 6, 0, 0, 0, 0, 10, 0, 4, 0, 0, 0])
        second = self.save_field("second", [0, 0, 9, 0, 3, 3, 0, 0, 0, 0, 0, 8])
        series = self.series([second, first, first])
        series["person_id"] = ["person_b", "person_a", "person_b"]
        series["series_num"] = [2, 1, 3]
        series["clinical_note"] = ["second field", "first field", "reused field"]
        original = series.copy(deep=True)
        master = self.master(series)
        self.assertEqual(master["person_id"].tolist(), ["person_b"] * 3 + ["person_a"] * 3 + ["person_b"] * 3)
        self.assertEqual(master["series_num"].tolist(), [2] * 3 + [1] * 3 + [3] * 3)
        self.assertEqual(master["clinical_note"].tolist(), ["second field"] * 3 + ["first field"] * 3 + ["reused field"] * 3)
        self.assertEqual(master["roi_org"].tolist(), self.names * 3)
        self.assertEqual(master["roi"].tolist(), ["1"] * 9)
        self.assertEqual(master["n_voxels"].tolist(), [1, 2, 1, 2, 1, 1, 2, 1, 1])
        self.assertEqual(master["n_voxels_atlas"].tolist(), [4] * 9)
        np.testing.assert_allclose(master["coverage_fraction"], master["n_voxels"] / 4)
        self.assertTrue(master["roi_sampling_domain"].eq("atlas_intersect_gmwm_nonzero").all())
        self.assertTrue(master["roi_sampling_rule"].eq("atlas label != 0 and field != 0").all())
        pd.testing.assert_frame_equal(series, original)

    def test_selected_roi_means_match_voxel_normalization_by_global_nonzero_mean(self):
        # The last plane is outside the atlas but contributes to the global
        # GM/WM mean, which is (2 + 8 + 4 + 6 + 10) / 5 = 6.
        values = np.array([0, 0, 2, 8, 0, 0, 4, 0, 0, 0, 0, 6, 0, 0, 0, 10], dtype=float)
        values = values.reshape((4, 2, 2))
        path = self.save_field("global_support", values)
        raw = self.master(self.series([path]))
        normalized = normalizer.normalize_master(raw)
        np.testing.assert_allclose(raw["mean"], [5, 4, 6])
        np.testing.assert_allclose(normalized["whole_brain_mean"], [6] * 3)
        self.assertEqual(normalized["whole_brain_n_voxels"].tolist(), [5] * 3)
        divided_voxels = values / 6
        expected = [divided_voxels[plane][values[plane] != 0].mean() for plane in range(3)]
        np.testing.assert_allclose(normalized["mean"], expected)
        for column in ["n_voxels", "n_voxels_atlas", "coverage_fraction", "roi_sampling_domain"]:
            pd.testing.assert_series_equal(normalized[column], raw[column])


if __name__ == "__main__":
    unittest.main()
