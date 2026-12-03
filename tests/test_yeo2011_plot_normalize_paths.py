"""Artifact checks for RESULTS_DIR ROI normalization and plotting outputs."""

from pathlib import Path
import os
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
from networks import mni_yeo2011_plot_correlations as roi_plotting
from cli.yeo2011 import mni_yeo2011_plot_correlations as plotting_cli
from cli.yeo2011 import mni_yeo2011_normalize_brain as normalizer_cli


class _Display:
    def savefig(self, filename, **kwargs):
        Path(filename).write_bytes(b"synthetic plot")

    def close(self):
        pass


class TestRoiNormalizationPaths(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.results = self.root / "results"
        environment = patch.dict(os.environ, {"RESULTS_DIR": str(self.results)})
        environment.start()
        self.addCleanup(environment.stop)
        self.analysis = self.results / "example"

    def test_legacy_input_uses_canonical_results_output(self):
        field_path = self.root / "field.nii.gz"
        field = np.arange(8, dtype=np.float32).reshape((2, 2, 2))
        nib.save(nib.Nifti1Image(field, np.eye(4)), field_path)
        source_path = self.root / "legacy_master.csv"
        master = pd.DataFrame({
            "field_name": ["magnE_mean"] * 2,
            "full_file_path": [str(field_path)] * 2,
            "mean": [3.0, 6.0],
            "n_voxels": [2, 4],
            "person_id": ["same_patient"] * 2,
            "series_num": [1, 2],
        })
        master.to_csv(source_path, index=False)
        normalizer_cli.main([
            "--analysis-name", "example", "--master-path", str(source_path),
        ])
        output = self.analysis / "data" / (
            "yeo2011_magnE_mean_series_ROI_master_"
            "normed_brain_magnE_mean_mean.csv"
        )
        saved = pd.read_csv(output)
        np.testing.assert_allclose(saved["mean"], [0.75, 1.5])
        np.testing.assert_allclose(saved["mean_raw"], [3, 6])
        # Background zero is excluded: mean(1, 2, ..., 7) = 4.
        np.testing.assert_allclose(saved["whole_brain_mean"], [4, 4])
        self.assertEqual(saved["whole_brain_n_voxels"].tolist(), [7, 7])
        self.assertTrue(saved["normalization_domain"].eq("gmwm_nonzero").all())
        self.assertTrue(saved["normalization_mask_path"].isna().all())
        self.assertEqual(saved["n_voxels"].tolist(), [2, 4])
        self.assertEqual(saved["series_num"].tolist(), [1, 2])
        self.assertTrue(saved["raw_master_path"].eq(str(source_path)).all())
        pd.testing.assert_frame_equal(pd.read_csv(source_path), master)
        self.assertFalse(source_path.with_name(
            "legacy_master_normed_brain_magnE_mean_mean.csv"
        ).exists())

    def test_same_grid_fields_use_their_own_support_and_each_path_loads_once(self):
        first = self.root / "first.nii.gz"
        second = self.root / "second.nii.gz"
        nib.save(nib.Nifti1Image(np.array([2, 4, 0, 0, 0, 0, 0, 0], dtype=float)
                                .reshape((2, 2, 2)), np.eye(4)), first)
        nib.save(nib.Nifti1Image(np.array([0, 0, 0, 8, 0, 0, 0, 0], dtype=float)
                                .reshape((2, 2, 2)), np.eye(4)), second)
        master = pd.DataFrame({
            "field_name": ["magnE_mean"] * 4,
            "full_file_path": [str(first), str(second), str(first), str(second)],
            "mean": [3.0, 8.0, 6.0, 4.0],
        })
        with patch.object(normalizer, "load_scalar_img", wraps=normalizer.load_scalar_img) as load:
            normalized = normalizer.normalize_master(master)
        self.assertEqual(load.call_count, 2)
        self.assertEqual({call.args[0] for call in load.call_args_list}, {str(first), str(second)})
        np.testing.assert_allclose(normalized["whole_brain_mean"], [3, 8, 3, 8])
        self.assertEqual(normalized["whole_brain_n_voxels"].tolist(), [2, 1, 2, 1])
        np.testing.assert_allclose(normalized["mean"], [1, 1, 2, 0.5])

    def test_singleton_fourth_dimension_is_supported(self):
        path = self.root / "singleton.nii.gz"
        values = np.array([0, 2, 6, 0, 0, 0, 0, 0], dtype=float).reshape((2, 2, 2, 1))
        nib.save(nib.Nifti1Image(values, np.eye(4)), path)
        normalized = normalizer.normalize_master(pd.DataFrame({
            "field_name": ["magnE_mean"], "full_file_path": [str(path)], "mean": [8.0],
        }))
        self.assertEqual(normalized["whole_brain_mean"].iloc[0], 4)
        self.assertEqual(normalized["whole_brain_n_voxels"].iloc[0], 2)
        self.assertEqual(normalized["mean"].iloc[0], 2)

    def test_roi_mean_division_matches_dividing_voxels_with_roi_zeros_retained(self):
        path = self.root / "field.nii.gz"
        field = np.array([0, 2, 4, 6, 0, 0, 0, 0], dtype=float).reshape((2, 2, 2))
        nib.save(nib.Nifti1Image(field, np.eye(4)), path)
        master = pd.DataFrame({
            "field_name": ["magnE_mean"] * 2, "full_file_path": [str(path)] * 2,
            "mean": [2.0, 3.0], "n_voxels": [3, 2], "median": [2.0, 3.0],
        })
        normalized = normalizer.normalize_master(master)
        # Nonzero GM+WM values (2, 4, 6) have mean 4. This legacy-style
        # master also checks normalization of ROI means that include zeros.
        divided_voxels = field.ravel() / 4
        expected = [divided_voxels[[0, 1, 2]].mean(), divided_voxels[[3, 4]].mean()]
        np.testing.assert_allclose(normalized["mean"], expected)
        np.testing.assert_allclose(normalized["whole_brain_mean"], [4, 4])
        self.assertEqual(normalized["n_voxels"].tolist(), [3, 2])
        np.testing.assert_allclose(normalized["median"], master["median"])

    def test_empty_nonfinite_and_nonpositive_gmwm_means_are_rejected(self):
        path = self.root / "invalid.nii.gz"
        master = pd.DataFrame({
            "field_name": ["magnE_mean"], "full_file_path": [str(path)], "mean": [1.0],
        })
        cases = {
            "all zero": [0, 0], "NaN": [2, np.nan],
            "positive infinity": [2, np.inf], "negative infinity": [2, -np.inf],
            "negative mean": [-2, -4], "zero mean": [-2, 2],
            "overflowing mean": [1e308, 1e308],
        }
        for label, values in cases.items():
            with self.subTest(label=label):
                field = np.array([*values, 0, 0, 0, 0, 0, 0], dtype=float).reshape((2, 2, 2))
                nib.save(nib.Nifti1Image(field, np.eye(4)), path)
                with self.assertRaises(ValueError), np.errstate(over="ignore"):
                    normalizer.normalize_master(master)

    def test_reject_output_escape_before_reading_images_or_csv(self):
        for output in (
            self.root / "wrong.csv",
            self.results / "other_analysis" / "wrong.csv",
        ):
            with self.subTest(output=output), patch.object(
                normalizer_cli, "normalize_master"
            ) as normalize, patch.object(normalizer.pd, "read_csv") as read:
                with self.assertRaises(ValueError):
                    normalizer_cli.main([
                        "--analysis-name", "example",
                        "--master-path", str(self.root / "missing.csv"),
                        "--output-path", str(output),
                    ])
                normalize.assert_not_called()
                read.assert_not_called()

    def test_reject_normalized_csv_symlink_before_reading(self):
        output = self.analysis / "data" / "normalized.csv"
        output.parent.mkdir(parents=True)
        outside = self.root / "outside.csv"
        outside.write_text("keep")
        output.symlink_to(outside)
        with patch.object(normalizer_cli, "normalize_master") as normalize:
            with self.assertRaises(ValueError):
                normalizer_cli.main([
                    "--analysis-name", "example",
                    "--master-path", str(self.root / "missing.csv"),
                    "--output-path", str(output),
                ])
            normalize.assert_not_called()
        self.assertEqual(outside.read_text(), "keep")


class TestRoiPlotPaths(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.results = self.root / "results"
        environment = patch.dict(os.environ, {"RESULTS_DIR": str(self.results)})
        environment.start()
        self.addCleanup(environment.stop)
        self.analysis = self.results / "example"
        self.output = self.analysis / "plots" / "raw"
        labels = np.zeros((5, 5, 5), dtype=np.int16)
        labels[:2] = 1
        labels[3:] = 2
        self.atlas = nib.Nifti1Image(labels, np.eye(4))
        self.atlas_path = self.root / "atlas.nii.gz"
        self.template_path = self.root / "template.nii.gz"
        self.lut_path = self.root / "atlas.txt"
        nib.save(self.atlas, self.atlas_path)
        nib.save(nib.Nifti1Image(np.ones((5, 5, 5)), np.eye(4)), self.template_path)
        self.lut_path.write_text(
            "1 7Networks_LH_Vis_1\n2 7Networks_RH_Vis_1\n"
        )
        self.results_frame = roi_plotting.annotate_correlation_features(pd.DataFrame({
            "x": [
                "magnE_mean_7Networks_LH_Vis_1",
                "magnE_mean_7Networks_RH_Vis_1",
                "magnE_mean_Vis_both_hemis",
            ],
            "y": ["cgi_change"] * 3,
            "n": [5] * 3,
            "rho": [0.0, -0.5, 0.75],
            "p_value": [1, 0.4, 0.2],
            "p_permutation": [1, 0.5, 0.3],
            "n_permutations": [9999] * 3,
            "permutation_seed": [42] * 3,
            "field_name": ["magnE_mean"] * 3,
            "metric": ["mean"] * 3,
            "model_type": ["skin"] * 3,
            "step": ["step_0"] * 3,
        }))

    def arguments(self, source):
        return [
            "--analysis-name", "example", "--correlations-path", str(source),
            "--atlas-path", str(self.atlas_path), "--lut-path", str(self.lut_path),
            "--template-path", str(self.template_path), "--no-overviews", "--dpi", "30",
        ]

    def test_raw_and_normalized_artifacts_preserve_source_parameters(self):
        for normalization, tag in (
            ("raw", "raw"),
            ("brain_mean", "normed_brain_magnE_mean_mean"),
        ):
            with self.subTest(normalization=normalization):
                frame = self.results_frame.copy()
                frame["normalization"] = normalization
                frame["normalization_tag"] = tag
                frame["roi_sampling_domain"] = "atlas_intersect_gmwm_nonzero"
                frame["roi_sampling_rule"] = "atlas label != 0 and field != 0"
                if normalization == "brain_mean":
                    frame["normalization_domain"] = "gmwm_nonzero"
                    frame["normalization_mask_rule"] = "field != 0"
                source = self.root / f"legacy_{tag}.csv"
                frame.to_csv(source, index=False)
                with patch.object(
                    roi_plotting.plotting, "plot_stat_map", return_value=_Display()
                ) as render:
                    plotting_cli.main(self.arguments(source))
                self.assertEqual(render.call_count, 2)
                self.assertIsNone(render.call_args.kwargs["threshold"])
                self.assertEqual(render.call_args.kwargs["vmin"], -1)
                self.assertEqual(render.call_args.kwargs["vmax"], 1)
                output = self.analysis / "plots" / tag
                manifest = pd.read_csv(output / "plot_manifest.csv")
                self.assertEqual(len(manifest), 2)
                self.assertTrue(manifest["normalization_tag"].eq(tag).all())
                self.assertTrue(manifest["roi_sampling_domain"].eq("atlas_intersect_gmwm_nonzero").all())
                self.assertTrue(manifest["correlations_path"].eq(str(source)).all())
                if normalization == "brain_mean":
                    self.assertTrue(manifest["normalization_domain"].eq("gmwm_nonzero").all())
                    self.assertTrue(manifest["normalization_mask_rule"].eq("field != 0").all())
                for row in manifest.itertuples():
                    for filename in (row.csv, row.png, row.nifti):
                        self.assertTrue(Path(filename).is_file())
                        self.assertTrue(Path(filename).is_relative_to(output))
                    saved = pd.read_csv(row.csv)
                    self.assertTrue(saved["roi_sampling_domain"].eq("atlas_intersect_gmwm_nonzero").all())
                    self.assertTrue(saved["n_permutations"].eq(9999).all())
                    self.assertTrue(saved["permutation_seed"].eq(42).all())
                    if normalization == "brain_mean":
                        self.assertTrue(saved["normalization_domain"].eq("gmwm_nonzero").all())
                        self.assertTrue(saved["normalization_mask_rule"].eq("field != 0").all())
                    np.testing.assert_allclose(
                        saved["p_permutation"],
                        frame.set_index("x").loc[saved["x"], "p_permutation"],
                    )
                    data = nib.load(row.nifti).get_fdata()
                    expected = [0, -0.5] if row.n_features == 2 else [0.75, 0.75]
                    np.testing.assert_allclose(data[[0, 4], 0, 0], expected)
                self.assertEqual(len(roi_plotting.plt.get_fignums()), 0)

    def test_reject_every_map_symlink_before_writing_any_artifacts(self):
        atlas, labels, metadata = roi_plotting.load_label_atlas(
            self.atlas_path, self.lut_path
        )
        jobs, _ = roi_plotting.build_plot_jobs(
            atlas, labels, metadata, "magnE_mean", plot_overviews=False
        )
        for extension in ("csv", "png", "nifti"):
            with self.subTest(extension=extension):
                output = self.output / extension
                paths = roi_plotting.map_output_paths(
                    output, jobs[-1], field_name="magnE_mean", metric="mean",
                    outcome="cgi_change", model_type="skin", step="step_0",
                    analysis_name="example",
                )
                outside = self.root / f"outside_{extension}"
                outside.write_text("keep")
                paths[extension].parent.mkdir(parents=True)
                paths[extension].symlink_to(outside)
                with patch.object(roi_plotting.plotting, "plot_stat_map") as render:
                    with self.assertRaises(ValueError):
                        roi_plotting.plot_correlation_configurations(
                            self.results_frame, atlas_path=self.atlas_path,
                            lut_path=self.lut_path, template_path=self.template_path,
                            output_dir=output, plot_overviews=False,
                            analysis_name="example",
                        )
                    render.assert_not_called()
                self.assertEqual(outside.read_text(), "keep")
                self.assertEqual(len(list(output.rglob("*.*"))), 1)

    def test_reject_manifest_symlink_before_plotting(self):
        self.output.mkdir(parents=True)
        outside = self.root / "outside.csv"
        outside.write_text("keep")
        (self.output / "plot_manifest.csv").symlink_to(outside)
        source = self.root / "legacy.csv"
        self.results_frame.to_csv(source, index=False)
        with patch.object(plotting_cli, "plot_correlation_configurations") as render:
            with self.assertRaises(ValueError):
                plotting_cli.main(self.arguments(source))
            render.assert_not_called()
        self.assertEqual(outside.read_text(), "keep")

    def test_reject_other_analysis_output_before_loading_input(self):
        with patch.object(plotting_cli, "load_correlation_results") as load:
            with self.assertRaises(ValueError):
                plotting_cli.main(self.arguments(self.root / "missing.csv") + [
                    "--output-dir", str(self.results / "different" / "plots"),
                ])
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
