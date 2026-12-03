"""Synthetic contracts for optional Yeo ROI extraction debug PNGs."""
from __future__ import annotations

import atexit
import contextlib
import csv
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

# Importing the numerical modules must never create a cache in the source tree
# or the user's home directory, including when this module runs by itself.
_IMPORT_CACHE = None
if not os.environ.get("MPLCONFIGDIR"):
    _IMPORT_CACHE = tempfile.TemporaryDirectory(prefix="yeo-debug-import-cache-")
    atexit.register(_IMPORT_CACHE.cleanup)
    os.environ["MPLCONFIGDIR"] = _IMPORT_CACHE.name
os.environ["MPLBACKEND"] = "Agg"
sys.dont_write_bytecode = True

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import nibabel as nib
import numpy as np
import pandas as pd
from PIL import Image

SOURCE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE / "src"))
sys.path.insert(0, str(SOURCE))
from networks import mni_yeo2011_prep_data as prep
from cli.yeo2011 import mni_yeo2011_prep_data as prep_cli


class TestYeoDebug(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="yeo-debug-test-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.results = self.root / "results"
        self.analysis = self.results / "debug_test"
        self.debug = self.analysis / "debug/roi_extraction"
        environment = patch.dict(os.environ, {
            "RESULTS_DIR": str(self.results),
            "YEO_QUERY_PATH": "query.csv", "YEO_CLINICAL_PATH": "clinical.xlsx",
            "MPLCONFIGDIR": str(self.root / "matplotlib_cache"),
            "MPLBACKEND": "Agg",
        })
        environment.start()
        self.addCleanup(environment.stop)
        # Five centered voxels cover -40,-20,0,20,40 mm on each axis, so all
        # three fixed orthogonal debug cuts lie inside this synthetic image.
        self.affine = np.diag([20.0, 20.0, 20.0, 1.0])
        self.affine[:3, 3] = -40.0
        self.labels = np.zeros((5, 5, 5), dtype=np.int16)
        self.labels[:2, 1:4, 1:4] = 1
        self.labels[3:, 1:4, 1:4] = 2
        self.atlas = self.write_image("atlas.nii.gz", self.labels)
        self.lut = self.root / "atlas.txt"
        self.lut.write_text("1 7Networks_LH_Vis\n2 7Networks_RH_Vis\n")
        self.first_values = np.zeros((5, 5, 5), dtype=np.float64)
        self.first_values[0, 1, 1] = 2.0
        self.first_values[1, 1, 1] = 4.0
        self.first_values[3, 2, 2] = 8.0
        self.first_values[2, 2, 2] = 99.0  # Nonzero field outside the atlas.
        self.second_values = np.zeros((5, 5, 5), dtype=np.float64)
        self.second_values[1, 3, 3] = 6.0
        self.second_values[4, 2, 3] = 12.0
        self.second_values[2, 1, 1] = 77.0
        self.first = self.write_image("inputs/first.nii.gz", self.first_values)
        self.second = self.write_image("inputs/second.nii.gz", self.second_values)

    def write_image(self, relative, values, affine=None):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(values, self.affine if affine is None else affine), path)
        return path

    def extract(self, paths, *, debug_dir=None, atlas=None, index=None):
        frame = pd.DataFrame({"full_file_path": [str(path) for path in paths]}, index=index)
        with contextlib.redirect_stdout(io.StringIO()):
            return prep.extract_region_stats(
                frame, self.atlas if atlas is None else atlas, self.lut,
                debug_dir=debug_dir,
            )

    def manifest(self):
        with (self.debug / "manifest.csv").open(newline="") as stream:
            reader = csv.DictReader(stream)
            rows = list(reader)
            self.assertEqual(reader.fieldnames, ["source_nifti", "png_path", "selected_voxels"])
            return rows

    def assert_sample(self, call, source, values, labels, affine):
        self.assertEqual(call.args, ())
        kwargs = call.kwargs
        self.assertEqual(kwargs["source_path"], source.resolve())
        self.assertTrue(kwargs["output_path"].is_relative_to(self.debug))
        self.assertEqual(kwargs["output_path"].suffix, ".png")
        expected = np.where((labels != 0) & (values != 0), values, 0.0)
        np.testing.assert_array_equal(kwargs["input_img"].get_fdata(), values)
        np.testing.assert_array_equal(kwargs["sampled_img"].get_fdata(), expected)
        np.testing.assert_array_equal(kwargs["aligned_labels_img"].get_fdata(), labels)
        for key in ("input_img", "sampled_img", "aligned_labels_img"):
            np.testing.assert_array_equal(kwargs[key].affine, affine)
        self.assertEqual(kwargs["selected_voxels"], int(np.count_nonzero(expected)))

    def test_on_off_tables_are_exact_and_each_same_grid_image_uses_its_own_selection(self):
        with patch.object(prep, "_save_roi_debug_png") as renderer:
            ordinary = self.extract([self.first, self.second], index=[9, 4])
            renderer.assert_not_called()
            debugged = self.extract([self.first, self.second], debug_dir=self.debug, index=[9, 4])
        self.assertEqual(set(ordinary), set(debugged))
        for statistic in ordinary:
            pd.testing.assert_frame_equal(ordinary[statistic], debugged[statistic], check_exact=True)
        self.assertEqual(renderer.call_count, 2)
        self.assert_sample(renderer.call_args_list[0], self.first, self.first_values, self.labels, self.affine)
        self.assert_sample(renderer.call_args_list[1], self.second, self.second_values, self.labels, self.affine)
        self.assertEqual([int(row["selected_voxels"]) for row in self.manifest()], [3, 2])
        self.assertFalse(list(self.debug.rglob("*.nii*")))
        np.testing.assert_array_equal(nib.load(self.first).get_fdata(), self.first_values)

    def test_debug_projection_uses_nearest_aligned_labels_on_a_different_grid(self):
        coarse_affine = self.affine.copy()
        coarse_affine[:3, :3] *= 2.0
        values = np.full((3, 3, 3), 11.0)
        values[1, 1, 1] = 88.0
        source = self.write_image("coarse.nii.gz", values, coarse_affine)
        with patch.object(prep, "_save_roi_debug_png") as renderer:
            self.extract([self.first, source, self.second], debug_dir=self.debug)
        self.assertEqual(renderer.call_count, 3)
        # These target voxel centers are exactly source indices 0,2,4; no
        # production resampling function is used to construct this reference.
        coarse_labels = self.labels[::2, ::2, ::2]
        self.assert_sample(renderer.call_args_list[1], source, values, coarse_labels, coarse_affine)
        self.assert_sample(renderer.call_args_list[2], self.second, self.second_values, self.labels, self.affine)

    def test_resolved_duplicates_render_once_and_same_basenames_have_distinct_pngs(self):
        first = self.write_image("one/field.nii.gz", self.first_values)
        second = self.write_image("two/field.nii.gz", self.second_values)
        alias = self.root / "alias.nii.gz"
        alias.symlink_to(first)
        with patch.object(prep, "_save_roi_debug_png") as renderer:
            statistics = self.extract([first, alias, second, first], debug_dir=self.debug, index=[7, 7, 2, 1])
        self.assertEqual(statistics["mean"].index.tolist(), [7, 7, 2, 1])
        self.assertEqual(renderer.call_count, 2)
        calls = renderer.call_args_list
        self.assertEqual({call.kwargs["source_path"] for call in calls}, {first.resolve(), second.resolve()})
        outputs = {call.kwargs["output_path"] for call in calls}
        self.assertEqual(len(outputs), 2)
        self.assertTrue(all(path.name.startswith("field") for path in outputs))
        manifest = self.manifest()
        self.assertEqual(len(manifest), 2)
        self.assertEqual({Path(row["png_path"]) for row in manifest}, outputs)

    def test_all_zero_and_no_atlas_voxels_still_emit_zero_debug_images(self):
        labels = np.zeros((5, 5, 5), dtype=np.int16)
        labels[0, 0, 0], labels[4, 4, 4] = 1, 2
        atlas = self.write_image("corner_atlas.nii.gz", labels)
        zero = self.write_image("zero.nii.gz", np.zeros((5, 5, 5)))
        cropped_affine = self.affine.copy()
        cropped_affine[:3, 3] = -20.0
        cropped_values = np.ones((3, 3, 3))
        cropped = self.write_image("no_atlas.nii.gz", cropped_values, cropped_affine)
        with patch.object(prep, "_save_roi_debug_png") as renderer:
            stats = self.extract([zero, cropped], debug_dir=self.debug, atlas=atlas)
        self.assertEqual(renderer.call_count, 2)
        self.assert_sample(renderer.call_args_list[0], zero, np.zeros((5, 5, 5)), labels, self.affine)
        self.assert_sample(renderer.call_args_list[1], cropped, cropped_values, np.zeros((3, 3, 3)), cropped_affine)
        self.assertTrue(np.isnan(stats["mean"].to_numpy()).all())
        self.assertTrue((stats["n_voxels"].to_numpy() == 0).all())
        np.testing.assert_array_equal(stats["n_voxels_atlas"].iloc[0], [1, 1])
        np.testing.assert_array_equal(stats["n_voxels_atlas"].iloc[1], [0, 0])
        self.assertEqual([int(row["selected_voxels"]) for row in self.manifest()], [0, 0])

    def test_nonfinite_values_even_outside_atlas_fail_before_any_debug_png(self):
        for label, invalid in (("nan", np.nan), ("inf", np.inf), ("negative_inf", -np.inf)):
            with self.subTest(label=label):
                values = self.first_values.copy()
                values[2, 2, 2] = invalid
                source = self.write_image(f"invalid_{label}.nii.gz", values)
                directory = self.debug / label
                with patch.object(prep, "_save_roi_debug_png") as renderer:
                    with self.assertRaisesRegex(ValueError, "Non-finite"):
                        self.extract([source], debug_dir=directory)
                    renderer.assert_not_called()
                self.assertFalse(list(directory.rglob("*.png")))

    def test_direct_debug_destination_cannot_escape_results_root(self):
        escaped = self.root / "escaped_debug"
        with patch.object(prep, "_save_roi_debug_png") as renderer:
            with self.assertRaises(ValueError):
                self.extract([self.first], debug_dir=escaped)
            renderer.assert_not_called()
        self.assertFalse(escaped.exists())

    def minimal_master(self):
        return pd.DataFrame({
            "person_id": ["synthetic_person"], "series_num": [1],
            "model_type": ["skin_single"], "step": ["step_0"],
            "field_name": ["magnE_mean"], "roi_name": ["7Networks_LH_Vis"],
            "mean": [3.0], "n_voxels": [2], "cgi_change": [1.0],
        })

    def test_cli_debug_is_opt_in_and_forwards_only_selected_analysis_debug_path(self):
        with patch.object(prep_cli, "build_series_roi_master", return_value=self.minimal_master()) as build:
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(prep_cli.main(["--analysis-name", "debug_test"]), 0)
            self.assertIsNone(build.call_args.kwargs["debug_dir"])
            master = self.analysis / "data/yeo2011_magnE_mean_series_ROI_master.csv"
            ordinary_bytes = master.read_bytes()
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(prep_cli.main(["--analysis-name", "debug_test", "--debug"]), 0)
            self.assertEqual(build.call_args.kwargs["debug_dir"], self.debug)
            self.assertEqual(master.read_bytes(), ordinary_bytes)

    def test_cli_rejects_output_escape_and_redirected_debug_before_data_loading(self):
        with patch.object(prep_cli, "build_series_roi_master") as build:
            with self.assertRaises(ValueError):
                prep_cli.main(["--analysis-name", "debug_test", "--debug", "--output-path", str(self.root / "escape.csv")])
            build.assert_not_called()
        self.analysis.mkdir(parents=True)
        outside = self.root / "outside"
        outside.mkdir()
        (self.analysis / "debug").symlink_to(outside, target_is_directory=True)
        with patch.object(prep_cli, "build_series_roi_master") as build:
            with self.assertRaises(ValueError):
                prep_cli.main(["--analysis-name", "debug_test", "--debug"])
            build.assert_not_called()
        self.assertEqual(list(outside.iterdir()), [])

    def test_unique_field_loader_forwards_debug_to_extraction(self):
        tables = {
            ("skin_single", "step_0"): pd.DataFrame({"full_file_path": [str(self.first), str(self.first)]}),
            ("skin_double", "step_0"): pd.DataFrame({"full_file_path": [str(self.second)]}),
        }
        expected = {"synthetic": object()}
        with patch.object(prep, "extract_region_stats", return_value=expected) as extract:
            unique, stats = prep.extract_unique_field_stats(tables, self.atlas, self.lut, debug_dir=self.debug)
        self.assertIs(stats, expected)
        self.assertEqual(unique["full_file_path"].tolist(), [str(self.first), str(self.second)])
        self.assertEqual(extract.call_args.kwargs["debug_dir"], self.debug)

    def test_master_builder_forwards_debug_without_loading_real_inputs(self):
        tables = {"synthetic": pd.DataFrame({"full_file_path": [str(self.first)]})}
        unique = tables["synthetic"]
        metadata = pd.DataFrame({"roi_name": ["7Networks_LH_Vis"]})
        field_rows = pd.DataFrame({"full_file_path": [str(self.first)]})
        expected = self.minimal_master()
        with patch.object(prep, "load_series_tables", return_value=tables), \
                patch.object(prep, "build_roi_metadata", return_value=metadata), \
                patch.object(prep, "extract_unique_field_stats", return_value=(unique, {})) as extract, \
                patch.object(prep, "roi_statistics_to_rows", return_value=field_rows), \
                patch.object(prep, "merge_series_with_rois", return_value=expected):
            actual = prep.build_series_roi_master("query", "clinical", "atlas", "lut", "scan_map", debug_dir=self.debug)
        self.assertIs(actual, expected)
        extract.assert_called_once_with(tables, "atlas", "lut", debug_dir=self.debug)

    def test_actual_tiny_png_uses_two_fixed_ortho_views_shared_limits_and_150_dpi(self):
        self.debug.mkdir(parents=True)
        output = self.debug / "smoke.png"
        sampled = np.where((self.labels != 0) & (self.first_values != 0), self.first_values, 0.0)
        original_save = Figure.savefig
        dpi_values = []

        def capture_save(figure, filename, *args, **kwargs):
            dpi_values.append(kwargs.get("dpi"))
            return original_save(figure, filename, *args, **kwargs)

        before = set(plt.get_fignums())
        with patch.object(prep.plotting, "plot_img", wraps=prep.plotting.plot_img) as plot, \
                patch.object(Figure, "savefig", new=capture_save):
            prep._save_roi_debug_png(
                source_path=self.first, input_img=nib.load(self.first),
                sampled_img=nib.Nifti1Image(sampled, self.affine),
                aligned_labels_img=nib.load(self.atlas), output_path=output,
                selected_voxels=3,
            )
        self.assertEqual(dpi_values, [150])
        self.assertEqual(plot.call_count, 2)
        for call in plot.call_args_list:
            self.assertEqual(call.kwargs["display_mode"], "ortho")
            self.assertEqual(tuple(call.kwargs["cut_coords"]), (0.0, -20.0, 20.0))
            self.assertIsNone(call.kwargs.get("bg_img"))
        self.assertEqual(
            [(call.kwargs["vmin"], call.kwargs["vmax"]) for call in plot.call_args_list],
            [(0.0, 99.0), (0.0, 99.0)],
        )
        with Image.open(output) as png:
            self.assertEqual(png.format, "PNG")
            self.assertGreater(png.width, 0)
            self.assertGreater(png.height, 0)
            png.verify()
        self.assertEqual(set(plt.get_fignums()), before)
        self.assertFalse(list(self.debug.rglob("*.nii*")))

    def test_rendering_failure_has_context_cleans_temporary_png_and_closes_figures(self):
        before = set(plt.get_fignums())
        with patch.object(Figure, "savefig", side_effect=OSError("synthetic PNG write failure")) as save:
            with self.assertRaises(RuntimeError) as raised:
                self.extract([self.first], debug_dir=self.debug)
        save.assert_called_once()
        self.assertIn(str(self.first.resolve()), str(raised.exception))
        self.assertIn(str(self.debug), str(raised.exception))
        self.assertIn("synthetic PNG write failure", str(raised.exception))
        self.assertEqual(set(plt.get_fignums()), before)
        self.assertFalse(list(self.debug.rglob("*.png")))
        self.assertFalse((self.debug / "manifest.csv").exists())

    def test_actual_all_zero_png_uses_finite_fallback_limits(self):
        zeros = np.zeros((5, 5, 5))
        source = self.write_image("all_zero_render.nii.gz", zeros)
        self.debug.mkdir(parents=True)
        output = self.debug / "all_zero.png"
        before = set(plt.get_fignums())
        with patch.object(prep.plotting, "plot_img", wraps=prep.plotting.plot_img) as plot:
            prep._save_roi_debug_png(
                source_path=source, input_img=nib.load(source),
                sampled_img=nib.Nifti1Image(zeros, self.affine),
                aligned_labels_img=nib.load(self.atlas), output_path=output,
                selected_voxels=0,
            )
        self.assertEqual(plot.call_count, 2)
        self.assertEqual(
            [(call.kwargs["vmin"], call.kwargs["vmax"]) for call in plot.call_args_list],
            [(0.0, 1.0), (0.0, 1.0)],
        )
        with Image.open(output) as png:
            png.verify()
        self.assertEqual(set(plt.get_fignums()), before)
        self.assertFalse(list(self.debug.rglob("*.nii*")))

    def test_out_of_fov_fixed_coordinates_fail_without_published_png(self):
        before = set(plt.get_fignums())
        with patch.object(prep, "DEBUG_CUT_COORDS", (100000.0, -20.0, 20.0)), \
                patch.object(Figure, "savefig") as save:
            with self.assertRaises(RuntimeError) as raised:
                self.extract([self.first], debug_dir=self.debug)
        save.assert_not_called()
        self.assertIn("outside", str(raised.exception))
        self.assertIn(str(self.first.resolve()), str(raised.exception))
        self.assertEqual(set(plt.get_fignums()), before)
        self.assertFalse(list(self.debug.rglob("*.png")))


if __name__ == "__main__":
    unittest.main()
