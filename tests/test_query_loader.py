"""Query loading keeps deployment paths in explicit caller configuration."""

from pathlib import Path
import tempfile
import unittest

import pandas as pd

from simnibs_parcel_analysis.utils.loader import load_query_results


class TestQueryLoader(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "query.csv"

    def write(self, **columns):
        pd.DataFrame(columns).to_csv(self.path, index=False)

    def test_explicit_mapping_overrides_csv_paths_and_preserves_rows(self):
        self.write(
            dataset_root=["new_dataset", "other_dataset", "new_dataset"],
            full_file_path=["/fields/one.msh", "/fields/two.msh", "/fields/three.msh"],
            fs_subjects_dir=["/old/path"] * 3,
            original_order=[3, 1, 2],
        )
        result = load_query_results(
            self.path,
            subjects_dirs={"new_dataset": Path("/new/subjects"), "other_dataset": "/other/subjects"},
        )
        self.assertEqual(result["fs_subjects_dir"].tolist(), ["/new/subjects", "/other/subjects", "/new/subjects"])
        self.assertEqual(result["original_order"].tolist(), [3, 1, 2])
        self.assertEqual(result["full_file_path"].tolist(), ["/fields/one.msh", "/fields/two.msh", "/fields/three.msh"])

    def test_mapping_requires_every_dataset_and_nonempty_paths(self):
        self.write(dataset_root=["new_dataset", "unmapped"])
        with self.assertRaisesRegex(ValueError, "unmapped"):
            load_query_results(self.path, subjects_dirs={"new_dataset": "/subjects"})
        for invalid in ("", "  ", None, 42):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "Invalid.*path"):
                load_query_results(self.path, subjects_dirs={"new_dataset": invalid})

    def test_mapping_requires_dataset_identifiers(self):
        self.write(full_file_path=["/fields/one.msh"])
        with self.assertRaisesRegex(ValueError, "dataset_root"):
            load_query_results(self.path, subjects_dirs={"new_dataset": "/subjects"})
        self.write(dataset_root=["new_dataset", None])
        with self.assertRaisesRegex(ValueError, "dataset_root values"):
            load_query_results(self.path, subjects_dirs={"new_dataset": "/subjects"})

    def test_no_mapping_needs_no_dataset_or_freesurfer_columns(self):
        self.write(full_file_path=["/fields/one.msh"])
        result = load_query_results(self.path)
        self.assertEqual(result.columns.tolist(), ["full_file_path"])

    def test_no_mapping_preserves_only_complete_existing_paths(self):
        self.write(fs_subjects_dir=["/subjects/one", "/subjects/two"])
        result = load_query_results(self.path)
        self.assertEqual(result["fs_subjects_dir"].tolist(), ["/subjects/one", "/subjects/two"])
        for incomplete in (None, "  "):
            self.write(full_file_path=["one", "two"], fs_subjects_dir=["/subjects/one", incomplete])
            self.assertNotIn("fs_subjects_dir", load_query_results(self.path))


if __name__ == "__main__":
    unittest.main()
