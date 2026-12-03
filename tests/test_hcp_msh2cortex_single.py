"""Check single-result cortical projection with temporary inputs and CLI stubs."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "cli/postprocessing/hcp/msh2cortex_single.py"
COLUMNS = ("full_file_path", "m2m_dir", "subject_dir", "dataset_root", "model_type_dir")


class TestMsh2cortexSingle(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="single cortex, ")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cwd = self.root / "unrelated caller directory"
        self.cwd.mkdir()
        self.query = self.root / "inventory, with spaces.csv"
        self.capture = self.root / "events.jsonl"
        self.modules = self.root / "stub modules"
        self.modules.mkdir()
        (self.modules / "simnibs.py").write_text(textwrap.dedent("""\
            import json
            import os
            from pathlib import Path
            import sys

            def record(event):
                with Path(os.environ['HCP_SINGLE_CAPTURE']).open('a') as stream:
                    stream.write(json.dumps(event) + '\\n')

            class Mesh:
                def write(self, path):
                    Path(path).write_text('retained E fields')
                    record({'event': 'write', 'path': path})

            class Msh:
                @staticmethod
                def read_hdf5(path, key):
                    assert Path(sys.argv[0]).name == 'hdf5_to_msh.py'
                    assert sys.argv[1:] == [path], 'converter requires exactly one HDF5 argument'
                    assert key == 'mesh_roi'
                    assert os.path.samefile(sys.executable, os.environ['HCP_SINGLE_PYTHON'])
                    record({'event': 'read', 'path': path, 'key': key})
                    if os.environ.get('HCP_SINGLE_FAIL_CONVERT'):
                        raise ValueError('stub single-result export failed')
                    return Mesh()
            """))
        self.bin = self.root / "bin"
        self.bin.mkdir()
        executable = self.bin / "msh2cortex"
        executable.write_text(f"#!{sys.executable}\n" + textwrap.dedent("""\
            import json
            import os
            from pathlib import Path
            import sys

            assert len(sys.argv[1:]) == 8
            args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
            assert set(args) == {'-i', '-m', '-o', '-f'}
            assert Path(args['-i']).is_file()
            assert Path(args['-i']).read_text() == 'retained E fields'
            with Path(os.environ['HCP_SINGLE_CAPTURE']).open('a') as stream:
                stream.write(json.dumps({'event': 'project', 'args': args}) + '\\n')
            if os.environ.get('HCP_SINGLE_FAIL_PROJECT'):
                sys.exit(19)
            for option in ('-o', '-f'):
                Path(args[option]).mkdir(exist_ok=True)
            """))
        executable.chmod(0o755)
        self.environment = dict(
            os.environ,
            PYTHONPATH=str(self.modules),
            PYTHONDONTWRITEBYTECODE="1",
            HCP_SINGLE_CAPTURE=str(self.capture),
            HCP_SINGLE_PYTHON=sys.executable,
            PATH=str(self.bin) + os.pathsep + os.environ["PATH"],
        )
        self.environment.pop("HCP_SINGLE_FAIL_CONVERT", None)
        self.environment.pop("HCP_SINGLE_FAIL_PROJECT", None)

    def make_job(self, name="first", subject="subj-cat-012-001", suffix=".hdf5", base=None):
        base = base or self.root
        step = base / f"step, {name} with spaces"
        step.mkdir(parents=True)
        source = step / f"tdcs_uq_gpc{suffix}"
        source.write_text("retained E fields" if suffix == ".msh" else "stub HDF5")
        m2m = base / "arbitrary m2m, per result" / f"unconventional {name}"
        m2m.mkdir(parents=True)
        row = {
            "full_file_path": str(source), "m2m_dir": str(m2m), "subject_dir": subject,
            "dataset_root": "unrelated_dataset", "model_type_dir": "unrelated_model",
        }
        return row, source, m2m

    def write_query(self, rows, columns=COLUMNS, query=None):
        query = query or self.query
        with query.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    def run_cli(self, *arguments, **environment):
        return subprocess.run(
            [sys.executable, "-B", str(SCRIPT), *(str(arg) for arg in arguments)],
            cwd=self.cwd, env=dict(self.environment, **environment),
            capture_output=True, text=True,
        )

    def events(self, kind=None):
        events = [json.loads(line) for line in self.capture.read_text().splitlines()] if self.capture.exists() else []
        return [event for event in events if kind is None or event["event"] == kind]

    def assert_projection(self, source, m2m):
        projects = self.events("project")
        self.assertEqual(len(projects), 1)
        mesh = source.with_suffix(".msh")
        self.assertEqual(projects[0]["args"], {
            "-i": str(mesh), "-m": str(m2m),
            "-o": str(source.parent / "subject_overlays"),
            "-f": str(source.parent / "fsavg_overlays"),
        })
        self.assertEqual(mesh.read_text(), "retained E fields")
        self.assertTrue((source.parent / "subject_overlays").is_dir())
        self.assertTrue((source.parent / "fsavg_overlays").is_dir())

    def test_direct_hdf5_always_exports_before_projection_even_with_existing_mesh(self):
        _, source, m2m = self.make_job()
        source.with_suffix(".msh").write_text("stale mesh must be replaced")
        result = self.run_cli(source, "--m2m-dir", m2m)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([event["event"] for event in self.events()], ["read", "write", "project"])
        self.assertEqual(self.events("read"), [{"event": "read", "path": str(source), "key": "mesh_roi"}])
        self.assert_projection(source, m2m)

    def test_direct_h5_exports_using_existing_converter(self):
        _, source, m2m = self.make_job(suffix=".h5")
        result = self.run_cli(source, "--m2m-dir", m2m)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([event["event"] for event in self.events()], ["read", "write", "project"])
        self.assert_projection(source, m2m)

    def test_projection_retains_both_permanent_overlay_directories_and_existing_files(self):
        _, source, m2m = self.make_job()
        markers = []
        for directory_name in ("subject_overlays", "fsavg_overlays"):
            directory = source.parent / directory_name
            directory.mkdir()
            marker = directory / "prior result.txt"
            marker.write_text(f"retain {directory_name}")
            markers.append(marker)
        result = self.run_cli(source, "--m2m-dir", m2m)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_projection(source, m2m)
        self.assertEqual([event["event"] for event in self.events()], ["read", "write", "project"])
        for marker in markers:
            self.assertEqual(marker.read_text(), f"retain {marker.parent.name}")
            self.assertEqual(list(marker.parent.iterdir()), [marker])

    def test_direct_msh_skips_export_and_simnibs_import(self):
        _, source, m2m = self.make_job(suffix=".msh")
        (self.modules / "simnibs.py").write_text("raise RuntimeError('direct mesh imported SimNIBS')\n")
        result = self.run_cli(source, "--m2m-dir", m2m)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([event["event"] for event in self.events()], ["project"])
        self.assert_projection(source, m2m)

    def test_single_csv_row_uses_literal_m2m_ignoring_unrelated_metadata(self):
        row, source, m2m = self.make_job()
        self.write_query([row])
        result = self.run_cli("--query-path", self.query)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_projection(source, m2m)

    def test_csv_row_number_is_one_based_and_excludes_header(self):
        first = self.make_job()
        second = self.make_job("second")
        self.write_query([first[0], second[0]])
        result = self.run_cli("--query-path", self.query, "--row", "2")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.events("read")[0]["path"], str(second[1]))
        self.assertFalse(first[1].with_suffix(".msh").exists())
        self.assert_projection(second[1], second[2])

    def test_csv_subject_selector_matches_complete_subject_id(self):
        first = self.make_job(subject="subject-1")
        second = self.make_job("second", subject="subject-10")
        self.write_query([first[0], second[0]])
        result = self.run_cli("--query-path", self.query, "--subject", "subject-1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_projection(first[1], first[2])
        self.assertFalse(second[1].with_suffix(".msh").exists())

    def test_file_selector_looks_up_exact_csv_full_file_path(self):
        first = self.make_job()
        second = self.make_job("second")
        self.write_query([first[0], second[0]])
        result = self.run_cli(second[1], "--query-path", self.query)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_projection(second[1], second[2])
        self.assertFalse(first[1].with_suffix(".msh").exists())

    def test_relative_csv_entries_are_relative_to_csv_parent(self):
        directory = self.root / "CSV directory, with spaces"
        directory.mkdir()
        row, source, m2m = self.make_job(base=directory)
        row["full_file_path"] = str(source.relative_to(directory))
        row["m2m_dir"] = str(m2m.relative_to(directory))
        query = directory / "relative entries.csv"
        self.write_query([row], query=query)
        result = self.run_cli("--query-path", query)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_projection(source, m2m)

    def test_relative_direct_paths_are_relative_to_caller_cwd(self):
        _, source, m2m = self.make_job(base=self.cwd)
        result = self.run_cli(source.relative_to(self.cwd), "--m2m-dir", m2m.relative_to(self.cwd))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_projection(source, m2m)

    def test_source_directory_symlink_is_preserved_in_output_arguments(self):
        _, source, m2m = self.make_job()
        linked_directory = self.root / "linked step, with spaces"
        linked_directory.symlink_to(source.parent, target_is_directory=True)
        linked_source = linked_directory / source.name
        result = self.run_cli(linked_source, "--m2m-dir", m2m)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.events("read")[0]["path"], str(linked_source))
        self.assert_projection(linked_source, m2m)

    def test_dry_run_validates_and_prints_without_writing_or_importing_simnibs(self):
        row, source, _ = self.make_job()
        self.write_query([row])
        (self.modules / "simnibs.py").write_text("raise RuntimeError('dry run imported SimNIBS')\n")
        before = set(self.root.rglob("*"))
        result = self.run_cli("--query-path", self.query, "--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(str(source), result.stdout)
        self.assertIn("msh2cortex", result.stdout)
        self.assertIn("subject_overlays", result.stdout)
        self.assertIn("fsavg_overlays", result.stdout)
        self.assertEqual(set(self.root.rglob("*")), before)
        self.assertEqual(self.events(), [])

    def test_conversion_failure_prevents_projection(self):
        _, source, m2m = self.make_job()
        result = self.run_cli(source, "--m2m-dir", m2m, HCP_SINGLE_FAIL_CONVERT="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("stub single-result export failed", result.stderr)
        self.assertEqual([event["event"] for event in self.events()], ["read"])
        self.assertFalse((source.parent / "subject_overlays").exists())

    def test_projection_failure_returns_nonzero(self):
        _, source, m2m = self.make_job(suffix=".msh")
        result = self.run_cli(source, "--m2m-dir", m2m, HCP_SINGLE_FAIL_PROJECT="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual([event["event"] for event in self.events()], ["project"])

    def test_ambiguous_or_missing_subject_fails_without_effects(self):
        first = self.make_job(subject="same-subject")
        second = self.make_job("second", subject="same-subject")
        self.write_query([first[0], second[0]])
        for subject in ("same-subject", "missing-subject"):
            with self.subTest(subject=subject):
                result = self.run_cli("--query-path", self.query, "--subject", subject)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(self.events(), [])
                self.assertFalse(first[1].with_suffix(".msh").exists())

    def test_multiple_rows_require_selector_and_row_bounds_are_checked(self):
        first = self.make_job()
        second = self.make_job("second")
        self.write_query([first[0], second[0]])
        for arguments in ((), ("--row", "0"), ("--row", "-1"), ("--row", "3")):
            with self.subTest(arguments=arguments):
                result = self.run_cli("--query-path", self.query, *arguments)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(self.events(), [])

    def test_conflicting_selection_modes_fail_without_effects(self):
        row, source, m2m = self.make_job()
        self.write_query([row])
        invalid = (
            ("--query-path", self.query, "--row", "1", "--subject", row["subject_dir"]),
            (source, "--query-path", self.query, "--row", "1"),
            (source, "--query-path", self.query, "--subject", row["subject_dir"]),
            (source, "--m2m-dir", m2m, "--query-path", self.query),
            ("--m2m-dir", m2m),
        )
        for arguments in invalid:
            with self.subTest(arguments=arguments):
                result = self.run_cli(*arguments)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(self.events(), [])

    def test_file_lookup_requires_a_matching_csv_path(self):
        first = self.make_job()
        second = self.make_job("second")
        self.write_query([first[0]])
        result = self.run_cli(second[1], "--query-path", self.query)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.events(), [])

    def test_missing_inputs_and_unsupported_file_types_fail_before_conversion(self):
        _, source, m2m = self.make_job()
        unsupported = source.with_suffix(".txt")
        unsupported.write_text("unsupported input")
        invalid = (
            (self.root / "missing.hdf5", "--m2m-dir", m2m),
            (source, "--m2m-dir", self.root / "missing m2m"),
            (unsupported, "--m2m-dir", m2m),
            ("--query-path", self.root / "missing.csv", "--row", "1"),
        )
        for arguments in invalid:
            with self.subTest(arguments=arguments):
                result = self.run_cli(*arguments)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(self.events(), [])

    def test_csv_requires_both_path_columns_and_subject_column_for_subject_selection(self):
        row, _, _ = self.make_job()
        for columns, arguments in (
            (("full_file_path",), ()),
            (("m2m_dir",), ()),
            (("full_file_path", "m2m_dir"), ("--subject", row["subject_dir"])),
        ):
            with self.subTest(columns=columns):
                self.write_query([row], columns=columns)
                result = self.run_cli("--query-path", self.query, *arguments)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(self.events(), [])

    def test_empty_csv_has_no_implicit_selection(self):
        self.write_query([])
        result = self.run_cli("--query-path", self.query)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.events(), [])


if __name__ == "__main__":
    unittest.main()
