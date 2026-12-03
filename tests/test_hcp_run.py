"""Validate the two cortical-projection stages using temporary inputs and stubs."""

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


HCP = Path(__file__).resolve().parents[1] / "cli/postprocessing/hcp"
PREPARE = HCP / "prepare_inputs.py"
RUN = HCP / "run.sh"
COLUMNS = ("dataset_root", "model_type_dir", "subject_dir", "full_file_path")
MANIFEST_COLUMNS = ("subject_msh", "m2m_dir")


class TestHcpStages(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="hcp stages, ")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.datasets = self.root / "data set, root"
        self.query = self.root / "query result, inventory.csv"
        self.manifest = self.root / "inputs quoted, with spaces.txt"
        self.capture = self.root / "events.jsonl"
        self.modules = self.root / "stub modules"
        self.modules.mkdir()
        self.bin = self.root / "bin"
        self.bin.mkdir()
        (self.modules / "simnibs.py").write_text(textwrap.dedent("""\
            import json
            import os
            from pathlib import Path
            import sys

            def record(event):
                with Path(os.environ['HCP_CAPTURE']).open('a') as stream:
                    stream.write(json.dumps(event) + '\\n')

            class Mesh:
                def write(self, path):
                    Path(path).write_text('magnE_mean retained')
                    record({'event': 'write', 'path': path})
                    if os.environ.get('HCP_FAIL_PARTIAL_EXPORT'):
                        raise ValueError('stub export failed after writing a partial mesh')

            class Msh:
                @staticmethod
                def read_hdf5(path, key):
                    assert Path(sys.argv[0]).name == 'hdf5_to_msh.py'
                    assert sys.argv[1:] == [path], 'converter must receive exactly one HDF5 argument'
                    assert os.path.samefile(sys.executable, os.environ['SIMNIBS_PYTHON'])
                    record({'event': 'read', 'path': path, 'key': key})
                    if os.environ.get('HCP_FAIL_EXPORT'):
                        raise ValueError('stub HDF5 export failed')
                    return Mesh()
            """))
        executable = self.bin / "msh2cortex"
        executable.write_text(f"#!{sys.executable}\n" + textwrap.dedent("""\
            import json
            import os
            from pathlib import Path
            import sys

            args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
            mesh = Path(args['-i'])
            assert mesh.is_file(), 'converted mesh must exist during projection'
            assert mesh.read_text() == 'magnE_mean retained'
            with Path(os.environ['HCP_CAPTURE']).open('a') as stream:
                stream.write(json.dumps({'event': 'project', 'args': args}) + '\\n')
            if os.environ.get('HCP_FAIL_PROJECTION'):
                sys.exit(17)
            for option in ('-o', '-f'):
                Path(args[option]).mkdir()
            """))
        executable.chmod(0o755)
        self.environment = dict(
            os.environ,
            SIMNIBS_PYTHON=sys.executable,
            PYTHONPATH=str(self.modules),
            PYTHONDONTWRITEBYTECODE="1",
            HCP_CAPTURE=str(self.capture),
            PATH=str(self.bin) + os.pathsep + os.environ["PATH"],
        )

    def make_row(self, dataset="STU00225089", model="skin_double", step="step_0"):
        subject = "subj-cat-012-001"
        directory = self.root / "results, with spaces" / dataset / model / subject / step
        directory.mkdir(parents=True, exist_ok=True)
        hdf5 = directory / "tdcs_uq_gpc.hdf5"
        hdf5.write_text("stub HDF5")
        m2m_root = self.datasets / "STU00225089"
        if dataset == "STU00225089_synthsr":
            m2m_root /= "synthsr"
        m2m = m2m_root / "m2ms" / model / f"m2m_{subject}"
        m2m.mkdir(parents=True, exist_ok=True)
        return dict(zip(COLUMNS, (dataset, model, subject, str(hdf5)))), hdf5, m2m

    def four_jobs(self):
        return [self.make_row(dataset, model)
                for dataset in ("STU00225089", "STU00225089_synthsr")
                for model in ("skin_double", "skin_single")]

    def write_query(self, rows, columns=COLUMNS):
        with self.query.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    def write_manifest(self, jobs):
        pairs = []
        for _, hdf5, m2m in jobs:
            mesh = hdf5.with_suffix(".msh")
            mesh.write_text("magnE_mean retained")
            pairs.append((str(mesh), str(m2m)))
        with self.manifest.open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(MANIFEST_COLUMNS)
            writer.writerows(pairs)

    def read_manifest(self, path=None):
        with (path or self.manifest).open(newline="") as stream:
            reader = csv.DictReader(stream)
            self.assertEqual(tuple(reader.fieldnames or []), MANIFEST_COLUMNS)
            return list(reader)

    def run_prepare(self, *arguments, **environment):
        return subprocess.run(
            [sys.executable, "-B", str(PREPARE), "--query-path", str(self.query),
             "--datasets-root", str(self.datasets), "--output", str(self.manifest), *arguments],
            cwd=self.root, env=dict(self.environment, **environment),
            capture_output=True, text=True,
        )

    def run_projection(self, *arguments, **environment):
        return subprocess.run(
            ["bash", str(RUN), str(self.manifest), *arguments],
            cwd=self.root, env=dict(self.environment, **environment),
            capture_output=True, text=True,
        )

    def events(self, kind=None):
        events = [json.loads(line) for line in self.capture.read_text().splitlines()] if self.capture.exists() else []
        return [event for event in events if kind is None or event["event"] == kind]

    def forbid_simnibs_import(self):
        (self.modules / "simnibs.py").write_text("raise RuntimeError('projection imported SimNIBS')\n")

    def test_preparation_maps_all_datasets_and_models_without_projecting(self):
        jobs = self.four_jobs()
        nifti = dict(jobs[0][0], full_file_path=str(self.root / "unused.nii.gz"))
        self.write_query([nifti, jobs[0][0], jobs[0][0], *(job[0] for job in jobs[1:])])
        result = self.run_prepare()
        self.assertEqual(result.returncode, 0, result.stderr)
        expected = [{"subject_msh": str(hdf5.with_suffix(".msh")), "m2m_dir": str(m2m)}
                    for _, hdf5, m2m in jobs]
        self.assertEqual(self.read_manifest(), expected)
        self.assertEqual(self.manifest.read_text().splitlines()[0], "subject_msh,m2m_dir")
        self.assertTrue(self.manifest.read_text().splitlines()[1].startswith('"'))
        self.assertEqual(len(self.events("read")), 4)
        self.assertEqual(len(self.events("write")), 4)
        self.assertEqual(self.events("project"), [])
        for read, write, (_, hdf5, _) in zip(self.events("read"), self.events("write"), jobs):
            self.assertEqual(read, {"event": "read", "path": str(hdf5), "key": "mesh_roi"})
            self.assertEqual(write, {"event": "write", "path": str(hdf5.with_suffix(".msh"))})
            self.assertEqual(hdf5.with_suffix(".msh").read_text(), "magnE_mean retained")
            self.assertFalse((hdf5.parent / "subject_overlays").exists())
            self.assertFalse((hdf5.parent / "fsavg_overlays").exists())

    def test_projection_consumes_pairs_without_exporting_or_importing_simnibs(self):
        jobs = self.four_jobs()
        self.write_manifest(jobs)
        for _, hdf5, _ in jobs:
            hdf5.unlink()
        self.forbid_simnibs_import()
        result = self.run_projection()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.events("read"), [])
        self.assertEqual(self.events("write"), [])
        self.assertEqual(len(self.events("project")), 4)
        for project, (_, hdf5, m2m) in zip(self.events("project"), jobs):
            self.assertEqual(project["args"], {
                "-i": str(hdf5.with_suffix(".msh")),
                "-m": str(m2m),
                "-o": str(hdf5.parent / "subject_overlays"),
                "-f": str(hdf5.parent / "fsavg_overlays"),
            })
            self.assertTrue((hdf5.parent / "subject_overlays").is_dir())
            self.assertTrue((hdf5.parent / "fsavg_overlays").is_dir())

    def test_existing_adjacent_mesh_is_reused(self):
        row, hdf5, m2m = self.make_row()
        mesh = hdf5.with_suffix(".msh")
        mesh.write_text("existing mesh must survive")
        self.write_query([row])
        self.forbid_simnibs_import()
        result = self.run_prepare()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(mesh.read_text(), "existing mesh must survive")
        self.assertEqual(self.read_manifest(), [{"subject_msh": str(mesh), "m2m_dir": str(m2m)}])
        self.assertEqual(self.events(), [])

    def test_preparation_dry_run_creates_nothing(self):
        row, hdf5, m2m = self.make_row()
        self.write_query([row])
        self.forbid_simnibs_import()
        before = set(self.root.rglob("*"))
        result = self.run_prepare("--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(str(hdf5.with_suffix(".msh")), result.stdout)
        self.assertIn(str(m2m), result.stdout)
        self.assertEqual(set(self.root.rglob("*")), before)
        self.assertEqual(self.events(), [])

    def test_projection_dry_run_creates_nothing(self):
        job = self.make_row()
        self.write_manifest([job])
        self.forbid_simnibs_import()
        before = set(self.root.rglob("*"))
        result = self.run_projection("--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("subject_overlays", result.stdout)
        self.assertIn("fsavg_overlays", result.stdout)
        self.assertEqual(set(self.root.rglob("*")), before)
        self.assertEqual(self.events(), [])

    def test_preparation_limit_applies_to_unique_hdf5_results(self):
        first = self.make_row()
        second = self.make_row(model="skin_single")
        self.write_query([first[0], first[0], second[0]])
        result = self.run_prepare("--limit", "1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.read_manifest(), [{
            "subject_msh": str(first[1].with_suffix(".msh")), "m2m_dir": str(first[2]),
        }])
        self.assertEqual(len(self.events("read")), 1)
        self.assertFalse(second[1].with_suffix(".msh").exists())
        self.assertEqual(self.events("project"), [])

    def test_defaults_write_and_read_inputs_in_callers_directory(self):
        row, hdf5, m2m = self.make_row()
        self.write_query([row])
        result = subprocess.run(
            [sys.executable, "-B", str(PREPARE), "--query-path", str(self.query),
             "--datasets-root", str(self.datasets)],
            cwd=self.root, env=self.environment, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.read_manifest(self.root / "inputs.txt"), [{
            "subject_msh": str(hdf5.with_suffix(".msh")), "m2m_dir": str(m2m),
        }])
        self.capture.unlink()
        self.forbid_simnibs_import()
        result = subprocess.run(
            ["bash", str(RUN)], cwd=self.root, env=self.environment,
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(self.events("project")), 1)
        self.assertEqual(self.events("read"), [])

    def test_export_failure_stops_and_preserves_existing_manifest(self):
        first = self.make_row()
        second = self.make_row(step="step_1")
        third = self.make_row(step="step_2")
        first[1].with_suffix(".msh").write_text("existing mesh")
        self.write_query([first[0], second[0], third[0]])
        self.manifest.write_text("existing manifest must survive\n")
        result = self.run_prepare(HCP_FAIL_EXPORT="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("stub HDF5 export failed", result.stderr)
        self.assertEqual(self.manifest.read_text(), "existing manifest must survive\n")
        self.assertEqual(self.events("read"), [{"event": "read", "path": str(second[1]), "key": "mesh_roi"}])
        self.assertEqual(self.events("write"), [])
        self.assertEqual(self.events("project"), [])
        self.assertEqual(first[1].with_suffix(".msh").read_text(), "existing mesh")
        self.assertFalse(second[1].with_suffix(".msh").exists())
        self.assertFalse(third[1].with_suffix(".msh").exists())

    def test_failed_partial_export_is_removed_and_manifest_is_preserved(self):
        row, hdf5, _ = self.make_row()
        self.write_query([row])
        self.manifest.write_text("existing manifest\n")
        result = self.run_prepare(HCP_FAIL_PARTIAL_EXPORT="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("partial mesh", result.stderr)
        self.assertEqual(self.manifest.read_text(), "existing manifest\n")
        self.assertEqual(len(self.events("read")), 1)
        self.assertEqual(len(self.events("write")), 1)
        self.assertFalse(hdf5.with_suffix(".msh").exists())
        self.assertEqual(self.events("project"), [])

    def test_manifest_output_cannot_overwrite_query_hdf5_or_mesh(self):
        row, hdf5, _ = self.make_row()
        self.write_query([row])
        mesh = hdf5.with_suffix(".msh")
        mesh.write_text("existing mesh must survive")
        for target in (self.query, hdf5, mesh):
            with self.subTest(target=target):
                original = target.read_bytes()
                result = self.run_prepare("--output", str(target))
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(target.read_bytes(), original)
                self.assertEqual(self.events(), [])

    def test_preparation_checks_all_selected_hdf5_files_before_export(self):
        first = self.make_row()
        second = self.make_row(model="skin_single")
        second[1].unlink()
        self.write_query([first[0], second[0]])
        result = self.run_prepare()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("HDF5", result.stderr)
        self.assertEqual(self.events(), [])
        self.assertFalse(self.manifest.exists())
        self.assertFalse(first[1].with_suffix(".msh").exists())

    def test_preparation_reports_missing_m2m_before_export(self):
        row, _, m2m = self.make_row()
        m2m.rmdir()
        self.write_query([row])
        result = self.run_prepare()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("m2m", result.stderr)
        self.assertEqual(self.events(), [])
        self.assertFalse(self.manifest.exists())

    def test_preparation_rejects_bad_mapping_components_and_models(self):
        row, _, _ = self.make_row()
        self.make_row(model="unknown_model")
        for changes in (
            {"dataset_root": "unsupported_dataset"},
            {"subject_dir": "../escape"},
            {"model_type_dir": "unknown_model"},
        ):
            with self.subTest(changes=changes):
                self.write_query([dict(row, **changes)])
                result = self.run_prepare()
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(self.events(), [])
                self.assertFalse(self.manifest.exists())

    def test_preparation_rejects_conflicting_duplicate_mappings(self):
        row, _, _ = self.make_row()
        self.make_row(model="skin_single")
        self.write_query([row, dict(row, model_type_dir="skin_single")])
        result = self.run_prepare()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Conflicting", result.stderr)
        self.assertEqual(self.events(), [])
        self.assertFalse(self.manifest.exists())

    def test_preparation_reports_missing_required_column(self):
        row, _, _ = self.make_row()
        self.write_query([row], columns=COLUMNS[:-1])
        result = self.run_prepare()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("full_file_path", result.stderr)
        self.assertEqual(self.events(), [])

    def test_projection_rejects_later_malformed_pair_before_execution(self):
        first = self.make_row()
        self.write_manifest([first])
        valid_line = self.manifest.read_text()
        self.forbid_simnibs_import()
        for malformed in ("one column\n", "one,two,three\n", ",missing mesh\n"):
            with self.subTest(malformed=malformed):
                self.manifest.write_text(valid_line + malformed)
                result = self.run_projection()
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(self.events(), [])
                self.assertFalse((first[1].parent / "subject_overlays").exists())

    def test_projection_requires_subject_msh_and_m2m_dir_csv_header(self):
        self.manifest.write_text("msh,m2m_dir\n")
        self.forbid_simnibs_import()
        result = self.run_projection()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.events(), [])

    def test_projection_checks_all_mesh_and_m2m_paths_before_execution(self):
        first = self.make_row()
        second = self.make_row(model="skin_single")
        self.write_manifest([first, second])
        self.forbid_simnibs_import()
        second_mesh = second[1].with_suffix(".msh")
        second_mesh.unlink()
        result = self.run_projection()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.events(), [])
        second_mesh.write_text("magnE_mean retained")
        second[2].rmdir()
        result = self.run_projection()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.events(), [])

    def test_projection_failure_stops_without_exporting(self):
        first = self.make_row()
        second = self.make_row(model="skin_single")
        self.write_manifest([first, second])
        self.forbid_simnibs_import()
        result = self.run_projection(HCP_FAIL_PROJECTION="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(len(self.events("project")), 1)
        self.assertEqual(self.events("read"), [])
        self.assertEqual(self.events("write"), [])
        self.assertTrue(first[1].with_suffix(".msh").is_file())
        self.assertFalse((second[1].parent / "subject_overlays").exists())


if __name__ == "__main__":
    unittest.main()
