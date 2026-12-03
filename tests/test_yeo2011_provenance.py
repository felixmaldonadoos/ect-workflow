"""Optional Git capture must not weaken mandatory file-hash validation."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch


MODULE_PATH = Path(__file__).resolve().parents[1] / 'runners/analysis/yeo2011/freeze_yeo2011_provenance.py'
spec = importlib.util.spec_from_file_location('yeo_provenance', MODULE_PATH)
provenance = importlib.util.module_from_spec(spec)
spec.loader.exec_module(provenance)


class TestYeoProvenance(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='yeo_provenance_')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.field = self.root / 'synthetic_input.txt'
        self.field.write_bytes(b'synthetic field bytes')
        for name, value in [('HERE', self.root), ('files_to_freeze', lambda: [(self.field, 'source_field')])]:
            mock = patch.object(provenance, name, value)
            mock.start()
            self.addCleanup(mock.stop)

    def manifest(self):
        return json.loads((self.root / 'frozen_inputs.json').read_text())

    def test_missing_or_failing_git_still_captures_file_hashes(self):
        failures = [
            FileNotFoundError('git'),
            PermissionError('git execution denied'),
            subprocess.CalledProcessError(128, ['git'], stderr='not a git repository'),
        ]
        for error in failures:
            with self.subTest(error=type(error).__name__):
                with patch.object(provenance.subprocess, 'check_output', side_effect=error):
                    provenance.main()
                manifest = self.manifest()
                self.assertEqual(manifest['git_metadata']['status'], 'unavailable')
                self.assertTrue(manifest['git_metadata']['reason'])
                self.assertIsNone(manifest['head'])
                self.assertIsNone(manifest['branch'])
                self.assertEqual(manifest['files'][0]['sha256'], hashlib.sha256(self.field.read_bytes()).hexdigest())
                self.assertFalse((self.root / 'working_tree.patch').exists())
                (self.root / 'frozen_inputs.json').unlink()

    def test_available_git_captures_metadata_and_detached_head(self):
        with patch.object(provenance.subprocess, 'check_output', side_effect=['diff text', 'status text', '', 'abc123\n']):
            provenance.main()
        manifest = self.manifest()
        self.assertEqual(manifest['git_metadata']['status'], 'available')
        self.assertEqual(manifest['branch'], '')
        self.assertEqual(manifest['head'], 'abc123')
        self.assertEqual((self.root / 'working_tree.patch').read_text(), 'diff text')
        self.assertEqual((self.root / 'git_status_before.txt').read_text(), 'status text')

    def test_verification_never_calls_git_and_rejects_changed_inputs(self):
        with patch.object(provenance.subprocess, 'check_output', side_effect=FileNotFoundError('git')):
            provenance.main()
        original = (self.root / 'frozen_inputs.json').read_bytes()
        with patch.object(provenance.subprocess, 'check_output') as git:
            provenance.main()
            self.assertEqual((self.root / 'frozen_inputs.json').read_bytes(), original)
            self.assertEqual(json.loads((self.root / 'post_run_hash_check.json').read_text())['changed'], [])
            self.field.write_bytes(b'changed field bytes')
            with self.assertRaises(SystemExit) as failure:
                provenance.main()
            self.assertEqual(failure.exception.code, 1)
            git.assert_not_called()
        self.assertEqual(json.loads((self.root / 'post_run_hash_check.json').read_text())['changed'], [str(self.field)])

    def test_missing_required_input_is_still_fatal_without_git(self):
        self.field.unlink()
        with patch.object(provenance.subprocess, 'check_output', side_effect=FileNotFoundError('git')):
            with self.assertRaises(FileNotFoundError):
                provenance.main()
        self.assertFalse((self.root / 'frozen_inputs.json').exists())


if __name__ == '__main__':
    unittest.main()
