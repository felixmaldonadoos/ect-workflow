"""Exercise the session mapping command independently of the source directory."""

import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class TestSessionFileCommand(unittest.TestCase):
    def test_matches_query_filters_and_writes_session_file_table(self):
        script = Path(__file__).resolve().parents[1] / "cli/prepare_session_file_table.py"
        with tempfile.TemporaryDirectory() as directory:
            cwd = Path(directory)
            field = "/simulation/subj-cat-901-001/step_2/tdcs_uq_gpc.hdf5"
            (cwd / "sessions.csv").write_text("subjid,electrode_placement,session_num\nsubj-cat-901,RUL,1\n")
            (cwd / "query.csv").write_text(
                "subject_dir,electrode_configuration,model_type_dir,step,full_file_path\n"
                f"subj-cat-901-001,RUL,skin_double,step_2,{field}\n"
                f"subj-cat-901-001,RUL,skin_double,step_0,{field.replace('step_2', 'step_0')}\n"
            )
            result = subprocess.run(
                [sys.executable, "-B", str(script), "--clinical-file", "sessions.csv",
                 "--query-path", "query.csv", "--model-type", "skin_double", "--step", "step_2",
                 "--filename", "tdcs_uq_gpc.hdf5", "--output", "mapped.csv"],
                cwd=cwd, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            with (cwd / "mapped.csv").open(newline="") as stream:
                self.assertEqual(list(csv.DictReader(stream)), [{
                    "subjid": "subj-cat-901", "electrode_placement": "RUL", "session_num": "1",
                    "full_file_path": field,
                }])
