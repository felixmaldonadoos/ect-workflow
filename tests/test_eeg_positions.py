"""EEG CSV parsing and distance checks with known coordinate geometry."""

from pathlib import Path
import tempfile
import unittest

from simnibs_parcel_analysis.eeg_positions import electrode_distances, read_eeg_positions


class TestEEGPositions(unittest.TestCase):
    def test_distances_and_label_whitespace(self):
        with tempfile.TemporaryDirectory() as directory:
            cap = Path(directory) / "cap.csv"
            cap.write_text(
                "Electrode,0,0,0,Fpz\n"
                "Electrode,3,4,0, FT7 \n"
                "Electrode,0,0,12,FT8\n"
                "Electrode,invalid,ignored,unused,Other\n"
            )
            self.assertEqual(electrode_distances(cap), {"FT7": 5.0, "FT8": 12.0})

    def test_missing_and_nonfinite_positions_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            cap = Path(directory) / "cap.csv"
            cap.write_text("Electrode,0,0,0,Fpz\n")
            with self.assertRaisesRegex(ValueError, "Missing EEG positions"):
                electrode_distances(cap)
            cap.write_text("Electrode,nan,0,0,Fpz\n")
            with self.assertRaisesRegex(ValueError, "Nonfinite EEG coordinates"):
                read_eeg_positions(cap, ["Fpz"])


if __name__ == "__main__":
    unittest.main()
