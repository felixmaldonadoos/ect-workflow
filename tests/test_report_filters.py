"""Run the production report JavaScript through actual filter event handlers."""

from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]


def test_report_filter_interactions_update_visible_inventory():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is unavailable for report UI interaction checks")
    completed = subprocess.run(
        [node, str(ROOT / "tests/test_report_filters.js"),
         str(ROOT / "src/simnibs_parcel_analysis/report_template.html")],
        cwd=ROOT, text=True, capture_output=True, timeout=60,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "16 filter interaction cases passed" in completed.stdout
