"""Regression tests for libraries, reusable commands, and workflow launchers."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / directory) for directory in (
    "src", "cli", "runners/analysis/legacy", "tests",
)]
