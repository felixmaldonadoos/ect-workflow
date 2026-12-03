"""Allow repository commands to run without an editable installation."""

from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]


def configure_imports() -> Path:
    """Make local libraries available, independently of the working directory."""
    source = str(REPO_ROOT / "src")
    if source not in sys.path:
        sys.path.insert(0, source)
    return REPO_ROOT
