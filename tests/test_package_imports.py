"""Keep numerical imports independent of atlas, PCA, and plotting dependencies."""

from __future__ import annotations

import importlib
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType

import pytest


def test_yeo_and_shared_core_import_without_heavy_optional_dependencies():
    source_dir = Path(__file__).resolve().parents[1] / "src"
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(source_dir), env.get("PYTHONPATH", "")]
    )
    script = """
import sys

blocked = {'matplotlib', 'nibabel', 'sklearn', 'simnibs'}

class BlockImports:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition('.')[0] in blocked:
            raise ImportError(f'Unexpected optional dependency: {fullname}')

sys.meta_path.insert(0, BlockImports())
import simnibs_parcel_analysis
assert not any(name.partition('.')[0] in blocked for name in sys.modules)
from simnibs_parcel_analysis.correlations import correlate_predictors
from networks.mni_yeo2011_correlations import run_spearman
import networks.mni_yeo2011_correlations_perm
import pandas as pd

frame = pd.DataFrame({'parcel': [1., 3., 2., 4.], 'outcome': [4., 2., 3., 1.]})
ordinary = run_spearman(frame, y='outcome', x=['parcel'])
result = correlate_predictors(frame[['parcel']], frame['outcome'], n_permutations=7)
assert ordinary.loc[0, 'rho'] == result.results.loc[0, 'rho']
assert not any(name.partition('.')[0] in blocked for name in sys.modules)
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        env=env, text=True, capture_output=True, timeout=60,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


@pytest.mark.parametrize("module_name, exported_name", [
    ("identifiers", "infer_subject_id"),
    ("identifiers", "build_scan_table"),
    ("summary", "weighted_percentile"),
    ("clinical", "compute_cgi_change"),
    ("atlas_surface", "SURFACE_ATLASES"),
    ("atlas_volume", "sample_volume_labels"),
    ("mesh_io", "discover_hdf5_files"),
    ("pca", "correlate_predictors"),
    ("pca", "ParcelPCA"),
    ("pipeline", "AnalysisResult"),
])
def test_package_exports_keep_their_original_implementations(module_name, exported_name):
    package = importlib.import_module("simnibs_parcel_analysis")
    implementation = importlib.import_module(f"simnibs_parcel_analysis.{module_name}")
    assert getattr(package, exported_name) is getattr(implementation, exported_name)
    assert exported_name in dir(package)


def test_session_table_export_remains_a_module():
    package = importlib.import_module("simnibs_parcel_analysis")
    exported = package.prepare_session_file_table
    assert isinstance(exported, ModuleType)
    assert exported is importlib.import_module(
        "simnibs_parcel_analysis.utils.prepare_session_file_table"
    )


def test_public_export_listing_and_unknown_attribute():
    package = importlib.import_module("simnibs_parcel_analysis")
    assert isinstance(package.__all__, list)
    assert len(package.__all__) == len(set(package.__all__))
    assert all(name in dir(package) for name in package.__all__)
    assert "infer_subject_id" not in package.__all__
    with pytest.raises(AttributeError, match="has no attribute 'missing_export'"):
        package.missing_export
