"""The two simple submission wrappers select genuine nested/nonnested pairs."""

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from patsy import dmatrix
import pytest


ROOT = Path(__file__).resolve().parents[1]
RUNNERS = ROOT / "runners/analysis/lmm_cgi_change_qoi"


@pytest.mark.parametrize("kind", ["nested", "nonnested"])
def test_comparison_wrapper_submits_all_variants_with_correct_formula_spaces(tmp_path, kind):
    capture = tmp_path / "submission.json"
    binaries = tmp_path / "bin"
    binaries.mkdir()
    scheduler = binaries / "sbatch"
    scheduler.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys\n"
        "keys = ('SEX_EFFECT', 'LINK_FUNCTIONS', 'MODEL_COMPARISON', 'FIXED_FORMULA', "
        "'FIXED_NULL_FORMULA', 'RANDOM_FORMULA', 'RANDOM_NULL_FORMULA', 'FORMULA', 'NULL_FORMULA')\n"
        "pathlib.Path(os.environ['COMPARISON_CAPTURE']).write_text(json.dumps("
        "{'argv': sys.argv[1:], 'settings': {key: os.environ.get(key) for key in keys}}))\n"
    )
    scheduler.chmod(0o755)
    environment = {
        **os.environ, "PATH": str(binaries) + os.pathsep + os.environ.get("PATH", ""),
        "COMPARISON_CAPTURE": str(capture), "FORMULA": "unwanted inherited formula",
        "NULL_FORMULA": "unwanted inherited null",
    }
    result = subprocess.run(["bash", str(RUNNERS / f"run_lmm_{kind}.sh")],
                            cwd=tmp_path, env=environment, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    submitted = json.loads(capture.read_text())
    assert submitted["argv"][:2] == ["--export=ALL", f"--job-name=lmm_{kind}"]
    assert submitted["argv"][2].endswith("/runners/analysis/lmm_cgi_change_qoi/run_lmm.sh")
    assert submitted["argv"][3].endswith("/masters.tsv")
    settings = submitted["settings"]
    assert settings["SEX_EFFECT"] == "both"
    assert settings["LINK_FUNCTIONS"] == "identity log"
    assert settings["MODEL_COMPARISON"] == "auto"
    assert settings["FORMULA"] is None and settings["NULL_FORMULA"] is None

    # Test the actual model spaces rather than matching formula strings. Include
    # independent placement, dose, and field variation to avoid accidental nesting.
    rng = np.random.default_rng(4501)
    n = 80
    frame = dict(cgi_start=rng.integers(3, 8, n), age=rng.uniform(20, 80, n),
                 ef_sf=rng.uniform(.4, 2, n), E=rng.uniform(.1, 2, n),
                 sex=np.tile(["F", "M"], n // 2),
                 electrode_placement=np.tile(["RUL", "BT", "BF", "RUL"], n // 4))
    for sex in ("FIXED", "RANDOM"):
        designs = [np.asarray(dmatrix(settings[f"{sex}_{suffix}"].split("~", 1)[1], frame))
                   for suffix in ("FORMULA", "NULL_FORMULA")]
        full, null = designs
        rank_full, rank_null = map(np.linalg.matrix_rank, designs)
        union_rank = np.linalg.matrix_rank(np.column_stack(designs))
        if kind == "nested":
            assert rank_full - rank_null == 2
            assert union_rank == rank_full
        else:
            assert union_rank > rank_full and union_rank > rank_null
        assert ("C(sex)" in settings[f"{sex}_FORMULA"]) == (sex == "FIXED")
        assert ("C(sex)" in settings[f"{sex}_NULL_FORMULA"]) == (sex == "FIXED")
