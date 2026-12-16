"""Real frozen link fits feed the ordinary saved-result report command."""

import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from simnibs_parcel_analysis.master_correlations import run_master_correlations


ROOT = Path(__file__).resolve().parents[1]


def _registry(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


@pytest.mark.parametrize("via_runner,comparison", [(False, "none"), (True, "nonnested"), (True, "nested")],
                         ids=["legacy-cli", "runner-j-comparison", "runner-f-comparison"])
def test_frozen_identity_and_log_both_sex_models_generate_html_csv_and_pdf(tmp_path, via_runner, comparison):
    rng = np.random.default_rng(419)
    n = 36
    field = rng.uniform(.1, 2, n)
    age = rng.uniform(20, 70, n)
    factor = rng.uniform(.5, 2.5, n)
    baseline = rng.integers(4, 8, n)
    sex = np.tile(["F", "M"], n // 2)
    change = np.exp(.1 + .25 * field + .002 * age + .04 * factor + np.where(sex == "M", .3, -.3))
    change += rng.normal(0, .15, n)
    change[:2] = [0, -.1]
    source = tmp_path / "clinical.csv"
    pd.DataFrame({
        "person_id": [f"p{i // 2}" for i in range(n)], "series_num": np.arange(n) % 2 + 1,
        "sex": sex, "age": age, "cgi_start": baseline, "cgi_end": baseline - change,
        "cgi_change": change, "ef_sf": factor, "magnE_mean_lh.V1": field,
        "field_name": "magnE_mean", "roi_statistic": "mean", "asf": "asf_5",
        "dataset_root": "source", "model_type_dir": "skin_single", "step": "step_0", "threshold": 80,
        "electrode_placement": np.where(np.arange(n) % 3 == 0, "bilateral", "RUL"),
    }).to_csv(source, index=False)
    original_hash = sha256(source.read_bytes()).hexdigest()
    batch = tmp_path / "batch"
    if not via_runner:
        batch.mkdir()
    environment = {**os.environ, "RESULTS_DIR": str(batch), "PYTHONDONTWRITEBYTECODE": "1",
                   "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MPLBACKEND": "Agg",
                   "MPLCONFIGDIR": str(tmp_path / "matplotlib")}
    if via_runner:
        sources = tmp_path / "sources.tsv"
        _registry(sources, [dict(atlas="hcp_parcel", roi_statistic="mean", master_path=str(source))])
        pairs = dict(
            FIXED_FORMULA="cgi_change ~ cgi_start + ef_sf + E + E:ef_sf + age + C(sex)",
            FIXED_NULL_FORMULA="cgi_change ~ cgi_start + electrode_placement + age + C(sex)",
            RANDOM_FORMULA="cgi_change ~ cgi_start + ef_sf + E + E:ef_sf + age",
            RANDOM_NULL_FORMULA="cgi_change ~ cgi_start + electrode_placement + age",
        )
        if comparison == "nested":
            pairs.update(FIXED_NULL_FORMULA="cgi_change ~ cgi_start + ef_sf + age + C(sex)",
                         RANDOM_NULL_FORMULA="cgi_change ~ cgi_start + ef_sf + age")
        completed = subprocess.run([
            "bash", str(ROOT / "runners/analysis/lmm_cgi_change_qoi/run_lmm.sh"), str(sources),
        ], cwd=tmp_path, env={**environment, **pairs, "RESULTS_ROOT": str(batch),
                              "ECT_WORKFLOW_ROOT": str(ROOT), "SIMNIBS_PYTHON": sys.executable,
                              "SEX_EFFECT": "both", "LINK_FUNCTIONS": "identity log", "SLURM_NTASKS": "1",
                              "SLURM_JOB_ID": "synthetic", "FORMULA": "", "NULL_FORMULA": "",
                              "MODEL_COMPARISON": "auto"},
           text=True, capture_output=True, timeout=360)
        assert completed.returncode == 0, completed.stdout + completed.stderr
        batches = list(batch.glob("lmm_*"))
        assert len(batches) == 1
        batch = batches[0]
    registrations = []
    for link in ("identity", "log"):
        name = "hcp_parcel_mean" + ("_log" if link == "log" else "")
        if not via_runner:
            completed = subprocess.run([
                sys.executable, "-B", str(ROOT / "cli/postprocessing/lmm.py"),
                "--master-path", str(source), "--analysis-name", name, "--atlas", "hcp_parcel",
                "--link-function", link, "--sex-effect", "both", "--no-ef-interaction",
            ], cwd=tmp_path, env=environment, text=True, capture_output=True, timeout=240)
            assert completed.returncode == 0, completed.stdout + completed.stderr
        folder = batch / "lmm" / name
        manifest = json.loads((folder / "run.json").read_text())
        assert manifest["link_function"] == link
        assert (folder / "runtime/src/series_models/gaussian_log.py").is_file()
        if via_runner:
            assert (folder / "runtime/src/series_models/model_comparison.py").is_file()
            assert manifest["comparison_settings"] == {"method": "auto"}
        assert manifest["inputs"]["master_path"]["sha256"] == original_hash
        statuses = pd.read_csv(folder / "fit_status.csv")
        assert set(statuses.sex_effect_choice) == {"fixed", "random"}
        assert statuses.link_function.eq(link).all()
        if link == "log":
            assert statuses.likelihood_valid.all(), statuses[["sex_effect_choice", "error"]].to_dict("records")
            assert statuses.fit_backend.eq("scipy_gaussian_log_ml").all()
            assert statuses.backend_version.eq(2).all()
        if via_runner:
            for sex_model in ("fixed", "random"):
                spec = manifest["models"][sex_model]
                assert ("C(sex)" in spec["full"]["fixed_formula"]) == (sex_model == "fixed")
                assert ("C(sex)" in spec["null"]["fixed_formula"]) == (sex_model == "fixed")
                saved = manifest["formula_options_by_sex"][sex_model]
                assert saved["formula"] == spec["full"]["full_formula"]
            nulls = pd.read_csv(folder / "null_results.csv")
            assert set(nulls.sex_effect_choice) == {"fixed", "random"}
            aic = pd.read_csv(folder / "aic/comparisons.csv")
            assert len(aic.loc[~aic.is_null]) == 2
            assert statuses.n_parameters.eq(statuses.n_fixed_effects + statuses.sex_effect_choice.map({"fixed": 1, "random": 2})).all()
            comparisons = pd.read_csv(folder / "model_comparisons.csv")
            assert len(comparisons) == 2
            assert comparisons.comparison_full_model_id.eq(comparisons.model_id).all()
            for row in comparisons.itertuples():
                if link == "identity" and row.sex_effect_choice == "fixed":
                    assert row.comparison_status == "ok"
                    if comparison == "nested":
                        assert row.comparison_method == "partial_f"
                        assert row.comparison_f_df_num == 2
                    else:
                        assert row.comparison_method == "davidson_mackinnon_j"
                        assert row.comparison_j_full_into_null_status == "ok"
                        assert row.comparison_j_null_into_full_status == "ok"
                else:
                    assert row.comparison_status == "unavailable"
        assert json.loads((folder / "summary.json").read_text())["status"] == "complete"
        registrations.append(dict(analysis=name, atlas="hcp_parcel", roi_statistic="mean",
                                  link_function=link, distribution_family="gaussian", master_path=str(source)))
    if not via_runner:
        _registry(batch / "analyses.tsv", registrations)
    # The old source-only registry must not conceal the new result registry.
    if not via_runner:
        _registry(batch / "masters.tsv", [{key: value for key, value in registrations[0].items()
                                           if key not in {"link_function", "distribution_family"}}])
    spear = tmp_path / "spearman"
    spear.mkdir()
    name = "hcp_parcel_mean"
    run_master_correlations(source, values="raw", skip_permutations=True,
                            output_dir=spear / name)
    _registry(spear / "masters.tsv", [{key: value for key, value in registrations[0].items()
                                       if key not in {"link_function", "distribution_family"}}])
    output = tmp_path / "report"
    reported = subprocess.run([
        sys.executable, "-B", str(ROOT / "cli/postprocessing/report.py"),
        "--lmm-run", str(batch), "--spearman-run", str(spear), "--output-dir", str(output),
        "--fdr-method", "bh", "--pdf",
    ], cwd=tmp_path, env=environment, text=True, capture_output=True, timeout=120)
    assert reported.returncode == 0, reported.stdout + reported.stderr
    html = (output / "index.html").read_text()
    match = re.search(r'<script\b(?=[^>]*\bid=["\']report-data["\'])[^>]*>(.*?)</script\s*>', html, re.S)
    assert match
    payload = json.loads(match.group(1))
    assert {(row["link_function"], row["sex_effect_choice"]) for row in payload["lmm"]} == {
        (link, sex) for link in ("identity", "log") for sex in ("fixed", "random")}
    assert payload["spearman"]
    assert all(row["source_master_match"] == "matched" for row in payload["provenance"])
    assert pd.read_csv(output / "lmm_fits.csv").shape[0] == 4
    if via_runner:
        exported = pd.read_csv(output / "lmm_fits.csv")
        assert exported.comparison_status.eq("ok").sum() == 1
        assert exported.comparison_status.eq("unavailable").sum() == 3
    assert (output / "report.pdf").read_bytes().startswith(b"%PDF-")
    assert sha256(source.read_bytes()).hexdigest() == original_hash
