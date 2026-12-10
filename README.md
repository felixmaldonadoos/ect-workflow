# ECT workflow

Reusable analysis code, command-line tools, and configured ECT workflows live in separate directories.

| Directory | Purpose |
| --- | --- |
| `src/` | Importable functions, classes, and analysis workflows. |
| `cli/` | Reusable Python commands, shell adapters, and Slurm workers. |
| `runners/` | Project-specific datasets, cohorts, model combinations, and job orchestration. |
| `tests/` | Numerical, file-selection, plotting, and mocked job-submission regression tests. |
| `examples/` | Python usage outlines for the library APIs. |
| `notebooks/` | Interactive analyses and historical notebook exports. |
| `docs/` | Workflow instructions and scientific assumptions. |
| `resources/`, `atlases/` | Configuration, QC masks, templates, and atlas assets. |
| `archive/` | Historical patches and preserved runtime logs. |

## Setup

Use the existing SimNIBS environment with Python 3.10 or newer. To make the libraries available to notebooks and other projects, install from this repository:

```bash
conda activate simnibs_env
python -m pip install --no-deps --no-build-isolation -e .
```

Dependencies and optional `lmm`, `networks`, and `test` groups are declared in [pyproject.toml](pyproject.toml). All library packages and utility subpackages are included. Repository commands locate `src/` themselves, so they can also be invoked by absolute path from another working directory.

## Run a workflow

Set an absolute results directory outside the repository:

```bash
export RESULTS_DIR=/projects/p32903/Alex2/results/ect-analysis

# Generic commands: inspect options and supply your inputs.
python cli/run_series_mixed_effects.py --help
python cli/run_mni_nifti_pca.py --help
python cli/yeo2011/mni_yeo2011_prep_data.py --help

# Configured study workflow.
bash runners/analysis/yeo2011/run.sh --help
```

Reusable NIfTI and mixed-effects submission adapters are in `cli/slurm/`. Configured multi-model launchers are in `runners/analysis/series_models/`. Earlier atlas/PCA workflows and their job arrays are in `runners/analysis/legacy/`. Meshing and FreeSurfer postprocessing follow the same CLI/runner split.

| Workflow | Documentation |
| --- | --- |
| Structure and migration | [Architecture](docs/ARCHITECTURE.md) |
| Meshing and FreeSurfer | [Preprocessing](docs/PREPROCESSING.md) |
| Yeo2011 | [ROI extraction and correlations](docs/yeo2011/README.md) |
| Generic master correlations | [Atlas-independent Spearman and permutation tests](cli/postprocessing/README.md) |
| Clinical ROI summaries | [Mean, trimmed mean, and percentile masters](docs/ROI_STATISTICS.md) |
| HCP correlations | [Prepared-master Spearman analysis](docs/HCP_CORRELATIONS_README.md) |
| NIfTI PCA | [NIfTI PCA](docs/NIFTI_PCA_README.md) |
| Mixed-effects models and AIC | [Series models](docs/SERIES_MIXED_EFFECTS_README.md) |
| Parcel PCA and global E | [Parcel analysis](docs/PARCEL_ANALYSIS.md) |
| Session tables | [Session APIs and mapping](docs/SESSION_TABLE_README.md) |

## Use the libraries

```python
from simnibs_parcel_analysis.atlas_workflow import run_all_atlases
from simnibs_parcel_analysis.global_e import run_all_atlases_global_p95_weighted
from simnibs_parcel_analysis.utils.prepare_session_file_table import map_session_files
from nifti_pca.pca import fit_pca
from series_models.fitting import FitSettings
from networks.mni_yeo2011_prep_data import build_series_roi_master
```

## Verify changes

```bash
python -m pytest -q
# Alternative test runner, with the scientific dependencies installed:
python run_tests.py
```

Job-submission tests use local stubs and do not submit cluster jobs.
