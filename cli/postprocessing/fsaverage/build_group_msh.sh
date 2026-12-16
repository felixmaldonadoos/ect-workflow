#!/usr/bin/env bash
#SBATCH --job-name=fsaverage_population
#SBATCH --account=p32903
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=00:25:00
#SBATCH --export=ALL

# Submit with sbatch build_group_msh.sh --master-path /path/to/clinical_master.csv.
# Source datasets are pooled within each simulation configuration.
# All configurations are saved as named fields in one fsaverage mesh.
set -euo pipefail

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    echo "Usage: sbatch build_group_msh.sh --master-path MASTER.csv [--results-root DIR] [--field-name FIELD] [--dry-run]"
    echo "Datasets are combined within each asf/model/step/threshold configuration."
    echo "One population_fsavg.msh contains mean and SD fields for all configurations."
    echo "Environment: SIMNIBS_PYTHON, or CONDA_INIT_SCRIPT and SIMNIBS_CONDA_ENV (default simnibs_env)."
    echo "FSAVERAGE_SCRIPT_DIR can override the directory containing build_group_msh.py."
    exit 0
fi

# Slurm runs a spooled copy of this script, so BASH_SOURCE cannot locate Python.
FSAVERAGE_SCRIPT_DIR="${FSAVERAGE_SCRIPT_DIR:-/projects/p32903/Alex2/ect-workflow/cli/postprocessing/fsaverage}"
RUNNER="$FSAVERAGE_SCRIPT_DIR/build_group_msh.py"
if [[ ! -f "$RUNNER" || ! -r "$RUNNER" ]]; then
    echo "Error: population-average runner not found or unreadable: $RUNNER" >&2
    exit 1
fi

if [[ -n "${SIMNIBS_PYTHON:-}" ]]; then
    FSAVERAGE_PYTHON="$SIMNIBS_PYTHON"
else
    CONDA_INIT_SCRIPT="${CONDA_INIT_SCRIPT:-$HOME/software/miniconda3/etc/profile.d/conda.sh}"
    if [[ ! -r "$CONDA_INIT_SCRIPT" ]]; then
        echo "Error: conda initialization script not found or unreadable: $CONDA_INIT_SCRIPT" >&2
        exit 1
    fi
    set +u
    # shellcheck source=/dev/null
    source "$CONDA_INIT_SCRIPT"
    conda activate "${SIMNIBS_CONDA_ENV:-simnibs_env}"
    set -u
    FSAVERAGE_PYTHON=python
fi

export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

echo "Job: ${SLURM_JOB_ID:-not set}; allocated CPUs: ${SLURM_CPUS_PER_TASK:-1}"
exec srun "$FSAVERAGE_PYTHON" -B -u "$RUNNER" "$@"
