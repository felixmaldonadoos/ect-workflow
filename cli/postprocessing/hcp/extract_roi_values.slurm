#!/usr/bin/env bash
#SBATCH --job-name=hcp_extract_roi_values
#SBATCH --account=p32903
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=13G 
#SBATCH --time=00:50:00
#SBATCH --export=ALL

## 10 min, 10GB for 408 meshes (2 models * 2 steps * N subjects = 408 calc)

# Submit with submit_extract_roi_values.sh, which sets CPU allocation and log paths.
set -euo pipefail

: "${HCP_SCRIPT_DIR:?Submit with submit_extract_roi_values.sh}"
RUNNER="$HCP_SCRIPT_DIR/extract_roi_values.py"
if [[ ! -f "$RUNNER" || ! -r "$RUNNER" ]]; then
    echo "Error: ROI extraction runner not found or unreadable: $RUNNER" >&2
    exit 1
fi

if [[ -n "${SIMNIBS_PYTHON:-}" ]]; then
    EXTRACT_ROI_PYTHON="$SIMNIBS_PYTHON"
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
    EXTRACT_ROI_PYTHON=python
fi

export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

echo "Job: ${SLURM_JOB_ID:-not set}; allocated CPUs: ${SLURM_CPUS_PER_TASK:-1}"
exec srun "$EXTRACT_ROI_PYTHON" -B -u "$RUNNER" "$@"
