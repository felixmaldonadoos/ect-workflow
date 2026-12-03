#!/usr/bin/env bash
#SBATCH --job-name=msh2cortex
#SBATCH --account=p32903
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=10G
#SBATCH --time=00:50:00
#SBATCH --output=logs/msh2cortex_%A_%a.out
#SBATCH --error=logs/msh2cortex_%A_%a.err
#SBATCH --export=ALL

# Submit with submit_msh2cortex_array.sh, which sets the array range and throttle.
set -euo pipefail

if (( $# > 0 )); then
    echo "Error: submit through submit_msh2cortex_array.sh; this worker takes no arguments." >&2
    exit 2
fi
: "${HCP_SCRIPT_DIR:?Submit with submit_msh2cortex_array.sh}"
: "${HCP_QUERY_PATH:?Submit with submit_msh2cortex_array.sh}"
if [[ ! "${SLURM_ARRAY_TASK_ID:-}" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: a positive SLURM_ARRAY_TASK_ID is required." >&2
    exit 1
fi
RUNNER="$HCP_SCRIPT_DIR/msh2cortex_single.py"
if [[ ! -r "$RUNNER" || ! -f "$HCP_QUERY_PATH" || ! -r "$HCP_QUERY_PATH" ]]; then
    echo "Error: single-row runner or query CSV is missing or unreadable." >&2
    exit 1
fi

if [[ -n "${SIMNIBS_PYTHON:-}" ]]; then
    ARRAY_PYTHON="$SIMNIBS_PYTHON"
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
    ARRAY_PYTHON=python
fi

export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export NUMEXPR_NUM_THREADS="$OMP_NUM_THREADS"

echo "Job: ${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-not set}}, task: $SLURM_ARRAY_TASK_ID"
echo "Query CSV: $HCP_QUERY_PATH"
exec srun "$ARRAY_PYTHON" -B -u "$RUNNER" \
    --query-path "$HCP_QUERY_PATH" --row "$SLURM_ARRAY_TASK_ID"
