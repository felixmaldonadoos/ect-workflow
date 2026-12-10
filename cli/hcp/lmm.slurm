#!/usr/bin/env bash
#SBATCH --job-name=hcp_lmm
#SBATCH --account=p32903
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=01:00:00
#SBATCH --export=ALL

# Submitted by submit_lmm.sh; the same worker also runs dependent finalization.
set -euo pipefail

SCRIPT_DIR="${HCP_LMM_SCRIPT_DIR:-/projects/p32903/Alex2/ect-workflow/cli/hcp}"
RUNNER="$SCRIPT_DIR/lmm.py"
if [[ ! -f "$RUNNER" || ! -r "$RUNNER" ]]; then
    echo "Error: HCP LMM runner is missing or unreadable: $RUNNER" >&2
    exit 1
fi
MODE="${1:-}"
case "$MODE" in
    fit|finalize) shift ;;
    *) echo "Usage: lmm.slurm fit|finalize --analysis-name NAME" >&2; exit 2 ;;
esac

if [[ -n "${HCP_LMM_PYTHON:-}" ]]; then
    ANALYSIS_PYTHON="$HCP_LMM_PYTHON"
else
    CONDA_INIT_SCRIPT="${HCP_LMM_CONDA_SH:-$HOME/software/miniconda3/etc/profile.d/conda.sh}"
    if [[ ! -f "$CONDA_INIT_SCRIPT" || ! -r "$CONDA_INIT_SCRIPT" ]]; then
        echo "Error: Conda initialization script is missing or unreadable: $CONDA_INIT_SCRIPT" >&2
        exit 1
    fi
    set +u
    # shellcheck source=/dev/null
    source "$CONDA_INIT_SCRIPT"
    conda activate "${HCP_LMM_CONDA_ENV:-simnibs_env}"
    set -u
    ANALYSIS_PYTHON=python
fi

export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
ARGS=("$MODE" "$@")
if [[ "$MODE" == fit ]]; then
    TASK_ID="${SLURM_ARRAY_TASK_ID:?Submit array fits using submit_lmm.sh}"
    if [[ ! "$TASK_ID" =~ ^[0-9]+$ ]]; then
        echo "Error: SLURM_ARRAY_TASK_ID must be a nonnegative integer." >&2
        exit 2
    fi
    ARGS+=(--task-id "$TASK_ID")
fi
exec srun --ntasks=1 "$ANALYSIS_PYTHON" -B -u "$RUNNER" "${ARGS[@]}"
