#!/usr/bin/env bash
#SBATCH --job-name=hcp_lmm_prepare
#SBATCH --account=p32903
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=01:00:00
#SBATCH --export=ALL

# Heavy preparation runs on this allocation, then queues children and exits.
set -euo pipefail
SCRIPT_DIR="${HCP_LMM_SCRIPT_DIR:-/projects/p32903/Alex2/ect-workflow/cli/hcp}"
SUBMITTER="$SCRIPT_DIR/submit_lmm.sh"
if [[ ! -f "$SUBMITTER" || ! -r "$SUBMITTER" ]]; then
    echo "Error: frozen HCP LMM submitter is missing or unreadable: $SUBMITTER" >&2
    exit 1
fi
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
exec bash "$SUBMITTER" "$@" --prepare-and-submit
