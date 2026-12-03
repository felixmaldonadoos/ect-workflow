#!/usr/bin/env bash
#SBATCH --job-name=hcp_spearman
#SBATCH --account=p32903
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:10:00
#SBATCH --chdir=/projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp
#SBATCH --output=logs/hcp_spearman%j/.out
#SBATCH --error=logs/hcp_spearman/%j/.err
#SBATCH --export=ALL

# Run directly with Bash or submit as one Slurm job.
set -euo pipefail

# Slurm runs a spool copy of this file, so use the recorded source directory.
SCRIPT_DIR="${HCP_SCRIPT_DIR:-/projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp}"
RUNNER="$SCRIPT_DIR/../../hcp/correlations.py"
if [[ ! -f "$RUNNER" || ! -r "$RUNNER" ]]; then
    echo "Error: correlation runner not found or unreadable: $RUNNER" >&2
    exit 1
fi

# Study settings; edit here or override with these environment variables.
MASTER_PATH="${HCP_MASTER_PATH:-/projects/p32903/Alex2/results/hpc/hpc_20261202/clinical_20261203_033426/magnE_mean_clinical_master.csv}"
FIELD_NAME="${HCP_FIELD_NAME:-magnE_mean}"
OUTCOME="${HCP_OUTCOME:-cgi_change}"
VALUES="${HCP_VALUES:-both}"
ALL_DATASETS="${HCP_ALL_DATASETS:-true}"
N_PERMUTATIONS="${HCP_N_PERMUTATIONS:-9999}"
SKIP_PERMUTATIONS="${HCP_SKIP_PERMUTATIONS:-false}"
SEED="${HCP_SEED:-42}"
BATCH_SIZE="${HCP_BATCH_SIZE:-256}"
HCP_REGION_LABELS_PATH="${HCP_REGION_LABELS_PATH:-/projects/p32903/Alex2/ect-workflow/atlases/hcp/HCP-MMP1_UniqueRegionList.csv}"

ARGS=(
    --master-path "$MASTER_PATH"
    --field-name "$FIELD_NAME"
    --outcome "$OUTCOME"
    --values "$VALUES"
    --n-permutations "$N_PERMUTATIONS"
    --seed "$SEED"
    --batch-size "$BATCH_SIZE"
)
case "$SKIP_PERMUTATIONS" in
    true) ARGS+=(--skip-permutations) ;;
    false) ;;
    *) echo "Error: HCP_SKIP_PERMUTATIONS must be true or false." >&2; exit 2 ;;
esac
case "$ALL_DATASETS" in
    true) ARGS+=(--all-datasets) ;;
    false) ;;
    *) echo "Error: HCP_ALL_DATASETS must be true or false." >&2; exit 2 ;;
esac
if [[ -n "${HCP_OUTPUT_DIR:-}" ]]; then
    ARGS+=(--output-dir "$HCP_OUTPUT_DIR")
fi
if [[ -n "${HCP_REGION_LABELS_PATH:-}" ]]; then
    ARGS+=(--region-labels "$HCP_REGION_LABELS_PATH")
fi

if [[ -n "${SIMNIBS_PYTHON:-}" ]]; then
    CORRELATIONS_PYTHON="$SIMNIBS_PYTHON"
else
    CONDA_INIT_SCRIPT="${CONDA_INIT_SCRIPT:-$HOME/software/miniconda3/etc/profile.d/conda.sh}"
    if [[ ! -f "$CONDA_INIT_SCRIPT" || ! -r "$CONDA_INIT_SCRIPT" ]]; then
        echo "Error: conda initialization script not found or unreadable: $CONDA_INIT_SCRIPT" >&2
        exit 1
    fi
    set +u
    # shellcheck source=/dev/null
    source "$CONDA_INIT_SCRIPT"
    conda activate "${SIMNIBS_CONDA_ENV:-simnibs_env}"
    set -u
    CORRELATIONS_PYTHON=python
fi

# Additional CLI options override the settings above. Output defaults to a
# unique dated directory beside the master, preserving earlier runs.
exec "$CORRELATIONS_PYTHON" -B -u \
    "$RUNNER" "${ARGS[@]}" "$@"
