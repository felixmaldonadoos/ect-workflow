#!/bin/bash
#SBATCH --account=p32903
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --job-name=lmm
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --export=ALL

# Submit through runners/analysis/legacy/run_lmm_submit.sh. The wrapper creates
# external log directories and exports the checkout location before submission.
# Model/simulation/aggregation selectors come from lmm_combinations.sh.

set -euo pipefail

TASK_ID="${SLURM_ARRAY_TASK_ID:?Submit using run_lmm_submit.sh}"
ANALYSIS_DIR="${ANALYSIS_DIR:-$PWD}"
REPOSITORY_ROOT="${ECT_WORKFLOW_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)}"
source "$REPOSITORY_ROOT/runners/analysis/legacy/lmm_combinations.sh"
TASK_MAX=$((${#LMM_COMBINATIONS[@]} - 1))
if [[ ! "$TASK_ID" =~ ^[0-9]+$ ]] || (( 10#$TASK_ID > TASK_MAX )); then
    printf 'ERROR: Invalid array task ID: %s (expected 0-%s).\n' "$TASK_ID" "$TASK_MAX" >&2
    exit 2
fi
read -r MODEL_TYPE SIMULATION_TYPE AGGREGATION <<< "${LMM_COMBINATIONS[10#$TASK_ID]}"

# These selectors also determine the output directory; prevent mismatched labels.
for ARGUMENT in "$@"; do
    case "${ARGUMENT%%=*}" in
        --model-type|--simulation-type|--aggregation|--output-dir)
            printf 'ERROR: %s is set by this script; edit lmm_combinations.sh or set OUTPUT_ROOT.\n' "${ARGUMENT}" >&2
            exit 2
            ;;
    esac
done

: "${SLURM_JOB_ID:?Submit this script using sbatch}"
# Slurm executes a spooled script copy: resolve the runner from the working directory.
cd -- "$ANALYSIS_DIR"
LMM_RUNNER="${LMM_RUNNER:-$REPOSITORY_ROOT/cli/run_lmm.py}"
QUERY_FILE="${QUERY_FILE:-/projects/p32903/Alex2/ect-results-tools/query_result.csv}"
CLINICAL_FILE="${CLINICAL_FILE:-/projects/p32903/Alex2/datasets/STU00225089/.clincal_notes/cgi_batch_latest.xlsx}"
SUBJECT_SCAN_MAP="${SUBJECT_SCAN_MAP:-$REPOSITORY_ROOT/resources/config/subject_scan_map.json}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RESULTS_DIR:?Set RESULTS_DIR or OUTPUT_ROOT}/legacy/lmm}"
OUTPUT_DIR="${OUTPUT_ROOT}/${MODEL_TYPE}/${SIMULATION_TYPE}/clinical_${AGGREGATION}/job_${SLURM_JOB_ID}"
LMM_CONDA_SH="${LMM_CONDA_SH:-$HOME/software/miniconda3/etc/profile.d/conda.sh}"
LMM_CONDA_ENV="${LMM_CONDA_ENV:-simnibs_env}"

for INPUT_FILE in "${LMM_RUNNER}" "${QUERY_FILE}" "${CLINICAL_FILE}" "${SUBJECT_SCAN_MAP}" "${LMM_CONDA_SH}"; do
    if [[ ! -f "${INPUT_FILE}" || ! -r "${INPUT_FILE}" ]]; then
        printf 'ERROR: Input file is missing or unreadable: %s\n' "${INPUT_FILE}" >&2
        exit 1
    fi
done

source "${LMM_CONDA_SH}"
conda activate "${LMM_CONDA_ENV}"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="${OMP_NUM_THREADS}"
export MKL_NUM_THREADS="${OMP_NUM_THREADS}"
export NUMEXPR_NUM_THREADS="${OMP_NUM_THREADS}"

printf 'Job: %s\nModel: %s\nSimulation: %s\nAggregation: %s\n' "${SLURM_JOB_ID}" "${MODEL_TYPE}" "${SIMULATION_TYPE}" "${AGGREGATION}"
printf 'Python: %s\nOutput: %s\n' "$(command -v python)" "${OUTPUT_DIR}"

SUBJECT_EXCLUSION_ARGUMENTS=()
if [[ -n "${LMM_EXCLUDE_SUBJECTS:-}" ]]; then
    read -r -a EXCLUDED_SUBJECT_IDS <<< "$LMM_EXCLUDE_SUBJECTS"
    SUBJECT_EXCLUSION_ARGUMENTS=(--exclude-subjects "${EXCLUDED_SUBJECT_IDS[@]}")
fi

exec srun --ntasks=1 python -u "${LMM_RUNNER}" \
    --sessions-xlsx "${CLINICAL_FILE}" \
    --session-sheet stimulus --outcome-sheet Sheet1 \
    --query-path "${QUERY_FILE}" \
    --model-type "${MODEL_TYPE}" --simulation-type "${SIMULATION_TYPE}" \
    --subject-scan-map "${SUBJECT_SCAN_MAP}" \
    "${SUBJECT_EXCLUSION_ARGUMENTS[@]}" \
    --dose-column ef_sf --aggregation "${AGGREGATION}" \
    --output-dir "${OUTPUT_DIR}" \
    "$@"
