#!/usr/bin/env bash
# Submit each configured model/simulation/aggregation combination.
# ARRAY_TASKS selects a subset; MAX_CONCURRENT limits queued task concurrency.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPOSITORY_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"
ARRAY_SCRIPT="$SCRIPT_DIR/run_lmm.slurm"
source "$SCRIPT_DIR/lmm_combinations.sh"
TASK_MAX=$((${#LMM_COMBINATIONS[@]} - 1))
export LMM_RUNNER="$REPOSITORY_ROOT/cli/run_lmm.py"
export ECT_WORKFLOW_ROOT="$REPOSITORY_ROOT"
export LMM_EXCLUDE_SUBJECTS="${LMM_EXCLUDE_SUBJECTS-subj-cat-010}"
ANALYSIS_DIR="$(cd -- "${ANALYSIS_DIR:-${SCRIPT_DIR}}" && pwd)"
export ANALYSIS_DIR
ARRAY_TASKS="${ARRAY_TASKS:-0-$TASK_MAX}"
MAX_CONCURRENT="${MAX_CONCURRENT:-${#LMM_COMBINATIONS[@]}}"
LOG_DIR="${LMM_LOG_DIR:-${RESULTS_DIR:?Set RESULTS_DIR or LMM_LOG_DIR}/legacy/lmm/logs}"

if [[ ! "${ARRAY_TASKS}" =~ ^[0-9]+(-[0-9]+)?(,[0-9]+(-[0-9]+)?)*$ ]]; then
    printf 'ERROR: ARRAY_TASKS must select task IDs from 0 to %s.\n' "$TASK_MAX" >&2
    exit 2
fi
IFS=',' read -r -a TASK_RANGES <<< "${ARRAY_TASKS}"
for TASK_RANGE in "${TASK_RANGES[@]}"; do
    if (( 10#${TASK_RANGE%-*} > 10#${TASK_RANGE#*-} || 10#${TASK_RANGE#*-} > TASK_MAX )); then
        printf 'ERROR: ARRAY_TASKS contains a reversed or out-of-bounds range: %s\n' "${TASK_RANGE}" >&2
        exit 2
    fi
done
if [[ ! "${MAX_CONCURRENT}" =~ ^[1-9][0-9]*$ ]]; then
    printf 'ERROR: MAX_CONCURRENT must be a positive integer.\n' >&2
    exit 2
fi

for INPUT_FILE in "${ARRAY_SCRIPT}" "${LMM_RUNNER}"; do
    if [[ ! -f "${INPUT_FILE}" || ! -r "${INPUT_FILE}" ]]; then
        printf 'ERROR: Required script is missing or unreadable: %s\n' "${INPUT_FILE}" >&2
        exit 1
    fi
done

# Slurm opens logs before the worker starts, so create the directory here.
mkdir -p -- "${LOG_DIR}"
LOG_DIR="$(cd -- "${LOG_DIR}" && pwd)"
printf 'Submitting LMM array %s (maximum %s concurrent tasks).\nLogs: %s\n' "${ARRAY_TASKS}" "${MAX_CONCURRENT}" "${LOG_DIR}"

exec sbatch \
    --chdir="${ANALYSIS_DIR}" \
    --array="${ARRAY_TASKS}%${MAX_CONCURRENT}" \
    --job-name=lmm \
    --output="${LOG_DIR}/%A_%a.out" \
    --error="${LOG_DIR}/%A_%a.err" \
    --export=ALL \
    "${ARRAY_SCRIPT}" "$@"
