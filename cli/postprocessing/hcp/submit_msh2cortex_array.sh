#!/usr/bin/env bash
# Submit one msh2cortex task per query CSV row.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORKER="$SCRIPT_DIR/msh2cortex_array.slurm"

# Study settings; optional environment overrides use these same names.
HCP_QUERY_PATH="${HCP_QUERY_PATH:-/projects/p32903/Alex2/ect-results-tools/query_result_5.csv}"
HCP_ARRAY_THROTTLE="${HCP_ARRAY_THROTTLE:-450}"
HCP_ARRAY_MAX_JOBS="${HCP_ARRAY_MAX_JOBS:-0}"
HCP_ARRAY_LOG_DIR="${HCP_ARRAY_LOG_DIR:-$SCRIPT_DIR/logs/msh2cortex_array}"
HCP_VALIDATE_PYTHON="${HCP_VALIDATE_PYTHON:-python3}"

DEBUG=false
DRY_RUN=false
for argument in "$@"; do
    case "$argument" in
        --debug) DEBUG=true ;;
        --dry-run) DRY_RUN=true ;;
        -h|--help)
            echo "Usage: bash submit_msh2cortex_array.sh [--debug] [--dry-run]"
            echo "Throttle: $HCP_ARRAY_THROTTLE; maximum jobs: $HCP_ARRAY_MAX_JOBS (0 means all CSV rows)."
            echo "--debug caps both jobs and concurrency at 5."
            echo "Configure HCP_QUERY_PATH, HCP_ARRAY_THROTTLE, HCP_ARRAY_MAX_JOBS, and HCP_ARRAY_LOG_DIR."
            exit 0
            ;;
        *) echo "Error: unknown option: $argument" >&2; exit 2 ;;
    esac
done

if [[ ! "$HCP_ARRAY_THROTTLE" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: HCP_ARRAY_THROTTLE must be a positive integer." >&2
    exit 2
fi
if [[ ! "$HCP_ARRAY_MAX_JOBS" =~ ^(0|[1-9][0-9]*)$ ]]; then
    echo "Error: HCP_ARRAY_MAX_JOBS must be a nonnegative integer (0 means all CSV rows)." >&2
    exit 2
fi
if [[ "$DEBUG" == true ]]; then
    if (( HCP_ARRAY_THROTTLE > 5 )); then HCP_ARRAY_THROTTLE=5; fi
    if (( HCP_ARRAY_MAX_JOBS == 0 || HCP_ARRAY_MAX_JOBS > 5 )); then HCP_ARRAY_MAX_JOBS=5; fi
fi

for required_file in "$WORKER" "$SCRIPT_DIR/msh2cortex_single.py" "$SCRIPT_DIR/validate_msh2cortex_array.py" "$SCRIPT_DIR/../hdf5_to_msh.py" "$HCP_QUERY_PATH"; do
    if [[ ! -f "$required_file" || ! -r "$required_file" ]]; then
        echo "Error: required file not found or unreadable: $required_file" >&2
        exit 1
    fi
done
HCP_QUERY_PATH="$(realpath -- "$HCP_QUERY_PATH")"
HCP_ARRAY_LOG_DIR="$(realpath -m -- "$HCP_ARRAY_LOG_DIR")"
TASK_COUNT="$("$HCP_VALIDATE_PYTHON" -B "$SCRIPT_DIR/validate_msh2cortex_array.py" "$HCP_QUERY_PATH" --max-jobs "$HCP_ARRAY_MAX_JOBS")"
if (( HCP_ARRAY_THROTTLE > TASK_COUNT )); then HCP_ARRAY_THROTTLE="$TASK_COUNT"; fi

export HCP_SCRIPT_DIR="$SCRIPT_DIR"
export HCP_QUERY_PATH
COMMAND=(
    sbatch
    --export=ALL
    --chdir="$SCRIPT_DIR"
    --array="1-${TASK_COUNT}%${HCP_ARRAY_THROTTLE}"
    --output="$HCP_ARRAY_LOG_DIR/msh2cortex_%A_%a.out"
    --error="$HCP_ARRAY_LOG_DIR/msh2cortex_%A_%a.err"
    "$WORKER"
)

echo "Query CSV: $HCP_QUERY_PATH"
echo "Array: first $TASK_COUNT rows, at most $HCP_ARRAY_THROTTLE concurrent tasks"
printf 'Submission:'
printf ' %q' "${COMMAND[@]}"
printf '\n'
if [[ "$DRY_RUN" == true ]]; then
    exit 0
fi
command -v sbatch >/dev/null 2>&1 || { echo "Error: sbatch not found." >&2; exit 1; }
mkdir -p -- "$HCP_ARRAY_LOG_DIR"
exec "${COMMAND[@]}"
