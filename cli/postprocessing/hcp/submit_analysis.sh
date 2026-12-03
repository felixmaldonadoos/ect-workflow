#!/usr/bin/env bash
# Submit one HCP ROI analysis job for all query CSV rows.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORKER="$SCRIPT_DIR/analysis.slurm"

# Study settings; optional environment overrides use these same names.
HCP_FIELD_NAME="${HCP_FIELD_NAME-magnE_mean}"
HCP_CPUS="${HCP_CPUS:-8}"
HCP_QUERY_PATH="${HCP_QUERY_PATH:-$SCRIPT_DIR/sample.csv}"
HCP_RESULTS_ROOT="${HCP_RESULTS_ROOT:-/projects/p32903/Alex2/results}"
HCP_ANALYSIS_LOG_DIR="${HCP_ANALYSIS_LOG_DIR:-$SCRIPT_DIR/logs/analysis}"

DRY_RUN=false
for argument in "$@"; do
    case "$argument" in
        --dry-run) DRY_RUN=true ;;
        -h|--help)
            echo "Usage: bash submit_analysis.sh [--dry-run]"
            echo "Configure HCP_FIELD_NAME, HCP_CPUS, HCP_QUERY_PATH, HCP_RESULTS_ROOT, and HCP_ANALYSIS_LOG_DIR."
            echo "Current field: $HCP_FIELD_NAME; CPUs: $HCP_CPUS; query: $HCP_QUERY_PATH"
            exit 0
            ;;
        *) echo "Error: unknown option: $argument" >&2; exit 2 ;;
    esac
done

if [[ ! "$HCP_CPUS" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: HCP_CPUS must be a positive integer." >&2
    exit 2
fi
if [[ -z "${HCP_FIELD_NAME//[[:space:]]/}" ]]; then
    echo "Error: HCP_FIELD_NAME must not be empty." >&2
    exit 2
fi
for required_file in "$WORKER" "$SCRIPT_DIR/analysis.py" "$HCP_QUERY_PATH"; do
    if [[ ! -f "$required_file" || ! -r "$required_file" ]]; then
        echo "Error: required file not found or unreadable: $required_file" >&2
        exit 1
    fi
done
HCP_QUERY_PATH="$(realpath -- "$HCP_QUERY_PATH")"
HCP_RESULTS_ROOT="$(realpath -m -- "$HCP_RESULTS_ROOT")"
HCP_ANALYSIS_LOG_DIR="$(realpath -m -- "$HCP_ANALYSIS_LOG_DIR")"

export HCP_SCRIPT_DIR="$SCRIPT_DIR"
COMMAND=(
    sbatch
    --export=ALL
    --chdir="$SCRIPT_DIR"
    --cpus-per-task="$HCP_CPUS"
    --output="$HCP_ANALYSIS_LOG_DIR/analysis_%j.out"
    --error="$HCP_ANALYSIS_LOG_DIR/analysis_%j.err"
    "$WORKER"
    --query-path "$HCP_QUERY_PATH"
    --results-root "$HCP_RESULTS_ROOT"
    --field-name "$HCP_FIELD_NAME"
    --cpus "$HCP_CPUS"
)

echo "Query CSV: $HCP_QUERY_PATH"
echo "Field: $HCP_FIELD_NAME; CPUs: $HCP_CPUS"
printf 'Submission:'
printf ' %q' "${COMMAND[@]}"
printf '\n'
if [[ "$DRY_RUN" == true ]]; then
    exit 0
fi
command -v sbatch >/dev/null 2>&1 || { echo "Error: sbatch not found." >&2; exit 1; }
mkdir -p -- "$HCP_ANALYSIS_LOG_DIR"
exec "${COMMAND[@]}"
