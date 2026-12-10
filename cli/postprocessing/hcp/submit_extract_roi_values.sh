#!/usr/bin/env bash
# Submit one HCP ROI extraction job for all query CSV rows and requested levels.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORKER="$SCRIPT_DIR/extract_roi_values.slurm"

# Study settings; optional environment overrides use these same names.
HCP_FIELD_NAME="${HCP_FIELD_NAME-magnE_mean}"
HCP_CPUS="${HCP_CPUS:-8}"
HCP_QUERY_PATH="${HCP_QUERY_PATH:-$SCRIPT_DIR/sample.csv}"
HCP_RESULTS_ROOT="${HCP_RESULTS_ROOT:-/projects/p32903/Alex2/results}"
HCP_EXTRACT_ROI_LOG_DIR="${HCP_EXTRACT_ROI_LOG_DIR:-$SCRIPT_DIR/logs/extract_roi_values}"
HCP_ROI_LEVEL="${HCP_ROI_LEVEL:-both}"
ROI_METHODS="${ROI_METHODS:-mean}"
TRIM_PERCENT="${TRIM_PERCENT:-5}"
PERCENTILE="${PERCENTILE:-95}"

DRY_RUN=false
for argument in "$@"; do
    case "$argument" in
        --dry-run) DRY_RUN=true ;;
        -h|--help)
            echo "Usage: bash submit_extract_roi_values.sh [--dry-run]"
            echo "Configure HCP_FIELD_NAME, HCP_CPUS, HCP_QUERY_PATH, HCP_RESULTS_ROOT, HCP_EXTRACT_ROI_LOG_DIR, HCP_ROI_LEVEL, and optional HCP_REGION_LABELS_PATH."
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
case "$HCP_ROI_LEVEL" in
    parcel|cortex|both) ;;
    *) echo "Error: HCP_ROI_LEVEL must be parcel, cortex, or both." >&2; exit 2 ;;
esac
for required_file in "$WORKER" "$SCRIPT_DIR/extract_roi_values.py" "$HCP_QUERY_PATH"; do
    if [[ ! -f "$required_file" || ! -r "$required_file" ]]; then
        echo "Error: required file not found or unreadable: $required_file" >&2
        exit 1
    fi
done
HCP_QUERY_PATH="$(realpath -- "$HCP_QUERY_PATH")"
HCP_RESULTS_ROOT="$(realpath -m -- "$HCP_RESULTS_ROOT")"
HCP_EXTRACT_ROI_LOG_DIR="$(realpath -m -- "$HCP_EXTRACT_ROI_LOG_DIR")"
if [[ -n "${HCP_REGION_LABELS_PATH:-}" ]]; then
    if [[ ! -f "$HCP_REGION_LABELS_PATH" || ! -r "$HCP_REGION_LABELS_PATH" ]]; then
        echo "Error: region labels CSV not found or unreadable: $HCP_REGION_LABELS_PATH" >&2
        exit 1
    fi
    HCP_REGION_LABELS_PATH="$(realpath -- "$HCP_REGION_LABELS_PATH")"
fi

export HCP_SCRIPT_DIR="$SCRIPT_DIR"
COMMAND=(
    sbatch
    --export=ALL
    --chdir="$SCRIPT_DIR"
    --cpus-per-task="$HCP_CPUS"
    --output="$HCP_EXTRACT_ROI_LOG_DIR/extract_roi_values_%j.out"
    --error="$HCP_EXTRACT_ROI_LOG_DIR/extract_roi_values_%j.err"
    "$WORKER"
    --query-path "$HCP_QUERY_PATH"
    --results-root "$HCP_RESULTS_ROOT"
    --field-name "$HCP_FIELD_NAME"
    --cpus "$HCP_CPUS"
    --roi-level "$HCP_ROI_LEVEL"
)
if [[ -n "${HCP_REGION_LABELS_PATH:-}" ]]; then
    COMMAND+=(--region-labels "$HCP_REGION_LABELS_PATH")
fi
if [[ "$ROI_METHODS" != mean || "$TRIM_PERCENT" != 5 || "$PERCENTILE" != 95 ]]; then
    read -r -a METHODS <<< "$ROI_METHODS"
    COMMAND+=(--roi-methods "${METHODS[@]}" --trim-percent "$TRIM_PERCENT" --percentile "$PERCENTILE")
fi

echo "Query CSV: $HCP_QUERY_PATH"
echo "Field: $HCP_FIELD_NAME; CPUs: $HCP_CPUS"
echo "ROI level: $HCP_ROI_LEVEL"
printf 'Submission:'
printf ' %q' "${COMMAND[@]}"
printf '\n'
if [[ "$DRY_RUN" == true ]]; then
    exit 0
fi
command -v sbatch >/dev/null 2>&1 || { echo "Error: sbatch not found." >&2; exit 1; }
mkdir -p -- "$HCP_EXTRACT_ROI_LOG_DIR"
exec "${COMMAND[@]}"
