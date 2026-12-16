#!/usr/bin/env bash
#SBATCH --job-name=cabnp_volume
#SBATCH --account=p32903
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=04:00:00

# Build reusable clinical inputs, extract CAB-NP volume parcels, then publish a master.
set -euo pipefail

usage() {
    cat <<'USAGE'
Usage: bash runners/analysis/cabnp/run.sh [--local] [--dry-run] [options]

Default: submit one Slurm job; --local runs its stages on this host.
--dry-run prints commands and creates no files or directories.
  --query-path CSV             Refreshed artifact inventory.
  --clinical-path XLSX         Workbook used only when preparing new clinical inputs.
  --clinical-master CSV        Reuse a saved ROI-free master; requires --simulation-summary.
  --simulation-summary CSV     Pinned simulation summary accompanying the saved master.
  --subject-scan-map JSON      Override scan choices; an empty value disables the default.
  --query-filter COLUMN=VALUE  Repeat for input selection; repeated columns use OR.
  --atlas-path CIFTI --lut-path TSV --field-name NAME
  --roi-methods METHOD [...]   mean, trimmean, percentile (default: mean).
  --trim-percent NUMBER       Percentage trimmed from each value tail (default: 5).
  --percentile NUMBER         Ordinary sample percentile (default: 95).
  --results-root DIR --output-dir DIR --cache-dir DIR
  --exclude-roi KEYVALUE       Repeat for explicit analysis exclusions.
  --check-files                Check preparation anchors and m2m paths on disk.

CABNP_* variables override the corresponding input paths, results root, field,
Slurm ACCOUNT/PARTITION/CPUS/MEM/TIME, LOG_DIR, CHUNK_SIZE, ROI_METHODS
(space-separated), TRIM_PERCENT, and PERCENTILE.
Interpreter: SIMNIBS_PYTHON, or CONDA_INIT_SCRIPT and SIMNIBS_CONDA_ENV.
USAGE
}
fail() { printf 'CAB-NP runner: %s\n' "$*" >&2; exit 2; }
print_command() { printf '  '; printf '%q ' "$@"; printf '\n'; }

REPO_ROOT="${CABNP_REPO_ROOT:-${ECT_WORKFLOW_ROOT:-}}"
if [[ -z "$REPO_ROOT" ]]; then
    if [[ -n "${SLURM_JOB_ID:-}" ]]; then
        REPO_ROOT=/projects/p32903/Alex2/ect-workflow
    else
        REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
    fi
fi
REPO_ROOT="$(realpath -- "$REPO_ROOT")"
PROJECT_ROOT="$(dirname -- "$REPO_ROOT")"
CLI_DIR="$REPO_ROOT/cli/postprocessing/cabnp"
ATLAS_DIR="$REPO_ROOT/atlases/ColeAnticevicNetPartition-master"
ATLAS_STEM=CortexSubcortex_ColeAnticevic_NetPartition_wSubcorGSR_parcels_LR
QUERY_PATH="${CABNP_QUERY_PATH:-$PROJECT_ROOT/ect-results-tools/query_result.csv}"
CLINICAL_PATH="${CABNP_CLINICAL_PATH:-$PROJECT_ROOT/datasets/STU00225089/.clincal_notes/cgi_batch_latest_20261202_2253.xlsx}"
CLINICAL_MASTER="${CABNP_CLINICAL_MASTER:-}"
SIMULATION_SUMMARY="${CABNP_SIMULATION_SUMMARY:-}"
SCAN_MAP="${CABNP_SUBJECT_SCAN_MAP-$REPO_ROOT/resources/config/subject_scan_map.json}"
ATLAS_PATH="${CABNP_ATLAS_PATH:-$ATLAS_DIR/$ATLAS_STEM.dlabel.nii}"
LUT_PATH="${CABNP_LUT_PATH:-$ATLAS_DIR/${ATLAS_STEM}_LabelKey.txt}"
FIELD_NAME="${CABNP_FIELD_NAME:-magnE_mean}"
RESULTS_ROOT="${CABNP_RESULTS_ROOT:-$PROJECT_ROOT/results/clinical_masters/cabnp_volume}"
RUN_DIR="${CABNP_OUTPUT_DIR:-}"
CACHE_DIR="${CABNP_CACHE_DIR:-}"
CHUNK_SIZE="${CABNP_CHUNK_SIZE:-100000}"
read -r -a ROI_METHODS <<< "${CABNP_ROI_METHODS:-mean}"
TRIM_PERCENT="${CABNP_TRIM_PERCENT:-5}"
PERCENTILE="${CABNP_PERCENTILE:-95}"
LOCAL=false
DRY_RUN=false
CHECK_FILES=false
FILTERS=()
EXCLUSIONS=()
while (( $# )); do
    case "$1" in
        --local) LOCAL=true; shift ;;
        --dry-run) DRY_RUN=true; shift ;;
        --check-files) CHECK_FILES=true; shift ;;
        --roi-methods)
            shift
            ROI_METHODS=()
            while (( $# )) && [[ "$1" != --* ]]; do
                ROI_METHODS+=("$1")
                shift
            done
            (( ${#ROI_METHODS[@]} )) || fail '--roi-methods requires at least one method.'
            ;;
        -h|--help) usage; exit 0 ;;
        --query-path|--clinical-path|--clinical-master|--simulation-summary|--subject-scan-map|--atlas-path|--lut-path|--field-name|--results-root|--output-dir|--cache-dir|--query-filter|--exclude-roi|--trim-percent|--percentile)
            (( $# >= 2 )) || fail "Missing value for $1"
            case "$1" in
                --query-path) QUERY_PATH="$2" ;; --clinical-path) CLINICAL_PATH="$2" ;;
                --clinical-master) CLINICAL_MASTER="$2" ;; --simulation-summary) SIMULATION_SUMMARY="$2" ;;
                --subject-scan-map) SCAN_MAP="$2" ;; --atlas-path) ATLAS_PATH="$2" ;;
                --lut-path) LUT_PATH="$2" ;; --field-name) FIELD_NAME="$2" ;;
                --results-root) RESULTS_ROOT="$2" ;; --output-dir) RUN_DIR="$2" ;;
                --cache-dir) CACHE_DIR="$2" ;; --query-filter) FILTERS+=("$2") ;;
                --exclude-roi) EXCLUSIONS+=("$2") ;;
                --trim-percent) TRIM_PERCENT="$2" ;; --percentile) PERCENTILE="$2" ;;
            esac
            shift 2 ;;
        *) fail "Unknown argument: $1" ;;
    esac
done
[[ "$FIELD_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || fail 'Invalid field name.'
[[ "$CHUNK_SIZE" =~ ^[1-9][0-9]*$ ]] || fail 'CABNP_CHUNK_SIZE must be positive.'
(( ${#ROI_METHODS[@]} )) || fail 'At least one ROI method is required.'
SEEN_ROI_METHODS=' '
for method in "${ROI_METHODS[@]}"; do
    case "$method" in mean|trimmean|percentile) ;; *) fail "Unknown ROI method: $method" ;; esac
    [[ "$SEEN_ROI_METHODS" != *" $method "* ]] || fail "Duplicate ROI method: $method"
    SEEN_ROI_METHODS+="$method "
done
for parameter in "$TRIM_PERCENT" "$PERCENTILE"; do
    [[ "$parameter" =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)$ ]] || fail 'ROI percentages must be finite nonnegative decimal numbers.'
done
awk -v trim="$TRIM_PERCENT" -v percentile="$PERCENTILE" 'BEGIN {exit !(trim >= 0 && trim < 50 && percentile >= 0 && percentile <= 100)}' || fail 'Require 0 <= trim-percent < 50 and 0 <= percentile <= 100.'
if [[ -n "$CLINICAL_MASTER" || -n "$SIMULATION_SUMMARY" ]]; then
    [[ -n "$CLINICAL_MASTER" && -n "$SIMULATION_SUMMARY" ]] || fail 'Reuse requires both --clinical-master and --simulation-summary.'
    (( ${#FILTERS[@]} == 0 )) || fail 'Query filters apply when preparing clinical inputs; reused masters already pin their simulations.'
fi
for roi in "${EXCLUSIONS[@]}"; do
    [[ "$roi" =~ ^[1-9][0-9]*$ ]] || fail "Invalid --exclude-roi: $roi"
done
QUERY_PATH="$(realpath -m -- "$QUERY_PATH")"
CLINICAL_PATH="$(realpath -m -- "$CLINICAL_PATH")"
ATLAS_PATH="$(realpath -m -- "$ATLAS_PATH")"
LUT_PATH="$(realpath -m -- "$LUT_PATH")"
RESULTS_ROOT="$(realpath -m -- "$RESULTS_ROOT")"
[[ -z "$SCAN_MAP" ]] || SCAN_MAP="$(realpath -m -- "$SCAN_MAP")"
[[ -z "$CACHE_DIR" ]] || CACHE_DIR="$(realpath -m -- "$CACHE_DIR")"
if [[ -n "$CLINICAL_MASTER" ]]; then
    CLINICAL_MASTER="$(realpath -m -- "$CLINICAL_MASTER")"
    SIMULATION_SUMMARY="$(realpath -m -- "$SIMULATION_SUMMARY")"
fi
if [[ -z "$RUN_DIR" ]]; then
    RUN_DIR="$RESULTS_ROOT/cabnp_$(TZ=America/Chicago date +%Y%m%d_%H%M%S_%N)_${SLURM_JOB_ID:-local}"
fi
RUN_DIR="$(realpath -m -- "$RUN_DIR")"
[[ ! -e "$RUN_DIR" ]] || fail "Output directory already exists: $RUN_DIR"
if [[ -n "${SIMNIBS_PYTHON:-}" && "$SIMNIBS_PYTHON" == */* ]]; then
    SIMNIBS_PYTHON="$(realpath -m -- "$SIMNIBS_PYTHON")"
    export SIMNIBS_PYTHON
fi
if [[ -n "${CONDA_INIT_SCRIPT:-}" ]]; then
    CONDA_INIT_SCRIPT="$(realpath -m -- "$CONDA_INIT_SCRIPT")"
    export CONDA_INIT_SCRIPT
fi
FORWARD=(--local --query-path "$QUERY_PATH" --clinical-path "$CLINICAL_PATH"
         --subject-scan-map "$SCAN_MAP" --atlas-path "$ATLAS_PATH" --lut-path "$LUT_PATH"
         --field-name "$FIELD_NAME" --results-root "$RESULTS_ROOT" --output-dir "$RUN_DIR")
FORWARD+=(--roi-methods "${ROI_METHODS[@]}" --trim-percent "$TRIM_PERCENT" --percentile "$PERCENTILE")
[[ -z "$CACHE_DIR" ]] || FORWARD+=(--cache-dir "$CACHE_DIR")
[[ -z "$CLINICAL_MASTER" ]] || FORWARD+=(--clinical-master "$CLINICAL_MASTER" --simulation-summary "$SIMULATION_SUMMARY")
[[ "$CHECK_FILES" == false ]] || FORWARD+=(--check-files)
for value in "${FILTERS[@]}"; do FORWARD+=(--query-filter "$value"); done
for value in "${EXCLUSIONS[@]}"; do FORWARD+=(--exclude-roi "$value"); done
LOG_DIR="$(realpath -m -- "${CABNP_LOG_DIR:-$RESULTS_ROOT/logs}")"
SUBMISSION=(sbatch --export=ALL --chdir="$REPO_ROOT" --job-name="${CABNP_JOB_NAME:-cabnp_volume}"
            --account="${CABNP_ACCOUNT:-p32903}" --partition="${CABNP_PARTITION:-short}"
            --nodes=1 --ntasks=1 --cpus-per-task="${CABNP_CPUS:-1}"
            --mem="${CABNP_MEM:-32G}" --time="${CABNP_TIME:-03:00:00}"
            --output="$LOG_DIR/cabnp_%j.out" --error="$LOG_DIR/cabnp_%j.err"
            "$REPO_ROOT/runners/analysis/cabnp/run.sh" "${FORWARD[@]}")

PREPARE=()
if [[ -z "$CLINICAL_MASTER" ]]; then
    CLINICAL_MASTER="$RUN_DIR/inputs/clinical_master.csv"
    SIMULATION_SUMMARY="$RUN_DIR/inputs/simulation_summary.csv"
    PREPARE=("$CLI_DIR/prepare_inputs.py" --query-path "$QUERY_PATH" --clinical-path "$CLINICAL_PATH" --output-dir "$RUN_DIR/inputs")
    [[ -z "$SCAN_MAP" ]] || PREPARE+=(--subject-scan-map "$SCAN_MAP")
    [[ "$CHECK_FILES" == false ]] || PREPARE+=(--check-files)
    for value in "${FILTERS[@]}"; do PREPARE+=(--query-filter "$value"); done
fi
EXTRACT=("$CLI_DIR/extract_roi_values.py" --simulation-summary "$SIMULATION_SUMMARY"
         --query-path "$QUERY_PATH" --atlas-path "$ATLAS_PATH" --lut-path "$LUT_PATH"
         --field-name "$FIELD_NAME" --output-dir "$RUN_DIR/extraction" --chunk-size "$CHUNK_SIZE")
EXTRACT+=(--roi-methods "${ROI_METHODS[@]}" --trim-percent "$TRIM_PERCENT" --percentile "$PERCENTILE")
[[ -z "$CACHE_DIR" ]] || EXTRACT+=(--cache-dir "$CACHE_DIR")
ASSEMBLE=("$CLI_DIR/prep_clinical_table.py" --clinical-master "$CLINICAL_MASTER"
          --qoi-path "$RUN_DIR/extraction/${FIELD_NAME}_all.csv" --field-name "$FIELD_NAME"
          --output-dir "$RUN_DIR/clinical")
ASSEMBLE+=(--roi-methods "${ROI_METHODS[@]}" --trim-percent "$TRIM_PERCENT" --percentile "$PERCENTILE")
for value in "${EXCLUSIONS[@]}"; do ASSEMBLE+=(--exclude-roi "$value"); done

if [[ "$DRY_RUN" == true ]]; then
    if [[ "$LOCAL" == false && -z "${SLURM_JOB_ID:-}" ]]; then
        printf 'Submission:\n'; print_command "${SUBMISSION[@]}"
    fi
    printf 'Run directory: %s\n' "$RUN_DIR"
    if (( ${#PREPARE[@]} )); then print_command "${SIMNIBS_PYTHON:-python}" -B -u "${PREPARE[@]}"; fi
    print_command "${SIMNIBS_PYTHON:-python}" -B -u "${EXTRACT[@]}"
    print_command "${SIMNIBS_PYTHON:-python}" -B -u "${ASSEMBLE[@]}"
    print_command cp -- "$RUN_DIR/clinical/masters.tsv" "$RUN_DIR/masters.tsv"
    exit 0
fi
for input in "$QUERY_PATH" "$ATLAS_PATH" "$LUT_PATH"; do
    [[ -f "$input" && -r "$input" ]] || fail "Input is not readable: $input"
done
if (( ${#PREPARE[@]} )); then
    [[ -f "$CLINICAL_PATH" && -r "$CLINICAL_PATH" ]] || fail "Clinical workbook is not readable: $CLINICAL_PATH"
    [[ -z "$SCAN_MAP" || -r "$SCAN_MAP" ]] || fail "Scan map is not readable: $SCAN_MAP"
else
    [[ -r "$CLINICAL_MASTER" && -r "$SIMULATION_SUMMARY" ]] || fail 'Saved clinical master or simulation summary is not readable.'
fi
if [[ "$LOCAL" == false && -z "${SLURM_JOB_ID:-}" ]]; then
    command -v sbatch >/dev/null 2>&1 || fail 'sbatch is not available; use --local on an appropriate host.'
    mkdir -p -- "$LOG_DIR"
    export CABNP_REPO_ROOT="$REPO_ROOT"
    "${SUBMISSION[@]}"
    exit 0
fi
if [[ -n "${SIMNIBS_PYTHON:-}" ]]; then
    PIPELINE_PYTHON="$SIMNIBS_PYTHON"
else
    set +u
    source "${CONDA_INIT_SCRIPT:-$HOME/software/miniconda3/etc/profile.d/conda.sh}"
    conda activate "${SIMNIBS_CONDA_ENV:-simnibs_env}"
    set -u
    PIPELINE_PYTHON=python
fi
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p -- "$(dirname -- "$RUN_DIR")"
mkdir -- "$RUN_DIR"
if (( ${#PREPARE[@]} )); then "$PIPELINE_PYTHON" -B -u "${PREPARE[@]}"; fi
"$PIPELINE_PYTHON" -B -u "${EXTRACT[@]}"
"$PIPELINE_PYTHON" -B -u "${ASSEMBLE[@]}"
cp -- "$RUN_DIR/clinical/masters.tsv" "$RUN_DIR/masters.tsv"
printf 'CAB-NP clinical master registry: %s\n' "$RUN_DIR/masters.tsv"
