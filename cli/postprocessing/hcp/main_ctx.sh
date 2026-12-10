#!/usr/bin/env bash
#SBATCH --job-name=hcp_spearman_ctx
#SBATCH --account=p32903
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=15G
#SBATCH --time=00:30:00
#SBATCH --output=main_ctx_%j.out
#SBATCH --error=main_ctx_%j.err
#SBATCH --export=ALL

# Start after msh2cortex: extract HCP ROI values, prepare clinical data, optionally correlate.
# Bash submits one job by default; --local runs synchronously on the current host.
set -euo pipefail

if [[ -n "${HCP_SCRIPT_DIR:-}" ]]; then
    SCRIPT_DIR="$HCP_SCRIPT_DIR"
elif [[ -n "${SLURM_JOB_ID:-}" ]]; then
    # Slurm executes a spool copy; this is the original source directory.
    SCRIPT_DIR=/projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp
else
    SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
fi

# Study settings. Environment values override these defaults.
HCP_QUERY_PATH="${HCP_QUERY_PATH:-$SCRIPT_DIR/sample.csv}"
HCP_CLINICAL_PATH="${HCP_CLINICAL_PATH:-/projects/p32903/Alex2/datasets/STU00225089/.clincal_notes/cgi_batch_latest_20261202_2253.xlsx}"
HCP_SUBJECT_SCAN_MAP="${HCP_SUBJECT_SCAN_MAP-$SCRIPT_DIR/../../../resources/config/subject_scan_map.json}"
HCP_REGION_LABELS_PATH="${HCP_REGION_LABELS_PATH:-$SCRIPT_DIR/../../../atlases/hcp/HCP-MMP1_UniqueRegionList.csv}"
HCP_RESULTS_ROOT="${HCP_RESULTS_ROOT:-/projects/p32903/Alex2/results}"
HCP_FIELD_NAME="${HCP_FIELD_NAME:-magnE_mean}"
HCP_ROI_LEVEL="${HCP_ROI_LEVEL:-cortex}"
HCP_NORMALIZATION_COLUMN="${HCP_NORMALIZATION_COLUMN:-}"
ROI_METHODS="${ROI_METHODS:-mean}"
TRIM_PERCENT="${TRIM_PERCENT:-5}"
PERCENTILE="${PERCENTILE:-95}"
HCP_CPUS="${HCP_CPUS:-${SLURM_CPUS_PER_TASK:-8}}"
HCP_OUTCOME="${HCP_OUTCOME:-cgi_change}"
HCP_VALUES="${HCP_VALUES:-both}"
HCP_ALL_DATASETS="${HCP_ALL_DATASETS:-true}"
HCP_SKIP_PERMUTATIONS="${HCP_SKIP_PERMUTATIONS:-false}"
HCP_N_PERMUTATIONS="${HCP_N_PERMUTATIONS:-9999}"
HCP_SEED="${HCP_SEED:-42}"
HCP_BATCH_SIZE="${HCP_BATCH_SIZE:-256}"
HCP_CTX_JOB_NAME="${HCP_CTX_JOB_NAME:-}"
HCP_CTX_LOG_DIR="${HCP_CTX_LOG_DIR:-}"
HCP_CTX_ACCOUNT="${HCP_CTX_ACCOUNT:-p32903}"
HCP_CTX_PARTITION="${HCP_CTX_PARTITION:-short}"
HCP_CTX_MEM="${HCP_CTX_MEM:-13G}"
HCP_CTX_TIME="${HCP_CTX_TIME:-01:00:00}"

LOCAL=false
DRY_RUN=false
MASTER_ONLY=false
for argument in "$@"; do
    case "$argument" in
        --local) LOCAL=true ;;
        --dry-run) DRY_RUN=true ;;
        --master-only) MASTER_ONLY=true ;;
        --skip-permutations) HCP_SKIP_PERMUTATIONS=true ;;
        -h|--help)
            cat <<'USAGE'
Usage: bash main_ctx.sh [--dry-run] [--master-only] [--skip-permutations] [--local]

Default: submit one Slurm job that runs extraction -> clinical master -> correlations.
Requires an existing fsaverage mesh query produced after msh2cortex.
--local runs all stages on the current host; --dry-run only prints commands.
--master-only stops after creating the clinical master for use in LMM analyses.

Inputs: HCP_QUERY_PATH, HCP_CLINICAL_PATH, HCP_SUBJECT_SCAN_MAP (empty disables),
        HCP_REGION_LABELS_PATH, HCP_RESULTS_ROOT, HCP_FIELD_NAME, HCP_CPUS.
ROI level: HCP_ROI_LEVEL=cortex (default) or parcel (360 labeled HCP ROIs).
Preparation: HCP_NORMALIZATION_COLUMN (empty disables; e.g. magnE_mean_brain_mean).
ROI summaries: ROI_METHODS (default mean), TRIM_PERCENT (default 5), PERCENTILE (default 95).
Statistics: HCP_OUTCOME, HCP_VALUES, HCP_ALL_DATASETS, HCP_SKIP_PERMUTATIONS,
            HCP_N_PERMUTATIONS, HCP_SEED, HCP_BATCH_SIZE.
Submission: HCP_CTX_JOB_NAME, HCP_CTX_LOG_DIR, HCP_CTX_ACCOUNT,
            HCP_CTX_PARTITION, HCP_CTX_MEM, HCP_CTX_TIME.
Interpreter: SIMNIBS_PYTHON, or CONDA_INIT_SCRIPT and SIMNIBS_CONDA_ENV.

Fresh stage outputs are passed explicitly; HCP_QOI_PATH, HCP_MASTER_PATH and
HCP_OUTPUT_DIR are not used.
USAGE
            exit 0 ;;
        *) echo "Error: unknown option: $argument" >&2; exit 2 ;;
    esac
done

if [[ "$MASTER_ONLY" == true ]]; then
    HCP_CTX_JOB_NAME="${HCP_CTX_JOB_NAME:-hcp_master_$HCP_ROI_LEVEL}"
    HCP_CTX_LOG_DIR="${HCP_CTX_LOG_DIR:-$SCRIPT_DIR/logs/make_clinical_master}"
else
    HCP_CTX_JOB_NAME="${HCP_CTX_JOB_NAME:-hcp_spearman_ctx}"
    HCP_CTX_LOG_DIR="${HCP_CTX_LOG_DIR:-$SCRIPT_DIR/logs/main_ctx}"
fi

fail() { echo "Error: $*" >&2; exit 2; }
print_command() { printf '  '; printf '%q ' "$@"; printf '\n'; }

read -r -a METHOD_NAMES <<< "$ROI_METHODS"
STATISTIC_IDS_TEXT="$(python3 -B - "$TRIM_PERCENT" "$PERCENTILE" "${METHOD_NAMES[@]}" <<'PY'
from decimal import Decimal
import math
import sys

trim, percentile = map(float, sys.argv[1:3])
trim, percentile = (0.0 if value == 0 else value for value in (trim, percentile))
methods = sys.argv[3:]
if not math.isfinite(trim) or not 0 <= trim < 50:
    raise SystemExit('TRIM_PERCENT must be finite and satisfy 0 <= value < 50.')
if not math.isfinite(percentile) or not 0 <= percentile <= 100:
    raise SystemExit('PERCENTILE must be finite and satisfy 0 <= value <= 100.')
if not methods or len(set(methods)) != len(methods) or set(methods) - {'mean', 'trimmean', 'percentile'}:
    raise SystemExit('ROI_METHODS must contain unique mean, trimmean, or percentile names.')
for method in sorted(methods, key=lambda name: name != 'mean'):
    value = trim if method == 'trimmean' else percentile
    print('mean' if method == 'mean' else f'{method}_{format(Decimal(str(value)).normalize(), "f")}')
PY
)" || fail 'Invalid ROI summary settings.'
mapfile -t STATISTIC_IDS <<< "$STATISTIC_IDS_TEXT"
SUMMARY_ARGS=()
if [[ "${METHOD_NAMES[*]}" != mean || "$TRIM_PERCENT" != 5 || "$PERCENTILE" != 95 ]]; then
    SUMMARY_ARGS=(--roi-methods "${METHOD_NAMES[@]}" --trim-percent "$TRIM_PERCENT" --percentile "$PERCENTILE")
fi

[[ "$HCP_CPUS" =~ ^[1-9][0-9]*$ ]] || fail 'HCP_CPUS must be a positive integer.'
[[ "$HCP_FIELD_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || fail 'Invalid HCP_FIELD_NAME.'
case "$HCP_ROI_LEVEL" in
    parcel)
        LEVEL_SUFFIX=''
        CLINICAL_SUBDIR=clinical
        CORRELATION_SUBDIR=spearman
        ;;
    cortex)
        LEVEL_SUFFIX=_cortex
        CLINICAL_SUBDIR=clinical_cortex
        CORRELATION_SUBDIR=spearman_cortex
        ;;
    *) fail 'HCP_ROI_LEVEL must be parcel or cortex.' ;;
esac
QOI_FILENAME="${HCP_FIELD_NAME}${LEVEL_SUFFIX}_all.csv"
MASTER_FILENAME="${HCP_FIELD_NAME}${LEVEL_SUFFIX}_clinical_master.csv"
if [[ "$MASTER_ONLY" == false ]]; then
    for count in "$HCP_N_PERMUTATIONS" "$HCP_BATCH_SIZE"; do
        [[ "$count" =~ ^[1-9][0-9]*$ ]] || fail 'Permutation and batch counts must be positive integers.'
    done
    [[ "$HCP_SEED" =~ ^[0-9]+$ ]] || fail 'HCP_SEED must be a nonnegative integer.'
    [[ -n "${HCP_OUTCOME//[[:space:]]/}" ]] || fail 'HCP_OUTCOME must not be blank.'
    [[ "$HCP_OUTCOME" != [[:space:]]* && "$HCP_OUTCOME" != *[[:space:]] ]] || fail 'HCP_OUTCOME must not have surrounding whitespace.'
    case "$HCP_VALUES" in raw|scaled|both) ;; *) fail 'HCP_VALUES must be raw, scaled or both.' ;; esac
    case "$HCP_ALL_DATASETS" in true|false) ;; *) fail 'HCP_ALL_DATASETS must be true or false.' ;; esac
    case "$HCP_SKIP_PERMUTATIONS" in true|false) ;; *) fail 'HCP_SKIP_PERMUTATIONS must be true or false.' ;; esac
fi
if [[ -n "${SLURM_CPUS_PER_TASK:-}" ]]; then
    [[ "$SLURM_CPUS_PER_TASK" =~ ^[1-9][0-9]*$ ]] || fail 'Invalid SLURM_CPUS_PER_TASK.'
    (( HCP_CPUS <= SLURM_CPUS_PER_TASK )) || fail 'HCP_CPUS exceeds the allocated CPUs.'
fi

SCRIPT_DIR="$(realpath -- "$SCRIPT_DIR")"
HCP_QUERY_PATH="$(realpath -m -- "$HCP_QUERY_PATH")"
HCP_CLINICAL_PATH="$(realpath -m -- "$HCP_CLINICAL_PATH")"
HCP_REGION_LABELS_PATH="$(realpath -m -- "$HCP_REGION_LABELS_PATH")"
HCP_RESULTS_ROOT="$(realpath -m -- "$HCP_RESULTS_ROOT")"
HCP_CTX_LOG_DIR="$(realpath -m -- "$HCP_CTX_LOG_DIR")"
if [[ -n "$HCP_SUBJECT_SCAN_MAP" ]]; then
    HCP_SUBJECT_SCAN_MAP="$(realpath -m -- "$HCP_SUBJECT_SCAN_MAP")"
fi
# Submission changes the working directory; preserve caller-relative overrides.
if [[ -n "${SIMNIBS_PYTHON:-}" && "$SIMNIBS_PYTHON" == */* ]]; then
    SIMNIBS_PYTHON="$(realpath -m -- "$SIMNIBS_PYTHON")"
    export SIMNIBS_PYTHON
fi
if [[ -n "${CONDA_INIT_SCRIPT:-}" ]]; then
    CONDA_INIT_SCRIPT="$(realpath -m -- "$CONDA_INIT_SCRIPT")"
    export CONDA_INIT_SCRIPT
fi
EXTRACT_RUNNER="$SCRIPT_DIR/extract_roi_values.py"
CLINICAL_RUNNER="$SCRIPT_DIR/prep_clinical_table.py"
CORRELATION_RUNNER="$SCRIPT_DIR/../../hcp/correlations.py"
RUNNERS=("$EXTRACT_RUNNER" "$CLINICAL_RUNNER")
[[ "$MASTER_ONLY" == true ]] || RUNNERS+=("$CORRELATION_RUNNER")
for runner in "${RUNNERS[@]}"; do
    [[ -f "$runner" && -r "$runner" ]] || fail "Runner not found or unreadable: $runner"
done

EXTRACT_ARGS=(--query-path "$HCP_QUERY_PATH" --results-root "$HCP_RESULTS_ROOT"
              --field-name "$HCP_FIELD_NAME" --cpus "$HCP_CPUS" --roi-level "$HCP_ROI_LEVEL"
              --region-labels "$HCP_REGION_LABELS_PATH")
CLINICAL_ARGS=(--clinical-path "$HCP_CLINICAL_PATH" --field-name "$HCP_FIELD_NAME"
               --region-labels "$HCP_REGION_LABELS_PATH")
EXTRACT_ARGS+=("${SUMMARY_ARGS[@]}")
CLINICAL_ARGS+=("${SUMMARY_ARGS[@]}")
if [[ -n "$HCP_SUBJECT_SCAN_MAP" ]]; then
    CLINICAL_ARGS+=(--subject-scan-map "$HCP_SUBJECT_SCAN_MAP")
fi
if [[ -n "$HCP_NORMALIZATION_COLUMN" ]]; then
    CLINICAL_ARGS+=(--normalization-column "$HCP_NORMALIZATION_COLUMN")
fi
if [[ "$MASTER_ONLY" == true ]]; then
    echo "HCP $HCP_ROI_LEVEL pipeline: extraction -> clinical master"
else
    CORRELATION_ARGS=(--field-name "$HCP_FIELD_NAME" --outcome "$HCP_OUTCOME"
                      --values "$HCP_VALUES" --n-permutations "$HCP_N_PERMUTATIONS"
                      --seed "$HCP_SEED" --batch-size "$HCP_BATCH_SIZE"
                      --region-labels "$HCP_REGION_LABELS_PATH")
    [[ "$HCP_ALL_DATASETS" == false ]] || CORRELATION_ARGS+=(--all-datasets)
    [[ "$HCP_SKIP_PERMUTATIONS" == false ]] || CORRELATION_ARGS+=(--skip-permutations)
    echo "HCP $HCP_ROI_LEVEL pipeline: extraction -> clinical master -> correlations"
    echo "Value families: $HCP_VALUES; pool datasets: $HCP_ALL_DATASETS; skip permutations: $HCP_SKIP_PERMUTATIONS"
fi
echo "Query: $HCP_QUERY_PATH"
echo "Field: $HCP_FIELD_NAME; CPUs: $HCP_CPUS"
echo "Normalization column: ${HCP_NORMALIZATION_COLUMN:-none}"
echo "ROI summaries: ${STATISTIC_IDS[*]}"

SUBMISSION=(sbatch --export=ALL --chdir="$SCRIPT_DIR"
            --job-name="$HCP_CTX_JOB_NAME" --account="$HCP_CTX_ACCOUNT"
            --partition="$HCP_CTX_PARTITION" --nodes=1 --ntasks=1
            --cpus-per-task="$HCP_CPUS" --mem="$HCP_CTX_MEM" --time="$HCP_CTX_TIME"
            --output="$HCP_CTX_LOG_DIR/main_ctx_%j.out"
            --error="$HCP_CTX_LOG_DIR/main_ctx_%j.err"
            "$SCRIPT_DIR/main_ctx.sh" --local)
[[ "$MASTER_ONLY" == false ]] || SUBMISSION+=(--master-only)
if [[ "$DRY_RUN" == true ]]; then
    if [[ "$LOCAL" == false && -z "${SLURM_JOB_ID:-}" ]]; then
        echo 'Submission:'
        print_command "${SUBMISSION[@]}"
    fi
    echo 'Sequential stages (the extraction run directory is chosen at runtime):'
    print_command "${SIMNIBS_PYTHON:-python}" -B -u "$EXTRACT_RUNNER" "${EXTRACT_ARGS[@]}" \
        --result-path-file '<private extraction receipt>'
    print_command "${SIMNIBS_PYTHON:-python}" -B -u "$CLINICAL_RUNNER" "${CLINICAL_ARGS[@]}" \
        --qoi-path "<new extraction run>/$QOI_FILENAME" \
        --output-dir "<new extraction run>/$CLINICAL_SUBDIR"
    if [[ "$MASTER_ONLY" == false ]]; then
        for statistic in "${STATISTIC_IDS[@]}"; do
            preview_clinical="<new extraction run>/$CLINICAL_SUBDIR"
            [[ "$statistic" == mean ]] || preview_clinical+="/statistics/$statistic"
            print_command "${SIMNIBS_PYTHON:-python}" -B -u "$CORRELATION_RUNNER" "${CORRELATION_ARGS[@]}" \
                --master-path "$preview_clinical/$MASTER_FILENAME" \
                --output-dir "$preview_clinical/$CORRELATION_SUBDIR"
        done
    fi
    exit 0
fi

for input_file in "$HCP_QUERY_PATH" "$HCP_CLINICAL_PATH" "$HCP_REGION_LABELS_PATH"; do
    [[ -f "$input_file" && -r "$input_file" ]] || fail "Input not found or unreadable: $input_file"
done
if [[ -n "$HCP_SUBJECT_SCAN_MAP" ]]; then
    [[ -f "$HCP_SUBJECT_SCAN_MAP" && -r "$HCP_SUBJECT_SCAN_MAP" ]] || fail "Subject-scan map not readable: $HCP_SUBJECT_SCAN_MAP"
fi

if [[ "$LOCAL" == false && -z "${SLURM_JOB_ID:-}" ]]; then
    command -v sbatch >/dev/null 2>&1 || fail 'sbatch not found.'
    export HCP_SCRIPT_DIR="$SCRIPT_DIR"
    export HCP_QUERY_PATH HCP_CLINICAL_PATH HCP_SUBJECT_SCAN_MAP HCP_REGION_LABELS_PATH HCP_RESULTS_ROOT
    export HCP_FIELD_NAME HCP_ROI_LEVEL HCP_CPUS HCP_OUTCOME HCP_VALUES HCP_ALL_DATASETS HCP_SKIP_PERMUTATIONS
    export HCP_NORMALIZATION_COLUMN
    export ROI_METHODS TRIM_PERCENT PERCENTILE
    export HCP_N_PERMUTATIONS HCP_SEED HCP_BATCH_SIZE
    mkdir -p -- "$HCP_CTX_LOG_DIR"
    echo 'Submitting one job:'
    print_command "${SUBMISSION[@]}"
    exec "${SUBMISSION[@]}"
fi

if [[ -n "${SIMNIBS_PYTHON:-}" ]]; then
    PIPELINE_PYTHON="$SIMNIBS_PYTHON"
else
    CONDA_INIT_SCRIPT="${CONDA_INIT_SCRIPT:-$HOME/software/miniconda3/etc/profile.d/conda.sh}"
    [[ -r "$CONDA_INIT_SCRIPT" ]] || fail "Conda initialization script not readable: $CONDA_INIT_SCRIPT"
    set +u
    # shellcheck source=/dev/null
    source "$CONDA_INIT_SCRIPT"
    conda activate "${SIMNIBS_CONDA_ENV:-simnibs_env}"
    set -u
    PIPELINE_PYTHON=python
fi
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

PIPELINE_TMP="$(mktemp -d "${TMPDIR:-/tmp}/hcp_ctx.XXXXXXXX")"
EXTRACTION_RECEIPT="$PIPELINE_TMP/extraction.path"
STATISTICS_RECEIPT="$PIPELINE_TMP/statistics.tsv"
cleanup() {
    local pipeline_status=$?
    rm -f -- "$EXTRACTION_RECEIPT" || :
    rm -f -- "$STATISTICS_RECEIPT" || :
    rmdir -- "$PIPELINE_TMP" || :
    return "$pipeline_status"
}
trap cleanup EXIT

STAGE_COUNT=3
[[ "$MASTER_ONLY" == false ]] || STAGE_COUNT=2
echo "Stage 1/$STAGE_COUNT: extract $HCP_ROI_LEVEL values from existing fsaverage meshes"
"$PIPELINE_PYTHON" -B -u "$EXTRACT_RUNNER" "${EXTRACT_ARGS[@]}" --result-path-file "$EXTRACTION_RECEIPT"
IFS= read -r EXTRACTION_DIR < "$EXTRACTION_RECEIPT" || fail 'Extraction did not publish its completed run directory.'
[[ "$EXTRACTION_DIR" == /* ]] || fail 'Extraction receipt must contain an absolute run directory.'
QOI_PATH="$EXTRACTION_DIR/$QOI_FILENAME"
[[ -f "$EXTRACTION_DIR/manifest.json" ]] || fail "Missing completed $HCP_ROI_LEVEL extraction: $EXTRACTION_DIR"
python3 -B - "$EXTRACTION_DIR" "${STATISTIC_IDS[@]}" > "$STATISTICS_RECEIPT" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1]).resolve()
manifest = json.loads((root / 'manifest.json').read_text())
if manifest.get('status') != 'complete':
    raise SystemExit('HCP extraction is not complete.')
registry = manifest.get('statistics', {'mean': {'path': '.'}})
for identifier in sys.argv[2:]:
    if identifier not in registry:
        raise SystemExit(f'Extraction did not create requested ROI statistic: {identifier}')
    directory = (root / registry[identifier]['path']).resolve()
    expected = root if identifier == 'mean' else root / 'statistics' / identifier
    if directory != expected:
        raise SystemExit(f'Unexpected ROI-statistic extraction directory: {directory}')
    print(identifier + '\t' + str(directory))
PY
while IFS=$'\t' read -r statistic qoi_dir; do
    [[ -f "$qoi_dir/$QOI_FILENAME" ]] || fail "Missing completed $statistic QOI: $qoi_dir/$QOI_FILENAME"
done < "$STATISTICS_RECEIPT"
CLINICAL_DIR="$EXTRACTION_DIR/$CLINICAL_SUBDIR"

echo "Stage 2/$STAGE_COUNT: prepare $HCP_ROI_LEVEL clinical master from $QOI_PATH"
"$PIPELINE_PYTHON" -B -u "$CLINICAL_RUNNER" "${CLINICAL_ARGS[@]}" --qoi-path "$QOI_PATH" --output-dir "$CLINICAL_DIR"
METHOD_DIRECTORIES=()
MASTERS_REGISTRY="$EXTRACTION_DIR/${HCP_ROI_LEVEL}_masters.tsv"
printf 'roi_statistic\tclinical_master\n' > "$MASTERS_REGISTRY"
for statistic in "${STATISTIC_IDS[@]}"; do
    method_dir="$CLINICAL_DIR"
    [[ "$statistic" == mean ]] || method_dir+="/statistics/$statistic"
    [[ -f "$method_dir/$MASTER_FILENAME" ]] || fail "Clinical preparation did not create the $statistic master: $method_dir/$MASTER_FILENAME"
    [[ -f "$method_dir/roi_labels.csv" ]] || fail "Clinical preparation did not create $statistic ROI labels: $method_dir/roi_labels.csv"
    METHOD_DIRECTORIES+=("$method_dir")
    printf '%s\t%s\n' "$statistic" "$method_dir/$MASTER_FILENAME" >> "$MASTERS_REGISTRY"
    echo "Clinical master ($statistic): $method_dir/$MASTER_FILENAME"
done
MASTER_PATH="${METHOD_DIRECTORIES[0]}/$MASTER_FILENAME"
CORRELATION_DIR="${METHOD_DIRECTORIES[0]}/$CORRELATION_SUBDIR"

if [[ "$MASTER_ONLY" == true ]]; then
    printf 'roi_level=%s\nfield_name=%s\nextraction_dir=%s\nclinical_master=%s\nslurm_job_id=%s\n' \
        "$HCP_ROI_LEVEL" "$HCP_FIELD_NAME" "$EXTRACTION_DIR" "$MASTER_PATH" "${SLURM_JOB_ID:-local}" \
        > "$EXTRACTION_DIR/${HCP_ROI_LEVEL}_master_complete.txt"
    echo "HCP master complete: $EXTRACTION_DIR/${HCP_ROI_LEVEL}_master_complete.txt"
    echo "Clinical master: $MASTER_PATH"
    echo "ROI labels: ${METHOD_DIRECTORIES[0]}/roi_labels.csv"
    echo "All clinical masters: $MASTERS_REGISTRY"
    exit 0
fi

for method_dir in "${METHOD_DIRECTORIES[@]}"; do
    echo "Stage 3/3: correlate $HCP_ROI_LEVEL fields from $method_dir/$MASTER_FILENAME"
    "$PIPELINE_PYTHON" -B -u "$CORRELATION_RUNNER" "${CORRELATION_ARGS[@]}" \
        --master-path "$method_dir/$MASTER_FILENAME" --output-dir "$method_dir/$CORRELATION_SUBDIR"
    [[ -f "$method_dir/$CORRELATION_SUBDIR/manifest.json" ]] || fail "Correlation run has no completion manifest: $method_dir/$CORRELATION_SUBDIR"
done

printf 'roi_level=%s\nfield_name=%s\nextraction_dir=%s\nclinical_master=%s\ncorrelations_dir=%s\nslurm_job_id=%s\n' \
    "$HCP_ROI_LEVEL" "$HCP_FIELD_NAME" "$EXTRACTION_DIR" "$MASTER_PATH" "$CORRELATION_DIR" "${SLURM_JOB_ID:-local}" \
    > "$EXTRACTION_DIR/${HCP_ROI_LEVEL}_pipeline_complete.txt"
echo "HCP pipeline complete: $EXTRACTION_DIR/${HCP_ROI_LEVEL}_pipeline_complete.txt"
echo "Clinical master: $MASTER_PATH"
echo "ROI labels: ${METHOD_DIRECTORIES[0]}/roi_labels.csv"
echo "Correlations: $CORRELATION_DIR"
echo "All clinical masters: $MASTERS_REGISTRY"

