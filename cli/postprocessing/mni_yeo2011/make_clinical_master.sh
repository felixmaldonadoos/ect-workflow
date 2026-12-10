#!/usr/bin/env bash
# Extract MNI Yeo2011 ROI means and attach clinical treatment-series data.
set -euo pipefail

usage() {
    cat <<'USAGE'
Usage: bash make_clinical_master.sh [--dry-run] [--local]

Submit one Slurm job to create a wide Yeo2011 clinical master for statistical analysis.
--local runs on the current host. --dry-run prints commands without writing files.

Inputs: YEO_QUERY_PATH, YEO_CLINICAL_PATH, YEO_SUBJECT_SCAN_MAP (empty disables),
        YEO_ATLAS_PATH, YEO_LUT_PATH, YEO_FIELD_NAME, YEO_RESULTS_ROOT (or RESULTS_DIR).
Selection: YEO_STEPS and YEO_EXCLUDE_SUBJECTS (space-separated, both empty by default).
Normalization: YEO_NORMALIZATION_COLUMN (empty disables; e.g. magnE_mean_brain_mean).
ROI summaries: ROI_METHODS (default mean), TRIM_PERCENT (default 5), PERCENTILE (default 95).
Submission: YEO_CPUS, YEO_MASTER_JOB_NAME, YEO_MASTER_LOG_DIR, YEO_MASTER_ACCOUNT,
            YEO_MASTER_PARTITION, YEO_MASTER_MEM, YEO_MASTER_TIME.
Interpreter: SIMNIBS_PYTHON, or CONDA_INIT_SCRIPT and SIMNIBS_CONDA_ENV.
             YEO_CONDA_SH and YEO_CONDA_ENV are also accepted.

Outputs use a fresh dated run below YEO_RESULTS_ROOT/mni_yeo2011/.
The wide master is <field_name>_clinical_master.csv within that run.
USAGE
}

LOCAL=false
DRY_RUN=false
for argument in "$@"; do
    case "$argument" in
        --local) LOCAL=true ;;
        --dry-run) DRY_RUN=true ;;
        -h|--help) usage; exit 0 ;;
        *) printf 'ERROR: Unknown argument: %s\n' "$argument" >&2; exit 2 ;;
    esac
done

if [[ -n "${YEO_SCRIPT_DIR:-}" ]]; then
    SCRIPT_DIR="$YEO_SCRIPT_DIR"
elif [[ -n "${SLURM_JOB_ID:-}" ]]; then
    SCRIPT_DIR=/projects/p32903/Alex2/ect-workflow/cli/postprocessing/mni_yeo2011
else
    SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
fi
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"

YEO_QUERY_PATH="${YEO_QUERY_PATH:-/projects/p32903/Alex2/ect-results-tools/query_result_7.csv}"
YEO_CLINICAL_PATH="${YEO_CLINICAL_PATH:-/projects/p32903/Alex2/datasets/STU00225089/.clincal_notes/cgi_batch_latest_20261202_2253.xlsx}"
YEO_SUBJECT_SCAN_MAP="${YEO_SUBJECT_SCAN_MAP-$REPO_ROOT/resources/config/subject_scan_map.json}"
YEO_ATLAS_PATH="${YEO_ATLAS_PATH:-$REPO_ROOT/atlases/Yeo2011/Yeo2011_7Networks_N1000.split_components.FSL_MNI152_1mm.nii.gz}"
YEO_LUT_PATH="${YEO_LUT_PATH:-$REPO_ROOT/atlases/Yeo2011/7Networks_ColorLUT_freeview.txt}"
YEO_FIELD_NAME="${YEO_FIELD_NAME:-magnE_mean}"
YEO_RESULTS_ROOT="${YEO_RESULTS_ROOT:-${RESULTS_DIR:-/projects/p32903/Alex2/results}}"
YEO_STEPS="${YEO_STEPS:-}"
YEO_EXCLUDE_SUBJECTS="${YEO_EXCLUDE_SUBJECTS:-}"
YEO_NORMALIZATION_COLUMN="${YEO_NORMALIZATION_COLUMN:-}"
ROI_METHODS="${ROI_METHODS:-mean}"
TRIM_PERCENT="${TRIM_PERCENT:-5}"
PERCENTILE="${PERCENTILE:-95}"
YEO_CPUS="${YEO_CPUS:-${SLURM_CPUS_PER_TASK:-1}}"
YEO_MASTER_JOB_NAME="${YEO_MASTER_JOB_NAME:-yeo2011_master}"
YEO_MASTER_LOG_DIR="${YEO_MASTER_LOG_DIR:-$SCRIPT_DIR/logs/make_clinical_master}"
YEO_MASTER_ACCOUNT="${YEO_MASTER_ACCOUNT:-p32903}"
YEO_MASTER_PARTITION="${YEO_MASTER_PARTITION:-short}"
YEO_MASTER_MEM="${YEO_MASTER_MEM:-4G}"
YEO_MASTER_TIME="${YEO_MASTER_TIME:-00:30:00}"

fail() { printf 'ERROR: %s\n' "$*" >&2; exit 2; }
print_command() { printf '  '; printf '%q ' "$@"; printf '\n'; }

[[ "$YEO_FIELD_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || fail 'Invalid YEO_FIELD_NAME.'
[[ "$YEO_CPUS" =~ ^[1-9][0-9]*$ ]] || fail 'YEO_CPUS must be a positive integer.'
for value in "$YEO_MASTER_JOB_NAME" "$YEO_MASTER_ACCOUNT" "$YEO_MASTER_PARTITION"; do
    [[ "$value" =~ ^[A-Za-z0-9][A-Za-z0-9_,.-]*$ ]] || fail 'Invalid Slurm job name, account, or partition.'
done
[[ "$YEO_MASTER_MEM" =~ ^[1-9][0-9]*[KkMmGgTtPp]?$ ]] || fail 'YEO_MASTER_MEM must be a positive Slurm memory amount, such as 4G.'
[[ "$YEO_MASTER_TIME" =~ ^[0-9][0-9:-]*$ ]] || fail 'YEO_MASTER_TIME must be a Slurm time, such as 00:30:00.'
if [[ -n "${SLURM_CPUS_PER_TASK:-}" ]]; then
    [[ "$SLURM_CPUS_PER_TASK" =~ ^[1-9][0-9]*$ ]] || fail 'Invalid SLURM_CPUS_PER_TASK.'
    (( YEO_CPUS <= SLURM_CPUS_PER_TASK )) || fail 'YEO_CPUS exceeds the allocated CPUs.'
fi
if [[ -n "$YEO_NORMALIZATION_COLUMN" ]]; then
    [[ "$YEO_NORMALIZATION_COLUMN" != [[:space:]]* && "$YEO_NORMALIZATION_COLUMN" != *[[:space:]] ]] || fail 'YEO_NORMALIZATION_COLUMN must not have surrounding whitespace.'
fi

SCRIPT_DIR="$(realpath -- "$SCRIPT_DIR")"
YEO_QUERY_PATH="$(realpath -m -- "$YEO_QUERY_PATH")"
YEO_CLINICAL_PATH="$(realpath -m -- "$YEO_CLINICAL_PATH")"
YEO_ATLAS_PATH="$(realpath -m -- "$YEO_ATLAS_PATH")"
YEO_LUT_PATH="$(realpath -m -- "$YEO_LUT_PATH")"
YEO_RESULTS_ROOT="$(realpath -m -- "$YEO_RESULTS_ROOT")"
YEO_MASTER_LOG_DIR="$(realpath -m -- "$YEO_MASTER_LOG_DIR")"
if [[ -n "$YEO_SUBJECT_SCAN_MAP" ]]; then
    YEO_SUBJECT_SCAN_MAP="$(realpath -m -- "$YEO_SUBJECT_SCAN_MAP")"
fi
# Slurm changes the working directory; resolve caller-relative interpreter settings now.
if [[ -n "${SIMNIBS_PYTHON:-}" && "$SIMNIBS_PYTHON" == */* ]]; then
    SIMNIBS_PYTHON="$(realpath -m -- "$SIMNIBS_PYTHON")"
    export SIMNIBS_PYTHON
fi
if [[ -n "${CONDA_INIT_SCRIPT:-${YEO_CONDA_SH:-}}" ]]; then
    CONDA_INIT_SCRIPT="$(realpath -m -- "${CONDA_INIT_SCRIPT:-$YEO_CONDA_SH}")"
    export CONDA_INIT_SCRIPT
fi

RUNNER="$SCRIPT_DIR/prep_clinical_table.py"
ARGS=(--query-path "$YEO_QUERY_PATH" --clinical-path "$YEO_CLINICAL_PATH"
      --atlas-path "$YEO_ATLAS_PATH" --lut-path "$YEO_LUT_PATH"
      --field-name "$YEO_FIELD_NAME" --results-root "$YEO_RESULTS_ROOT")
if [[ -n "$YEO_SUBJECT_SCAN_MAP" ]]; then
    ARGS+=(--subject-scan-map "$YEO_SUBJECT_SCAN_MAP")
fi
if [[ -n "$YEO_NORMALIZATION_COLUMN" ]]; then
    ARGS+=(--normalization-column "$YEO_NORMALIZATION_COLUMN")
fi
if [[ "$ROI_METHODS" != mean || "$TRIM_PERCENT" != 5 || "$PERCENTILE" != 95 ]]; then
    read -r -a METHODS <<< "$ROI_METHODS"
    ARGS+=(--roi-methods "${METHODS[@]}" --trim-percent "$TRIM_PERCENT" --percentile "$PERCENTILE")
fi
STEPS=()
EXCLUDED_SUBJECTS=()
read -r -a STEPS <<< "$YEO_STEPS"
read -r -a EXCLUDED_SUBJECTS <<< "$YEO_EXCLUDE_SUBJECTS"
if (( ${#STEPS[@]} )); then
    for step in "${STEPS[@]}"; do
        [[ "$step" =~ ^step_[0-9]+$ ]] || fail "Invalid YEO_STEPS label: $step"
    done
    ARGS+=(--steps "${STEPS[@]}")
fi
for subject in "${EXCLUDED_SUBJECTS[@]}"; do
    ARGS+=(--exclude-subject "$subject")
done

SUBMISSION=(sbatch --export=ALL --chdir="$SCRIPT_DIR"
            --job-name="$YEO_MASTER_JOB_NAME" --account="$YEO_MASTER_ACCOUNT"
            --partition="$YEO_MASTER_PARTITION" --nodes=1 --ntasks=1
            --cpus-per-task="$YEO_CPUS" --mem="$YEO_MASTER_MEM" --time="$YEO_MASTER_TIME"
            --output="$YEO_MASTER_LOG_DIR/make_clinical_master_%j.out"
            --error="$YEO_MASTER_LOG_DIR/make_clinical_master_%j.err"
            "$SCRIPT_DIR/make_clinical_master.sh" --local)

if [[ "$DRY_RUN" == true ]]; then
    if [[ "$LOCAL" == false && -z "${SLURM_JOB_ID:-}" ]]; then
        printf 'Submission:\n'
        print_command "${SUBMISSION[@]}"
    fi
    printf 'Build wide clinical master:\n'
    print_command "${SIMNIBS_PYTHON:-python}" -B -u "$RUNNER" "${ARGS[@]}"
    exit 0
fi

for input_file in "$RUNNER" "$YEO_QUERY_PATH" "$YEO_CLINICAL_PATH" "$YEO_ATLAS_PATH" "$YEO_LUT_PATH"; do
    [[ -f "$input_file" && -r "$input_file" ]] || fail "Input not found or unreadable: $input_file"
done
if [[ -n "$YEO_SUBJECT_SCAN_MAP" ]]; then
    [[ -f "$YEO_SUBJECT_SCAN_MAP" && -r "$YEO_SUBJECT_SCAN_MAP" ]] || fail "Subject-scan map not readable: $YEO_SUBJECT_SCAN_MAP"
fi

if [[ "$LOCAL" == false && -z "${SLURM_JOB_ID:-}" ]]; then
    command -v sbatch >/dev/null 2>&1 || fail 'sbatch not found.'
    export YEO_SCRIPT_DIR="$SCRIPT_DIR"
    export YEO_QUERY_PATH YEO_CLINICAL_PATH YEO_SUBJECT_SCAN_MAP YEO_ATLAS_PATH YEO_LUT_PATH
    export YEO_FIELD_NAME YEO_RESULTS_ROOT YEO_STEPS YEO_EXCLUDE_SUBJECTS YEO_NORMALIZATION_COLUMN YEO_CPUS
    export ROI_METHODS TRIM_PERCENT PERCENTILE
    export YEO_MASTER_JOB_NAME YEO_MASTER_LOG_DIR YEO_MASTER_ACCOUNT YEO_MASTER_PARTITION YEO_MASTER_MEM YEO_MASTER_TIME
    mkdir -p -- "$YEO_MASTER_LOG_DIR"
    printf 'Submitting one Yeo2011 master job:\n'
    print_command "${SUBMISSION[@]}"
    exec "${SUBMISSION[@]}"
fi

if [[ -n "${SIMNIBS_PYTHON:-}" ]]; then
    PIPELINE_PYTHON="$SIMNIBS_PYTHON"
else
    CONDA_INIT_SCRIPT="${CONDA_INIT_SCRIPT:-${YEO_CONDA_SH:-$HOME/software/miniconda3/etc/profile.d/conda.sh}}"
    [[ -r "$CONDA_INIT_SCRIPT" ]] || fail "Conda initialization script not readable: $CONDA_INIT_SCRIPT"
    set +u
    # shellcheck source=/dev/null
    source "$CONDA_INIT_SCRIPT"
    conda activate "${SIMNIBS_CONDA_ENV:-${YEO_CONDA_ENV:-simnibs_env}}"
    set -u
    PIPELINE_PYTHON=python
fi
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg
exec "$PIPELINE_PYTHON" -B -u "$RUNNER" "${ARGS[@]}"
