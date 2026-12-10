#!/usr/bin/env bash
# Run atlas-independent correlations on a prepared wide clinical master.
set -euo pipefail

usage() {
    cat <<'USAGE'
Usage: bash run_correlations.sh --master-path MASTER.csv [--local] [--dry-run] [options]

Submit one Slurm job to run Spearman correlations and outcome-pairing permutations.
--local runs on the current host; --dry-run prints commands without writing files.
All analysis options are passed to correlations.py:
  --field-name FIELD                 Default magnE_mean.
  --outcome COLUMN                   Default cgi_change.
  --values raw|scaled|both            Feature families in a generated master.
  --features COLUMN [COLUMN ...]      Explicit atlas-independent feature columns.
  --feature-prefix PREFIX            Select feature columns by prefix; repeatable.
  --feature-metadata PATH            Optional feature label metadata CSV.
  --group-columns COLUMN [...]       Configuration grouping columns.
  --sample-columns COLUMN [...]      Observation key columns.
  --all-datasets                     Pool source datasets within configurations (default).
  --separate-datasets                Analyze each source dataset separately.
  --missing error|drop               Missing-value handling.
  --n-permutations N --seed N --batch-size N
  --skip-permutations                Ordinary Spearman tests only.
  --output-dir DIRECTORY             Fresh output directory.

Submission: CORRELATIONS_JOB_NAME, CORRELATIONS_LOG_DIR, CORRELATIONS_ACCOUNT,
            CORRELATIONS_PARTITION, CORRELATIONS_CPUS, CORRELATIONS_MEM,
            CORRELATIONS_TIME. Logs default to <master parent>/logs/correlations/.
Interpreter: SIMNIBS_PYTHON, or CONDA_INIT_SCRIPT and SIMNIBS_CONDA_ENV.
Run correlations.py --help for the full analysis interface.
USAGE
}

LOCAL=false
DRY_RUN=false
ARGS=()
for argument in "$@"; do
    case "$argument" in
        --local) LOCAL=true ;;
        --dry-run) DRY_RUN=true ;;
        -h|--help) usage; exit 0 ;;
        *) ARGS+=("$argument") ;;
    esac
done

fail() { printf 'ERROR: %s\n' "$*" >&2; exit 2; }
print_command() { printf '  '; printf '%q ' "$@"; printf '\n'; }

MASTER_PATH=
for (( index=0; index<${#ARGS[@]}; index++ )); do
    case "${ARGS[index]}" in
        --master-path)
            (( index + 1 < ${#ARGS[@]} )) || fail '--master-path requires a CSV path.'
            MASTER_PATH="${ARGS[index+1]}"
            [[ "$MASTER_PATH" != --* ]] || fail '--master-path requires a CSV path.'
            ;;
        --master-path=*) MASTER_PATH="${ARGS[index]#--master-path=}" ;;
    esac
done
[[ -n "$MASTER_PATH" ]] || fail '--master-path is required.'

CALLER_DIR="$(pwd -P)"
SCRIPT_DIR="${CORRELATIONS_SCRIPT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
SCRIPT_DIR="$(realpath -- "$SCRIPT_DIR")"
RUNNER="$SCRIPT_DIR/correlations.py"
MASTER_PATH="$(realpath -m -- "$MASTER_PATH")"

CORRELATIONS_JOB_NAME="${CORRELATIONS_JOB_NAME:-spearman_correlations}"
CORRELATIONS_LOG_DIR="${CORRELATIONS_LOG_DIR:-$(dirname -- "$MASTER_PATH")/logs/correlations}"
CORRELATIONS_LOG_DIR="$(realpath -m -- "$CORRELATIONS_LOG_DIR")"
CORRELATIONS_ACCOUNT="${CORRELATIONS_ACCOUNT:-p32903}"
CORRELATIONS_PARTITION="${CORRELATIONS_PARTITION:-short}"
CORRELATIONS_CPUS="${CORRELATIONS_CPUS:-${SLURM_CPUS_PER_TASK:-1}}"
CORRELATIONS_MEM="${CORRELATIONS_MEM:-4G}"
CORRELATIONS_TIME="${CORRELATIONS_TIME:-00:30:00}"

[[ "$CORRELATIONS_CPUS" =~ ^[1-9][0-9]*$ ]] || fail 'CORRELATIONS_CPUS must be a positive integer.'
for value in "$CORRELATIONS_JOB_NAME" "$CORRELATIONS_ACCOUNT" "$CORRELATIONS_PARTITION"; do
    [[ "$value" =~ ^[A-Za-z0-9][A-Za-z0-9_,.-]*$ ]] || fail 'Invalid Slurm job name, account, or partition.'
done
[[ "$CORRELATIONS_MEM" =~ ^[1-9][0-9]*[KkMmGgTtPp]?$ ]] || fail 'CORRELATIONS_MEM must be a positive Slurm memory amount, such as 4G.'
[[ "$CORRELATIONS_TIME" =~ ^[0-9][0-9:-]*$ ]] || fail 'CORRELATIONS_TIME must be a Slurm time, such as 00:30:00.'
if [[ -n "${SLURM_CPUS_PER_TASK:-}" ]]; then
    [[ "$SLURM_CPUS_PER_TASK" =~ ^[1-9][0-9]*$ ]] || fail 'Invalid SLURM_CPUS_PER_TASK.'
    (( CORRELATIONS_CPUS <= SLURM_CPUS_PER_TASK )) || fail 'CORRELATIONS_CPUS exceeds the allocated CPUs.'
fi
if [[ -n "${SIMNIBS_PYTHON:-}" && "$SIMNIBS_PYTHON" == */* ]]; then
    SIMNIBS_PYTHON="$(realpath -m -- "$SIMNIBS_PYTHON")"
    export SIMNIBS_PYTHON
fi
if [[ -n "${CONDA_INIT_SCRIPT:-}" ]]; then
    CONDA_INIT_SCRIPT="$(realpath -m -- "$CONDA_INIT_SCRIPT")"
    export CONDA_INIT_SCRIPT
fi

# Keep the caller's working directory so every forwarded relative path retains
# its meaning, including feature metadata and output paths.
SUBMISSION=(sbatch --export=ALL --chdir="$CALLER_DIR"
            --job-name="$CORRELATIONS_JOB_NAME" --account="$CORRELATIONS_ACCOUNT"
            --partition="$CORRELATIONS_PARTITION" --nodes=1 --ntasks=1
            --cpus-per-task="$CORRELATIONS_CPUS" --mem="$CORRELATIONS_MEM" --time="$CORRELATIONS_TIME"
            --output="$CORRELATIONS_LOG_DIR/correlations_%j.out"
            --error="$CORRELATIONS_LOG_DIR/correlations_%j.err"
            "$SCRIPT_DIR/run_correlations.sh" --local "${ARGS[@]}")

if [[ "$DRY_RUN" == true ]]; then
    if [[ "$LOCAL" == false && -z "${SLURM_JOB_ID:-}" ]]; then
        printf 'Submission:\n'
        print_command "${SUBMISSION[@]}"
    fi
    printf 'Correlate prepared master:\n'
    print_command "${SIMNIBS_PYTHON:-python}" -B -u "$RUNNER" "${ARGS[@]}"
    exit 0
fi

[[ -f "$RUNNER" && -r "$RUNNER" ]] || fail "Correlation runner not found or unreadable: $RUNNER"
[[ -f "$MASTER_PATH" && -r "$MASTER_PATH" ]] || fail "Master not found or unreadable: $MASTER_PATH"

if [[ "$LOCAL" == false && -z "${SLURM_JOB_ID:-}" ]]; then
    command -v sbatch >/dev/null 2>&1 || fail 'sbatch not found.'
    export CORRELATIONS_SCRIPT_DIR="$SCRIPT_DIR"
    export CORRELATIONS_JOB_NAME CORRELATIONS_LOG_DIR CORRELATIONS_ACCOUNT CORRELATIONS_PARTITION
    export CORRELATIONS_CPUS CORRELATIONS_MEM CORRELATIONS_TIME
    mkdir -p -- "$CORRELATIONS_LOG_DIR"
    printf 'Submitting one correlation job:\n'
    print_command "${SUBMISSION[@]}"
    exec "${SUBMISSION[@]}"
fi

if [[ -n "${SIMNIBS_PYTHON:-}" ]]; then
    ANALYSIS_PYTHON="$SIMNIBS_PYTHON"
else
    CONDA_INIT_SCRIPT="${CONDA_INIT_SCRIPT:-$HOME/software/miniconda3/etc/profile.d/conda.sh}"
    [[ -r "$CONDA_INIT_SCRIPT" ]] || fail "Conda initialization script not readable: $CONDA_INIT_SCRIPT"
    set +u
    # shellcheck source=/dev/null
    source "$CONDA_INIT_SCRIPT"
    conda activate "${SIMNIBS_CONDA_ENV:-simnibs_env}"
    set -u
    ANALYSIS_PYTHON=python
fi
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec "$ANALYSIS_PYTHON" -B -u "$RUNNER" "${ARGS[@]}"
