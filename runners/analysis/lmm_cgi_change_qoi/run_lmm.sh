#!/usr/bin/env bash
#SBATCH --job-name=lmm_cgi_change_qoi
#SBATCH --account=p32903
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:30:00
#SBATCH --output=/projects/p32903/Alex2/ect-workflow/runners/analysis/lmm_cgi_change_qoi/lmm_%j.out
#SBATCH --error=/projects/p32903/Alex2/ect-workflow/runners/analysis/lmm_cgi_change_qoi/lmm_%j.err

# Submit with: sbatch runners/analysis/lmm_cgi_change_qoi/run_lmm.sh /path/to/masters.tsv
# Existing masters only. Preparation, fits, and finalization stay in this job.
# Override --ntasks to run atlas/statistic masters in parallel within this job.
set -euo pipefail

REPO_ROOT="${ECT_WORKFLOW_ROOT:-/projects/p32903/Alex2/ect-workflow}"
RESULTS_ROOT="${RESULTS_ROOT:-/projects/p32903/Alex2/results/analysis/lmm_cgi_change_qoi}"
FIELD_NAME="${FIELD_NAME:-magnE_mean}"
SEX_EFFECT="${SEX_EFFECT:-both}"
FORMULA="${FORMULA:-}"
NULL_FORMULA="${NULL_FORMULA:-}"
MAX_PARALLEL="${SLURM_NTASKS:-1}"

if [[ "${1:-}" == -h || "${1:-}" == --help ]]; then
    echo "Usage: sbatch $0 /path/to/masters.tsv (or set MASTERS_TSV)"
    echo "Parallel masters: sbatch --ntasks=8 --cpus-per-task=1 --mem=16G $0 /path/to/masters.tsv"
    exit 0
fi
if (( $# > 1 )) || [[ -z "${1:-${MASTERS_TSV:-}}" ]]; then
    echo "Supply one masters.tsv path as an argument or set MASTERS_TSV." >&2
    exit 2
fi
MASTERS_TSV="${1:-$MASTERS_TSV}"

if [[ ! "$MAX_PARALLEL" =~ ^[1-9][0-9]*$ ]]; then
    echo 'SLURM_NTASKS must be a positive integer.' >&2
    exit 2
fi
if (( MAX_PARALLEL > 1 )); then
    [[ -n "${SLURM_JOB_ID:-}" ]] || { echo 'Parallel masters require sbatch or an existing allocation.' >&2; exit 2; }
    command -v srun >/dev/null || { echo 'Parallel masters require srun on PATH.' >&2; exit 2; }
fi

RUNNER="$REPO_ROOT/cli/postprocessing/lmm.py"
[[ -r "$RUNNER" ]] || { echo "LMM runner not readable: $RUNNER" >&2; exit 1; }
MASTER_ROWS="$(python3 -B "$REPO_ROOT/cli/_master_registry.py" -- "$MASTERS_TSV")"
MASTERS_TSV="$(realpath -- "$MASTERS_TSV")"
export MASTERS_TSV
mapfile -t MASTERS <<< "$MASTER_ROWS"
echo "Master registry: $MASTERS_TSV (${#MASTERS[@]} analyses)"
case "$SEX_EFFECT" in fixed|random|both) ;; *) echo 'SEX_EFFECT must be fixed, random, or both.' >&2; exit 1 ;; esac
if { [[ -n "$FORMULA" ]] && [[ -z "$NULL_FORMULA" ]]; } ||
   { [[ -z "$FORMULA" ]] && [[ -n "$NULL_FORMULA" ]]; }; then
    echo 'Set both FORMULA and NULL_FORMULA, or leave both unset for the existing presets.' >&2
    exit 1
fi

if [[ -n "${SIMNIBS_PYTHON:-}" ]]; then
    ANALYSIS_PYTHON="$SIMNIBS_PYTHON"
else
    set +u
    source "${CONDA_INIT_SCRIPT:-$HOME/software/miniconda3/etc/profile.d/conda.sh}"
    conda activate "${SIMNIBS_CONDA_ENV:-simnibs_env}"
    set -u
    ANALYSIS_PYTHON=python
fi
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

RUN_DIR="$RESULTS_ROOT/lmm_$(TZ=America/Chicago date +%Y%m%d_%H%M%S)_${SLURM_JOB_ID:-local}"
mkdir -p -- "$RESULTS_ROOT"
mkdir -- "$RUN_DIR"
RUN_DIR="$(realpath -- "$RUN_DIR")"
export RESULTS_DIR="$RUN_DIR"
cp -- "$MASTERS_TSV" "$RUN_DIR/input_masters.tsv"
printf 'analysis\tatlas\troi_statistic\tmaster_path\n' > "$RUN_DIR/masters.tsv"
COMMON_ARGS=(--field-name "$FIELD_NAME" --sex-effect "$SEX_EFFECT" --all-datasets)
if [[ -n "$FORMULA" ]]; then
    COMMON_ARGS+=(--formula "$FORMULA" --null-formula "$NULL_FORMULA")
fi
echo "Maximum concurrent atlas/statistic masters: $MAX_PARALLEL"

# Save the full validated registry before starting any analysis processes.
for row in "${MASTERS[@]}"; do
    IFS=$'\t' read -r name atlas statistic master <<< "$row"
    printf '%s\t%s\t%s\t%s\n' "$name" "$atlas" "$statistic" "$master" >> "$RUN_DIR/masters.tsv"
done

if (( MAX_PARALLEL > 1 )); then
    mkdir -- "$RUN_DIR/logs"
fi
MASTER_PIDS=()
inflight=0
failure=0
for row in "${MASTERS[@]}"; do
    if (( inflight >= MAX_PARALLEL )); then
        if wait -n; then
            inflight=$((inflight - 1))
        else
            status=$?
            # Very short processes may all finish before wait -n starts.
            # Their exit statuses are checked explicitly by PID below.
            if (( status == 127 )); then
                inflight=0
            else
                failure="$status"
                break
            fi
        fi
    fi
    IFS=$'\t' read -r name atlas statistic master <<< "$row"
    echo "Running LMM for $name: $master"
    if (( MAX_PARALLEL == 1 )); then
        "$ANALYSIS_PYTHON" -B -u "$RUNNER" \
            --master-path "$master" --analysis-name "$name" "${COMMON_ARGS[@]}"
    else
        echo "Logs: $RUN_DIR/logs/$name.out and $RUN_DIR/logs/$name.err"
        # Each master owns one CPU; steps share the job's total memory allocation.
        srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=0 \
            "$ANALYSIS_PYTHON" -B -u "$RUNNER" \
            --master-path "$master" --analysis-name "$name" "${COMMON_ARGS[@]}" \
            > "$RUN_DIR/logs/$name.out" 2> "$RUN_DIR/logs/$name.err" &
        MASTER_PIDS+=("$!")
        inflight=$((inflight + 1))
    fi
done

for pid in "${MASTER_PIDS[@]}"; do
    wait "$pid" || failure=$?
done
if (( failure != 0 )); then
    echo "An LMM master failed (exit $failure). See $RUN_DIR/logs/." >&2
    exit "$failure"
fi

echo "All LMM runs complete: $RUN_DIR/lmm"
