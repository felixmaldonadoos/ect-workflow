#!/usr/bin/env bash
#SBATCH --job-name=lmm_multiple
#SBATCH --account=p32903
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=03:00:00
#SBATCH --output=/projects/p32903/Alex2/ect-workflow/runners/analysis/lmm_cgi_change_qoi/lmm_multiple_%j.out
#SBATCH --error=/projects/p32903/Alex2/ect-workflow/runners/analysis/lmm_cgi_change_qoi/lmm_multiple_%j.err

# One job: source masters x named JSON experiments x selected mean links.
# Each analysis prepares, fits serially, and finalizes using the existing CLI.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${ECT_WORKFLOW_ROOT:-$(cd -- "$SCRIPT_DIR/../../.." && pwd)}"
RESULTS_ROOT="${RESULTS_ROOT:-/projects/p32903/Alex2/results/analysis/lmm_cgi_change_qoi}"
FORMULA_CONFIG="${FORMULA_CONFIG:-$REPO_ROOT/resources/config/hcp_lmm_formula_experiments.json}"
MAX_PARALLEL="${SLURM_NTASKS:-1}"
MASTERS_TSV="${MASTERS_TSV:-}"
MODE=run
positional=0

usage() {
    cat <<'USAGE'
Usage: sbatch run_lmm_multiple.sh /path/to/masters.tsv [--config experiments.json]
       bash run_lmm_multiple.sh /path/to/masters.tsv [--config experiments.json] --dry-run
       bash run_lmm_multiple.sh /path/to/masters.tsv [--config experiments.json] --prepare-only

MASTERS_TSV and FORMULA_CONFIG can also be exported instead of passing paths.
Default config: resources/config/hcp_lmm_formula_experiments.json.
JSON experiment sex_effect and link_function override shared environment settings.
LINK_FUNCTIONS="identity log" selects both links for experiments without a link override.
GLOBAL_FIELD_NORMALIZATION=as-is|raw|normalized|both defaults to as-is.
Normalization precedence: experiment JSON, environment, shared JSON, as-is.
--dry-run validates the batch and prints its plan without files, fits, or jobs.
--prepare-only exports designs using the existing CLI without fitting any models.
Use --ntasks to bound concurrent master/formula/link analyses in one Slurm job.
USAGE
}

while (( $# )); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --config)
            if (( $# < 2 )) || [[ -z "$2" ]]; then
                echo '--config requires an experiment JSON path.' >&2
                exit 2
            fi
            FORMULA_CONFIG="$2"
            shift 2
            ;;
        --dry-run|--prepare-only)
            if [[ "$MODE" != run ]]; then
                echo 'Choose only one of --dry-run and --prepare-only.' >&2
                exit 2
            fi
            MODE="${1#--}"
            shift
            ;;
        --*) echo "Unknown argument: $1" >&2; exit 2 ;;
        *)
            if (( positional )); then
                echo 'Supply one masters.tsv path.' >&2
                exit 2
            fi
            MASTERS_TSV="$1"
            positional=1
            shift
            ;;
    esac
done
[[ -n "$MASTERS_TSV" ]] || { usage >&2; exit 2; }
if [[ ! "$MAX_PARALLEL" =~ ^[1-9][0-9]*$ ]]; then
    echo 'SLURM_NTASKS must be a positive integer.' >&2
    exit 2
fi
if [[ "$MODE" != dry-run ]] && (( MAX_PARALLEL > 1 )); then
    [[ -n "${SLURM_JOB_ID:-}" ]] || { echo 'Parallel analyses require sbatch or an existing allocation.' >&2; exit 2; }
    command -v srun >/dev/null || { echo 'Parallel analyses require srun on PATH.' >&2; exit 2; }
fi

PLANNER="$REPO_ROOT/cli/postprocessing/lmm_multiple.py"
RUNNER="$REPO_ROOT/cli/postprocessing/lmm.py"
[[ -r "$PLANNER" && -r "$RUNNER" ]] || { echo 'LMM batch planner or runner is not readable.' >&2; exit 2; }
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

RUN_ID="$(TZ=America/Chicago date +%Y%m%d_%H%M%S_%N)_${SLURM_JOB_ID:-local}"
PLAN_ARGS=(--masters-tsv "$MASTERS_TSV" --config "$FORMULA_CONFIG"
           --results-root "$RESULTS_ROOT" --run-id "$RUN_ID")
if [[ "$MODE" == dry-run ]]; then
    "$ANALYSIS_PYTHON" -B "$PLANNER" "${PLAN_ARGS[@]}" --dry-run
    exit 0
fi
if [[ "$MODE" == prepare-only ]]; then
    PLAN_ARGS+=(--prepare-only)
fi
RUN_DIR="$("$ANALYSIS_PYTHON" -B "$PLANNER" "${PLAN_ARGS[@]}")"
export RESULTS_DIR="$RUN_DIR"
mkdir -p -- "$RUN_DIR/logs"
mapfile -t ANALYSES < "$RUN_DIR/analysis_names.txt"
echo "Batch: $RUN_DIR"
echo "Formula config: $FORMULA_CONFIG"
echo "Analyses: ${#ANALYSES[@]}; maximum concurrent master/formula/link analyses: $MAX_PARALLEL"
echo "Result registry: $RUN_DIR/analyses.tsv"

run_analysis() {
    local name="$1" argument
    local -a arguments=()
    while IFS= read -r -d '' argument; do
        arguments+=("$argument")
    done < "$RUN_DIR/commands/$name.args"
    (( ${#arguments[@]} )) || { echo "Missing arguments for $name" >&2; return 2; }
    if (( MAX_PARALLEL > 1 )); then
        srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=0 \
            "$ANALYSIS_PYTHON" -B -u "$RUNNER" "${arguments[@]}"
    else
        "$ANALYSIS_PYTHON" -B -u "$RUNNER" "${arguments[@]}"
    fi
}

PIDS=()
inflight=0
failure=0
for name in "${ANALYSES[@]}"; do
    if (( inflight >= MAX_PARALLEL )); then
        if wait -n; then
            inflight=$((inflight - 1))
        else
            status=$?
            if (( status == 127 )); then
                inflight=0
            else
                failure="$status"
                break
            fi
        fi
    fi
    echo "Running $name; logs: $RUN_DIR/logs/$name.out and $RUN_DIR/logs/$name.err"
    if (( MAX_PARALLEL == 1 )); then
        if run_analysis "$name" > "$RUN_DIR/logs/$name.out" 2> "$RUN_DIR/logs/$name.err"; then
            :
        else
            failure=$?
            break
        fi
    else
        run_analysis "$name" > "$RUN_DIR/logs/$name.out" 2> "$RUN_DIR/logs/$name.err" &
        PIDS+=("$!")
        inflight=$((inflight + 1))
    fi
done
for pid in "${PIDS[@]}"; do
    wait "$pid" || failure=$?
done
if (( failure )); then
    echo "An LMM formula analysis failed (exit $failure). See $RUN_DIR/logs/." >&2
    exit "$failure"
fi
if [[ "$MODE" == prepare-only ]]; then
    echo "All formula designs exported: $RUN_DIR"
else
    echo "All formula analyses complete: $RUN_DIR"
fi
echo "Report input: --lmm-run $RUN_DIR"
