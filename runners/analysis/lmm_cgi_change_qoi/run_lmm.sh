#!/usr/bin/env bash
#SBATCH --job-name=lmm_cgi_change_qoi
#SBATCH --account=p32903
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=2G
#SBATCH --time=01:30:00
#SBATCH --output=/projects/p32903/Alex2/ect-workflow/runners/analysis/lmm_cgi_change_qoi/logs/lmm_%j.out
#SBATCH --error=/projects/p32903/Alex2/ect-workflow/runners/analysis/lmm_cgi_change_qoi/logs/lmm_%j.err

# Submit with: sbatch runners/analysis/lmm_cgi_change_qoi/run_lmm.sh /path/to/masters.tsv
# Existing masters only. Preparation, fits, and finalization stay in this job.
# Override --ntasks to run atlas/statistic masters in parallel within this job.
set -euo pipefail

REPO_ROOT="${ECT_WORKFLOW_ROOT:-/projects/p32903/Alex2/ect-workflow}"
RESULTS_ROOT="${RESULTS_ROOT:-/projects/p32903/Alex2/results/analysis/lmm_cgi_change_qoi}"
FIELD_NAME="${FIELD_NAME:-magnE_mean}"
MISSING="${MISSING:-error}"
SEX_EFFECT="${SEX_EFFECT:-fixed}"
LINK_FUNCTIONS="${LINK_FUNCTIONS-identity}"
GLOBAL_FIELD_NORMALIZATION="${GLOBAL_FIELD_NORMALIZATION-as-is}"
MODEL_COMPARISON="${MODEL_COMPARISON:-none}"
COMPARISON_BLOCK="${COMPARISON_BLOCK:-}"
COMPARISON_AGE_VIEW="${COMPARISON_AGE_VIEW:-}"
INTERACTION_NULL_FORMULA="${INTERACTION_NULL_FORMULA:-}"
FORMULA="${FORMULA:-}"
NULL_FORMULA="${NULL_FORMULA:-}"
FIXED_FORMULA="${FIXED_FORMULA:-}"
FIXED_NULL_FORMULA="${FIXED_NULL_FORMULA:-}"
RANDOM_FORMULA="${RANDOM_FORMULA:-}"
RANDOM_NULL_FORMULA="${RANDOM_NULL_FORMULA:-}"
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
case "$MODEL_COMPARISON" in none|auto|partial_f) ;; *) echo 'MODEL_COMPARISON must be none, auto, or partial_f.' >&2; exit 2 ;; esac
ANALYSIS_SUFFIX=""
if [[ "$MODEL_COMPARISON" == partial_f ]]; then
    [[ "$SEX_EFFECT" == fixed && "$LINK_FUNCTIONS" == identity ]] || {
        echo 'partial_f requires SEX_EFFECT=fixed and LINK_FUNCTIONS=identity.' >&2; exit 2;
    }
    case "$COMPARISON_BLOCK" in efield|dosage|electrode_placement) ;; *) echo 'partial_f requires COMPARISON_BLOCK=efield, dosage, or electrode_placement.' >&2; exit 2 ;; esac
    case "$COMPARISON_AGE_VIEW" in standard|binned) ;; *) echo 'partial_f requires COMPARISON_AGE_VIEW=standard or binned.' >&2; exit 2 ;; esac
    [[ -z "$INTERACTION_NULL_FORMULA" || "$COMPARISON_BLOCK" == efield ]] || {
        echo 'INTERACTION_NULL_FORMULA is supported only for COMPARISON_BLOCK=efield.' >&2; exit 2;
    }
    ANALYSIS_SUFFIX="_fscore_${COMPARISON_BLOCK}_${COMPARISON_AGE_VIEW}"
elif [[ -n "$COMPARISON_BLOCK$COMPARISON_AGE_VIEW$INTERACTION_NULL_FORMULA" ]]; then
    echo 'F-score comparison metadata requires MODEL_COMPARISON=partial_f.' >&2
    exit 2
fi
case "$GLOBAL_FIELD_NORMALIZATION" in
    as-is|raw|normalized) NORMALIZATIONS=("$GLOBAL_FIELD_NORMALIZATION") ;;
    both) NORMALIZATIONS=(raw normalized) ;;
    *) echo 'GLOBAL_FIELD_NORMALIZATION must be as-is, raw, normalized, or both.' >&2; exit 2 ;;
esac
read -r -a LINKS <<< "${LINK_FUNCTIONS//$'\n'/ }"
(( ${#LINKS[@]} > 0 )) || { echo 'LINK_FUNCTIONS must contain identity and/or log.' >&2; exit 2; }
declare -A SEEN_LINKS=() ANALYSIS_NAMES=()
for link in "${LINKS[@]}"; do
    case "$link" in identity|log) ;; *) echo 'LINK_FUNCTIONS supports identity and log only.' >&2; exit 2 ;; esac
    [[ -z "${SEEN_LINKS[$link]:-}" ]] || { echo "Duplicate LINK_FUNCTIONS entry: $link" >&2; exit 2; }
    SEEN_LINKS[$link]=1
done
ANALYSES=()
for row in "${MASTERS[@]}"; do
    IFS=$'\t' read -r name atlas statistic master <<< "$row"
    for normalization in "${NORMALIZATIONS[@]}"; do
      for link in "${LINKS[@]}"; do
        analysis="$name"
        [[ "$normalization" == as-is ]] || analysis="${analysis}_${normalization}"
        [[ "$link" == identity ]] || analysis="${analysis}_log"
        analysis="${analysis}${ANALYSIS_SUFFIX}"
        [[ -z "${ANALYSIS_NAMES[$analysis]:-}" ]] || { echo "Analysis name collision: $analysis" >&2; exit 2; }
        ANALYSIS_NAMES[$analysis]=1
        ANALYSES+=("$analysis"$'\t'"$atlas"$'\t'"$statistic"$'\t'"$master"$'\t'"$link"$'\t'"$normalization")
      done
    done
done
for prefix in '' FIXED_ RANDOM_; do
    formula_key="${prefix}FORMULA"
    null_key="${prefix}NULL_FORMULA"
    if { [[ -n "${!formula_key}" ]] && [[ -z "${!null_key}" ]]; } ||
       { [[ -z "${!formula_key}" ]] && [[ -n "${!null_key}" ]]; }; then
        echo "Set both $formula_key and $null_key, or leave both unset." >&2
        exit 1
    fi
done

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
export RESULTS_DIR="$RUN_DIR"
COMMON_ARGS=(--field-name "$FIELD_NAME" --sex-effect "$SEX_EFFECT" --missing "$MISSING" --all-datasets)
if [[ "$MODEL_COMPARISON" != none ]]; then
    COMMON_ARGS+=(--model-comparison "$MODEL_COMPARISON")
fi
if [[ -n "$COMPARISON_BLOCK" ]]; then
    COMMON_ARGS+=(--comparison-block "$COMPARISON_BLOCK" --comparison-age-view "$COMPARISON_AGE_VIEW")
fi
if [[ -n "$INTERACTION_NULL_FORMULA" ]]; then
    COMMON_ARGS+=(--interaction-null-formula "$INTERACTION_NULL_FORMULA")
fi
if [[ -n "$FORMULA" ]]; then
    COMMON_ARGS+=(--formula "$FORMULA" --null-formula "$NULL_FORMULA")
fi
for mode in fixed random; do
    formula_key="${mode^^}_FORMULA"
    null_key="${mode^^}_NULL_FORMULA"
    if [[ -n "${!formula_key}" ]]; then
        COMMON_ARGS+=("--$mode-formula" "${!formula_key}" "--$mode-null-formula" "${!null_key}")
    fi
done
echo "Maximum concurrent atlas/statistic/normalization/link analyses: $MAX_PARALLEL"

# Design checks are independent of the Gaussian link. Validate each source
# master and normalization once before creating batch outputs, using the same allocation limit.
# Preparation validates the source and designs again before freezing its run.
PREFLIGHT_PIDS=()
preflight_failure=0
for row in "${MASTERS[@]}"; do
    IFS=$'\t' read -r name atlas statistic master <<< "$row"
  for normalization in "${NORMALIZATIONS[@]}"; do
    echo "Validating LMM designs for $name (normalization=$normalization): $master"
    if (( MAX_PARALLEL == 1 )); then
        "$ANALYSIS_PYTHON" -B -u "$RUNNER" \
            --master-path "$master" --analysis-name "${name}${ANALYSIS_SUFFIX}" --atlas "$atlas" \
            --link-function "${LINKS[0]}" --global-field-normalization "$normalization" "${COMMON_ARGS[@]}" --dry-run > /dev/null
    else
        srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=0 \
            "$ANALYSIS_PYTHON" -B -u "$RUNNER" \
            --master-path "$master" --analysis-name "${name}${ANALYSIS_SUFFIX}" --atlas "$atlas" \
            --link-function "${LINKS[0]}" --global-field-normalization "$normalization" "${COMMON_ARGS[@]}" --dry-run > /dev/null &
        PREFLIGHT_PIDS+=("$!")
        if (( ${#PREFLIGHT_PIDS[@]} >= MAX_PARALLEL )); then
            for pid in "${PREFLIGHT_PIDS[@]}"; do
                wait "$pid" || preflight_failure=$?
            done
            PREFLIGHT_PIDS=()
            (( preflight_failure == 0 )) || break 2
        fi
    fi
  done
done
for pid in "${PREFLIGHT_PIDS[@]}"; do
    wait "$pid" || preflight_failure=$?
done
if (( preflight_failure != 0 )); then
    echo "LMM design validation failed (exit $preflight_failure); no batch outputs were created." >&2
    exit "$preflight_failure"
fi

mkdir -p -- "$RESULTS_ROOT"
mkdir -- "$RUN_DIR"
RUN_DIR="$(realpath -- "$RUN_DIR")"
export RESULTS_DIR="$RUN_DIR"
cp -- "$MASTERS_TSV" "$RUN_DIR/input_masters.tsv"
printf 'analysis\tatlas\troi_statistic\tmaster_path\n' > "$RUN_DIR/masters.tsv"
if [[ -n "$COMPARISON_BLOCK" ]]; then
    printf 'analysis\tatlas\troi_statistic\tglobal_field_normalization\tlink_function\tdistribution_family\tmaster_path\tcomparison_block\tcomparison_age_view\n' > "$RUN_DIR/analyses.tsv"
else
    printf 'analysis\tatlas\troi_statistic\tglobal_field_normalization\tlink_function\tdistribution_family\tmaster_path\n' > "$RUN_DIR/analyses.tsv"
fi

# Save the full validated registry before starting any analysis processes.
for row in "${MASTERS[@]}"; do
    IFS=$'\t' read -r name atlas statistic master <<< "$row"
    printf '%s\t%s\t%s\t%s\n' "$name" "$atlas" "$statistic" "$master" >> "$RUN_DIR/masters.tsv"
done
for row in "${ANALYSES[@]}"; do
    IFS=$'\t' read -r name atlas statistic master link normalization <<< "$row"
    if [[ -n "$COMPARISON_BLOCK" ]]; then
        printf '%s\t%s\t%s\t%s\t%s\tgaussian\t%s\t%s\t%s\n' "$name" "$atlas" "$statistic" "$normalization" "$link" "$master" "$COMPARISON_BLOCK" "$COMPARISON_AGE_VIEW" >> "$RUN_DIR/analyses.tsv"
    else
        printf '%s\t%s\t%s\t%s\t%s\tgaussian\t%s\n' "$name" "$atlas" "$statistic" "$normalization" "$link" "$master" >> "$RUN_DIR/analyses.tsv"
    fi
done

if (( MAX_PARALLEL > 1 )); then
    mkdir -- "$RUN_DIR/logs"
fi
MASTER_PIDS=()
inflight=0
failure=0
for row in "${ANALYSES[@]}"; do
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
    IFS=$'\t' read -r name atlas statistic master link normalization <<< "$row"
    echo "Running LMM for $name (normalization=$normalization, link=$link): $master"
    if (( MAX_PARALLEL == 1 )); then
        "$ANALYSIS_PYTHON" -B -u "$RUNNER" \
            --master-path "$master" --analysis-name "$name" --atlas "$atlas" \
            --link-function "$link" --global-field-normalization "$normalization" "${COMMON_ARGS[@]}"
    else
        echo "Logs: $RUN_DIR/logs/$name.out and $RUN_DIR/logs/$name.err"
        # Each master owns one CPU; steps share the job's total memory allocation.
        srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=0 \
            "$ANALYSIS_PYTHON" -B -u "$RUNNER" \
            --master-path "$master" --analysis-name "$name" --atlas "$atlas" \
            --link-function "$link" --global-field-normalization "$normalization" "${COMMON_ARGS[@]}" \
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
