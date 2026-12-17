#!/usr/bin/env bash
#SBATCH --job-name=spearman_cgi_change_qoi
#SBATCH --account=p32903
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:15:00
#SBATCH --output=spearman_cgi_change_qoi_%j.out
#SBATCH --error=spearman_cgi_change_qoi_%j.err

# Submit with: sbatch runners/analysis/spearman_cgi_change_qoi/run_correlations.sh /path/to/masters.tsv
# Analyze existing masters sequentially in this one job.
set -euo pipefail

REPO_ROOT="${ECT_WORKFLOW_ROOT:-/projects/p32903/Alex2/ect-workflow}"
RESULTS_ROOT="${RESULTS_ROOT:-/projects/p32903/Alex2/results/analysis/spearman_cgi_change_qoi}"
FIELD_NAME="${FIELD_NAME:-magnE_mean}"
OUTCOME="${OUTCOME:-cgi_change}"
VALUES="${VALUES:-both}"
N_PERMUTATIONS="${N_PERMUTATIONS:-9999}"
SEED="${SEED:-42}"
BATCH_SIZE="${BATCH_SIZE:-256}"
MISSING="${MISSING:-error}"
GLOBAL_FIELD_NORMALIZATION="${GLOBAL_FIELD_NORMALIZATION-as-is}"
# MISSING=per-feature retains NaN ROIs and tests each ROI's finite outcome/predictor pairs.

if [[ "${1:-}" == -h || "${1:-}" == --help ]]; then
    echo "Usage: sbatch $0 /path/to/masters.tsv (or set MASTERS_TSV)"
    exit 0
fi
if (( $# > 1 )) || [[ -z "${1:-${MASTERS_TSV:-}}" ]]; then
    echo "Supply one masters.tsv path as an argument or set MASTERS_TSV." >&2
    exit 2
fi
MASTERS_TSV="${1:-$MASTERS_TSV}"

RUNNER="$REPO_ROOT/cli/postprocessing/correlations.py"
[[ -r "$RUNNER" ]] || { echo "Correlation runner not readable: $RUNNER" >&2; exit 1; }
MASTER_ROWS="$(python3 -B "$REPO_ROOT/cli/_master_registry.py" -- "$MASTERS_TSV")"
MASTERS_TSV="$(realpath -- "$MASTERS_TSV")"
export MASTERS_TSV
mapfile -t MASTERS <<< "$MASTER_ROWS"
echo "Master registry: $MASTERS_TSV (${#MASTERS[@]} analyses)"
case "$GLOBAL_FIELD_NORMALIZATION" in
    as-is|raw|normalized) NORMALIZATIONS=("$GLOBAL_FIELD_NORMALIZATION") ;;
    both) NORMALIZATIONS=(raw normalized) ;;
    *) echo 'GLOBAL_FIELD_NORMALIZATION must be as-is, raw, normalized, or both.' >&2; exit 2 ;;
esac
declare -A ANALYSIS_NAMES=()
ANALYSES=()
for row in "${MASTERS[@]}"; do
    IFS=$'\t' read -r name atlas statistic master <<< "$row"
    for normalization in "${NORMALIZATIONS[@]}"; do
        analysis="$name"
        [[ "$normalization" == as-is ]] || analysis="${analysis}_${normalization}"
        [[ -z "${ANALYSIS_NAMES[$analysis]:-}" ]] || { echo "Analysis name collision: $analysis" >&2; exit 2; }
        ANALYSIS_NAMES[$analysis]=1
        ANALYSES+=("$analysis"$'\t'"$atlas"$'\t'"$statistic"$'\t'"$master"$'\t'"$normalization")
    done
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

RUN_DIR="$RESULTS_ROOT/spearman_$(TZ=America/Chicago date +%Y%m%d_%H%M%S)_${SLURM_JOB_ID:-local}"
export RESULTS_DIR="$RUN_DIR"
COMMON_ARGS=(--field-name "$FIELD_NAME" --outcome "$OUTCOME" --values "$VALUES"
             --all-datasets --n-permutations "$N_PERMUTATIONS" --seed "$SEED"
             --batch-size "$BATCH_SIZE" --missing "$MISSING")
# Validate every requested normalization before reserving batch outputs.
for row in "${ANALYSES[@]}"; do
    IFS=$'\t' read -r name atlas statistic master normalization <<< "$row"
    "$ANALYSIS_PYTHON" -B -u "$RUNNER" \
        --master-path "$master" --output-dir "$RUN_DIR/$name" \
        --global-field-normalization "$normalization" "${COMMON_ARGS[@]}" --dry-run > /dev/null
done
mkdir -p -- "$RESULTS_ROOT"
mkdir -- "$RUN_DIR"
RUN_DIR="$(realpath -- "$RUN_DIR")"
cp -- "$MASTERS_TSV" "$RUN_DIR/input_masters.tsv"
printf 'analysis\tatlas\troi_statistic\tmaster_path\n' > "$RUN_DIR/masters.tsv"
printf 'analysis\tatlas\troi_statistic\tglobal_field_normalization\tmaster_path\n' > "$RUN_DIR/analyses.tsv"
for row in "${MASTERS[@]}"; do
    IFS=$'\t' read -r name atlas statistic master <<< "$row"
    printf '%s\t%s\t%s\t%s\n' "$name" "$atlas" "$statistic" "$master" >> "$RUN_DIR/masters.tsv"
done
for row in "${ANALYSES[@]}"; do
    IFS=$'\t' read -r name atlas statistic master normalization <<< "$row"
    printf '%s\t%s\t%s\t%s\t%s\n' "$name" "$atlas" "$statistic" "$normalization" "$master" >> "$RUN_DIR/analyses.tsv"
done
for row in "${ANALYSES[@]}"; do
    IFS=$'\t' read -r name atlas statistic master normalization <<< "$row"
    echo "Running $name: $master"
    "$ANALYSIS_PYTHON" -B -u "$RUNNER" \
        --master-path "$master" --output-dir "$RUN_DIR/$name" \
        --global-field-normalization "$normalization" "${COMMON_ARGS[@]}"
done

echo "All correlations complete: $RUN_DIR"
