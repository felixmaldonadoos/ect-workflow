#!/bin/bash
#SBATCH --job-name=yeo2011_plots
#SBATCH --account=p32903
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --array=0-1
#SBATCH --chdir=/projects/p32903/Alex2/ect-workflow/cli/yeo2011
#SBATCH --output=/projects/p32903/Alex2/results/mni_yeo2011_nov17/mni_yeo2011_roi_gmwm_support_slurm/logs/%x_%A_%a.out
#SBATCH --error=/projects/p32903/Alex2/results/mni_yeo2011_nov17/mni_yeo2011_roi_gmwm_support_slurm/logs/%x_%A_%a.err

set -euo pipefail

export RESULTS_DIR=/projects/p32903/Alex2/results/mni_yeo2011_nov17
ANALYSIS_NAME=mni_yeo2011_roi_gmwm_support_slurm
FIELD_NAME=magnE_mean
SCRIPT_ROOT=/projects/p32903/Alex2/ect-workflow/cli/yeo2011
RUN_DIR="$RESULTS_DIR/$ANALYSIS_NAME"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg

source /home/vum3263/software/miniconda3/etc/profile.d/conda.sh
conda activate simnibs_env

# Each task renders all four model/step configurations for one analysis variant.
case "${SLURM_ARRAY_TASK_ID:?Submit this script with sbatch.}" in
    0) SUFFIX=""; VARIANT=raw ;;
    1) VARIANT="normed_brain_${FIELD_NAME}_mean"; SUFFIX="_$VARIANT" ;;
    *) printf 'ERROR: Expected array task 0 or 1.\n' >&2; exit 2 ;;
esac

CORRELATIONS="$RUN_DIR/data/spearman_${FIELD_NAME}_ROImean_and_network${SUFFIX}_permutation_annotated.csv"
OUTPUT_DIR="$RUN_DIR/plots/$VARIANT"
if [[ -e "$OUTPUT_DIR/plot_manifest.csv" ]]; then
    printf 'ERROR: Completed plots already exist in %s.\n' "$OUTPUT_DIR" >&2
    exit 1
fi

srun python -B -u "$SCRIPT_ROOT/mni_yeo2011_plot_correlations.py" \
    --analysis-name "$ANALYSIS_NAME" \
    --field-name "$FIELD_NAME" \
    --correlations-path "$CORRELATIONS" \
    --output-dir "$OUTPUT_DIR"
