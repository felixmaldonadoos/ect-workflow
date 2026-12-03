#!/bin/bash
#SBATCH --job-name=yeo2011_audit
#SBATCH --account=p32903
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --chdir=/projects/p32903/Alex2/ect-workflow/cli/yeo2011
#SBATCH --output=/projects/p32903/Alex2/results/mni_yeo2011_nov17/mni_yeo2011_roi_gmwm_support_slurm/logs/%x_%j.out
#SBATCH --error=/projects/p32903/Alex2/results/mni_yeo2011_nov17/mni_yeo2011_roi_gmwm_support_slurm/logs/%x_%j.err

set -euo pipefail

export RESULTS_DIR=/projects/p32903/Alex2/results/mni_yeo2011_nov17
ANALYSIS_NAME=mni_yeo2011_roi_gmwm_support_slurm
EVALUATION_DIR="$RESULTS_DIR/$ANALYSIS_NAME/evaluation"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg
export MPLCONFIGDIR="$RESULTS_DIR/$ANALYSIS_NAME/logs/matplotlib_cache"

source /home/vum3263/software/miniconda3/etc/profile.d/conda.sh
conda activate simnibs_env

for VARIANT in raw normed_brain_magnE_mean_mean; do
    if [[ ! -s "$RESULTS_DIR/$ANALYSIS_NAME/plots/$VARIANT/plot_manifest.csv" ]]; then
        printf 'ERROR: Complete the %s plotting task first.\n' "$VARIANT" >&2
        exit 1
    fi
done

# Verify pre-run hashes, then independently validate both correlation tables
# and all 128 maps against the staged image oracle and November baseline.
sha256sum --check "$EVALUATION_DIR/audit_scripts.sha256"
srun python -B -u "$EVALUATION_DIR/freeze_provenance.py"
srun python -B -u "$EVALUATION_DIR/correlation_audit.py"
srun python -B -u "$EVALUATION_DIR/freeze_provenance.py"
sha256sum --check "$EVALUATION_DIR/audit_scripts.sha256"
srun python -B -u - "$EVALUATION_DIR/comparison_summary.json" <<'PY'
import json
from pathlib import Path
import sys

summary = json.loads(Path(sys.argv[1]).read_text())
assert summary["status"] == "passed"
assert summary["maps"]["status"] == "passed"
assert summary["maps"]["map_sets"] == 128
print("Numerical validation and all 128 map checks passed.", flush=True)
PY
