#!/bin/bash
#SBATCH --job-name=yeo2011_analysis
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

YEO_DEBUG="${YEO_DEBUG:-0}"
while (( $# )); do
    case "$1" in
        --debug) YEO_DEBUG=1; shift ;;
        *) printf 'ERROR: Unknown argument: %s. Usage: sbatch %s [--debug]\n' "$1" "$0" >&2; exit 2 ;;
    esac
done
if [[ "$YEO_DEBUG" != "0" && "$YEO_DEBUG" != "1" ]]; then
    printf 'ERROR: YEO_DEBUG must be 0 or 1.\n' >&2
    exit 2
fi
export YEO_DEBUG

# Keep these settings and the log paths consistent across the three job files.
export RESULTS_DIR=/projects/p32903/Alex2/results/mni_yeo2011_nov17
export ANALYSIS_NAME=mni_yeo2011_roi_gmwm_support_slurm
export FIELD_NAME=magnE_mean
export YEO_SCRIPT_ROOT=/projects/p32903/Alex2/ect-workflow/cli/yeo2011
export YEO_CONDA_ENV=simnibs_env
export YEO_CONDA_SH=/home/vum3263/software/miniconda3/etc/profile.d/conda.sh
export YEO_VALIDATE_PYTHON=/home/vum3263/software/miniconda3/envs/simnibs_env/bin/python
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg
export PLOT_RESULTS=0
export YEO_QUERY_PATH=/projects/p32903/Alex2/ect-results-tools/query_result_2.csv
export YEO_CLINICAL_PATH=/projects/p32903/Alex2/datasets/STU00225089/.clincal_notes/cgi_batch_latest_20261029_1207.xlsx
export YEO_SUBJECT_SCAN_MAP=/projects/p32903/Alex2/ect-workflow/resources/config/subject_scan_map.json
export YEO_STEPS="step_0 step_9"
export YEO_EXCLUDE_SUBJECTS=subj-cat-010-001

RUN_DIR="$RESULTS_DIR/$ANALYSIS_NAME"
EVALUATION_DIR="$RUN_DIR/evaluation"
AUDIT_SOURCE="$RESULTS_DIR/mni_yeo2011_roi_gmwm_support/evaluation"

if ! module load git; then
    printf 'Git module unavailable; continuing with optional Git metadata.\n' >&2
fi

if [[ -e "$RUN_DIR/data/yeo2011_${FIELD_NAME}_series_ROI_master.csv" ]]; then
    printf 'ERROR: A master already exists in %s; choose a fresh analysis name.\n' "$RUN_DIR" >&2
    exit 1
fi
if [[ -e "$EVALUATION_DIR/frozen_inputs.json" ]]; then
    printf 'ERROR: A frozen run already exists in %s; keep its audit scripts and choose a fresh analysis name.\n' "$RUN_DIR" >&2
    exit 1
fi

# Stage provenance from the repository and the one-time baseline audits from
# the completed run. Each staged script writes beside its own file.
mkdir -p -- "$EVALUATION_DIR"
cp -- "${YEO_PROVENANCE_SCRIPT:-/projects/p32903/Alex2/ect-workflow/runners/analysis/yeo2011/freeze_yeo2011_provenance.py}" "$EVALUATION_DIR/freeze_provenance.py"
for SCRIPT in independent_voxel_oracle.py correlation_audit.py; do
    cp -- "$AUDIT_SOURCE/$SCRIPT" "$EVALUATION_DIR/$SCRIPT"
done
sha256sum "$EVALUATION_DIR/freeze_provenance.py" \
    "$EVALUATION_DIR/independent_voxel_oracle.py" \
    "$EVALUATION_DIR/correlation_audit.py" > "$EVALUATION_DIR/audit_scripts.sha256"

srun "$YEO_VALIDATE_PYTHON" -B -u "$EVALUATION_DIR/freeze_provenance.py"
for PHASE in pilot full; do
    srun "$YEO_VALIDATE_PYTHON" -B -u "$EVALUATION_DIR/independent_voxel_oracle.py" \
        --phase "$PHASE" --frozen-manifest "$EVALUATION_DIR/frozen_inputs.json"
done

# Prep, GM/WM normalization, and ordinary/permutation correlations for both variants.
bash "$YEO_SCRIPT_ROOT/run_mni_yeo2011_all.sh"


# Check candidate ROI values and exact cohort before releasing the plotting job.
srun "$YEO_VALIDATE_PYTHON" -B -u - "$EVALUATION_DIR" <<'PY'
import json
from pathlib import Path
import sys

evaluation = Path(sys.argv[1])
sys.path.insert(0, str(evaluation))
from correlation_audit import audit_masters

summary, *_ = audit_masters()
(evaluation / "candidate_master_gate.json").write_text(json.dumps(summary, indent=2) + "\n")
print("Candidate master gate passed.", flush=True)
PY
