#!/bin/bash
#SBATCH --job-name=yeo2011_prep
#SBATCH --account=p32903
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:05:00
# Submit through run_mni_yeo2011_submit.sh to configure per-analysis Slurm logs.
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

set -euo pipefail

YEO_DEBUG="${YEO_DEBUG:-0}"
while (( $# )); do
    case "$1" in
        --debug) YEO_DEBUG=1; shift ;;
        *) printf 'ERROR: Unknown argument: %s. Use run_mni_yeo2011_submit.sh to configure this job.\n' "$1" >&2; exit 2 ;;
    esac
done
if [[ "$YEO_DEBUG" != "0" && "$YEO_DEBUG" != "1" ]]; then
    printf 'ERROR: YEO_DEBUG must be 0 or 1.\n' >&2
    exit 2
fi
export YEO_DEBUG
PREP_ARGS=()
if [[ "$YEO_DEBUG" == "1" ]]; then
    PREP_ARGS+=(--debug)
fi

SCRIPT_ROOT="${YEO_SCRIPT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
YEO_REPO_ROOT="${YEO_REPO_ROOT:-$(cd -- "$SCRIPT_ROOT/../.." && pwd)}"
export YEO_REPO_ROOT
ANALYSIS_NAME="${ANALYSIS_NAME:-mni_yeo2011}"
FIELD_NAME="${FIELD_NAME:-magnE_mean}"
export PYTHONDONTWRITEBYTECODE=1

ANALYSIS_DIR="$("${YEO_VALIDATE_PYTHON:-python3}" -B - "$YEO_REPO_ROOT/src" "$ANALYSIS_NAME" "$FIELD_NAME" <<'PY'
import re
import sys

sys.path.insert(0, sys.argv[1])
from analysis_paths import resolve_analysis_dir, validate_output_path

if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", sys.argv[3]):
    raise SystemExit("FIELD_NAME must be a single filename-safe field name.")
try:
    analysis_dir = resolve_analysis_dir(sys.argv[2])
    for suffix in ("data", "logs/matplotlib_cache"):
        validate_output_path(analysis_dir / suffix, analysis_name=sys.argv[2])
except ValueError as error:
    raise SystemExit(str(error)) from error
print(analysis_dir)
PY
)"
DATA_DIR="$ANALYSIS_DIR/data"
export MPLCONFIGDIR="$ANALYSIS_DIR/logs/matplotlib_cache"

source "${YEO_CONDA_SH:-$HOME/software/miniconda3/etc/profile.d/conda.sh}"
conda activate "${YEO_CONDA_ENV:-simnibs_env}"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export NUMEXPR_NUM_THREADS="$OMP_NUM_THREADS"
export MPLBACKEND=Agg

mkdir -p -- "$DATA_DIR" "$ANALYSIS_DIR/logs"

srun python -B -u \
    "$SCRIPT_ROOT/mni_yeo2011_prep_data.py" \
    --analysis-name "$ANALYSIS_NAME" \
    --field-name "$FIELD_NAME" \
    --output-path "$DATA_DIR/yeo2011_${FIELD_NAME}_series_ROI_master.csv" \
    "${PREP_ARGS[@]}"
