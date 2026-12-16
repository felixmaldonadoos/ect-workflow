#!/usr/bin/env bash
# Generate the Excel clinical report. Explicit CLI arguments override defaults.
# Usage: bash cli/clinical/clinical_report.sh [--clinical-path clinical.xlsx]
#        [--output-dir /path/to/new/report] [--cohort eligible|all]
#        [--sf-sessions representative|all]
# Workbook: clinical_report.xlsx, with Male, Female, and All summary columns.
# Environment: CLINICAL_REPORT_PATH, CLINICAL_REPORT_OUTPUT_DIR,
# SIMNIBS_PYTHON, CONDA_INIT_SCRIPT, SIMNIBS_CONDA_ENV.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CLINICAL_PATH="${CLINICAL_REPORT_PATH:-/projects/p32903/Alex2/datasets/STU00225089/.clincal_notes/cgi_batch_latest_20261202_2253.xlsx}"
ARGS=(--clinical-path "$CLINICAL_PATH")
if [[ -n "${CLINICAL_REPORT_OUTPUT_DIR:-}" ]]; then
    ARGS+=(--output-dir "$CLINICAL_REPORT_OUTPUT_DIR")
fi

if [[ -n "${SIMNIBS_PYTHON:-}" ]]; then
    REPORT_PYTHON="$SIMNIBS_PYTHON"
else
    set +u
    source "${CONDA_INIT_SCRIPT:-$HOME/software/miniconda3/etc/profile.d/conda.sh}"
    conda activate "${SIMNIBS_CONDA_ENV:-simnibs_env}"
    set -u
    REPORT_PYTHON=python
fi
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

exec "$REPORT_PYTHON" -B -u "$SCRIPT_DIR/clinical_report.py" "${ARGS[@]}" "$@"
