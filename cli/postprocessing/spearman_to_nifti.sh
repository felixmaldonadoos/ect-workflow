#!/usr/bin/env bash
# Export one saved Spearman batch using its existing coefficients and labels.
set -euo pipefail

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    echo "Usage: bash spearman_to_nifti.sh --run-dir DIR [--dry-run] [--overwrite]"
    echo "Writes atlas/configuration/raw-or-scaled coefficient maps under DIR/mri."
    echo "Environment: SIMNIBS_PYTHON, or CONDA_INIT_SCRIPT and SIMNIBS_CONDA_ENV (default simnibs_env)."
    echo "SPEARMAN_NIFTI_SCRIPT_DIR can override the directory containing spearman_to_nifti.py."
    exit 0
fi

SPEARMAN_NIFTI_SCRIPT_DIR="${SPEARMAN_NIFTI_SCRIPT_DIR:-/projects/p32903/Alex2/ect-workflow/cli/postprocessing}"
RUNNER="$SPEARMAN_NIFTI_SCRIPT_DIR/spearman_to_nifti.py"
if [[ ! -f "$RUNNER" || ! -r "$RUNNER" ]]; then
    echo "Error: Spearman NIfTI exporter not found or unreadable: $RUNNER" >&2
    exit 1
fi

if [[ -n "${SIMNIBS_PYTHON:-}" ]]; then
    SPEARMAN_NIFTI_PYTHON="$SIMNIBS_PYTHON"
else
    CONDA_INIT_SCRIPT="${CONDA_INIT_SCRIPT:-$HOME/software/miniconda3/etc/profile.d/conda.sh}"
    if [[ ! -f "$CONDA_INIT_SCRIPT" || ! -r "$CONDA_INIT_SCRIPT" ]]; then
        echo "Error: conda initialization script not found or unreadable: $CONDA_INIT_SCRIPT" >&2
        exit 1
    fi
    set +u
    # shellcheck source=/dev/null
    source "$CONDA_INIT_SCRIPT"
    conda activate "${SIMNIBS_CONDA_ENV:-simnibs_env}"
    set -u
    SPEARMAN_NIFTI_PYTHON=python
fi

export PYTHONDONTWRITEBYTECODE=1
exec "$SPEARMAN_NIFTI_PYTHON" -B -u "$RUNNER" "$@"
