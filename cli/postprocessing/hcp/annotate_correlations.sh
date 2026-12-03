#!/usr/bin/env bash
# Add region names to a new copy of one explicitly selected saved run.
set -euo pipefail

SCRIPT_DIR="${HCP_SCRIPT_DIR:-/projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp}"
RUNNER="$SCRIPT_DIR/../../hcp/annotate_correlations.py"
if [[ ! -f "$RUNNER" || ! -r "$RUNNER" ]]; then
    echo "Error: annotation runner not found or unreadable: $RUNNER" >&2
    exit 1
fi

ARGS=()
if [[ -n "${HCP_REGION_LABELS_PATH:-}" ]]; then
    ARGS+=(--region-labels "$HCP_REGION_LABELS_PATH")
fi

if [[ -n "${SIMNIBS_PYTHON:-}" ]]; then
    ANNOTATION_PYTHON="$SIMNIBS_PYTHON"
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
    ANNOTATION_PYTHON=python
fi

exec "$ANNOTATION_PYTHON" -B -u \
    "$RUNNER" "${ARGS[@]}" "$@"
