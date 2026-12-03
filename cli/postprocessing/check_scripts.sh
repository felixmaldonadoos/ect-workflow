#!/usr/bin/env bash
# Validate the postprocessing shell commands without creating outputs.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

SCRIPTS=(
    "${REPO_ROOT}/runners/postprocessing/submit_aparc_stats.sh"
    "${REPO_ROOT}/runners/postprocessing/run_fix_broken_reconall.sh"
    "${SCRIPT_DIR}/build_subjvolumes_list.sh"
    "${SCRIPT_DIR}/aparc_asegstats_worker.slurm"
    "${SCRIPT_DIR}/asegstats2table.slurm"
    "${SCRIPT_DIR}/hcp/prepare_inputs.slurm"
    "${SCRIPT_DIR}/hcp/submit_prepare_inputs.sh"
    "${SCRIPT_DIR}/hcp/msh2cortex_array.slurm"
    "${SCRIPT_DIR}/hcp/submit_msh2cortex_array.sh"
)

for script in "${SCRIPTS[@]}"; do
    [[ -f "${script}" ]] || { echo "Missing script: ${script}" >&2; exit 1; }
    bash -n "${script}"
    echo "Syntax OK: ${script#"${REPO_ROOT}/"}"
done
