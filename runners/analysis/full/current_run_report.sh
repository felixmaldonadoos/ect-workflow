#!/usr/bin/env bash
#SBATCH --account=p32903
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
set -euo pipefail

# Submitted by main.sh with an afterok dependency on this run's analysis jobs.
run="${1:?Supply the full run directory}"
view="${2:?Supply standard or binned}"
repo="${ECT_WORKFLOW_ROOT:?Set ECT_WORKFLOW_ROOT to the analysis checkout}"
args=()
shopt -s nullglob
add_batch() {
    local kind="$1" parent="$2"
    local -a matches=("$run/$parent"/"${kind}"_*/analyses.tsv)
    (( ${#matches[@]} == 1 )) || { echo "Expected one $kind batch under $run/$parent, found ${#matches[@]}" >&2; exit 1; }
    args+=("--$kind-run" "${matches[0]%/analyses.tsv}")
}
case "$view" in
    standard)
        title='HCP, Yeo2011, and CAB-NP ROI analyses'
        add_batch lmm standard_lmm
        add_batch lmm cabnp_lmm
        add_batch spearman standard_spearman
        add_batch spearman cabnp_spearman
        ;;
    binned)
        title='HCP, Yeo2011, and CAB-NP models with binned age'
        add_batch lmm binned_lmm
        add_batch lmm binned_cabnp_lmm
        ;;
    *) echo "Unknown report selection: $view" >&2; exit 2 ;;
esac
# HTML and CSV are the default. For a full PDF, set REPORT_PDF=1 and use
# the same Matplotlib-capable Python environment as the analyses.
report_python="${SIMNIBS_PYTHON:-python3}"
if [[ "${REPORT_PDF:-0}" == 1 ]]; then
    args+=(--pdf)
    if [[ -z "${SIMNIBS_PYTHON:-}" ]]; then
        set +u
        source "${CONDA_INIT_SCRIPT:-$HOME/software/miniconda3/etc/profile.d/conda.sh}"
        conda activate "${SIMNIBS_CONDA_ENV:-simnibs_env}"
        set -u
        report_python=python
    fi
fi
exec "$report_python" -B "$repo/cli/postprocessing/report.py" "${args[@]}" --output-dir "$run/report_$view" --title "$title"
