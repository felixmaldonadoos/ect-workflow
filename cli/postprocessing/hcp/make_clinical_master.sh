#!/usr/bin/env bash
# Extract HCP parcel fields and create a clinical master for subsequent LMM analysis.
# Bash submits one Slurm job by default; --local runs on the current host.
set -euo pipefail

export HCP_ROI_LEVEL="${HCP_ROI_LEVEL:-parcel}"

for argument in "$@"; do
    case "$argument" in
        -h|--help)
            cat <<'USAGE'
Usage: bash make_clinical_master.sh [--dry-run] [--local]

Submit one Slurm job to extract HCP ROI values and create the clinical master.
The master is ready for subsequent LMM analysis; this command stops after preparation.
--local runs on the current host. --dry-run prints commands without writing files.

Inputs: HCP_QUERY_PATH, HCP_CLINICAL_PATH, HCP_SUBJECT_SCAN_MAP (empty disables),
        HCP_REGION_LABELS_PATH, HCP_RESULTS_ROOT, HCP_FIELD_NAME, HCP_CPUS.
ROI level: HCP_ROI_LEVEL=parcel (default, 360 labeled ROIs) or cortex (44 groups).
Normalization: HCP_NORMALIZATION_COLUMN (empty disables; e.g. magnE_mean_brain_mean).
ROI summaries: ROI_METHODS (default mean), TRIM_PERCENT (default 5), PERCENTILE (default 95).
Submission: HCP_CTX_JOB_NAME, HCP_CTX_LOG_DIR, HCP_CTX_ACCOUNT,
            HCP_CTX_PARTITION, HCP_CTX_MEM, HCP_CTX_TIME.
Interpreter: SIMNIBS_PYTHON, or CONDA_INIT_SCRIPT and SIMNIBS_CONDA_ENV.

Outputs use a fresh dated extraction run under HCP_RESULTS_ROOT/hcp/.
The parcel master is clinical/<field_name>_clinical_master.csv within that run.
The cortex master is clinical_cortex/<field_name>_cortex_clinical_master.csv.
roi_labels.csv beside the master contains the name of each labeled ROI.
USAGE
            exit 0 ;;
    esac
done

if [[ -n "${HCP_SCRIPT_DIR:-}" ]]; then
    SCRIPT_DIR="$HCP_SCRIPT_DIR"
elif [[ -n "${SLURM_JOB_ID:-}" ]]; then
    SCRIPT_DIR=/projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp
else
    SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
fi

exec bash "$SCRIPT_DIR/main_ctx.sh" --master-only "$@"
