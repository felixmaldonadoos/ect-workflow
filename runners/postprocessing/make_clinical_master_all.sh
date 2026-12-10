#!/usr/bin/env bash
#SBATCH --job-name=clinical_masters_all
#SBATCH --account=p32903
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=10G
#SBATCH --time=00:45:00
#SBATCH --output=/projects/p32903/Alex2/ect-workflow/runners/postprocessing/clinical_masters_all_%j.out
#SBATCH --error=/projects/p32903/Alex2/ect-workflow/runners/postprocessing/clinical_masters_all_%j.err

# Submit with: sbatch runners/postprocessing/make_clinical_master_all.sh
# Logs are written beside this script, regardless of the submission directory.
# All stages run sequentially inside this job; no additional jobs are submitted.
set -euo pipefail

# Shared settings for Yeo2011, HCP parcels, and HCP cortex groups.
REPO_ROOT="${ECT_WORKFLOW_ROOT:-/projects/p32903/Alex2/ect-workflow}"
QUERY_PATH="${QUERY_PATH:-/projects/p32903/Alex2/ect-results-tools/query_result.csv}"
CLINICAL_PATH="${CLINICAL_PATH:-/projects/p32903/Alex2/datasets/STU00225089/.clincal_notes/cgi_batch_latest_20261202_2253.xlsx}"
RESULTS_ROOT="${RESULTS_ROOT:-/projects/p32903/Alex2/results/clinical_masters}"
FIELD_NAME="${FIELD_NAME:-magnE_mean}"
SUBJECT_SCAN_MAP="${SUBJECT_SCAN_MAP-$REPO_ROOT/resources/config/subject_scan_map.json}"
NORMALIZATION_COLUMN="${NORMALIZATION_COLUMN:-}"
ROI_METHODS="${ROI_METHODS:-mean}"
TRIM_PERCENT="${TRIM_PERCENT:-5}"
PERCENTILE="${PERCENTILE:-95}"
CPUS="${SLURM_CPUS_PER_TASK:-1}"
CLI_DIR="$REPO_ROOT/cli/postprocessing"
HCP_LABELS="$REPO_ROOT/atlases/hcp/HCP-MMP1_UniqueRegionList.csv"

echo "Clinical master job: ${SLURM_JOB_ID:-local}"
echo "Shared results query: $QUERY_PATH"

if [[ -n "${SIMNIBS_PYTHON:-}" ]]; then
    PIPELINE_PYTHON="$SIMNIBS_PYTHON"
else
    set +u
    source "${CONDA_INIT_SCRIPT:-$HOME/software/miniconda3/etc/profile.d/conda.sh}"
    conda activate "${SIMNIBS_CONDA_ENV:-simnibs_env}"
    set -u
    PIPELINE_PYTHON=python
fi
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

read -r -a METHODS <<< "$ROI_METHODS"
ROI_ARGS=(--roi-methods "${METHODS[@]}" --trim-percent "$TRIM_PERCENT" --percentile "$PERCENTILE")
STATISTICS_TEXT="$("$PIPELINE_PYTHON" -B - "$REPO_ROOT/src" "$ROI_METHODS" "$TRIM_PERCENT" "$PERCENTILE" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
from simnibs_parcel_analysis.roi_statistics import resolve_roi_statistics
for spec in resolve_roi_statistics(sys.argv[2].split(), float(sys.argv[3]), float(sys.argv[4])):
    print(spec['roi_statistic'])
PY
)"
mapfile -t STATISTICS <<< "$STATISTICS_TEXT"

for input in "$QUERY_PATH" "$CLINICAL_PATH" "$HCP_LABELS"; do
    [[ -r "$input" ]] || { echo "Input not readable: $input" >&2; exit 1; }
done

RUN_DIR="$RESULTS_ROOT/masters_$(TZ=America/Chicago date +%Y%m%d_%H%M%S)_${SLURM_JOB_ID:-local}"
mkdir -p -- "$RESULTS_ROOT"
mkdir -- "$RUN_DIR"
RUN_DIR="$(realpath -- "$RUN_DIR")"
echo "Clinical workbook: $CLINICAL_PATH"
echo "Shared results query: $QUERY_PATH"
echo "Output directory: $RUN_DIR"

# HCP needs only fsaverage meshes; derive its view from the same shared query.
# Yeo preparation selects its MNI field rows from the original query itself.
"$PIPELINE_PYTHON" -B - "$QUERY_PATH" "$RUN_DIR/hcp_query.csv" "$FIELD_NAME" <<'PY'
import csv
from pathlib import Path
import sys

with Path(sys.argv[1]).open(newline='') as stream:
    reader = csv.DictReader(stream)
    columns = reader.fieldnames
    rows = list(reader)
meshes = [row for row in rows if row.get('step_result') == 'fsavg_overlays'
          and Path(row['full_file_path']).name == 'tdcs_uq_gpc_fsavg.msh']
fields = [row for row in rows if row.get('step_result') == 'mni_volumes'
          and Path(row['full_file_path']).name == f'tdcs_uq_gpc_MNI_{sys.argv[3]}.nii.gz']
if not meshes or not fields:
    raise SystemExit('The shared query must contain both fsaverage meshes and the selected MNI field.')
with Path(sys.argv[2]).open('x', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    writer.writerows(meshes)
print(f'Shared query: {len(fields)} MNI fields, {len(meshes)} fsaverage meshes.', flush=True)
PY

CLINICAL_ARGS=(--clinical-path "$CLINICAL_PATH" --field-name "$FIELD_NAME")
if [[ -n "$SUBJECT_SCAN_MAP" ]]; then
    CLINICAL_ARGS+=(--subject-scan-map "$SUBJECT_SCAN_MAP")
fi
if [[ -n "$NORMALIZATION_COLUMN" ]]; then
    CLINICAL_ARGS+=(--normalization-column "$NORMALIZATION_COLUMN")
fi

echo 'Stage 1/4: Yeo2011 clinical master'
"$PIPELINE_PYTHON" -B -u "$CLI_DIR/mni_yeo2011/prep_clinical_table.py" \
    --query-path "$QUERY_PATH" --results-root "$RUN_DIR" \
    --output-dir "$RUN_DIR/mni_yeo2011" "${CLINICAL_ARGS[@]}" "${ROI_ARGS[@]}"

echo 'Stage 2/4: extract HCP parcel and cortex values together'
"$PIPELINE_PYTHON" -B -u "$CLI_DIR/hcp/extract_roi_values.py" \
    --query-path "$RUN_DIR/hcp_query.csv" --results-root "$RUN_DIR" \
    --field-name "$FIELD_NAME" --roi-level both --region-labels "$HCP_LABELS" \
    --cpus "$CPUS" --result-path-file "$RUN_DIR/hcp_extraction.path" "${ROI_ARGS[@]}"
IFS= read -r HCP_DIR < "$RUN_DIR/hcp_extraction.path"
[[ "$HCP_DIR" == /* && -d "$HCP_DIR" ]] || { echo 'Invalid HCP extraction receipt.' >&2; exit 1; }

echo 'Stage 3/4: HCP parcel clinical master'
"$PIPELINE_PYTHON" -B -u "$CLI_DIR/hcp/prep_clinical_table.py" \
    --qoi-path "$HCP_DIR/${FIELD_NAME}_all.csv" --output-dir "$HCP_DIR/clinical" \
    --region-labels "$HCP_LABELS" "${CLINICAL_ARGS[@]}" "${ROI_ARGS[@]}"

echo 'Stage 4/4: HCP cortex clinical master'
"$PIPELINE_PYTHON" -B -u "$CLI_DIR/hcp/prep_clinical_table.py" \
    --qoi-path "$HCP_DIR/${FIELD_NAME}_cortex_all.csv" --output-dir "$HCP_DIR/clinical_cortex" \
    --region-labels "$HCP_LABELS" "${CLINICAL_ARGS[@]}" "${ROI_ARGS[@]}"

echo 'Clinical masters complete:'
printf 'atlas\troi_statistic\tmaster_path\n' > "$RUN_DIR/masters.tsv"
for statistic in "${STATISTICS[@]}"; do
    suffix=""
    [[ "$statistic" == mean ]] || suffix="/statistics/$statistic"
    for entry in \
        "mni_yeo2011|$RUN_DIR/mni_yeo2011$suffix/${FIELD_NAME}_clinical_master.csv" \
        "hcp_parcel|$HCP_DIR/clinical$suffix/${FIELD_NAME}_clinical_master.csv" \
        "hcp_cortex|$HCP_DIR/clinical_cortex$suffix/${FIELD_NAME}_cortex_clinical_master.csv"; do
        atlas="${entry%%|*}"
        master_path="${entry#*|}"
        [[ -f "$master_path" ]] || { echo "Missing $statistic master: $master_path" >&2; exit 1; }
        printf '  %s\n' "$master_path"
        printf '%s\t%s\t%s\n' "$atlas" "$statistic" "$master_path" >> "$RUN_DIR/masters.tsv"
    done
done

