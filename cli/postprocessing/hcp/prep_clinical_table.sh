#!/usr/bin/env bash
# Attach clinical data to one parcel or cortex extraction table.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
QOI_PATH="${HCP_QOI_PATH:-/projects/p32903/Alex2/results/hpc/hpc_20261202/magnE_mean_all.csv}"
CLINICAL_PATH="${HCP_CLINICAL_PATH:-/projects/p32903/Alex2/datasets/STU00225089/.clincal_notes/cgi_batch_latest_20261202_2253.xlsx}"
FIELD_NAME="${HCP_FIELD_NAME:-magnE_mean}"
SUBJECT_SCAN_MAP="${HCP_SUBJECT_SCAN_MAP-$SCRIPT_DIR/../../../resources/config/subject_scan_map.json}"
NORMALIZATION_COLUMN="${HCP_NORMALIZATION_COLUMN:-}"

ARGS=(--qoi-path "$QOI_PATH" --clinical-path "$CLINICAL_PATH" --field-name "$FIELD_NAME")
if [[ -n "$SUBJECT_SCAN_MAP" ]]; then
    ARGS+=(--subject-scan-map "$SUBJECT_SCAN_MAP")
fi
if [[ -n "$NORMALIZATION_COLUMN" ]]; then
    ARGS+=(--normalization-column "$NORMALIZATION_COLUMN")
fi
if [[ -n "${HCP_OUTPUT_DIR:-}" ]]; then
    ARGS+=(--output-dir "$HCP_OUTPUT_DIR")
fi

# Explicit CLI arguments override the settings above.
exec "${SIMNIBS_PYTHON:-python3}" -B -u "$SCRIPT_DIR/prep_clinical_table.py" "${ARGS[@]}" "$@"
