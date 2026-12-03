#!/usr/bin/env bash
# Project-specific inputs for the reusable NIfTI PCA command.
# Run from any directory. Additional options override these defaults.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPOSITORY_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"
BRAIN_MASK="${NIFTI_BRAIN_MASK:-/projects/p32903/Alex2/ecstim/resources/templates/MNI152_T1_1mm_brain.nii.gz}"
STEP_ARGUMENTS=(--steps step_0 step_9)
for argument in "$@"; do
    case "$argument" in
        --steps|--steps=*|--all-steps) STEP_ARGUMENTS=() ;;
    esac
done

exec "${NIFTI_PYTHON:-python}" -B "$REPOSITORY_ROOT/cli/run_mni_nifti_pca.py" \
    --query-path "${NIFTI_QUERY_PATH:-/projects/p32903/Alex2/ect-results-tools/query_result_2.csv}" \
    --clinical-path "${NIFTI_CLINICAL_PATH:-/projects/p32903/Alex2/datasets/STU00225089/.clincal_notes/cgi_batch_latest_20261029_1207.xlsx}" \
    --subject-scan-map "${NIFTI_SUBJECT_SCAN_MAP:-$REPOSITORY_ROOT/resources/config/subject_scan_map.json}" \
    --brain-mask "$BRAIN_MASK" \
    --background-path "${NIFTI_BACKGROUND_PATH:-$BRAIN_MASK}" \
    --exclude-subjects subj-cat-010-001 \
    "${STEP_ARGUMENTS[@]}" "$@"
