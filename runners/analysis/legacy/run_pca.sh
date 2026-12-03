#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPOSITORY_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"
SUBJECT_SCAN_MAP="${SUBJECT_SCAN_MAP:-$REPOSITORY_ROOT/resources/config/subject_scan_map.json}"

ARRAY_TASKS=0-3 bash "$SCRIPT_DIR/run_pca_array_submit.sh" \
    --subject-scan-map "$SUBJECT_SCAN_MAP" \
    --demean-by brain_mean parcel_p95_mean parcel_mean
