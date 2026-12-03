#!/usr/bin/env bash
# Configured Yeo2011 study run. Arguments are forwarded to the reusable submitter.
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
export YEO_REPO_ROOT="$REPO_ROOT"
export YEO_QUERY_PATH="${YEO_QUERY_PATH:-/projects/p32903/Alex2/ect-results-tools/query_result_2.csv}"
export YEO_CLINICAL_PATH="${YEO_CLINICAL_PATH:-/projects/p32903/Alex2/datasets/STU00225089/.clincal_notes/cgi_batch_latest_20261029_1207.xlsx}"
export YEO_SUBJECT_SCAN_MAP="${YEO_SUBJECT_SCAN_MAP:-$REPO_ROOT/resources/config/subject_scan_map.json}"
export YEO_STEPS="${YEO_STEPS:-step_0 step_9}"
export YEO_EXCLUDE_SUBJECTS="${YEO_EXCLUDE_SUBJECTS:-subj-cat-010-001}"
exec bash "$REPO_ROOT/cli/yeo2011/run_mni_yeo2011_submit.sh" "$@"
