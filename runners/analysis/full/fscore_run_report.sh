#!/usr/bin/env bash
#SBATCH --account=p32903
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
set -euo pipefail

(( $# == 1 )) || { echo "Usage: bash $0 /path/to/fscore_run" >&2; exit 2; }
run="$(realpath -- "$1")"
repo="${ECT_WORKFLOW_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd -P)}"
report_python="${SIMNIBS_PYTHON:-python3}"
archive="$run/report_fscore.tar.gz"
[[ ! -e "$archive" ]] || { echo "Report archive already exists: $archive" >&2; exit 1; }

"$report_python" -B "$repo/cli/postprocessing/report_fscore.py" --run-dir "$run"
[[ -f "$run/report_fscore/index.html" && -f "$run/report_fscore/manifest.json" ]] || {
    echo "Report output is incomplete: $run/report_fscore" >&2; exit 1;
}
archive_tmp="$(mktemp -- "$run/.report_fscore.XXXXXX.tar.gz")"
trap 'rm -f -- "$archive_tmp"' EXIT
tar -czf "$archive_tmp" -C "$run" report_fscore
mv -- "$archive_tmp" "$archive"
echo "Report archive: $archive"
