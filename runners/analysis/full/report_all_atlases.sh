#!/usr/bin/env bash
#SBATCH --job-name=analysis_report
#SBATCH --account=p32903
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=10G
#SBATCH --time=00:5:00
#SBATCH --output=logs/.out
#SBATCH --error=logs/.err
set -euo pipefail

# Run with: bash /projects/p32903/Alex2/ect-workflow/runners/analysis/full/report_all_atlases.sh
REPO_ROOT=/projects/p32903/Alex2/ect-workflow
ANALYSIS_ROOT=/projects/p32903/Alex2/results/analysis
OUTPUT_DIR="${OUTPUT_DIR:-$ANALYSIS_ROOT/reports/all_atlases_$(TZ=America/Chicago date +%Y%m%d_%H%M%S_%N)}"
echo "running"
python3 -B "$REPO_ROOT/cli/postprocessing/report.py" \
    --lmm-run "$ANALYSIS_ROOT/lmm_cgi_change_qoi/lmm_20261211_093752_6320773" \
    --lmm-run "$ANALYSIS_ROOT/lmm_cgi_change_qoi/lmm_20261216_122858_7160211" \
    --spearman-run "$ANALYSIS_ROOT/spearman_cgi_change_qoi/spearman_20261208_140516_5580307" \
    --spearman-run "$ANALYSIS_ROOT/spearman_cgi_change_qoi/spearman_20261216_122858_7160212" \
    --output-dir "$OUTPUT_DIR" \
    --title "HCP, Yeo2011, and CAB-NP analysis" \
    "$@"

echo "preparing to compress output"
REPORT_DIR="$(realpath -- "$OUTPUT_DIR")"
ARCHIVE_PATH="${REPORT_DIR}.tar.gz"
tar -czf "$ARCHIVE_PATH" -C "$(dirname -- "$REPORT_DIR")" -- "$(basename -- "$REPORT_DIR")"
printf 'Report directory: %s\nArchive: %s\n' "$REPORT_DIR" "$ARCHIVE_PATH"  
