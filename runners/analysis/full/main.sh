#!/usr/bin/env bash
# Preview: bash runners/analysis/full/main.sh --dry-run
# Submit:  bash runners/analysis/full/main.sh
set -euo pipefail

case "${1:-}" in
    --help|-h)
        cat <<EOF
Usage: bash $0 [--dry-run]
Submit the ROI models, Spearman analyses, and dependent reports.
--dry-run checks the four input registries and prints the Slurm commands.
GLOBAL_FIELD_NORMALIZATION defaults to both (raw and normalized).
Set REPORT_PDF=1 to add PDFs to the HTML and CSV reports.
EOF
        exit 0 ;;
    --dry-run|'') ;;
    *) echo "Usage: bash $0 [--dry-run]" >&2; exit 2 ;;
esac
(( $# <= 1 )) || { echo "Expected at most --dry-run" >&2; exit 2; }
preview=false
[[ ${1:-} != --dry-run ]] || preview=true

full_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
export ECT_WORKFLOW_ROOT="${ECT_WORKFLOW_ROOT:-$(cd -- "$full_dir/../../.." && pwd -P)}"
masters=/projects/p32903/Alex2/results/clinical_masters
standard="${STANDARD_MASTERS_TSV:-$masters/masters_20261208_122057_5572368/masters.tsv}"
binned="${BINNED_MASTERS_TSV:-$masters/masters_20261208_122057_5572368_bin_age/masters.tsv}"
cabnp="${CABNP_MASTERS_TSV:-$masters/cabnp_volume/cabnp_global_field_20261216/masters.tsv}"
binned_cabnp="${BINNED_CABNP_MASTERS_TSV:-$masters/cabnp_volume/cabnp_global_field_20261216_bin_age/clinical/masters.tsv}"
results_root="$(realpath -m -- "${FULL_RESULTS_ROOT:-/projects/p32903/Alex2/results/analysis/full}")"
lmm="$ECT_WORKFLOW_ROOT/runners/analysis/lmm_cgi_change_qoi/run_lmm.sh"
spearman="$ECT_WORKFLOW_ROOT/runners/analysis/spearman_cgi_change_qoi/run_correlations.sh"
report="$full_dir/current_run_report.sh"

# Model and field settings apply to the standard and binned-age batches.
export GLOBAL_FIELD_NORMALIZATION="${GLOBAL_FIELD_NORMALIZATION:-both}"
export SEX_EFFECT=fixed LINK_FUNCTIONS='identity log' VALUES=both FIELD_NAME=magnE_mean OUTCOME=cgi_change
export MODEL_COMPARISON="${MODEL_COMPARISON:-auto}"
unset FORMULA NULL_FORMULA
export FIXED_FORMULA='cgi_change ~ cgi_start + ef_sf + E + E:ef_sf + age + C(sex)'
export FIXED_NULL_FORMULA='cgi_change ~ cgi_start + electrode_placement + age + C(sex)'
export RANDOM_FORMULA='cgi_change ~ cgi_start + ef_sf + E + E:ef_sf + age'
export RANDOM_NULL_FORMULA='cgi_change ~ cgi_start + electrode_placement + age'
unset RANDOM_FORMULA RANDOM_NULL_FORMULA

# Resolve every source before submitting the first job. Numerical design and
# missing-value checks run in the allocated jobs using the scientific Python.
for script in "$lmm" "$spearman" "$report"; do
    [[ -r "$script" ]] || { echo "Missing runner: $script" >&2; exit 1; }
done
python3 -B - "$ECT_WORKFLOW_ROOT/cli" "$GLOBAL_FIELD_NORMALIZATION" "$standard" "$cabnp" "$binned" "$binned_cabnp" <<'PY'
import csv
import sys
sys.path.insert(0, sys.argv[1])
from _master_registry import load_master_registry

mode = sys.argv[2]
if mode not in ("as-is", "raw", "normalized", "both"):
    sys.exit(f"Invalid GLOBAL_FIELD_NORMALIZATION: {mode}")
names_by_report = {"standard": set(), "binned-age": set()}
for report, path in zip(("standard", "standard", "binned-age", "binned-age"), sys.argv[3:]):
    records = load_master_registry(path)
    names = {row["analysis"] for row in records}
    overlap = names_by_report[report] & names
    if overlap:
        sys.exit(f"Duplicate analysis names in the {report} report registries: {sorted(overlap)}")
    names_by_report[report].update(names)
    if mode in ("both", "normalized"):
        for row in records:
            with open(row["master_path"], newline="", encoding="utf-8-sig") as stream:
                if "magnE_mean_brain_mean" not in next(csv.reader(stream)):
                    sys.exit(f"Missing magnE_mean_brain_mean: {row['master_path']}")
    print(f"{len(records)} atlas/statistic masters: {path}")
PY

# New parent directories give each report exactly one batch per job.
if "$preview"; then
    run="$results_root/<new-run>"
else
    command -v sbatch >/dev/null || { echo 'Slurm sbatch is required to submit.' >&2; exit 1; }
    mkdir -p -- "$results_root"
    run="$(mktemp -d -- "$results_root/run_$(TZ=America/Chicago date +%Y%m%d_%H%M%S)_XXXXXX")"
    mkdir -- "$run/logs"
    printf 'job\tjob_id\n' > "$run/jobs.tsv"
fi
echo "Run directory: $run"
echo "Global field: $GLOBAL_FIELD_NORMALIZATION | Sex: $SEX_EFFECT | Links: $LINK_FUNCTIONS | Spearman values: $VALUES"

# Site limits and the number of fits vary. Override PARTITION, MODEL_TIME,
# SPEARMAN_TIME, REPORT_TIME or REPORT_MEM when choosing a different allocation.
partition="${PARTITION:-normal}"
model_opts=(--time="${MODEL_TIME:-02:00:00}")
spearman_opts=(--time="${SPEARMAN_TIME:-00:45:00}" --mem=4G)
report_opts=(--time="${REPORT_TIME:-00:20:00}" --mem="${REPORT_MEM:-15G}" --kill-on-invalid-dep=yes)

submit() {
    local name="$1" receipt
    shift
    local -a cmd=(sbatch --parsable --export=ALL --partition="$partition" --job-name="$name"
                  --output="$run/logs/%x_%j.out" --error="$run/logs/%x_%j.err" "$@")
    if "$preview"; then
        printf '%s ' "$name"; printf '%q ' "${cmd[@]}"; printf '\n'
        submitted_id="$name"
    else
        receipt="$("${cmd[@]}")"
        submitted_id="${receipt%%;*}"
        [[ "$submitted_id" =~ ^[0-9]+$ ]] || { echo "Invalid sbatch receipt for $name: $receipt" >&2; exit 1; }
        printf '%s\t%s\n' "$name" "$submitted_id" | tee -a "$run/jobs.tsv"
    fi
}

# The standard masters are complete. CAB-NP retains unavailable ROI values.
MISSING=error RESULTS_ROOT="$run/standard_lmm" submit standard_lmm "${model_opts[@]}" "$lmm" "$standard"
standard_model_id="$submitted_id"
MISSING=error RESULTS_ROOT="$run/standard_spearman" submit standard_spearman "${spearman_opts[@]}" "$spearman" "$standard"
standard_spearman_id="$submitted_id"
MISSING=per-feature RESULTS_ROOT="$run/cabnp_lmm" submit cabnp_lmm "${model_opts[@]}" "$lmm" "$cabnp"
cabnp_model_id="$submitted_id"
MISSING=per-feature RESULTS_ROOT="$run/cabnp_spearman" submit cabnp_spearman "${spearman_opts[@]}" "$spearman" "$cabnp"
cabnp_spearman_id="$submitted_id"

submit standard_report "${report_opts[@]}" \
    --dependency="afterok:$standard_model_id:$standard_spearman_id:$cabnp_model_id:$cabnp_spearman_id" \
    "$report" "$run" standard

# Age enters the model formulas. The age-binned masters give the same
# unadjusted Spearman ranks and have their own model sensitivity report.
MISSING=error RESULTS_ROOT="$run/binned_lmm" submit binned_lmm "${model_opts[@]}" "$lmm" "$binned"
binned_model_id="$submitted_id"
MISSING=per-feature RESULTS_ROOT="$run/binned_cabnp_lmm" submit binned_cabnp_lmm "${model_opts[@]}" "$lmm" "$binned_cabnp"
binned_cabnp_id="$submitted_id"
submit binned_report "${report_opts[@]}" --dependency="afterok:$binned_model_id:$binned_cabnp_id" "$report" "$run" binned
echo "Report destinations: $run/report_standard/index.html and $run/report_binned/index.html"
