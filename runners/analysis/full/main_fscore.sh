#!/usr/bin/env bash
# Preview: bash runners/analysis/full/main_fscore.sh --dry-run
# Submit:  bash runners/analysis/full/main_fscore.sh
set -euo pipefail

case "${1:-}" in
    --help|-h)
        cat <<EOF
Usage: bash $0 [--dry-run]
Submit three nested partial-F experiments and one dependent report/archive.
The efield experiment also tests the E:ef_sf interaction using the same full fit.
--dry-run validates the four registries and prints all formulas and submissions;
it creates no files and submits no jobs.
GLOBAL_FIELD_NORMALIZATION: both (default), raw, or normalized.
Override FSCORE_RESULTS_ROOT, PARTITION, MODEL_TIME, MODEL_MEM, MODEL_NTASKS,
REPORT_TIME or REPORT_MEM to choose output and Slurm resources.
EOF
        exit 0 ;;
    --dry-run|'') ;;
    *) echo "Usage: bash $0 [--dry-run]" >&2; exit 2 ;;
esac
(( $# <= 1 )) || { echo 'Expected at most --dry-run.' >&2; exit 2; }
preview=false
[[ ${1:-} != --dry-run ]] || preview=true

full_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
export ECT_WORKFLOW_ROOT="${ECT_WORKFLOW_ROOT:-$(cd -- "$full_dir/../../.." && pwd -P)}"
masters=/projects/p32903/Alex2/results/clinical_masters
standard="${STANDARD_MASTERS_TSV:-$masters/masters_20261208_122057_5572368/masters.tsv}"
binned="${BINNED_MASTERS_TSV:-$masters/masters_20261208_122057_5572368_bin_age/masters.tsv}"
cabnp="${CABNP_MASTERS_TSV:-$masters/cabnp_volume/cabnp_global_field_20261216/masters.tsv}"
binned_cabnp="${BINNED_CABNP_MASTERS_TSV:-$masters/cabnp_volume/cabnp_global_field_20261216_bin_age/clinical/masters.tsv}"
results_root="$(realpath -m -- "${FSCORE_RESULTS_ROOT:-/projects/p32903/Alex2/results/analysis/fscore}")"
lmm="$ECT_WORKFLOW_ROOT/runners/analysis/lmm_cgi_change_qoi/run_lmm.sh"
report="$full_dir/fscore_run_report.sh"

export GLOBAL_FIELD_NORMALIZATION="${GLOBAL_FIELD_NORMALIZATION:-both}"
case "$GLOBAL_FIELD_NORMALIZATION" in raw|normalized|both) ;; *) echo 'GLOBAL_FIELD_NORMALIZATION must be raw, normalized, or both for F-score experiments.' >&2; exit 2 ;; esac
export SEX_EFFECT=fixed LINK_FUNCTIONS=identity FIELD_NAME=magnE_mean OUTCOME=cgi_change
export MODEL_COMPARISON=partial_f
unset FORMULA NULL_FORMULA RANDOM_FORMULA RANDOM_NULL_FORMULA
export FIXED_FORMULA='cgi_change ~ cgi_start + age + C(sex) + C(electrode_placement) + E * ef_sf'
interaction_null='cgi_change ~ cgi_start + age + C(sex) + C(electrode_placement) + E + ef_sf'
blocks=(efield dosage electrode_placement)
declare -A nulls=(
    [efield]='cgi_change ~ cgi_start + age + C(sex) + C(electrode_placement) + ef_sf'
    [dosage]='cgi_change ~ cgi_start + age + C(sex) + C(electrode_placement) + E'
    [electrode_placement]='cgi_change ~ cgi_start + age + C(sex) + E + ef_sf + E:ef_sf'
)

for script in "$lmm" "$report"; do
    [[ -r "$script" ]] || { echo "Missing runner: $script" >&2; exit 1; }
done
standard="$(realpath -- "$standard")"
binned="$(realpath -- "$binned")"
cabnp="$(realpath -- "$cabnp")"
binned_cabnp="$(realpath -- "$binned_cabnp")"
python3 -B - "$ECT_WORKFLOW_ROOT/cli" "$GLOBAL_FIELD_NORMALIZATION" "$standard" "$cabnp" "$binned" "$binned_cabnp" <<'PY'
import csv
import sys
sys.path.insert(0, sys.argv[1])
from _master_registry import load_master_registry

mode = sys.argv[2]
names_by_view = {"standard": set(), "binned": set()}
for view, path in zip(("standard", "standard", "binned", "binned"), sys.argv[3:]):
    records = load_master_registry(path)
    names = {row["analysis"] for row in records}
    overlap = names_by_view[view] & names
    if overlap:
        sys.exit(f"Duplicate analysis names in the {view} registries: {sorted(overlap)}")
    names_by_view[view].update(names)
    if mode in ("both", "normalized"):
        for row in records:
            with open(row["master_path"], newline="", encoding="utf-8-sig") as stream:
                if "magnE_mean_brain_mean" not in next(csv.reader(stream)):
                    sys.exit(f"Missing magnE_mean_brain_mean: {row['master_path']}")
    print(f"{len(records)} atlas/statistic masters: {path}")
PY

printf 'Three experiments, four contrasts; fixed sex, Gaussian identity; global field: %s\n' "$GLOBAL_FIELD_NORMALIZATION"
printf 'Shared full: %s\n' "$FIXED_FORMULA"
for block in "${blocks[@]}"; do
    printf '%s null: %s\n' "$block" "${nulls[$block]}"
done
printf 'interaction null (efield only): %s\n' "$interaction_null"

if "$preview"; then
    run="$results_root/<new-run>"
else
    command -v sbatch >/dev/null || { echo 'Slurm sbatch is required to submit.' >&2; exit 1; }
    mkdir -p -- "$results_root"
    run="$(mktemp -d -- "$results_root/run_$(TZ=America/Chicago date +%Y%m%d_%H%M%S)_XXXXXX")"
    mkdir -- "$run/logs"
    printf 'job\tjob_id\n' > "$run/jobs.tsv"
    printf 'block\tage_view\tmaster_family\tresults_root\tjob_id\n' > "$run/experiments.tsv"
fi
echo "Run directory: $run"
partition="${PARTITION:-normal}"
model_opts=(--time="${MODEL_TIME:-02:00:00}")
[[ -z "${MODEL_MEM:-}" ]] || model_opts+=(--mem="$MODEL_MEM")
[[ -z "${MODEL_NTASKS:-}" ]] || model_opts+=(--ntasks="$MODEL_NTASKS")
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

model_ids=()
for block in "${blocks[@]}"; do
    export COMPARISON_BLOCK="$block" FIXED_NULL_FORMULA="${nulls[$block]}"
    unset INTERACTION_NULL_FORMULA
    [[ "$block" != efield ]] || export INTERACTION_NULL_FORMULA="$interaction_null"
    for age_view in standard binned; do
        export COMPARISON_AGE_VIEW="$age_view"
        for master_family in standard cabnp; do
            if [[ "$age_view" == standard && "$master_family" == standard ]]; then
                registry="$standard"; parent=standard_lmm; missing=error
            elif [[ "$age_view" == standard ]]; then
                registry="$cabnp"; parent=cabnp_lmm; missing=per-feature
            elif [[ "$master_family" == standard ]]; then
                registry="$binned"; parent=binned_lmm; missing=error
            else
                registry="$binned_cabnp"; parent=binned_cabnp_lmm; missing=per-feature
            fi
            destination="$run/$block/$parent"
            name="fscore_${block}_${age_view}_${master_family}"
            printf 'Batch: block=%s age_view=%s master_family=%s RESULTS_ROOT=%s MISSING=%s\n' \
                "$block" "$age_view" "$master_family" "$destination" "$missing"
            MISSING="$missing" RESULTS_ROOT="$destination" submit "$name" "${model_opts[@]}" "$lmm" "$registry"
            model_ids+=("$submitted_id")
            if ! "$preview"; then
                printf '%s\t%s\t%s\t%s\t%s\n' "$block" "$age_view" "$master_family" "$destination" "$submitted_id" >> "$run/experiments.tsv"
            fi
        done
    done
done
dependency=afterok
for job_id in "${model_ids[@]}"; do dependency+=":$job_id"; done
submit fscore_report "${report_opts[@]}" --dependency="$dependency" "$report" "$run"
echo "Report: $run/report_fscore/index.html"
echo "Archive: $run/report_fscore.tar.gz"
