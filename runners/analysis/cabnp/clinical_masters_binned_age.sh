#!/usr/bin/env bash
# Generate the three CAB-NP masters using the HCP/Yeo decade-binned age convention.
set -euo pipefail

if (( $# != 0 )); then
    echo "Usage: bash $0" >&2
    exit 2
fi

repo=/projects/p32903/Alex2/ect-workflow
base=/projects/p32903/Alex2/results/clinical_masters/cabnp_volume
source_inputs="$base/cabnp_20261215_122402_571859124_local/inputs"
extraction="$base/cabnp_20261215_142736_031484665_7064615/extraction"
out="${CABNP_OUTPUT_DIR:-$base/cabnp_global_field_20261216_bin_age}"
py="${SIMNIBS_PYTHON:-$HOME/software/miniconda3/envs/simnibs_env/bin/python}"

# Reserve a fresh destination before writing the binned clinical input.
mkdir -- "$out"
mkdir -- "$out/inputs"

"$py" -B - "$source_inputs/clinical_master.csv" "$out/inputs/clinical_master.csv" <<'PY'
import csv
import sys

with open(sys.argv[1], newline="") as src, open(sys.argv[2], "x", newline="") as dst:
    reader = csv.DictReader(src)
    writer = csv.DictWriter(dst, fieldnames=reader.fieldnames)
    writer.writeheader()
    for row in reader:
        # Round the analysis age to the nearest decade, with ties rounded up.
        row["age"] = ((int(row["age"]) + 5) // 10) * 10
        writer.writerow(row)
PY

cp -- "$source_inputs"/{match_summary,unassigned_clinical_series,simulation_summary}.csv \
    "$out/inputs/"

"$py" -B "$repo/cli/postprocessing/cabnp/prep_clinical_table.py" \
    --clinical-master "$out/inputs/clinical_master.csv" \
    --qoi-path "$extraction/magnE_mean_all.csv" \
    --roi-methods mean trimmean percentile \
    --trim-percent 5 --percentile 95 \
    --output-dir "$out/clinical"

cat -- "$out/clinical/masters.tsv"
