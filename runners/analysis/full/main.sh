#!/usr/bin/env bash
set -euo pipefail

# Run with: bash /projects/p32903/Alex2/ect-workflow/runners/analysis/full/main.sh
REPO_ROOT=/projects/p32903/Alex2/ect-workflow
MASTERS_TSV=/projects/p32903/Alex2/results/clinical_masters/masters_20261208_122057_5572368/masters.tsv

unset FORMULA NULL_FORMULA
export SEX_EFFECT="fixed"
export LINK_FUNCTIONS="identity log"

export FIXED_FORMULA='cgi_change ~ cgi_start + ef_sf + E + E:ef_sf + age + C(sex)'
export FIXED_NULL_FORMULA='cgi_change ~ cgi_start + electrode_placement + age + C(sex)'

export RANDOM_FORMULA='cgi_change ~ cgi_start + ef_sf + E + E:ef_sf + age'
export RANDOM_NULL_FORMULA='cgi_change ~ cgi_start + electrode_placement + age'

# Only pass formula overrides for the selected sex treatment.
if [[ "$SEX_EFFECT" == fixed ]]; then
    unset RANDOM_FORMULA RANDOM_NULL_FORMULA
elif [[ "$SEX_EFFECT" == random ]]; then
    unset FIXED_FORMULA FIXED_NULL_FORMULA
fi

LMM_RUNNER_SCRIPT="$REPO_ROOT/runners/analysis/lmm_cgi_change_qoi/run_lmm.sh"
# sbatch --export=ALL "$LMM_RUNNER_SCRIPT" "$MASTERS_TSV"

MASTERS_TSV=/projects/p32903/Alex2/results/clinical_masters/masters_20261208_122057_5572368_bin_age/masters.tsv
# sbatch --export=ALL --job-name "ba_lmm_cgi_change_qoi" "$LMM_RUNNER_SCRIPT" "$MASTERS_TSV"


## RUN LMM and Correlation analyis with CAB-NP atlases
capnp_run_lmm(){
    # CAB-NP: mean, trimmean_5, and percentile_95; reuse the LMM settings above.
    # Keep missing measurements as NaN and use available observations per ROI.
    CABNP_MASTERS_TSV=/projects/p32903/Alex2/results/clinical_masters/cabnp_volume/cabnp_20261215_142736_031484665_7064615/clinical_nan/masters.tsv
    MISSING=per-feature sbatch --export=ALL --job-name "cabnp_lmm_cgi_change_qoi" "$LMM_RUNNER_SCRIPT" "$CABNP_MASTERS_TSV"
    MISSING=per-feature sbatch --export=ALL --time=01:00:00 --job-name "cabnp_spearman_cgi_change_qoi" "$REPO_ROOT/runners/analysis/spearman_cgi_change_qoi/run_correlations.sh" "$CABNP_MASTERS_TSV"
}

capnp_run_lmm
