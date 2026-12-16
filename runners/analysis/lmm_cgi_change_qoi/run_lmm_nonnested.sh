#!/usr/bin/env bash
# Submit with: bash runners/analysis/lmm_cgi_change_qoi/run_lmm_nonnested.sh
set -euo pipefail

REPO_ROOT=/projects/p32903/Alex2/ect-workflow
MASTERS_TSV=/projects/p32903/Alex2/results/clinical_masters/masters_20261208_122057_5572368/masters.tsv

unset FORMULA NULL_FORMULA
export SEX_EFFECT=both
export LINK_FUNCTIONS="identity log"
export MODEL_COMPARISON=auto

export FIXED_FORMULA='cgi_change ~ cgi_start + ef_sf + E + E:ef_sf + age + C(sex)'
export FIXED_NULL_FORMULA='cgi_change ~ cgi_start + electrode_placement + age + C(sex)'
export RANDOM_FORMULA='cgi_change ~ cgi_start + ef_sf + E + E:ef_sf + age'
export RANDOM_NULL_FORMULA='cgi_change ~ cgi_start + electrode_placement + age'

sbatch --export=ALL --job-name=lmm_nonnested \
    "$REPO_ROOT/runners/analysis/lmm_cgi_change_qoi/run_lmm.sh" "$MASTERS_TSV"
