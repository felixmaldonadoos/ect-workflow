#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"


### SEX as FIXED effect ###
bash "$SCRIPT_DIR/run_series_mixed_effects_with_aic_submit.sh" \
  age_continuous_sex_fixed --sex-effect fixed

### SEX as RANDOM effect ###
bash "$SCRIPT_DIR/run_series_mixed_effects_with_aic_submit.sh" \
  age_continuous_sex_random --sex-effect random