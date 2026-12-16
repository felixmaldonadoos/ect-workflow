#!/bin/bash

LMM_RUN=/projects/p32903/Alex2/results/analysis/lmm_cgi_change_qoi/lmm_20261211_093752_6320772
SPEARMAN_RUN=/projects/p32903/Alex2/results/analysis/spearman_cgi_change_qoi/spearman_20261208_140516_5580307
REPORT_SCRIPT=/projects/p32903/Alex2/ect-workflow/cli/postprocessing/report.py
OUTPUT_DIR=/projects/p32903/Alex2/results/analysis/reports/today/standard

python3 -B "${REPORT_SCRIPT}" \
  --lmm-run "${LMM_RUN}" \
  --spearman-run "${SPEARMAN_RUN}" \
  --output-dir "${OUTPUT_DIR}"

### binned age
LMM_RUN=/projects/p32903/Alex2/results/analysis/lmm_cgi_change_qoi/lmm_20261211_093752_6320773
OUTPUT_DIR=/projects/p32903/Alex2/results/analysis/reports/today/binned_age

python3 -B "${REPORT_SCRIPT}" \
  --lmm-run "${LMM_RUN}" \
  --spearman-run "${SPEARMAN_RUN}" \
  --output-dir "${OUTPUT_DIR}"

tar -cvf report_today.tar.gz /projects/p32903/Alex2/results/analysis/reports/today