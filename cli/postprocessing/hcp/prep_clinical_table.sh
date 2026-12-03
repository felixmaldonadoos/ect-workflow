#!/bin/bash

QOI_PATH=/projects/p32903/Alex2/results/hpc/hpc_20261202/magnE_mean_all.csv
SCRIPT=prep_clinical_table.py
CLINICAL_PATH=/projects/p32903/Alex2/datasets/STU00225089/.clincal_notes/cgi_batch_latest_20261202_2253.xlsx
FIELD_NAME=magnE_mean
SUBJECT_SCAN_MAP=/projects/p32903/Alex2/ect-workflow/resources/config/subject_scan_map.json
python3 $SCRIPT \
  --qoi-path $QOI_PATH \
  --clinical-path $CLINICAL_PATH  \
  --field-name $FIELD_NAME \
  --subject-scan-map $SUBJECT_SCAN_MAP