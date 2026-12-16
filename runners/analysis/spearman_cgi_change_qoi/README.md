# Spearman analyses from a shared master registry

Supply the generated `masters.tsv` to run every listed master in one job:

```bash
MASTERS_TSV=/projects/p32903/Alex2/results/clinical_masters/masters_20261208_122057_5572368/masters.tsv
sbatch /projects/p32903/Alex2/ect-workflow/runners/analysis/spearman_cgi_change_qoi/run_correlations.sh "$MASTERS_TSV"
```

To run LMM on exactly the same list:

```bash
sbatch /projects/p32903/Alex2/ect-workflow/runners/analysis/lmm_cgi_change_qoi/run_lmm.sh "$MASTERS_TSV"
```

Alternatively, export `MASTERS_TSV` and omit the positional argument from
both submissions. An explicit argument takes precedence. A registry is
required; neither runner has a hard-coded fallback master list.

The TSV must have `atlas`, `roi_statistic`, and `master_path` columns. All
entries are checked before output creation, including file existence,
duplicate inputs/names, and agreement between the registered statistic and
the CSV's `roi_statistic`. Legacy CSVs without that column are treated as
`mean`. Relative paths resolve against the registry's directory. Labels must
be safe filename components.

Every row is processed in TSV order and gets its own directory named
`<atlas>_<roi_statistic>`, such as `mni_yeo2011_trimmean_5`. This allows all
nine mean/trimmed-mean/percentile masters to be analyzed without changing
either script's source.

Results default to:

```text
/projects/p32903/Alex2/results/analysis/spearman_cgi_change_qoi/
    spearman_<timestamp>_<job_id>/
        input_masters.tsv
        masters.tsv
        mni_yeo2011_mean/
        hcp_parcel_mean/
        ...
        hcp_cortex_percentile_95/
```

`input_masters.tsv` is a copy of the supplied registry; `masters.tsv` records
the validated analysis names and absolute paths actually used. Each master
also retains the generic correlation runner's source hash and numerical audits.

Shared analysis settings remain at the top of `run_correlations.sh`, including
`RESULTS_ROOT`, `FIELD_NAME`, `OUTCOME`, `VALUES`, `N_PERMUTATIONS`, `SEED`,
`BATCH_SIZE`, and `MISSING`. Datasets are pooled and both raw/scaled features
are analyzed by default. Resource directives and submission-directory log
locations retain the script's configured behavior.

## Missing ROI measurements

Use `MISSING=per-feature` for masters that retain unavailable ROI measurements
as `NaN`, including CAB-NP volume masters:

```bash
MISSING=per-feature sbatch --export=ALL \
  runners/analysis/spearman_cgi_change_qoi/run_correlations.sh "$MASTERS_TSV"
```

Each ROI uses observations with a measured predictor and outcome. A missing
measurement in one ROI does not remove observations from other ROIs. Results
retain every selected ROI, with sample counts and explicit statuses/reasons;
unavailable correlations have `NaN` statistics. Permutation and sample audits
record the observations actually used for each result. No values are imputed.

`MISSING=error` remains the default. The existing `MISSING=drop` mode removes
incomplete observations jointly across all selected ROIs, so it is unsuitable
when any selected ROI is entirely missing.

## Export saved coefficients for visualization

Convert every atlas/statistic row in a completed batch to NIfTI:

```bash
RUN=/projects/p32903/Alex2/results/analysis/spearman_cgi_change_qoi/spearman_20261208_140516_5580307
EXPORTER=/projects/p32903/Alex2/ect-workflow/cli/postprocessing/spearman_to_nifti.sh

bash "$EXPORTER" --run-dir "$RUN" --dry-run
bash "$EXPORTER" --run-dir "$RUN"
```

The exporter reads saved results without requiring the original clinical
masters. It writes 216 NIfTIs for this batch under `$RUN/mri`, separating
atlas, ROI statistic, `asf`, model, step, threshold, and raw/scaled values.
For example:

```text
mri/hcp_parcel_mean_asf_5_skin_double_step_0_80_raw.nii.gz
```

Every label receives its saved signed `rho`, including nonsignificant values.
HCP cortex coefficients fill their saved member parcel unions. HCP outputs
retain the HCP MNI152NLin2009cAsym grid; Yeo outputs retain FSL MNI152 geometry.
Use the corresponding viewing background for each atlas. Add `--overwrite`
to replace matching exports. See the
[postprocessing guide](../../../cli/postprocessing/README.md#export-a-saved-spearman-batch-to-nifti)
for output conventions, environment settings, and provenance details.
