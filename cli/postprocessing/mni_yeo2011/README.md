# MNI Yeo2011 wide clinical master

Build a master with one row per treatment series and simulation configuration,
and one column per Yeo2011 split-component ROI. This uses MNI NIfTI fields and
the bundled 7-network split-component atlas. It can feed the existing HCP
correlation and independent-course model scripts.

```bash
bash /projects/p32903/Alex2/ect-workflow/cli/postprocessing/mni_yeo2011/make_clinical_master.sh --dry-run
bash /projects/p32903/Alex2/ect-workflow/cli/postprocessing/mni_yeo2011/make_clinical_master.sh
```

The default command submits one Slurm job, activates `simnibs_env`, extracts
regional means, joins the clinical workbook, and stops after writing the master.
Optional `ROI_METHODS="mean trimmean percentile"` builds separate summary
masters using `TRIM_PERCENT=5` and `PERCENTILE=95` by default. See
[ROI summary methods](../../../docs/ROI_STATISTICS.md) for the calculations
and nested output layout. Mean remains the default.
Use `--local` to run on the current host. `--dry-run` prints commands without
creating output or submitting jobs. Each run reserves a fresh dated directory;
existing masters are never overwritten.

The defaults use `ect-results-tools/query_result_7.csv`, the December 2, 2026
workbook in `datasets/STU00225089/.clincal_notes/`, and the bundled
`resources/config/subject_scan_map.json`. Only query rows with
`step_result=mni_volumes` and the exact filename
`tdcs_uq_gpc_MNI_<field_name>.nii.gz` are extracted. Every matching ASF, dataset,
model, step, and threshold is retained by default; no subjects are excluded.

| Environment variable | Purpose |
| --- | --- |
| `YEO_QUERY_PATH` | Simulation query CSV |
| `YEO_CLINICAL_PATH` | Clinical workbook with `Sheet1` and `stimulus` sheets |
| `YEO_SUBJECT_SCAN_MAP` | Modeled scan selection JSON; empty disables it |
| `YEO_ATLAS_PATH`, `YEO_LUT_PATH` | Categorical MNI atlas and Yeo label lookup |
| `YEO_FIELD_NAME` | NIfTI field tag; default `magnE_mean` |
| `YEO_RESULTS_ROOT` | Output root; falls back to `RESULTS_DIR`, then `/projects/p32903/Alex2/results` |
| `YEO_STEPS` | Optional space-separated steps, such as `step_0 step_9` |
| `YEO_EXCLUDE_SUBJECTS` | Optional space-separated modeled scan IDs or participant IDs |
| `YEO_NORMALIZATION_COLUMN` | Optional joined non-ROI divisor, such as `magnE_mean_brain_mean` |
| `YEO_MASTER_LOG_DIR` | Slurm logs; default `logs/make_clinical_master/` beside the launcher |

To select the steps and exclusion used by the existing configured Yeo analysis:

```bash
YEO_STEPS='step_0 step_9' \
YEO_EXCLUDE_SUBJECTS='subj-cat-010-001' \
  bash cli/postprocessing/mni_yeo2011/make_clinical_master.sh
```

`SIMNIBS_PYTHON` selects an explicit interpreter. Otherwise use
`CONDA_INIT_SCRIPT` and `SIMNIBS_CONDA_ENV`, or `YEO_CONDA_SH` and `YEO_CONDA_ENV`.
Slurm defaults are account `p32903`, partition `short`, one CPU, 4 GB, and 30
minutes. Override with `YEO_CPUS` and
`YEO_MASTER_JOB_NAME/ACCOUNT/PARTITION/MEM/TIME`.
Extraction is sequential; numerical libraries use one thread.

## Master contents and output

```text
<results_root>/mni_yeo2011/yeo2011_<YYYYMMDD_HHMMSS>/
    magnE_mean_all.csv
    magnE_mean_clinical_master.csv
    roi_labels.csv
    region_labels.csv
    match_summary.csv
    unassigned_clinical_series.csv
    manifest.json
    configurations/configuration_0001.csv
    ...
```

Dates use America/Chicago. The master preserves HCP configuration columns
(`asf`, `dataset_root`, `model_type_dir`, `step`, `threshold`, `field_name`),
clinical outcomes and demographics, session-2 stimulation settings, `ef_sf`,
modeled scan IDs, paths, and matching diagnostics. `atlas=mni_yeo2011` records
the atlas; `roi_level=parcel` denotes its component ROIs for the shared analysis
interface. Missing session 2 or missing simulations retain clinical rows with
missing feature values, as in HCP preparation. Each dataset's eligible cohort
comes from participant membership across its available query configurations.

For a label such as `7Networks_LH_Cont_PFCl`, the feature columns are:

- `magnE_mean_lh.Cont_PFCl`: regional field mean, optionally divided by the chosen normalization column.
- `magnE_mean_scaled_lh.Cont_PFCl`: that value multiplied by `ef_sf`.

The full network/component code is preserved to avoid collisions between
networks. The master has both raw and scaled feature families. Features use
nearest-neighbor atlas alignment and only nonzero GM/WM field voxels inside
each ROI. A region without sampled support has a missing mean. Input fields
must already be restricted to GM and WM with zero background, as in the
existing MNI Yeo workflow.

`magnE_mean_brain_mean` is the arithmetic mean over **all nonzero input field
voxels**, including those outside the cortical atlas. It is saved even when
normalization is disabled. Unlike the HCP surface mean, this is a volume mean.
Normalization divides ROI values before stimulation scaling and retains the
source brain mean and divisor. Nonfinite inputs, empty whole-volume support,
ambiguous mappings, and invalid normalization divisors fail the run.

## Reuse the statistical scripts

Supply the printed master path to the generic correlation runner. It reads
`roi_labels.csv` beside the master automatically and runs permutation tests by
default. See the [generic correlation documentation](../README.md) for feature
selection, missing data, and grouping options.

```bash
bash cli/postprocessing/run_correlations.sh \
  --master-path /path/to/run/magnE_mean_clinical_master.csv \
  --output-dir /path/to/new/correlations

bash cli/hcp/submit_lmm.sh yeo2011_models \
  --master-path /path/to/run/magnE_mean_clinical_master.csv
```

The statistics scripts retain their existing requirements for complete
covariates and feature values. Inspect `match_summary.csv` for unmatched series.
Dataset pooling remains an explicit analysis option.

The Python entrypoint also accepts `--output-dir` for an explicit fresh run
directory, `--steps`, repeatable `--exclude-subject`, and the corresponding
input path arguments. Run `python cli/postprocessing/mni_yeo2011/prep_clinical_table.py --help`
for all options.
