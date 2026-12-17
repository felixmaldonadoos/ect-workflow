# Correlations from prepared wide masters

Global-field normalization is available through
`--global-field-normalization as-is|raw|normalized`; `as-is` preserves saved
values by default. The batch runner also accepts
`GLOBAL_FIELD_NORMALIZATION=both` to compare original and normalized fields.
See [normalization behavior and references](../../docs/ROI_STATISTICS.md#global-field-normalization-at-analysis-time).

To review saved Spearman and regression runs together, use
[`report.py`](report.py). It generates an offline HTML report and consolidated
CSVs without fitting models or changing source results. See
[the reporting guide](../../docs/ANALYSIS_REPORT.md) for usage and interpretation.

`run_correlations.sh` runs Spearman correlations and outcome-pairing permutation
tests directly from a generated clinical master. It supports Yeo2011, HCP, and
other wide tables without importing atlas code, rebuilding clinical joins, or
opening any source NIfTI/mesh files.

```bash
bash /projects/p32903/Alex2/ect-workflow/cli/postprocessing/run_correlations.sh \
  --master-path /path/to/magnE_mean_clinical_master.csv
```

The default submits one Slurm job, activates `simnibs_env`, and runs both raw
and stimulation-scaled ROI features against `cgi_change`, using 9,999
permutations, seed 42, and batches of 256. Source datasets are pooled within
each configuration by default, for every atlas/master. Add `--local` to run on the current
host or `--dry-run` to print commands without submitting or writing files.

Output goes in a fresh `spearman_<timestamp>/` directory beside the master.
Use `--output-dir /path/to/new/run` to choose another fresh directory. Existing
directories are never overwritten. Dates use America/Chicago.

## Feature selection

Generated masters work without a lookup argument. Automatic selection uses
`<field>_lh.<ROI>` and `<field>_rh.<ROI>` for raw features and
`<field>_scaled_lh.<ROI>` / `<field>_scaled_rh.<ROI>` for scaled features.
Global summaries such as `magnE_mean_brain_mean` are not automatically selected;
the legacy `lh.???` / `rh.???` placeholders are excluded. There is no fixed
ROI count, atlas naming list, or parcel/cortex validation.

```bash
# Analyze one feature family and select the outcome.
bash cli/postprocessing/run_correlations.sh \
  --master-path /path/to/master.csv \
  --field-name magnE_mean --values raw --outcome cgi_change \
  --n-permutations 9999 --seed 42

# Arbitrary columns and observation/configuration keys.
bash cli/postprocessing/run_correlations.sh \
  --master-path /path/to/another_master.csv \
  --outcome response --features network_A network_B \
  --sample-columns participant course --group-columns model condition

# Select arbitrary feature namespaces by repeated prefixes.
bash cli/postprocessing/run_correlations.sh \
  --master-path /path/to/another_master.csv \
  --feature-prefix parcel_ --feature-prefix network_ \
  --sample-columns sample_id
```

`--features` and `--feature-prefix` select exact source columns and produce the
`custom` value family. They override `--values` and disable the automatic
`field_name` row filter. Choose prefixes that select predictors only. Default
automatic selection filters `field_name` to `--field-name` when that column is
present, and requires matching raw/scaled coverage when `--values both` is used.

## Grouping and observation keys

By default, each observed combination of the following **present** columns is
analyzed separately:

```text
atlas, roi_level, normalization_method, normalization_column,
asf, model_type_dir, step, threshold, field_name
```

Supply `--group-columns` for other simulation/configuration keys; an empty
`--group-columns` requests a single group. Present atlas, spatial-level, and
normalization columns always separate groups. Blank normalization columns in
unnormalized masters retain their rows.

Observation keys default to `person_id series_num`, or `sample_id` when those
clinical columns are absent. Use `--sample-columns` for another unique key.
CSV key values retain text identity, including leading zeros. Duplicate sample
keys within a group and inconsistent outcomes across repeated configuration
records are errors. Generated audit names `group_id` and `missing_columns`
cannot serve as sample keys; generated result names cannot serve as group keys.

Datasets are joined by default; `dataset_root` is not a default grouping
dimension. Use `--separate-datasets` to analyze them separately, or
`all_datasets=False` in either Python API. `--all-datasets` explicitly selects
the default pooling behavior. When a generic table has no `dataset_root`,
it is analyzed normally without adding a dataset requirement. Pooling
rejects duplicate observation keys rather than counting overlapping subjects
twice. Source dataset metadata remains in `samples.csv`. Pooling adds no dataset
adjustment or permutation stratification.

## Missing data and inference

The default `--missing error` rejects missing or nonfinite outcomes/features.
With `--missing drop`, one complete-case mask is computed across the outcome
and **all selected features from all requested families** within each
configuration. Raw and scaled comparisons therefore share the same cohort.
Excluded keys and offending columns are recorded in `dropped_samples.csv`.
Invalid numeric strings, fewer than three complete observations, and constant
outcomes/features raise errors with configuration context. All groups are
validated before an output directory is created.

The shared numerical engine uses average ranks for ties, ordinary two-sided
Spearman inference, and unrestricted outcome-pairing permutations within each
configuration. It uses exact enumeration when the requested count reaches
`n!`; otherwise it uses seeded Monte Carlo resampling with the add-one
correction. Permutation p-values use SciPy's two-sided convention, twice the
smaller one-sided tail, capped at one. P-values are unadjusted; every tested
hypothesis is saved. Treatment series are independent samples, including
multiple series from one person. No covariate or repeated-person adjustment
is applied.

`--skip-permutations` computes ordinary Spearman inference only while retaining
rank/sample audits and empty permutation null arrays.

## Optional feature labels

A sibling `roi_labels.csv`, when present, is read automatically. Alternatively,
use `--feature-metadata /path/to/labels.csv`. This generic CSV must have a unique
`x` column containing exact source feature column names; other columns are
optional annotations. For example:

```csv
x,display_name,network
magnE_mean_lh.Cont_PFCl,Left control PFCl,Control
```

Raw annotations are copied to the corresponding scaled columns when needed.
Optional lookup rows can also declare additional automatically selected raw
features beginning with `<field>_`, with their matching scaled columns.
Partial labels do not remove otherwise discoverable convention-named ROIs.
Missing labels remain blank. Annotation fields are saved as
`feature_<column>` in result tables to avoid replacing statistical columns.
The generated Yeo and HCP `roi_labels.csv` files already have this format.
No atlas-specific lookup is required.

## Outputs and reusable APIs

```text
spearman_<timestamp>/
    spearman.csv
    spearman_raw.csv                 # Or scaled/custom, according to selection
    spearman_scaled.csv
    group_summary.csv
    samples.csv
    dropped_samples.csv
    feature_metadata.csv
    audits/group_0001_raw.npz
    audits/group_0001_scaled.npz
    ...
    manifest.json
```

Results include `rho`, `p_value`, `p_permutation`, sample counts, actual/exact
permutation settings, configuration fields, and audit-file/feature indices.
Compressed audit files contain feature order, sample keys, normalized ranks,
and permutation null distributions. Read them with
`numpy.load(path, allow_pickle=False)`. The completion manifest is written last
and records source hashes, feature selection, grouping, inference settings,
and library versions. An interrupted run has no complete manifest.

The Python CLI can be used independently of Slurm:

```bash
python cli/postprocessing/correlations.py --master-path /path/to/master.csv
python cli/postprocessing/correlations.py --help
```

Importable functions are available without shell or atlas dependencies:

```python
from simnibs_parcel_analysis.master_correlations import (
    iter_master_correlations,
    run_master_correlations,
)

directory = run_master_correlations("/path/to/master.csv", n_permutations=9999)

# In-memory tables, with explicit generic keys and predictors.
for group in iter_master_correlations(
    dataframe, outcome="response", features=["feature_A", "feature_B"],
    sample_columns=["participant", "course"], group_columns=["model"],
):
    print(group.results)
```

The launcher accepts `SIMNIBS_PYTHON` or
`CONDA_INIT_SCRIPT` / `SIMNIBS_CONDA_ENV`. Scheduler resources use
`CORRELATIONS_JOB_NAME`, `CORRELATIONS_ACCOUNT`, `CORRELATIONS_PARTITION`,
`CORRELATIONS_CPUS`, `CORRELATIONS_MEM`, and `CORRELATIONS_TIME`; defaults are
`p32903`, `short`, one CPU, 4 GB, and 30 minutes. Analysis is sequential with
one numerical-library thread. Logs default to
`<master parent>/logs/correlations/`, overridden by `CORRELATIONS_LOG_DIR`.

## Export a saved Spearman batch to NIfTI

`spearman_to_nifti.py` validates a saved batch's `input_masters.tsv` and
source-only `masters.tsv`, then uses `analyses.tsv` when present to locate the
expanded result directories. Older batches use `masters.tsv` directly. It
reads completed analysis manifests and `spearman.csv` files and paints each saved
signed `rho` onto the corresponding Yeo label, HCP parcel, or HCP cortex group.
It does not reopen clinical masters or recalculate correlations.

```bash
RUN=/projects/p32903/Alex2/results/analysis/spearman_cgi_change_qoi/spearman_20261208_140516_5580307
EXPORTER=/projects/p32903/Alex2/ect-workflow/cli/postprocessing/spearman_to_nifti.sh

bash "$EXPORTER" --run-dir "$RUN" --dry-run
bash "$EXPORTER" --run-dir "$RUN"
```

The Bash launcher runs locally and accepts `SIMNIBS_PYTHON` or
`CONDA_INIT_SCRIPT` / `SIMNIBS_CONDA_ENV`, defaulting to `simnibs_env`.
Use `SPEARMAN_NIFTI_SCRIPT_DIR` to select another checkout. The Python CLI can
also run directly with an interpreter that provides NumPy, pandas, and nibabel;
the exporter does not import SimNIBS.

Each registry row is exported separately, grouping by
`asf × model_type_dir × step × threshold`. Raw and scaled results go into
distinct files. The filename includes the ROI statistic so mean, trimmed-mean,
and percentile analyses remain separate:

```text
<run>/mri/<atlas>_<roi_statistic>_<asf>_<model>_<step>_<threshold>_<raw|scaled>.nii.gz
<run>/mri/hcp_parcel_mean_asf_5_skin_double_step_0_80_raw.nii.gz
```

Explicit global-field modes add `_raw` or `_normalized` after the ROI
statistic, independently of the final stimulation value family. For example,
`hcp_parcel_mean_normalized_asf_5_skin_double_step_0_80_scaled.nii.gz` contains
saved correlations of globally normalized, stimulation-scaled ROI values.
`as-is` retains the existing filenames. The export manifest records the
analysis mode and saved effective normalization metadata.

The example batch produces 216 volumes: nine atlas/statistic analyses,
12 configurations each, and two value families. Maps are 3D float32, contain
all signed coefficients without significance filtering or smoothing, and use
zero background with display limits `[-1, 1]`. HCP cortex values fill the union
of the saved member parcels in the corresponding hemisphere.

Each atlas retains its native voxel grid and spatial transforms: HCP uses
MNI152NLin2009cAsym, while Yeo uses FSL MNI152. These are distinct templates;
view each output with its corresponding anatomical background. The bundled
HCP atlas and lookup are documented in [`atlases/hcp/mni`](../../atlases/hcp/mni/).

All label mappings and output names are checked before writing. `--dry-run`
writes nothing; `--overwrite` permits replacement of matching exported files.
The completion manifest at `mri/manifest.json` records source tables, atlas
provenance and spatial references, configurations, and output filenames.
