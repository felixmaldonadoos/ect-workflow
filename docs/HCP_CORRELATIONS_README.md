# HCP parcel and cortex correlations

`cli/hcp/correlations.py` tests regional field values against a clinical outcome
using a prepared HCP clinical master. It runs ordinary two-sided Spearman and
outcome-pairing permutation inference for each selected feature. The numerical
engine in `src/simnibs_parcel_analysis/correlations.py` is also used by the Yeo2011
adapters; atlas-specific grouping, feature selection, and annotations stay in
their respective adapters.
The HCP adapter's `all_datasets` option chooses the source rows and observation
groups before it calls that engine. The numerical engine has no dataset or
pooling option, and the Yeo adapters keep their existing behavior.

## Extract and prepare each ROI level

The extraction entrypoints are `cli/postprocessing/hcp/extract_roi_values.py`,
`extract_roi_values.slurm`, and `submit_extract_roi_values.sh`. Extraction defaults
to `--roi-level both` (`HCP_ROI_LEVEL=both` in the submitter). A new run under
`results_root/hcp/hcp_YYYYMMDD` contains both `<field_name>_all.csv` for parcels
and `<field_name>_cortex_all.csv` for cortex groups. `--roi-level parcel` or
`--roi-level cortex` selects a single output level.

```bash
bash /projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/submit_extract_roi_values.sh

python /projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/prep_clinical_table.py \
  --qoi-path /path/to/magnE_mean_cortex_all.csv \
  --clinical-path /path/to/clinical.xlsx \
  --field-name magnE_mean

python /projects/p32903/Alex2/ect-workflow/cli/hcp/correlations.py \
  --master-path /path/to/magnE_mean_cortex_clinical_master.csv \
  --all-datasets --skip-permutations
```

Clinical preparation writes
`<field_name>_cortex_clinical_master.csv` for cortex inputs and retains the
existing `<field_name>_clinical_master.csv` name for parcels. Each input file
contains one constant `roi_level`: `parcel` or `cortex`. Preparation and
correlations infer that level from the input; older files without it are
treated as parcels. Mixed levels or feature identifiers inconsistent with the
declared level raise errors.

Cortex means are calculated directly from the union of member surface nodes
using their triangle-derived area weights. They are not averages of parcel
means. The current region list defines 22 `Cortex_ID` groups per hemisphere,
giving 44 separate left/right features. For example, `lh.cortex_1` becomes
`magnE_mean_lh.cortex_1` and `magnE_mean_scaled_lh.cortex_1` after preparation.
Unscaled values are optionally normalized and then scaled during clinical
preparation with each series' recorded `ef_sf`; the correlation command uses
the saved values directly.

## Run

For the prepared study master, run the local launcher from any directory:

```bash
bash /projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/correlations.slurm
```

For an initial run with ordinary Spearman statistics only:

```bash
bash /projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/correlations.slurm --skip-permutations
```

This skips all resampling and RNG use while retaining `rho` and ordinary
`p_value`. Permutation p-values stay blank, `permutation_enabled` is false,
and the actual resample count is zero. Small audit sidecars still retain ranked
inputs and sample provenance; their null arrays have shape `(f, 0)`.
The manifest records `settings.skip_permutations`. The same flag is available
on the Python command, or set `HCP_SKIP_PERMUTATIONS=true` in the environment.

To pool the source datasets while initially skipping permutations:

```bash
bash /projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/correlations.slurm \
  --all-datasets --skip-permutations
```

`--all-datasets` produces pooled results only. The Python entrypoint defaults
to separate datasets when the flag is omitted. The study Bash launcher defaults
to `HCP_ALL_DATASETS=true`; use `HCP_ALL_DATASETS=false bash correlations.slurm`
for separate datasets through that launcher. Pooling changes the sample grouping;
`--skip-permutations` independently selects whether to compute permutation inference.

The study settings are at the top of `correlations.slurm`. Environment overrides
use `HCP_MASTER_PATH`, `HCP_FIELD_NAME`, `HCP_OUTCOME`, `HCP_VALUES`,
`HCP_ALL_DATASETS` (`true` or `false`), `HCP_N_PERMUTATIONS`,
`HCP_SKIP_PERMUTATIONS` (`true` or `false`), `HCP_SEED`,
`HCP_BATCH_SIZE`, optional `HCP_OUTPUT_DIR`, and optional `HCP_REGION_LABELS_PATH`.
The launcher activates `simnibs_env`, following the existing HCP launchers.
`SIMNIBS_PYTHON` selects an interpreter directly; `CONDA_INIT_SCRIPT` and
`SIMNIBS_CONDA_ENV` override Conda setup. Additional CLI options can override the
study settings, for example `bash correlations.slurm --values raw`. Invoking it
with Bash runs locally; the `#SBATCH` lines are comments in that case.

The source directory defaults to
`/projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp`. Set `HCP_SCRIPT_DIR`
to override that location when using another checkout. This explicit directory
also lets the Slurm copy of the script find the original Python entrypoint.

To submit one Slurm job instead, create the log directory before submission:

```bash
mkdir -p /projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/logs
sbatch \
  --output=/projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/logs/hcp_spearman_%j.out \
  --error=/projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/logs/hcp_spearman_%j.err \
  /projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/correlations.slurm --skip-permutations
```

The batch directives set a fixed working directory; relative log paths resolve
beneath it. Resources and log filenames remain configured in `correlations.slurm`;
their parent directories must exist before submission. Changing `HCP_SCRIPT_DIR`
does not change those directives.
The example overrides the script's log filenames with files directly under
the log directory created above.
The single job analyzes all observed configurations and selected value families.

From the repository root, with the analysis environment active:

```bash
python cli/hcp/correlations.py \
  --master-path /path/to/magnE_mean_clinical_master.csv
```

The command defaults to `--field-name magnE_mean`, `--outcome cgi_change`,
`--values both`, `--n-permutations 9999`, `--seed 42`, and `--batch-size 256`.
Datasets are analyzed separately by default. For pooled ordinary Spearman
results through the Python entrypoint:

```bash
python cli/hcp/correlations.py \
  --master-path /path/to/magnE_mean_clinical_master.csv \
  --all-datasets --skip-permutations
```

To select one value family or another supplied field:

```bash
python cli/hcp/correlations.py \
  --master-path /path/to/magnJ_clinical_master.csv \
  --field-name magnJ --values scaled \
  --output-dir /path/to/new_correlation_run
```

`--output-dir` must name a new directory. When omitted, the command creates a
unique dated directory beside the input master. Existing runs and the master
are never overwritten. Invalid input or settings cause the command to fail;
rows and features are not silently dropped. A completed run has a
`manifest.json` written after its results and audit files.

## Observations and features

By default, the HCP adapter filters to one observed combination of `asf`,
`dataset_root`, `model_type_dir`, `step`, `threshold`, and `field_name` before constructing any
predictor or outcome table. Every `(person_id, series_num)` must be unique in
that configuration, and its outcome must agree across repeated configuration
records. Samples are aligned and ordered by these keys. Different treatment
series that share the same mesh remain separate observations.

With explicit `--all-datasets`, only the `dataset_root` grouping dimension is
removed. Each analysis still uses exactly one observed `asf`, `model_type_dir`,
`step`, `threshold`, and `field_name` combination, and raw/scaled families stay
separate. Every source dataset observed for the selected field must contribute
to every such configuration; an absent dataset causes an error before any
output is created. A `(person_id, series_num)` appearing in more than one
source dataset anywhere among the selected-field rows is also rejected before
output. The same person may contribute different series from different datasets.
Series are never globally deduplicated, averaged, or reassigned to another
dataset. The prepared master and unassigned-series report remain unchanged.

Before computing correlations, the run reports its dataset mode, grouping
dimensions, and contributor counts. Result rows use `dataset_mode="separate"`
with the original `dataset_root`, or `dataset_mode="pooled"` with
`dataset_root="all_datasets"`. The actual source datasets and their contributor
counts are recorded in `source_dataset_roots` and `source_dataset_counts` as
JSON columns in the result CSVs, and as structured fields in the manifest and
audit metadata. Ordered sample metadata retains each sample's original dataset.

Raw features such as `magnE_mean_lh.V1` and scaled features such as
`magnE_mean_scaled_lh.V1` are analyzed separately. Scaled values are used as
recorded; the stimulation factor is not applied again. Preparation can divide
ROI features by a named numeric column with
`--normalization-column magnE_mean_brain_mean`. In that case the existing raw
columns contain `E_roi / divisor`, and scaled columns contain that quotient
times `ef_sf`; correlation does not divide them again. The extracted `brain_mean`
is an area-weighted mean across all cortical surface nodes, including unknown
and unassigned nodes, saved as `magnE_mean_brain_mean` in the clinical master.
It differs from Yeo's GM/WM volume mean and is not automatically selected as a
correlation feature. Older extraction tables without `brain_mean` must be
re-extracted before clinical preparation. The chosen divisor uses the final
joined column name (including clinical `_cgi`/`_stim` suffixes when present).
Preparation records `normalization_method=none|divide` and
`normalization_column` in its tables and match summary; these columns and the
brain mean remain in correlation sample audit metadata. Only the explicit `lh.???` and
`rh.???` parcels are excluded. Original field and parcel names are preserved,
hemispheres are annotated, and no HCP network assignments are inferred.
Cortex inputs use the same raw/scaled separation with `cortex_N` identifiers.
Each run contains one ROI level, recorded in result CSVs, manifests, audit
metadata, and ordered per-feature atlas metadata. The shared numerical engine
has no atlas-level option and is unchanged.

Each test requires at least three observations and complete, real, finite,
nonconstant predictors and outcomes. Treatment series are treated as
independent observations. Results report `n_series` and `n_people`; dependence
between series from one person remains unadjusted. There is no covariate
adjustment or multiple-testing correction.

For the master described in [the handoff](HCP_SPEARMAN_HANDOFF.md), each
configuration has 16 or 19 series. Its 24 configurations and 360 labeled parcels
give 8,640 hypotheses per value family, or 17,280 with `--values both`. Ordinary
and permutation p-values describe the same hypotheses. With `--all-datasets`,
the same master gives 12 pooled configurations, each with 35 series from 26
people, and 4,320 hypotheses per value family, or 8,640 with `--values both`.
With the same cohort/configuration layout and 44 cortex features, separate
datasets give 1,056 hypotheses per family (2,112 total); pooling gives **528 per
family and 1,056 total**. Neither inference method creates extra hypotheses.

## Region names

Parcel correlation runs add `roi_name` from the region-list CSV's `regionLongName`
column, preserving the value exactly, for example `Polar_10p_L`. The existing
`x`, `roi`, `roi_org`, `hemi`, and input CSV stay unchanged. The new column
follows `roi`, or `x` when an older results table has no `roi` column.
Available atlas fields follow `roi_name` in source CSV column order. For the
supplied region list these are `regionName`,
`regionLongName`, `regionIdLabel`, `LR`, `region`, `Lobe`, `cortex`, `regionID`,
and `Cortex_ID`. Absent optional fields are omitted. Blank values and identifier
strings are preserved; coordinates and volume fields are not copied. The same
atlas columns are retained in full results, `significant/` results, and newly
labeled copies of existing runs.

The label file defaults to
`atlases/hcp/HCP-MMP1_UniqueRegionList.csv` in this checkout. Set
`HCP_REGION_LABELS_PATH` or pass `--region-labels /path/to/region_list.csv` to
override it; the explicit CLI option takes precedence. For example, to use the
study's region list on a later pooled run:

```bash
bash /projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/correlations.slurm \
  --all-datasets --skip-permutations \
  --region-labels /projects/p32903/Alex2/ect-workflow/atlases/hcp/HCP-MMP1_UniqueRegionList.csv
```

The HCP adapter loads the label table once before analysis and requires a match
for every selected parcel. Matching uses the region code after the final period
in `x` together with its `lh.`/`rh.` hemisphere, so the two hemisphere rows for
a region do not produce duplicate joins. The only approved code alias is `7PL`
to `7Pl` for lookup; original feature names and the region-list CSV are retained.
Region naming stays outside the shared numerical engine. The manifest records
the label source and its provenance. `region_labels.retained_columns` and
`region_labels.output_columns` record the exact source fields retained and
output fields written. The lookup alias does not change original identifiers:
an original `7PL` remains in `x` and `roi`, while the new atlas `region` field
retains the source value `7Pl`. New analysis audit files include
`feature_roi_names` in the same order as `feature_names`, plus
`feature_atlas_metadata_json`, a scalar JSON string containing one object per
feature in that order with `roi_level`, `roi_name`, and its retained atlas fields.

For cortex runs, lookup uses `(Cortex_ID, hemisphere)`. `roi_name` combines the
canonical cortex name and side, for example `Primary_Visual_L`. Added fields
are `LR`, `cortex`, `Cortex_ID`, `Lobe`, `member_regions`, `member_lobes`, and
`source_cortex_names`. The last three contain JSON lists. `Lobe` is retained
when every member has the same value and is blank otherwise. The explicit
ID15 source alias `Temporo-Parieto_Occipital_Junction` maps to
`Temporo-Parieto-Occipital_Junction`; original source names remain recorded in
`source_cortex_names`. No member parcel's name or identifier is used as the
name of the whole cortex group.

To add names to one existing run later, use the annotation wrapper:

```bash
bash /projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/annotate_correlations.sh \
  --run-dir /path/to/existing_correlation_run
```

`--run-dir` is required. This command copies the selected run into a new unique
sibling named `<source_run>_labeled`, adds names to its full and `significant/`
result CSVs along with the available atlas columns, and refreshes the CSV hashes and label provenance in the copied
manifests. It copies numerical audit files unchanged and does not rerun
correlations or change the original run. An explicit `--output-dir` must name a
new directory outside the source run tree. The annotation wrapper accepts the
same optional `--region-labels` or `HCP_REGION_LABELS_PATH` override and
`SIMNIBS_PYTHON`/Conda settings as the correlation wrapper.
The annotation command supports both parcel and cortex saved runs, inferring
their single `roi_level`; legacy runs without that field remain parcel runs.
For cortex results, annotation verifies that the lookup retains the saved member
parcels before refreshing names or lobe labels. Changing cortex membership
requires new extraction and correlations. A legacy cortex table without saved
membership can be annotated only with its original lookup hash.

## Results and audit files

The output directory contains:

- `spearman_raw.csv` and/or `spearman_scaled.csv`: one row per feature and
  configuration, including ordinary `rho`/`p_value`, `p_permutation`, original
  feature names, ROI metadata including `roi_name`, configuration identifiers, sample counts,
  dataset mode and source contributor counts, statistical settings, and
  `source_master_path` provenance.
- `audit/configuration_0001_raw.npz` and corresponding configuration/family
  sidecars: compressed numeric permutation inputs and full null distributions.
- `manifest.json`: completion status, source identity and hash, settings,
  configuration counts, output schemas, software versions, and interpretation.
- `significant/`: a mirror containing the same CSV filenames and columns, but
  retaining only rows where `p_value <= 0.05` **or** `r_squared >= 0.1`.
  It includes its own `manifest.json` with filtered counts and file hashes,
  plus an `audit/` copy so the relative audit paths still work.

Filtering uses the ordinary `p_value`; either condition is sufficient and the
thresholds are inclusive. The original tables keep every row. CSV column order,
row order, and `permutation_feature_index` are preserved in the filtered copies.
An empty selection still produces a CSV with the original headers. Audit files
retain all original feature arrays, so use `permutation_feature_index` to look
up retained features rather than their filtered CSV row positions. This mirror
is saved automatically, including when permutations are skipped.

Each CSV row references its sidecar with `permutation_audit_path`, relative to
the run directory, and `permutation_feature_index`. With `f` features, `s`
samples, and `r` actual resamples, the NPZ fields are:

| Field | Contents |
| --- | --- |
| `null_distributions` | Numeric array, shape `(f, r)` |
| `x_ranks` | Centered, L2-normalized average predictor ranks, shape `(s, f)` |
| `y_ranks` | Centered, L2-normalized average outcome ranks, shape `(s,)` |
| `feature_names` | Ordered original feature names |
| `feature_roi_names` | Corresponding parcel or cortex display names in new analysis runs; saved audits copied during annotation retain their original fields |
| `feature_atlas_metadata_json` | Scalar JSON string containing an ordered list of per-feature objects with `roi_level`, `roi_name`, and retained atlas/group metadata; new analysis runs only |
| `sample_keys_json` | JSON string containing ordered sample-key records |
| `sample_metadata_json` | JSON string containing ordered non-feature source rows, including recorded scan, mesh/m2m, and stimulation provenance |
| `excluded_parcels_json` | JSON string recording the explicit parcel exclusions |
| `audit_metadata_json` | JSON string containing configuration, dataset mode and source contributor counts, permutation settings, and source-master identity |

For example, to retrieve one CSV row's null distribution:

```python
from pathlib import Path
import numpy as np
import pandas as pd

run_dir = Path("/path/to/completed_run")
row = pd.read_csv(run_dir / "spearman_raw.csv").iloc[0]
with np.load(run_dir / row["permutation_audit_path"], allow_pickle=False) as audit:
    feature_index = int(row["permutation_feature_index"])
    null = audit["null_distributions"][feature_index]
    feature = audit["feature_names"][feature_index]
```

Permutation testing fixes predictor ranks and shuffles outcome pairings. Pooled
mode shuffles freely across the entire pooled cohort, without restricting
permutations to source datasets. It does not adjust for dataset membership.
The same seeded shuffles are shared across identically ordered samples. SciPy
enumerates all `s!` pairings when the request reaches that count; otherwise it
uses Monte Carlo sampling with add-one correction. The two-sided p-value is
`min(1, 2 * min(p_less, p_greater))`. Requested and actual resample counts,
exact-test status, RNG information, sample/feature order, and software versions
are retained for audit. Yeo continues to use its legacy CSV serialization.

## Validation and analysis boundary

Regression tests cover synthetic parcel/cortex fixtures, clinical scaling and
unmatched cohorts, dataset grouping, saved-output provenance, and independent
tied-rank/exact-permutation checks. Execute them only when authorized by the
active work instructions.
The command consumes only the prepared master; it does not reconstruct clinical
joins or reopen clinical workbooks, meshes, or m2m assets. Job submission and
access to the project's `datasets` directory remain outside the handoff's
authorization.
