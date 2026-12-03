# HCP parcel correlations

`cli/hcp/correlations.py` tests regional field values against a clinical outcome
using a prepared HCP clinical master. It runs ordinary two-sided Spearman and
outcome-pairing permutation inference for each selected feature. The numerical
engine in `src/simnibs_parcel_analysis/correlations.py` is also used by the Yeo2011
adapters; atlas-specific grouping, feature selection, and annotations stay in
their respective adapters.
The HCP adapter's `all_datasets` option chooses the source rows and observation
groups before it calls that engine. The numerical engine has no dataset or
pooling option, and the Yeo adapters keep their existing behavior.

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

`--all-datasets` produces pooled results only. Omitting it produces separate
dataset results only. Pooling changes the sample grouping; `--skip-permutations`
independently selects whether to compute permutation inference. The launcher
also accepts `HCP_ALL_DATASETS=true`; its default is `false`.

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
sbatch /projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/correlations.slurm --skip-permutations
```

The batch directives set a fixed working directory; relative log paths resolve
beneath it. Logs use
`logs/hcp_spearman_<job_id>.out` and `.err` beside the launcher; no per-job log
directory is required. Changing `HCP_SCRIPT_DIR` does not change those directives.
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
recorded; the stimulation factor is not applied again. This scaling does not
perform Yeo's GM/WM brain-mean normalization. Only the explicit `lh.???` and
`rh.???` parcels are excluded. Original field and parcel names are preserved,
hemispheres are annotated, and no HCP network assignments are inferred.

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

## Region names

Future correlation runs add `roi_name` from the region-list CSV's `regionLongName`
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
feature in that order with `roi_name` and its retained atlas fields.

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
| `feature_roi_names` | Corresponding exact `regionLongName` values in new analysis runs; saved audits copied during annotation retain their original fields |
| `feature_atlas_metadata_json` | Scalar JSON string containing an ordered list of per-feature objects with `roi_name` and retained source atlas columns; new analysis runs only |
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

Implementation validation uses synthetic fixtures and existing regression
tests, including independent tied-rank and exact-permutation checks. No formal
HCP correlation analysis has been launched as part of this implementation.
The `--all-datasets` and region-label extensions were implemented without
executing tests, analysis, annotation of saved runs, or jobs; only static syntax
checks were performed for those extensions.
The command consumes only the prepared master; it does not reconstruct clinical
joins or reopen clinical workbooks, meshes, or m2m assets. Job submission and
access to the project's `datasets` directory remain outside the handoff's
authorization.
