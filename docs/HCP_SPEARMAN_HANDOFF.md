# Handoff: reusable Spearman analysis for HCP and Yeo2011

Updated: 2026-12-03

## Goal

Implement correlations between `cgi_change` and regional field values,
following the existing MNI Yeo2011 statistical behavior. Share numerical
functions across analyses; keep atlas-specific input adaptation, annotations,
and launchers separate.

Implemented: the shared numerical engine, Yeo compatibility wrappers, and HCP
entrypoint are described in [HCP parcel and cortex correlations](HCP_CORRELATIONS_README.md).
Validation uses synthetic fixtures and regression tests. Formal HCP correlation
analysis has not been run as part of this work.

## Parcel and cortex levels

The extraction files are now `cli/postprocessing/hcp/extract_roi_values.py`,
`extract_roi_values.slurm`, and `submit_extract_roi_values.sh`.
`--roi-level parcel|cortex|both` defaults to `both`; the submitter uses
`HCP_ROI_LEVEL` with the same default. New run directories live under
`results_root/hcp/hcp_YYYYMMDD` and contain `<field_name>_all.csv` for parcels
and `<field_name>_cortex_all.csv` for cortex groups. Both preserve the query
metadata and have a constant `roi_level` column.

Cortex means use the union of member surface nodes with triangle-derived
node-area weights, calculated directly from field values. Do not average
parcel means to obtain a cortex mean. Group by `Cortex_ID`, keeping left and
right hemispheres separate. The current source defines 22 groups per side,
or 44 features. Cortex features use `lh.cortex_1`/`rh.cortex_1`; clinical
preparation preserves the physical field name in
`magnE_mean_lh.cortex_1` and `magnE_mean_scaled_lh.cortex_1`.

Preparation and correlations infer the single `roi_level` from each input.
Older inputs without it are parcels; mixed levels and identifiers inconsistent
with the declared level raise errors, including an unselected raw/scaled family
with inconsistent identifiers. The level is retained on unmatched clinical
rows and recorded in results, manifests, and audit metadata. Configuration
dimensions and the shared numerical engine are unchanged.

Prepare the two extraction CSVs separately. Parcel output keeps the existing
`<field_name>_clinical_master.csv` name; cortex output uses
`<field_name>_cortex_clinical_master.csv`, including when its clinical cohort is
empty. Raw cortex values use the same per-series stimulation scaling as
parcels, and correlation never applies that factor again.

Cortex `roi_name` is the canonical cortex name plus side, for example
`Primary_Visual_L`. Group metadata comprises `LR`, `cortex`, `Cortex_ID`,
`Lobe`, and JSON lists `member_regions`, `member_lobes`, and
`source_cortex_names`. `Lobe` is blank when the members span multiple lobes.
The explicit ID15 source alias `Temporo-Parieto_Occipital_Junction` resolves to
`Temporo-Parieto-Occipital_Junction`; original source names remain recorded.
Saved-run annotation supports both levels, copying original audit bytes and
preserving the input run. No arbitrary member parcel supplies group metadata.

With the current 12 pooled configurations, cortex output has **528 hypotheses
per family and 1,056 total**. Separate datasets give 24 configurations and
**1,056 per family / 2,112 total**. These counts describe the configured layout.

## Input and current state

Repository:

```text
/projects/p32903/Alex2/ect-workflow
```

Validated HCP master:

```text
/projects/p32903/Alex2/results/hpc/hpc_20261202/clinical_20261203_000054/magnE_mean_clinical_master.csv
```

The master contains:

- **420 rows**, representing **35 treatment series from 26 participants**
  repeated across simulation configurations.
- **24 configurations:** two datasets, two model types, two steps, and three
  thresholds. `asf_5` and `magnE_mean` are fixed in this run.
- Original dataset: **16 series / 11 participants** per configuration.
- SynthSR dataset: **19 series / 15 participants** per configuration.
- No missing outcomes or ROI values among included rows.
- Three series retain `needs_review=True`; retain them by default.
- Participant `subj-cat-010` is unassigned and absent from this master.

Use the prepared master directly. Do not reconstruct clinical joins or select
modeled scans again. Preserve the recorded full modeled scan IDs and mesh/m2m
provenance.

## Mandatory selection order: filter first, then analyze

The same clinical series appears under multiple simulation combinations.
Before constructing a session/series input list, predictor matrix, outcome
vector, or simulation-file list, the default mode filters the master to exactly
one combination:

```text
asf
dataset_root
model_type_dir
step
threshold
field_name
```

Loop over the observed combinations; do not hard-code the current thresholds,
models, or steps. Within each filtered subset:

1. Require unique `(person_id, series_num)` observation keys.
2. Align predictors and outcomes using those keys.
3. Analyze raw and stimulation-scaled features separately.
4. Attach the complete configuration and value type to every result.

Do not pool configurations by default, average their field values, or
deduplicate clinical series globally. Shared mesh paths across distinct
treatment series are permitted. A treatment series uses the representative session-2 stimulation
settings already recorded in the master.

For this master, each default correlation uses **16 or 19 series**, never all
420 rows.

Explicit `--all-datasets` is the approved exception to keeping `dataset_root`
separate: it produces pooled results only, grouping by `asf`, `model_type_dir`,
`step`, `threshold`, and `field_name`. Raw/scaled families remain separate.
Every dataset observed for the selected field must contribute to each pooled
configuration. Reject a `(person_id, series_num)` found in different source
datasets anywhere in the selected-field records; do not silently deduplicate
it. Different treatment series from the same person remain allowed. Validate
dataset coverage and cross-dataset series uniqueness before output creation.
Do not modify the master or add unassigned clinical series.

For the current master, pooled mode has **12 configurations**, each using
**35 series from 26 people**. Result rows use `dataset_root="all_datasets"` and
`dataset_mode="pooled"`; default rows use their actual root and
`dataset_mode="separate"`. Record actual contributors and counts in CSV JSON
columns `source_dataset_roots` and `source_dataset_counts`, structured
manifest/audit fields, and ordered sample metadata retaining source dataset.
Print mode, grouping dimensions, and contributor counts before computation.

## Confirmed feature selection and statistical behavior

The user selected:

- Both raw and stimulation-scaled analyses.
- Ordinary Spearman and permutation inference.
- Exclusion of exactly `lh.???` and `rh.???`, leaving **360 labeled parcels**
  per value family. Record these exclusions explicitly.

Preserve the supplied field name and single underscore separators:

```text
magnE_mean_lh.V1
magnE_mean_scaled_lh.V1
```

Support other field names, such as `magnJ`. Do not introduce `E` or `EF` aliases,
double underscore separators, or infer the field name by splitting underscores.

Select raw and scaled columns explicitly: a broad
`startswith(field_name + "_")` would mix both families. Use existing scaled
values directly; do not multiply by `ef_sf` again.

Match current Yeo behavior:

- Two-sided `scipy.stats.spearmanr`; report `rho`, `p_value`, and sample count.
- At least three observations; all selected values numeric, finite, and
  nonconstant.
- Reject duplicate observations and inconsistent outcomes for a treatment
  series across repeated configuration records.
- Raise informative errors with configuration/feature context. No silent row
  deletion, duplicate averaging, feature skipping, or catch-and-continue behavior.
- Permutation defaults: **9,999 resamples, seed 42, batch size 256**.
- Use average-tie ranks, centered and L2-normalized. Hold predictor ranks fixed
  and permute outcome pairings.
- Preserve shared outcome shuffles for identically ordered samples.
- In explicit pooled mode, shuffle freely across the entire pooled cohort;
  do not restrict outcome permutations by source dataset.
- Preserve SciPy's exact-enumeration behavior, Monte Carlo add-one correction,
  and two-sided convention `min(1, 2 * min(p_less, p_greater))`.
- Treat treatment series as independent observations, matching Yeo. Report
  `n_series`, `n_people`, and that repeated-person dependence is unadjusted.
- No covariate adjustment or multiple-testing correction in this implementation.

Stimulation scaling is distinct from Yeo's GM/WM brain-mean normalization.
Do not add brain normalization to HCP by reinterpreting its scaled columns.

## Shared code and atlas-specific adapters

Inspect these existing implementations, relative to the repository root:

```text
src/networks/mni_yeo2011_correlations.py
src/networks/mni_yeo2011_correlations_perm.py
src/nifti_pca/correlations.py
```

Extract reusable validation, Spearman, and permutation functions into an
atlas-neutral module, for example:

```text
src/simnibs_parcel_analysis/correlations.py
```

The numerical core should accept explicitly selected predictors and outcomes
with stable observation keys. Keep grouping assumptions, atlas parsing,
clinical loading, and filesystem handling outside it. ROI names are opaque
feature identifiers to this core.
Dataset pooling is an HCP adapter choice before the numerical call. The shared
engine has no dataset grouping option; its numerical behavior and the Yeo
adapters remain unchanged by `--all-datasets`.

Make both HCP and Yeo call the shared engine. Preserve existing Yeo public
functions, CLI behavior, result schemas, normalization provenance, and numerical
results through compatibility wrappers. Use the PCA implementation as prior
art rather than making HCP depend on a PCA-specific API.

Adapters remain specific:

- **HCP:** wide master, raw/scaled feature families, original `lh.`/`rh.` labels,
  hemisphere annotations, and either 360 labeled parcels or 44 cortex groups
  in the current atlas. Respect the input's single `roi_level`. Do not invent
  network assignments.
- **Yeo:** existing long-to-wide conversion, ROI annotations, and seven
  bilateral network means. Preserve equal weighting of regional means before
  correlation. Retain its existing raw/brain-normalized master behavior.

## CLI and outputs

Provide an HCP correlation entrypoint with:

```text
--master-path
--field-name          default magnE_mean
--outcome             default cgi_change
--values              raw | scaled | both; default both
--all-datasets        explicit pooled-only analysis; default separate datasets
--n-permutations      default 9999
--skip-permutations   ordinary Spearman only; no resampling or RNG use
--seed                default 42
--batch-size          default 256
--output-dir          optional unique dated directory beside the master
```

Save separate raw/scaled result CSVs with configuration identifiers, original
predictor names, ROI metadata, sample counts, ordinary and permutation results,
and source-master provenance.

Preserve permutation audit information. Store large HCP null arrays in
compressed sidecars referenced by the CSVs; retain legacy Yeo serialization.
Record sample/feature order, ranked inputs, RNG settings, actual resample
counts, exact-test status, and software versions.

Expected default HCP results for the current master: **8,640 hypotheses per value
family; 17,280 total**, each carrying ordinary and, unless skipped, permutation p-values.
The two inference methods do not represent separate hypotheses.
With `--all-datasets`, expected output is **4,320 hypotheses per value family;
8,640 total**. Combine with `--skip-permutations` for pooled ordinary results:

```bash
python cli/hcp/correlations.py \
  --master-path /path/to/magnE_mean_clinical_master.csv \
  --all-datasets --skip-permutations
```

The launcher forwards CLI options and accepts `HCP_ALL_DATASETS=true|false`,
default `true`. The Python CLI and library default remain separate datasets;
set `HCP_ALL_DATASETS=false` for that behavior through the study launcher.

## Acceptance checks

Use synthetic fixtures to verify:

- Different thresholds, models, steps, or fields never enter the same
  observation set or session input list. Datasets stay separate unless
  `--all-datasets` was explicitly selected.
- Pooled mode requires complete observed-dataset coverage and rejects any
  cross-dataset occurrence of the same series key before creating output.
- Duplicate series within one configuration raise errors.
- Distinct treatment series sharing a mesh remain distinct observations.
- Equivalent HCP-wide and Yeo-long inputs produce identical shared-core results.
- Raw/scaled families remain separate; field names remain unchanged.
- Parcel and cortex levels remain separate; absent level metadata retains
  legacy parcel behavior and inconsistent identifiers raise errors.
- Cortex clinical masters retain level metadata on unmatched/empty cohorts,
  use their distinct filename, and scale once with each series' recorded factor.
- Cortex result/audit names, member metadata, source aliases and significant
  mirrors remain aligned with the full original feature order.
- Only the two explicitly excluded parcels are omitted.
- Independent tied-rank and exact-permutation tests still pass.
- Monte Carlo correction, deterministic seeds, and row-order invariance remain
  correct.
- Missing, infinite, nonnumeric, constant, and insufficient inputs raise errors.
- Existing Yeo numerical, provenance, path, and CLI tests remain compatible.
- Output files cannot replace the input master or earlier runs.

Useful existing regression tests:

```text
tests/test_yeo2011_correlations_numerical.py
tests/test_yeo2011_correlation_paths.py
tests/test_nifti_pca_correlations.py
tests/test_hcp_clinical_table.py
```

## Permissions and boundaries

The `--all-datasets`, region-label, and cortex extensions are code-only work:
do not execute tests, extraction, preparation, correlation analysis, saved-run
annotation, or jobs for these extensions. Static syntax checks are
allowed. Earlier implementation validation described above predates this
restriction. New synthetic regression tests are written as source only.

- Do not read anything under `/projects/p32903/Alex2/datasets` or its
  `/gpfs/projects/p32903/Alex2/datasets` equivalent.
- Do not reopen clinical workbooks, meshes, or m2m assets.
- Do not submit jobs.
- Retain synthetic fixtures for later authorized validation. This handoff
  itself does not authorize launching formal analysis jobs or executing tests
  for the current extensions.
