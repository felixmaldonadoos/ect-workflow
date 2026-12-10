# Cortical overlays

Clinical masters support separate mean, trimmed-mean, and percentile outputs.
Mean remains the default. Set `ROI_METHODS="mean trimmean percentile"`,
`TRIM_PERCENT=5`, and `PERCENTILE=95` to build all summaries. See
[ROI summary methods](../../../docs/ROI_STATISTICS.md) for calculations,
Python CLI options, and the `statistics/<id>/` output layout.

Prepare the inputs and run the projections as two separate steps. All Python
code lives in `.py` files; `run.sh` handles environment setup and launches `run.py`.

## Build a 360-parcel clinical master for LMM

Use `make_clinical_master.sh` to extract individual HCP parcel values and prepare the clinical
master in one Slurm job. It starts from an existing fsaverage mesh query after
`msh2cortex` and runs these two stages only. The bundled atlas provides 180
parcels per hemisphere, giving 360 labeled ROI features. Submit normalized
parcel extraction and master preparation with one command:

```bash
HCP_QUERY_PATH=/path/to/fsaverage_query.csv \
HCP_CLINICAL_PATH=/path/to/clinical.xlsx \
HCP_ROI_LEVEL=parcel \
HCP_NORMALIZATION_COLUMN=magnE_mean_brain_mean \
  bash /projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/make_clinical_master.sh
```

Add `--dry-run` to preview the submission and both commands. `--local` runs them
synchronously on the current host. An empty or unset
`HCP_NORMALIZATION_COLUMN` keeps the extracted ROI values unnormalized.
The wrapper defaults to `HCP_ROI_LEVEL=parcel`; explicitly setting `cortex`
instead selects the 44 larger cortex groups named `lh.cortex_N`/`rh.cortex_N`.
The wrapper uses the input, normalization, interpreter, and submission settings
described below. Its parcel mode is equivalent to
`HCP_ROI_LEVEL=parcel bash main_ctx.sh --master-only`; that
mode also accepts `--dry-run` and `--local`.
The default job name is `hcp_master_parcel`, with logs in
`logs/make_clinical_master/main_ctx_<job_id>.out` and `.err` beside the launcher.
`HCP_CTX_JOB_NAME` and `HCP_CTX_LOG_DIR` override those defaults.

Each invocation creates a fresh extraction run under `HCP_RESULTS_ROOT`. With
the default field name, parcel outputs include `magnE_mean_all.csv` and
`clinical/magnE_mean_clinical_master.csv`, alongside the clinical
configuration tables, `roi_labels.csv`, and matching reports. On success,
`<extraction_dir>/parcel_master_complete.txt` records the ROI level, field,
extraction directory, clinical-master path, and Slurm job ID. The script prints
the master path to use with the LMM launcher's `--master-path`, or as
`master_path` in a formula-experiment JSON file. See
[HCP LMM instructions](../../../docs/HCP_LMM_README.md).
Without a `--features` filter, the LMM adapter selects all 360 labeled parcel
ROIs. Names such as `lh.V1` and `rh.V1` remain the feature identifiers; the
readable HCP names are available in the adjacent `roi_labels.csv`.

## Cortex pipeline after msh2cortex

`main_ctx.sh` starts with an existing query of fsaverage meshes after
`msh2cortex`. It runs cortex extraction, clinical preparation, and correlations
in that order. By default, Bash submits **one Slurm job** for all three stages:

```bash
bash /projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/main_ctx.sh --dry-run
bash /projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/main_ctx.sh --skip-permutations
```

`--dry-run` prints the submission and stage commands without creating output or
log directories, activating Conda, or submitting a job. Omit
`--skip-permutations` to retain permutation inference. To run synchronously on
the current host instead of submitting:

```bash
bash /projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/main_ctx.sh --local --skip-permutations
```

Direct submission with `sbatch main_ctx.sh` is also supported. An existing Slurm
job runs the stages directly, without submitting a nested job. The default
allocation is 8 CPUs, 13G memory, and one hour on `short`, account `p32903`.
Auto-submission logs go to `logs/main_ctx/main_ctx_<job_id>.out` and `.err`;
direct `sbatch` uses `main_ctx_<job_id>.out` and `.err` in its working directory.

Configure the same inputs as the individual commands: `HCP_QUERY_PATH`,
`HCP_CLINICAL_PATH`, `HCP_RESULTS_ROOT`, `HCP_SUBJECT_SCAN_MAP` (empty disables
the map), and `HCP_REGION_LABELS_PATH`. The defaults match the existing HCP
launchers. `HCP_FIELD_NAME` defaults to `magnE_mean`; `HCP_CPUS` defaults to the
allocated CPU count, or 8 outside Slurm, and cannot exceed an existing
allocation. Statistical defaults are `HCP_OUTCOME=cgi_change`,
`HCP_VALUES=both`, `HCP_ALL_DATASETS=true`, `HCP_SKIP_PERMUTATIONS=false`,
`HCP_N_PERMUTATIONS=9999`, `HCP_SEED=42`, and `HCP_BATCH_SIZE=256`.
Set `HCP_NORMALIZATION_COLUMN=magnE_mean_brain_mean` to divide ROI features by
the cortical surface mean during preparation; an empty or unset value disables
normalization. The dry run shows the selected column in the preparation command.

Submission settings are `HCP_CTX_LOG_DIR`, `HCP_CTX_JOB_NAME`, `HCP_CTX_ACCOUNT`,
`HCP_CTX_PARTITION`, `HCP_CTX_MEM`, and `HCP_CTX_TIME`. `SIMNIBS_PYTHON` selects
one interpreter for all stages; otherwise the job activates the configured
`SIMNIBS_CONDA_ENV` through `CONDA_INIT_SCRIPT` once. Paths containing spaces
are passed as individual arguments. `HCP_SCRIPT_DIR` identifies the original
source directory when Slurm runs its spool copy.

`main_ctx.sh` defaults to `HCP_ROI_LEVEL=cortex`; set `HCP_ROI_LEVEL=parcel` to
use the individual parcels. Its private
`--result-path-file` receipt identifies the exact new extraction directory;
it never selects a latest run or searches existing outputs. For a field named
`magnE_mean`, the stages pass these paths explicitly:

1. `<extraction_dir>/magnE_mean_cortex_all.csv`
2. `<extraction_dir>/clinical_cortex/magnE_mean_cortex_clinical_master.csv`
3. `<extraction_dir>/clinical_cortex/spearman_cortex/`

`HCP_QOI_PATH`, `HCP_MASTER_PATH`, and `HCP_OUTPUT_DIR` do not override this
chain. Clinical and correlation outputs use fresh directories inside the new
extraction run. Each stage must succeed and publish its expected output before
the next starts. Only after the correlation manifest exists does the pipeline
write `<extraction_dir>/cortex_pipeline_complete.txt`, recording all output
paths. A failed stage returns a nonzero status and leaves no completion marker.
The master-only mode stops after the clinical table and writes
`<roi_level>_master_complete.txt`. In cortex mode, its paths remain
`magnE_mean_cortex_all.csv` and
`clinical_cortex/magnE_mean_cortex_clinical_master.csv`.

## HCP ROI extraction

`extract_roi_values.py` processes every mesh in the query CSV and saves its
area-weighted HCP parcel and cortex means alongside the query metadata.
Submit a single Slurm job with:

```bash
HCP_FIELD_NAME=magnE_mean HCP_CPUS=4 \
    bash /projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/submit_extract_roi_values.sh
```

Edit the settings in `submit_extract_roi_values.sh` or override them in the environment:

| Setting | Default |
| --- | --- |
| `HCP_FIELD_NAME` | `magnE_mean` |
| `HCP_CPUS` | `8` worker processes and allocated CPUs |
| `HCP_ROI_LEVEL` | `both` (`parcel`, `cortex`, or `both`) |
| `HCP_QUERY_PATH` | `sample.csv` beside `extract_roi_values.py` |
| `HCP_RESULTS_ROOT` | `/projects/p32903/Alex2/results` |
| `HCP_EXTRACT_ROI_LOG_DIR` | `hcp/logs/extract_roi_values` |
| `HCP_REGION_LABELS_PATH` | Bundled `atlases/hcp/HCP-MMP1_UniqueRegionList.csv` |

Add `--dry-run` to preview the submission. The wrapper requests `HCP_CPUS` CPUs
and passes the same count to Python. `extract_roi_values.slurm` configures the remaining
resources and activates `simnibs_env`; `SIMNIBS_CONDA_ENV`, `CONDA_INIT_SCRIPT`,
and `SIMNIBS_PYTHON` override environment setup. Native math libraries use one
thread per worker. Logs include the Slurm job ID; result CSVs use unique dated
`hcp/hcp_YYYYMMDD` directories under the results root.

To run directly in the SimNIBS environment:

```bash
python extract_roi_values.py --field-name magnE_mean --cpus 4 --roi-level both \
    --query-path /path/to/query.csv --results-root /path/to/results
```

The default `--roi-level both` saves `<field_name>_all.csv` (parcels) and
`<field_name>_cortex_all.csv` (cortex groups) in the same new run directory.
Each CSV retains query/mesh metadata and adds its constant `roi_level` and
`brain_mean`. This scalar is the area-weighted mean over all left and right
cortical surface nodes, including unknown or unassigned nodes. Both ROI levels
receive the same scalar from the same mesh; it is not an average of ROI means
or a GM/WM volume mean.
Use `--roi-level parcel` or `--roi-level cortex` to save a single level.
The current atlas gives 22 cortex groups per hemisphere, or 44 features named
`lh.cortex_1`, `rh.cortex_1`, etc. Cortex means use the direct union of member
surface nodes with triangle-derived node-area weights, not an average of
parcel means. Unknown parcels remain in the parcel output and do not contribute
to cortex groups. The extraction manifest records both output files and their
level/grouping provenance.

## Join HCP results to clinical information

After ROI extraction, run the clinical preparation command in `simnibs_env`:

```bash
python /projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/prep_clinical_table.py \
    --qoi-path /path/to/magnE_mean_all.csv \
    --clinical-path /path/to/clinical.xlsx \
    --field-name magnE_mean
```

The clinical workbook must contain `Sheet1` (CGI courses) and `stimulus`.
Each sheet is loaded once. Eligible courses have `in_stim == True` and
`batch_num > 0`; `cgi_change` is `cgi_start - cgi_end`. The representative
stimulation settings come from session 2 of each `(person_id, series_num)`.
Course `age`, `sex`, and `dob` take precedence over stimulation copies;
other overlapping clinical columns receive `_cgi` and `_stim` suffixes.

The command reuses the saved ROI values without reading meshes. It builds a
table for each observed `asf`, `dataset_root`, `model_type_dir`, `step`, and
`threshold` combination, keeping original and SynthSR datasets separate.
It accepts one ROI level per input: `roi_level=parcel` or `roi_level=cortex`.
Older inputs without that column are parcels. Mixed levels or inconsistent
feature names are rejected; level metadata remains populated on unmatched rows.
The input must also contain the extracted `brain_mean`; re-extract older QOI
tables that lack it. The clinical output stores it as `<field_name>_brain_mean`,
using the same recorded mesh match and BL/BT fallback as the ROI features.
Each dataset's clinical cohort contains only participants present in that
dataset anywhere in the full supplied ROI inventory, across all configurations.
Participants present in both datasets belong to both cohorts. Once assigned to
a dataset, a participant's eligible courses remain in that dataset's tables
even when a particular model, step, or threshold has no matching simulation.
Matching uses the base clinical participant ID and session-2 placement. The
clinical scan suffix does not select a modeled scan; original clinical subject
IDs remain unchanged in the output. A unique qualifying modeled scan is selected
automatically. Multiple qualifying modeled scans raise an error and require
`--subject-scan-map /path/to/explicit.json`. BL/BT fallback is used only when the
exact placement is missing, and it retains the same selected modeled scan.
Both clinical and simulation placements are retained. Ambiguous runs and
conflicting records raise errors; no latest run is chosen automatically.
The subject scan must also agree with scan IDs in the mesh and m2m path metadata.
These checks inspect path strings without opening meshes or m2m directories.

ROI column names preserve the requested field name and use single underscore
separators, for example `magnE_mean_lh.V1` and `magnE_mean_scaled_lh.V1`, or
`magnJ_lh.V1` and `magnJ_scaled_lh.V1`. By default, the scaled value is the raw value times
`ef_sf = pulse_width_ms * frequency_hz * percent_charge`, using the recorded
units. This represents session 2, rather than a whole-course aggregation.

Optionally pass `--normalization-column magnE_mean_brain_mean` to divide each
unscaled ROI feature by that row's cortical surface mean. Any numeric non-ROI
column in the joined clinical table can be selected; use its final output name,
including `_cgi` or `_stim` when the clinical sources share a column name.
The column must exist and contain finite positive values on matched rows;
invalid denominators fail the run before outputs are created. Existing feature
names are retained: the unscaled value becomes `E_roi / normalization_column`,
and the scaled value becomes that quotient times `ef_sf`. The divisor, brain
mean, and clinical columns retain their original values. Unmatched rows retain
empty ROI and brain-mean values.

Every output table and `match_summary.csv` records `normalization_method`
(`none` or `divide`) and `normalization_column` (empty when disabled). Thus
downstream `raw` means the unscaled representation saved by preparation,
which may be normalized. The brain mean is available as a divisor or covariate;
correlation and model feature selectors continue to select hemisphere ROIs.

All eligible courses for a dataset's participants remain in every configuration
of that dataset, including courses with missing CGI outcomes, missing session 2,
or missing simulations. Unmatched courses have empty ROI values and a
`simulation_match_status` of
`missing_session2` or `missing_simulation`. Successful matches are `matched`
or `matched_bl_bt_fallback`; `simulation_match_reason` explains missing matches.
Dataset membership does not change modeled-scan selection. Missing session 2
and missing simulations remain intentional table statuses. Actual validation,
input, matching, and output errors propagate with their original exceptions
and tracebacks.

Eligible clinical series whose participant is absent from every dataset in the
supplied inventory are reported once in `unassigned_clinical_series.csv`, with
their original course columns and `dataset_assignment_reason`. These rows are
not assigned a `dataset_root` or repeated across configuration tables.

By default, outputs go into a new `clinical_YYYYMMDD_HHMMSS` directory beside
the extracted ROI CSV, with a suffix if that name already exists. Alternatively,
pass `--output-dir /path/to/new_directory`; an existing directory is refused.
The output contains:

- `<field_name>_clinical_master.csv`: all configuration tables combined.
- `<field_name>_cortex_clinical_master.csv`: the corresponding master name when
  the input is the cortex extraction CSV, replacing the parcel filename above.
- `configurations/configuration_0001.csv`, etc.: one wide table per configuration.
- `roi_labels.csv`: readable labels and atlas metadata for the selected labeled
  ROIs, retaining their source feature identifiers. Unknown `lh.???`/`rh.???`
  placeholders are excluded from this lookup and from downstream feature selection.
- `match_summary.csv`: configuration identifiers, normalization settings, counts by match status, and
  the relative path to each configuration table.
- `unassigned_clinical_series.csv`: clinical series absent from every dataset,
  written with headers even when no series are unassigned.

`roi_labels.csv` uses `x` for the exact unscaled feature column (for example,
`magnE_mean_lh.V1`) and maps it to `roi_org`, `roi`, `hemi`,
`roi_level`, and readable `roi_name`, retaining the available source atlas
metadata. Parcel names come from `regionLongName` in
`atlases/hcp/HCP-MMP1_UniqueRegionList.csv` (for example,
`lh.V1` corresponds to `Primary_Visual_Cortex_L`). The LMM output retains
the feature IDs; use the lookup for readable names. Pass
`--region-labels /path/to/HCP-MMP1_UniqueRegionList.csv` to preparation to use
an alternate lookup, or set `HCP_REGION_LABELS_PATH` for the launchers.

The anchored `prep_clinical_table.sh` launcher works from another directory and
forwards CLI overrides. Its environment settings are `HCP_QOI_PATH`,
`HCP_CLINICAL_PATH`, `HCP_FIELD_NAME`, `HCP_SUBJECT_SCAN_MAP`, and optional
`HCP_OUTPUT_DIR` and `HCP_NORMALIZATION_COLUMN`; an empty subject-scan-map setting
disables that map, and an empty normalization column disables normalization.
For example, prepare the cortex CSV separately:

```bash
bash /projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/prep_clinical_table.sh \
    --qoi-path /path/to/magnE_mean_cortex_all.csv \
    --clinical-path /path/to/clinical.xlsx
```

To prepare normalized cortex features, add
`--normalization-column magnE_mean_brain_mean` to this command, or set
`HCP_NORMALIZATION_COLUMN=magnE_mean_brain_mean` for either launcher.

Each run creates a new output directory, preserving earlier preparations.
To resolve multiple modeled scans, supply the explicit map:

```bash
python prep_clinical_table.py \
    --qoi-path /path/to/magnE_mean_all.csv \
    --clinical-path /path/to/clinical.xlsx \
    --field-name magnE_mean \
    --subject-scan-map /path/to/explicit.json
```

These are intermediate tables for subsequent modeling; this command does not
run correlations or mixed models.

## HCP correlations

Run the prepared clinical master locally; the launcher activates `simnibs_env`:

```bash
bash /projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/correlations.slurm
```

For ordinary Spearman results without permutations, add `--skip-permutations`:

```bash
bash /projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/correlations.slurm --skip-permutations
```

Alternatively set `HCP_SKIP_PERMUTATIONS=true`. This keeps ordinary `rho` and
`p_value`, leaves permutation p-values blank, and stores zero null samples.

The study Bash launcher defaults to pooled datasets (`HCP_ALL_DATASETS=true`).
The Python entrypoint defaults to separate datasets. To request pooling
explicitly and skip permutations:

```bash
bash /projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/correlations.slurm \
    --all-datasets --skip-permutations
```

Use `HCP_ALL_DATASETS=false bash correlations.slurm` for separate datasets
through the Bash launcher. The flag produces pooled results only. Pooling
removes only the dataset grouping dimension: `asf`, model, step, threshold,
field, and raw/scaled value families remain separate. Each pooled configuration
must include every dataset observed for the selected field. The same
`(person_id, series_num)` cannot occur in different source datasets anywhere
among the selected-field rows; different series from one person are allowed.
These checks run before output creation. The input master and unassigned-series
report are not modified. If permutations are enabled, they shuffle freely over
the pooled cohort rather than within source datasets.

For the prepared master, separate mode has 24 configurations with 16 or 19
series, giving 17,280 hypotheses across both value families. Pooled mode has 12
configurations with 35 series from 26 people, giving 8,640 hypotheses across
both value families. Pooled rows use `dataset_root="all_datasets"` and
`dataset_mode="pooled"`; separate rows retain their original root and use
`dataset_mode="separate"`. CSV JSON columns `source_dataset_roots` and
`source_dataset_counts`, manifest/audit metadata, and ordered source-sample
metadata preserve the contributors. Mode, grouping dimensions, and contributor
counts are printed before computation.

Correlations infer the master file's single `roi_level`. For cortex features,
use the prepared cortex master explicitly:

```bash
bash /projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/correlations.slurm \
    --master-path /path/to/magnE_mean_cortex_clinical_master.csv --skip-permutations
```

The current 44 cortex features yield 528 hypotheses per value family in the 12
pooled configurations, or 1,056 total. Separate datasets yield 2,112 total.
`magnE_mean_lh.cortex_1` and `magnE_mean_scaled_lh.cortex_1` remain separate
families; the saved stimulation factor is never applied twice. The shared
statistical engine and existing parcel behavior are unchanged.

New runs include `roi_name`, preserving the label table's `regionLongName` exactly,
such as `Polar_10p_L`. The default table is
`atlases/hcp/HCP-MMP1_UniqueRegionList.csv` in this checkout. Set
`HCP_REGION_LABELS_PATH` or pass `--region-labels /path/to/region_list.csv` to
override it. Matching uses both the region code after the last period in `x`
and its `lh.`/`rh.` hemisphere. The sole lookup alias is `7PL` to `7Pl`;
feature identifiers and the source label CSV are preserved. All selected
features must match, and the label table is loaded once before analysis.
Original `x`, `roi`, `roi_org`, and `hemi` fields stay unchanged. Available source
fields follow `roi_name` in this order: `regionName`, `regionLongName`,
`regionIdLabel`, `LR`, `region`, `Lobe`, `cortex`, `regionID`, and `Cortex_ID`.
Absent optional columns are omitted, blanks and identifier strings are
preserved, and coordinates and volume fields are not copied. Full and
`significant/` CSVs receive these same atlas fields. A feature originally named
`7PL` retains that identifier; its added atlas `region` uses the source `7Pl`.
The manifest records the label source and the exact copied fields in
`region_labels.retained_columns` and `region_labels.output_columns`. New audits
include ordered `feature_roi_names` alongside `feature_names` and a scalar
`feature_atlas_metadata_json` JSON list containing `roi_level`, `roi_name`, and retained
source fields for each feature in that order.

Cortex names come from `(Cortex_ID, hemisphere)`, such as `Primary_Visual_L`.
Their metadata fields are `LR`, `cortex`, `Cortex_ID`, `Lobe`, `member_regions`,
`member_lobes`, and `source_cortex_names`; the last three are JSON lists.
`Lobe` is blank for groups spanning multiple lobes. For ID15, the explicit
source alias `Temporo-Parieto_Occipital_Junction` uses the canonical display
name `Temporo-Parieto-Occipital_Junction`, while source names remain recorded.
Saved-run annotation also checks cortex membership before refreshing labels.
It rejects changed member parcels; cortex tables without saved membership
require the original lookup hash. Numerical audits remain unchanged.

Edit the settings at the top of `correlations.slurm` or pass CLI overrides such as
`--master-path /path/to/master.csv` and `--output-dir /path/to/new_run`.
`SIMNIBS_PYTHON` bypasses Conda activation when selecting an interpreter directly.
`HCP_SCRIPT_DIR` overrides the source directory used to find the Python command,
including when Slurm executes its copied script.

To submit a single job instead of running locally, create its log directory
before calling `sbatch`:

```bash
mkdir -p /projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/logs
sbatch \
    --output=/projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/logs/hcp_spearman_%j.out \
    --error=/projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/logs/hcp_spearman_%j.err \
    /projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/correlations.slurm --skip-permutations
```

The batch directives specify the working directory; relative log paths resolve
beneath it. Resource/log settings remain in `correlations.slurm`, and their
configured parent directories must exist before submission.
The example overrides the script's log filenames to use files directly under
the log directory created above.
These directive paths stay fixed when `HCP_SCRIPT_DIR` is overridden.
It analyzes raw and scaled values separately and writes
separate CSVs, compressed audit arrays, and a completion manifest to a unique
directory beside the master. See [HCP correlation details](../../../docs/HCP_CORRELATIONS_README.md).
The HCP adapter implements dataset grouping before calling the atlas-neutral
numerical engine; the engine and Yeo behavior remain unchanged.

## Add region names to a saved correlation run

To label one existing run later without recomputing correlations:

```bash
bash /projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/annotate_correlations.sh \
    --run-dir /path/to/existing_correlation_run
```

`--run-dir` is required; the wrapper does not search for or process other runs.
It uses `simnibs_env` or the configured `SIMNIBS_PYTHON`, and accepts
`--region-labels /path/to/region_list.csv` or `HCP_REGION_LABELS_PATH`.
By default it creates a unique sibling `<source_run>_labeled`. An explicit
`--output-dir` must be new and outside the source run tree. It annotates full
and `significant/` CSVs with `roi_name` after `roi` (or after `x` when `roi` is
absent), followed by the available atlas fields listed above. It copies
numerical audit files unchanged and updates CSV hashes and
label provenance in the copied manifests. The original results remain intact.
This wrapper calls only the saved-run labeling API and does not run analysis.

## Single file or CSV row

`msh2cortex_single.py` runs one entry directly, using `full_file_path` and
`m2m_dir` from the query CSV. It does not rebuild the m2m mapping from metadata.
Use the SimNIBS environment and select a 1-based data row (the header is excluded):

```bash
conda activate simnibs_env
python /projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/msh2cortex_single.py \
    --query-path /projects/p32903/Alex2/ect-results-tools/query_result_5.csv --row 1
```

The default CSV is `query_result_5.csv`, so `--row 1` alone also works. To select
one file from that CSV, pass its path instead of `--row`:

```bash
python /projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/msh2cortex_single.py \
    /path/to/tdcs_uq_gpc.hdf5
```

To process a file without any CSV, supply its m2m directory explicitly:

```bash
python /projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/msh2cortex_single.py \
    /path/to/result.msh --m2m-dir /path/to/m2m_subject
```

HDF5 inputs are converted with `../hdf5_to_msh.py` before calling `msh2cortex`,
regenerating the adjacent same-basename `.msh`. Mesh inputs go directly to
`msh2cortex`. Both `subject_overlays` and `fsavg_overlays` are retained under the
input file's parent directory. Add `--dry-run` to print commands without running
them. `--subject SUBJECT_ID` selects by `subject_dir` only when exactly one row
matches; use `--row` when a subject has multiple simulations.

## Slurm array: one projection per task

`submit_msh2cortex_array.sh` submits `msh2cortex_array.slurm`. Each task calls
`msh2cortex_single.py` once, with its array task ID as the 1-based CSV data-row
number. HDF5 conversion happens within that task before its single `msh2cortex`
call. The m2m directory comes directly from the selected row.

```bash
# All CSV rows, at most 100 running at once.
bash /projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/submit_msh2cortex_array.sh

# Debug: first 5 rows, at most 5 running at once.
bash /projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/submit_msh2cortex_array.sh --debug

# Preview the debug submission without submitting or creating logs.
bash /projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/submit_msh2cortex_array.sh --debug --dry-run
```

Edit the study settings in the submitter, or override them in the environment:

| Setting | Default |
| --- | --- |
| `HCP_QUERY_PATH` | `/projects/p32903/Alex2/ect-results-tools/query_result_5.csv` |
| `HCP_ARRAY_THROTTLE` | `100` concurrent tasks |
| `HCP_ARRAY_MAX_JOBS` | `0`: all CSV rows |
| `HCP_ARRAY_LOG_DIR` | `hcp/logs/msh2cortex_array` |

The throttle must be a positive integer. The maximum-job setting must be
nonnegative: `0` submits all rows, and a positive value selects that many rows
at most. Debug mode caps both jobs and concurrency at five, including when the
maximum is `0`, while preserving smaller custom limits. The array shrinks when
fewer CSV rows are available.
`validate_msh2cortex_array.py` counts CSV records correctly even when quoted paths
contain commas or newlines, and checks selected inputs before submission.

Each task defaults to one CPU, 9 GB of memory, and 45 minutes on `short` under
account `p32903`. Resource settings live in `msh2cortex_array.slurm`. Task logs are
`msh2cortex_ARRAYJOB_TASK.out` and `.err` in the configured log directory.

## 1. Prepare inputs.txt

Use the SimNIBS Python environment:

```bash
conda activate simnibs_env
python /projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/prepare_inputs.py \
    --query-path /projects/p32903/Alex2/ect-results-tools/query_hdf5.csv \
    --output /projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/inputs.txt
```

To prepare the meshes on a compute node, use the submission script:

```bash
bash /projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/submit_prepare_inputs.sh
```

The preparation files have separate roles:

| File | Role |
| --- | --- |
| `prepare_inputs.py` | Python preparation logic; can be run directly for debugging. |
| `prepare_inputs.slurm` | Compute-node worker with fixed preparation arguments and Slurm resource settings. |
| `submit_prepare_inputs.sh` | Study configuration, path checks, log-directory creation, and `sbatch` submission. |

Edit the study settings at the top of `submit_prepare_inputs.sh`:
`HCP_QUERY_PATH`, `HCP_DATASETS_ROOT`, `HCP_INPUTS_PATH`, and `HCP_LOG_DIR`.
Environment overrides also work. The default query is
`ect-results-tools/query_hdf5.csv`; output is `hcp/inputs.txt`, and logs are
`hcp/logs/prepare_inputs/prepare_inputs_JOBID.out` and `.err`.

The submitter and worker take no command-line arguments. The submitter exports
the configured paths to the worker, which activates `simnibs_env` and runs
`prepare_inputs.py`. Set `SIMNIBS_CONDA_ENV`, `CONDA_INIT_SCRIPT`, or
`SIMNIBS_PYTHON` to override environment setup. Resource defaults are one CPU,
16 GB of memory, and one hour on `normal` under account `p32903`; edit the
`#SBATCH` directives in `prepare_inputs.slurm` to change them.

Preparation selects only HDF5 rows and deduplicates their paths. It matches each
subject using both `dataset_root` and `model_type_dir`: original data use
`STU00225089/m2ms`, SynthSR data use `STU00225089/synthsr/m2ms`, and both retain
the `skin_single` or `skin_double` subdirectory.

Missing meshes are exported with `../hdf5_to_msh.py` to the same directory and
basename as their HDF5 source. Existing `.msh` files are reused. No cortical
projection runs during preparation.

Despite its `.txt` extension, `inputs.txt` is CSV with these two columns:

```csv
subject_msh,m2m_dir
/path/to/step_0/tdcs_uq_gpc.msh,/path/to/skin_double/m2m_subj-cat-012-001
```

Add `--limit 1 --dry-run` to preview preparation without exporting meshes or
writing the CSV.

## 2. Run msh2cortex

```bash
bash /projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/run.sh \
    /projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/inputs.txt
```

The runner reads only the prepared CSV and calls
[`msh2cortex`](https://simnibs.github.io/simnibs/build/html/documentation/command_line/msh2cortex.html)
for each row, using the mesh's parent directory for both outputs:

```bash
msh2cortex -i SUBJECT_MSH -m M2M_DIR \
    -o STEP_DIR/subject_overlays -f STEP_DIR/fsavg_overlays
```

Add `--dry-run` to print the commands. To debug the runner directly, use
`python /projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/run.py /projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/inputs.txt --dry-run`.
