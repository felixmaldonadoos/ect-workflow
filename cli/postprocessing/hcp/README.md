# Cortical overlays

Prepare the inputs and run the projections as two separate steps. All Python
code lives in `.py` files; `run.sh` handles environment setup and launches `run.py`.

## HCP ROI analysis

`analysis.py` processes every mesh in the query CSV and saves its area-weighted
HCP ROI means alongside the query metadata. Submit a single Slurm job with:

```bash
HCP_FIELD_NAME=magnE_mean HCP_CPUS=4 \
    bash /projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/submit_analysis.sh
```

Edit the settings in `submit_analysis.sh` or override them in the environment:

| Setting | Default |
| --- | --- |
| `HCP_FIELD_NAME` | `magnE_mean` |
| `HCP_CPUS` | `1` worker process and allocated CPU |
| `HCP_QUERY_PATH` | `sample.csv` beside `analysis.py` |
| `HCP_RESULTS_ROOT` | `/projects/p32903/Alex2/results` |
| `HCP_ANALYSIS_LOG_DIR` | `hcp/logs/analysis` |

Add `--dry-run` to preview the submission. The wrapper requests `HCP_CPUS` CPUs
and passes the same count to Python. `analysis.slurm` configures the remaining
resources and activates `simnibs_env`; `SIMNIBS_CONDA_ENV`, `CONDA_INIT_SCRIPT`,
and `SIMNIBS_PYTHON` override environment setup. Native math libraries use one
thread per worker. Logs include the Slurm job ID; result CSVs use unique dated
`hpc_YYYYMMDD` directories under the results root.

To run directly in the SimNIBS environment:

```bash
python analysis.py --field-name magnE_mean --cpus 4 \
    --query-path /path/to/query.csv --results-root /path/to/results
```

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
`magnJ_lh.V1` and `magnJ_scaled_lh.V1`. The scaled value is the raw value times
`ef_sf = pulse_width_ms * frequency_hz * percent_charge`, using the recorded
units. This represents session 2, rather than a whole-course aggregation.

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
- `configurations/configuration_0001.csv`, etc.: one wide table per configuration.
- `match_summary.csv`: configuration identifiers, counts by match status, and
  the relative path to each configuration table.
- `unassigned_clinical_series.csv`: clinical series absent from every dataset,
  written with headers even when no series are unassigned.

To regenerate the tables using the existing launcher, run
`bash prep_clinical_table.sh` from the `hcp` directory. Each run creates a new
output directory, preserving earlier preparations.

The launcher does not forward a subject-scan map. To resolve multiple modeled
scans, run Python directly in `simnibs_env` and supply the explicit map:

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

Datasets are analyzed separately by default. To pool all source datasets within
each otherwise identical simulation configuration and skip permutations:

```bash
bash /projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/correlations.slurm \
    --all-datasets --skip-permutations
```

Alternatively set `HCP_ALL_DATASETS=true` (`false` by default). The flag produces
pooled results only; omitting it produces separate dataset results only. Pooling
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
`feature_atlas_metadata_json` JSON list containing `roi_name` and retained
source fields for each feature in that order.

Edit the settings at the top of `correlations.slurm` or pass CLI overrides such as
`--master-path /path/to/master.csv` and `--output-dir /path/to/new_run`.
`SIMNIBS_PYTHON` bypasses Conda activation when selecting an interpreter directly.
`HCP_SCRIPT_DIR` overrides the source directory used to find the Python command,
including when Slurm executes its copied script.

To submit a single job instead of running locally, create its log directory
before calling `sbatch`:

```bash
mkdir -p /projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/logs
sbatch /projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/correlations.slurm --skip-permutations
```

The batch directives specify the working directory; relative log paths resolve
beneath it as `logs/hcp_spearman_<job_id>.out` and `.err`. No per-job directory is
needed.
These directive paths stay fixed when `HCP_SCRIPT_DIR` is overridden.
It analyzes raw and scaled values separately and writes
separate CSVs, compressed audit arrays, and a completion manifest to a unique
directory beside the master. See [HCP correlation details](../../../docs/HCP_CORRELATIONS_README.md).
The HCP adapter implements dataset grouping before calling the atlas-neutral
numerical engine; the engine and Yeo behavior remain unchanged. The
`--all-datasets` extension received static syntax checks only; no tests,
correlation runs, or jobs were executed for that extension.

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
Region-label support received static syntax checks only; no tests, saved-run
annotation, correlation runs, or jobs were executed for that extension.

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
