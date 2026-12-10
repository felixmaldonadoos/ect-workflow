# LMM analyses from a shared master registry

Supply the generated TSV when submitting the job:

```bash
MASTERS_TSV=/projects/p32903/Alex2/results/clinical_masters/masters_20261208_122057_5572368/masters.tsv
sbatch /projects/p32903/Alex2/ect-workflow/runners/analysis/lmm_cgi_change_qoi/run_lmm.sh "$MASTERS_TSV"
```

Both LMM and Spearman accept the same required `masters.tsv`, either as their
only positional argument or through exported `MASTERS_TSV`. An explicit
argument takes precedence. There are no per-atlas path overrides or default
master lists. The job reads the listed CSVs, prepares model inputs, fits every configuration/ROI, then
finalizes coefficients, diagnostics, and AIC comparisons. It does not generate
clinical masters, rematch scans, or submit child jobs.

Source datasets are pooled within each simulation configuration. All ROI
columns use the saved unscaled field values; the existing model computes its
stimulation interaction from `ef_sf`. Values already normalized during master
preparation retain that normalization. The saved scaled columns are not used
as a second feature family for LMM fitting.

The existing model presets include baseline CGI, `ef_sf`, regional E-field,
`E:ef_sf`, age, and the selected treatment of sex, with matching null models.
`SEX_EFFECT=both` fits the fixed-sex and random-sex variants. To fit only the
random-sex mixed model:

```bash
SEX_EFFECT=random sbatch runners/analysis/lmm_cgi_change_qoi/run_lmm.sh "$MASTERS_TSV"
```

Custom full/null formulas can be set together using `FORMULA` and
`NULL_FORMULA`. Formula syntax, model definitions, independence assumptions,
and statistical diagnostics are documented in the
[existing LMM workflow](../../../docs/HCP_LMM_README.md).

## Settings and outputs

| Variable | Default or purpose |
| --- | --- |
| `RESULTS_ROOT` | `/projects/p32903/Alex2/results/analysis/lmm_cgi_change_qoi` |
| `MASTERS_TSV` | Required registry if no positional TSV is supplied |
| `FIELD_NAME` | `magnE_mean` |
| `SEX_EFFECT` | `both`, `fixed`, or `random` |
| `FORMULA`, `NULL_FORMULA` | Optional paired full/null formulas |
| `SIMNIBS_PYTHON` | Optional explicit Python; otherwise activate `simnibs_env` |

Each submission reserves a fresh batch directory:

```text
<RESULTS_ROOT>/lmm_<timestamp>_<job_id>/
    masters.tsv
    input_masters.tsv
    lmm/
        mni_yeo2011_mean/
        hcp_parcel_mean/
        hcp_cortex_mean/
        mni_yeo2011_trimmean_5/
        ...
```

The TSV must contain `atlas`, `roi_statistic`, and `master_path`. Rows launch in
file order and are named `<atlas>_<roi_statistic>`. Relative master paths
resolve against the input TSV directory. All files and statistic descriptors
are validated before outputs are created; duplicate inputs or output names
are rejected. Legacy CSVs without the descriptor are accepted as `mean`.
Each batch saves the original TSV as `input_masters.tsv` and its validated,
absolute-path input list as `masters.tsv`.

Each master directory contains `run.json`, model inputs and task records,
`fit_status.csv`, `coefficients.csv`, `null_results.csv`,
`aic/comparisons.csv`, AIC plots, and `summary.json`. Per-ROI failures and
convergence diagnostics remain explicit in the saved results. The workflow
freezes its source code during preparation and uses that frozen version for
fitting/finalization. Existing results are never overwritten.

Slurm logs are written beside `run_lmm.sh`, as `lmm_<job_id>.out` and `.err`.
Resource requests are defined in the script's `#SBATCH` directives. Override
them with ordinary `sbatch` options.

## Parallel masters in one job

Use `--ntasks` to choose the maximum number of simultaneous atlas/statistic
analyses:

```bash
sbatch --ntasks=8 --cpus-per-task=1 --mem=16G \
  /projects/p32903/Alex2/ect-workflow/runners/analysis/lmm_cgi_change_qoi/run_lmm.sh \
  /projects/p32903/Alex2/results/clinical_masters/masters_20261208_122057_5572368/masters.tsv
```

The shell runner uses `SLURM_NTASKS` as its concurrency limit. Each TSV entry,
such as `hcp_cortex_mean` or `hcp_cortex_trimmean_5`, runs in a separate
process. Up to eight masters run at once in this example. Each master's
preparation, fitting, and finalization run sequentially in that process; the
computation entrypoint is unchanged. Every analysis keeps its own existing
result directory.

Each master uses a one-task, one-CPU `srun` step inside the same allocation;
there are no child jobs. Numerical library threads stay at one per process.
Step memory is shared within the job's total allocation. The example requests
16 GB total for eight workers; `--mem` is a job allocation, not a per-worker
setting. The default remains one worker and the existing 2 GB total request.
Changing only `--cpus-per-task` does not increase the worker count.

Parallel runs write separate stdout/stderr logs to
`<batch>/logs/<atlas>_<roi_statistic>.out` and `.err`. The full validated
registry is saved before any processes start. A failed master makes the job
fail; already running masters finish before the runner exits. The job prints
its completion message only when every master succeeds.

## Run a single master

The reusable Python entrypoint runs the complete workflow on the current host:

```bash
export RESULTS_DIR=/projects/p32903/Alex2/results/analysis/lmm_single_master
python cli/postprocessing/lmm.py \
  --master-path /path/to/magnE_mean_clinical_master.csv \
  --analysis-name yeo2011_models --sex-effect both
```

It writes `RESULTS_DIR/lmm/yeo2011_models/`. Add `--dry-run` to validate and
print the plan without writes/fitting, or `--prepare-only` to export designs
without fitting. Preparation-only runs are complete exports and cannot later
be fitted; use a fresh analysis name for a full run.

Use `--features` for a subset of ROI identifiers, `--separate-datasets` for
separate source cohorts, or `--help` for all options. The same entrypoint
supports the saved Yeo and HCP master column conventions without atlas lookup
files.

