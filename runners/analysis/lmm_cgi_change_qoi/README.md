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

Set `GLOBAL_FIELD_NORMALIZATION=raw`, `normalized`, or `both` to select the
field representation. The default `as-is` uses the saved preparation values
and keeps existing output names. Explicit modes append `_raw` or `_normalized`
to each analysis name; `_log` follows that suffix for log-link analyses.

```bash
GLOBAL_FIELD_NORMALIZATION=both LINK_FUNCTIONS="identity log" SEX_EFFECT=both \
  sbatch --export=ALL runners/analysis/lmm_cgi_change_qoi/run_lmm.sh "$MASTERS_TSV"
```

Normalized models use `E = ROI / <field_name>_brain_mean`, then compute
`E:ef_sf` from that quotient and the saved factor. The denominator is the
existing atlas-specific global mean, including for trimmed means and
percentiles. Source masters are unchanged. A source already divided by its
global mean can be reused by `normalized` without another division; `raw` and
`both` require an unnormalized source. Invalid or unavailable divisors fail
preflight before creating the batch. CAB-NP masters missing the global scalar
must first be rebuilt from their saved extraction QOI. Results and reports
identify the effective representation with `normed_global_field`.

The existing model presets include baseline CGI, `ef_sf`, regional E-field,
`E:ef_sf`, age, and the selected treatment of sex, with matching null models.
`SEX_EFFECT=both` fits the fixed-sex and random-sex variants. To fit only the
random-sex mixed model:

```bash
SEX_EFFECT=random sbatch runners/analysis/lmm_cgi_change_qoi/run_lmm.sh "$MASTERS_TSV"
```

Identity is the default Gaussian mean link. To compare it with Gaussian/log
for both sex treatments using the same saved masters:

```bash
LINK_FUNCTIONS="identity log" SEX_EFFECT=both \
  sbatch runners/analysis/lmm_cgi_change_qoi/run_lmm.sh "$MASTERS_TSV"
```

The additional directories end in `_log`; identity names stay unchanged. Log
fits use the Python/SciPy Gaussian maximum-likelihood backend, including
numerical marginalization of random sex intercepts. This changes the mean
link, not the outcome: zeros and negative changes are retained. The Gaussian
approximation does not enforce CGI's bounded support. See the model guide
for inference and prediction-bound diagnostics.

`run_lmm.sh` uses its settings and the supplied master registry. It does not
read the formula-experiments JSON. Custom full/null formulas can be set together
using `FORMULA` and `NULL_FORMULA`. For different sex treatments in the same run,
set exact pairs independently:

```bash
export FIXED_FORMULA='cgi_change ~ cgi_start + ef_sf + E + E:ef_sf + age + C(sex)'
export FIXED_NULL_FORMULA='cgi_change ~ cgi_start + electrode_placement + age + C(sex)'
export RANDOM_FORMULA='cgi_change ~ cgi_start + ef_sf + E + E:ef_sf + age'
export RANDOM_NULL_FORMULA='cgi_change ~ cgi_start + electrode_placement + age'
LINK_FUNCTIONS='identity log' SEX_EFFECT=both \
  sbatch --export=ALL runners/analysis/lmm_cgi_change_qoi/run_lmm.sh "$MASTERS_TSV"
```

Each selected sex treatment uses its own override pair, otherwise the shared
pair, otherwise its existing preset. Always provide both formulas in a pair.
Custom formulas are literal: the runner does not add or remove `C(sex)` for you.
The example preserves the existing nonnested full/null predictor choices.

Random-sex models reject fixed designs that already represent every sex-level
intercept, including `C(sex)` alongside the usual intercept. Such a model's
random sex variance is structurally redundant under ML. The ordinary intercept
alone is valid. Both full and null designs are checked; the random
`age_sex_interaction` preset is also rejected because it inserts `C(sex)`.
Explicit sex-specific slopes may be used when their design passes this check.

Before creating a batch, the launcher runs one complete design dry run per
source master and selected normalization, bounded by `SLURM_NTASKS`. These
checks are independent of the Gaussian link. Preparation reads and validates each input again before freezing
the actual run. Formula syntax, independence assumptions, and statistical
diagnostics are documented in the [LMM workflow](../../../docs/HCP_LMM_README.md).

## Missing ROI measurements

Use `MISSING=per-feature` when the supplied master retains unavailable ROI
measurements as `NaN`:

```bash
MISSING=per-feature sbatch --export=ALL \
  runners/analysis/lmm_cgi_change_qoi/run_lmm.sh "$MASTERS_TSV"
```

Each ROI is fitted using its observed E-field values. All source ROI columns
and clinical rows remain in the saved master; no measurements are imputed.
Fit statuses record the input, used, and missing observation counts. Empty or
insufficient ROI designs produce explicit failure records and unavailable
statistics while the other ROI fits continue. Clinical covariates, infinite
E-field values, and negative E-field values still receive strict validation.

Each full model and its null/reference model use exactly the same observations.
Null fits are reused only for identical clinical cohorts, and AIC/model
comparisons retain those cohort identities. `MISSING=error` remains the default
for existing workflows. The CAB-NP block in `runners/analysis/full/main.sh`
selects `per-feature` for both LMM and Spearman.

## Full/null hypothesis comparisons

Two simple submission scripts contain their own master path and exact formula
pairs. Edit those settings in the selected script, then run it with Bash:

```bash
bash runners/analysis/lmm_cgi_change_qoi/run_lmm_nested.sh
bash runners/analysis/lmm_cgi_change_qoi/run_lmm_nonnested.sh
```

Each script submits one existing `run_lmm.sh` job with both Gaussian links and
both sex treatments. The nested pair removes `E` and `E:ef_sf` from the full
model while retaining baseline CGI, `ef_sf`, age, and fixed sex where applicable.
The nonnested pair instead uses baseline CGI, electrode placement, age, and
fixed sex where applicable in the null. Both retain the current full model.
These wrappers submit jobs themselves; do not submit the wrappers with `sbatch`.

They enable `MODEL_COMPARISON=auto`. The pipeline checks the actual Patsy design
spaces on the shared full/null rows. A strict nested null receives a partial
F-test; distinct nonnested spaces receive Davidson–MacKinnon J-tests in both
directions. Equivalent designs and reverse nesting receive explicit unavailable
results. This option defaults to `none` in the ordinary runner and is also
available as `--model-comparison auto` in the Python and staged interfaces.

These classical tests are available only for Gaussian/identity with fixed sex.
The log-link and random-sex fits remain in the outputs with an explicit
unavailable reason and empty test statistics. Comparison validity is checked
separately from coefficient Wald inference and AIC eligibility.

The F-test compares the specified pair using residual sums of squares and
residual degrees of freedom. It does not change the pipeline's existing ML
variance estimates or normal-Wald coefficient p-values. The J-test's
`full_into_null` direction tests the maintained null by adding the full model's
fitted predictions; `null_into_full` tests the maintained full in reverse.
Each direction has its own signed t-statistic, two-sided p-value, residual
degrees of freedom, and availability reason. Both directions can reject, and
neither direction can reject; no automatic winning model is assigned.
The J-test's statistical justification is asymptotic, even though the auxiliary
regression p-value uses a Student-t distribution. The directional convention
matches [statsmodels `compare_j`](https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.compare_j.html).

Enabled runs add `model_comparisons.csv` per analysis and per worker, plus
`comparison_*` columns in `fit_status.csv`. Formula, full/null model identities,
sample size, design ranks, and residual sums of squares accompany the statistics.
Worker receipts cover the additional artifacts. Existing coefficient and AIC
outputs retain their meanings. The current `report.py` command remains usable,
and its complete `lmm_fits.csv` export retains the comparison columns. The HTML
tables do not yet display the new comparison statistics. Comparison p-values
are not included in coefficient FDR calculations.

## Multiple formulas in one job

Use `run_lmm_multiple.sh` to read the named experiments from
[`hcp_lmm_formula_experiments.json`](../../../resources/config/hcp_lmm_formula_experiments.json)
and run every experiment across the same master registry:

```bash
# Inspect all names, formulas, sex treatments, and commands without writing outputs.
bash runners/analysis/lmm_cgi_change_qoi/run_lmm_multiple.sh "$MASTERS_TSV" --dry-run

# Submit one job. Each analysis prepares, fits, and finalizes within this job.
sbatch --ntasks=8 --mem=2G \
  runners/analysis/lmm_cgi_change_qoi/run_lmm_multiple.sh "$MASTERS_TSV"
```

`--config /path/to/experiments.json` selects another list; exported
`FORMULA_CONFIG` is the equivalent environment setting. The default is the
existing repository JSON. The master registry supplies all source paths and
atlas labels, replacing the JSON's legacy single `master_path` and `atlas`.
The original JSON file is preserved with the batch for provenance.

Each experiment's `formula`, `null_formula`, and explicit `sex_effect` are
honored. **The current JSON sets all eight experiments to fixed sex.** To
request another treatment, change the applicable experiment's `sex_effect` to
`random` or `both`. An omitted sex setting uses exported `SEX_EFFECT`, falling
back to `both`. Explicit formulas describe the fixed part exactly:
`sex_effect=random` adds a sex random intercept and does not remove `C(sex)`
from a supplied formula. A supplied fixed design that already spans all sex
intercepts is rejected during design validation. Preset Boolean options can be used instead of an
explicit formula pair when automatic sex-specific fixed terms are desired.

An experiment's explicit `link_function` takes precedence. Otherwise exported
`LINK_FUNCTIONS` selects links, followed by the JSON's shared `link_function`,
then `identity`. For both links:

```bash
LINK_FUNCTIONS="identity log" sbatch --export=ALL --ntasks=8 --mem=2G \
  runners/analysis/lmm_cgi_change_qoi/run_lmm_multiple.sh "$MASTERS_TSV"
```

Both JSON formula drivers accept shared or experiment-level
`global_field_normalization` (`as-is`, `raw`, `normalized`, or `both`). Each
experiment's setting wins, followed by exported `GLOBAL_FIELD_NORMALIZATION`,
then the shared JSON setting, then `as-is`. For example, a shared
`"global_field_normalization": "both"` compares each formula with raw and
normalized fields. The same normalization suffixes precede `_log`, and the
expanded plan records the selected mode for every analysis.

Nine masters and eight experiments produce 72 analyses for one link, or 144
for both links when no experiment overrides the shared link selection.
`GLOBAL_FIELD_NORMALIZATION=both` doubles those counts. Each
sex treatment is fitted within its analysis. Formula names are appended to
the original atlas/statistic name; log runs additionally end in `_log`.
Every analysis has separate stdout/stderr logs under the new batch's `logs/`.

All names, formula syntax, source registry rows, and overlapping duplicate
models are checked before creating a batch. `--dry-run` performs this planning
validation; it does not read the numerical predictors to validate their global
divisors or model designs. Each worker validates its requested normalization,
complete data, and design before fitting. Consequently an invalid divisor can
leave a staged formula-batch plan and logs, but no fits for the failed worker.
`--prepare-only` exports the designs without numerical fits. Neither mode
submits jobs. Formula arguments are passed literally, without shell evaluation.

Outputs are grouped under a fresh `lmm_multiple_<timestamp>_<job_id>/` batch,
with `plan.json`, the input JSON/registry copies, source-only `masters.tsv`,
expanded `analyses.tsv`, and the usual `lmm/<analysis>/` results. Generate one
report for the entire batch using the existing interface:

```bash
python cli/postprocessing/report.py --lmm-run /path/to/lmm_multiple_<timestamp>_<job_id>
```

Formula identities remain separate in report tables, matrices, forest plots,
and stability summaries. The normal optional FDR family still spans included
formula variants. Only outer master/formula/link analyses run concurrently;
the script uses one bounded `SLURM_NTASKS` pool, one CPU per step, and no child
job submissions. Size the allocation for the complete formula workload using
the runtime guidance below.

## Settings and outputs

| Variable | Default or purpose |
| --- | --- |
| `RESULTS_ROOT` | `/projects/p32903/Alex2/results/analysis/lmm_cgi_change_qoi` |
| `MASTERS_TSV` | Required registry if no positional TSV is supplied |
| `FIELD_NAME` | `magnE_mean` |
| `SEX_EFFECT` | `both`, `fixed`, or `random` |
| `GLOBAL_FIELD_NORMALIZATION` | `as-is` (default), `raw`, `normalized`, or `both` |
| `LINK_FUNCTIONS` | Space-separated `identity` (default), `log`, or `identity log` |
| `MODEL_COMPARISON` | `none` (default) or `auto`; partial F/nonnested J for identity/fixed fits |
| `FORMULA`, `NULL_FORMULA` | Optional paired full/null formulas |
| `FIXED_FORMULA`, `FIXED_NULL_FORMULA` | Exact fixed-sex pair, overriding the shared pair |
| `RANDOM_FORMULA`, `RANDOM_NULL_FORMULA` | Exact random-sex pair, overriding the shared pair |
| `SIMNIBS_PYTHON` | Optional explicit Python; otherwise activate `simnibs_env` |

Each submission reserves a fresh batch directory:

```text
<RESULTS_ROOT>/lmm_<timestamp>_<job_id>/
    masters.tsv
    input_masters.tsv
    analyses.tsv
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
`analyses.tsv` lists the fitted variants with atlas, statistic, source master,
normalization mode, link, and Gaussian family. Feed the batch directory to the ordinary report
generator; its arguments do not change when both links are present.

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

The shell runner uses `SLURM_NTASKS` as its concurrency limit. Each master/link entry,
such as `hcp_cortex_mean` or `hcp_cortex_trimmean_5`, runs in a separate
process. Up to eight masters run at once in this example. Each master's
preparation, fitting, and finalization run sequentially in that process; the
computation entrypoint is unchanged. Every analysis keeps its own existing
result directory.

Each master uses a one-task, one-CPU `srun` step inside the same allocation;
there are no child jobs. Numerical library threads stay at one per process.
Step memory is shared within the job's total allocation. The example requests
16 GB total for eight workers; `--mem` is a job allocation, not a per-worker
setting. The default remains one worker; current memory/time defaults are the
script's `#SBATCH` directives.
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

For a standalone log run, add `--link-function log --atlas mni_yeo2011` and
choose a fresh analysis name. The explicit atlas also supports standalone
report discovery without guessing from a link-suffixed name.

Log mixed-model fits require repeated adaptive integrations and can take
longer than identity fits. Measure representative fits before choosing an
allocation; increasing `--ntasks` changes outer concurrency, not the fitting
algorithm or its accuracy. Numerical integration and fitting remain serial.

One 2026-12-10 synthetic benchmark used 35 courses, two sex categories, the
default baseline/dose/E-interaction formulas, and one numerical thread. With
imports already loaded, fixed/log (seven coefficients) took 0.026 seconds and
random/log (six coefficients) took 3.62 seconds; both passed likelihood and
inference checks. This is one fixture, not a production timing guarantee.
At that illustrative mixed-fit rate, 360 ROIs across 12 configurations would
take about 4.3 hours for the random/log portion of one analysis, before nulls,
fixed-sex fits, exports, and I/O. Choose walltime and partition for the measured
workload and the slowest master/link unit; outer concurrency cannot accelerate
that unit's serial ROI loop. The existing scheduler defaults are unchanged.

