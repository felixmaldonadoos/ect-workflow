# HCP ROI series models

The HCP runner reads the existing clinical master and fits one model per labeled
ROI and simulation configuration using its saved session-2 exposures.
Each treatment course is an independent observation. Patient IDs
remain observation keys and provenance; these models contain no patient effects
or adjustment for repeated courses from the same person.

## Gaussian identity and log links

Preparation accepts `--link-function identity|log`; omission preserves the
existing Gaussian/identity OLS and MixedLM implementations. Both fixed and
random sex treatments support Gaussian/log through the Python/SciPy backend.
The fixed formulas, Patsy terms, source rows, and unscaled predictors stay the
same. Formula experiment JSON accepts shared `link_function` and an optional
per-experiment override. Optional `atlas` identifies standalone report inputs.

With log, the conditional mean is `exp(X beta + b_sex)`; fixed-sex models have
no random intercept. This is not regression on `log(cgi_change)`. Genuine zeros
and negative observations remain in the fit. Gaussian residual variability is
constant on the response scale. The mean must be positive, so the log model
cannot express an expected worsening or exactly zero expected change.

CGI start/end are bounded 1–7 scores. At baseline `s`, the change score lies in
`[s-7, s-1]`, with an overall range of -6–6. The Gaussian models are working
approximations to this bounded score. Log fitted-mean diagnostics flag bound
violations without clipping. Random-model diagnostic means average `exp(b)`
over the fitted posterior for each observed sex category; they are not
`exp(E[b])` or population-marginal effects.

Log fits use ML with all Gaussian constants, analytic scores and observed
information, and deterministic multistart L-BFGS-B. Mixed likelihoods integrate
each independent sex intercept using serial adaptive quadrature split across
all posterior modes. Final likelihood and score evaluations use tighter
integration tolerances. Coefficient inference is asymptotic normal Wald on
the log-mean scale and includes nuisance variances in the covariance calculation.
Fixed fits use nonlinear least-squares starts and observed-information Newton
polishing after L-BFGS-B to meet the saved score tolerance. Backend version 2
also constructs and polishes an exact-zero-variance candidate for random
models using their own fixed design. Its complete score must satisfy the
boundary variance condition; interior starts remain available and candidates
are compared using tightly evaluated likelihoods. Raw optimizer success,
validated convergence, and polishing diagnostics are saved separately. Numerically
unidentified or escaping means fail a `1e-10` information-conditioning gate;
the historical identity diagnostics are unchanged.

Sex variance at or below `1e-8` is flagged as a boundary. Such a random fit can
retain verified likelihood and provisional AIC, while coefficient Wald
inference remains unavailable. Numerical integration, stationarity, escaping
parameters, and covariance failures remain visible separately. Nominal AIC
counts are fixed coefficients plus residual variance, and additionally sex
variance for random models. Cross-link AIC rankings are not generated.

Use the [multi-master runner](../runners/analysis/lmm_cgi_change_qoi/README.md)
with `LINK_FUNCTIONS="identity log"` for a comparison batch. Its `analyses.tsv`
registry identifies variants without duplicating the source-master registry.
The existing HTML/CSV/PDF report command reads both links from that batch.

## Build a 360-parcel clinical master

Use the standalone preparation launcher with an existing fsaverage mesh query
after `msh2cortex`. It extracts individual HCP parcel values and creates the
clinical master for LMM in one Slurm job. The bundled atlas provides 180
parcels per hemisphere, or 360 labeled ROIs. Submit the preparation with
normalization by the cortical surface mean in one command:

```bash
HCP_QUERY_PATH=/path/to/fsaverage_query.csv \
HCP_CLINICAL_PATH=/path/to/clinical.xlsx \
HCP_ROI_LEVEL=parcel \
HCP_NORMALIZATION_COLUMN=magnE_mean_brain_mean \
  bash /projects/p32903/Alex2/ect-workflow/cli/postprocessing/hcp/make_clinical_master.sh
```

Add `--dry-run` to preview the submission and both stages; `--local` runs them
synchronously on the current host. Empty or unset `HCP_NORMALIZATION_COLUMN`
disables normalization. Input, interpreter, and Slurm settings match
`main_ctx.sh`; `HCP_ROI_LEVEL=parcel bash main_ctx.sh --master-only` is the
equivalent entry point. The standalone wrapper defaults to parcel mode.
Set `HCP_ROI_LEVEL=cortex` explicitly to extract the 44 larger groups instead.
See the [preparation README](../cli/postprocessing/hcp/README.md) for those settings.

Each run creates a fresh extraction directory under `HCP_RESULTS_ROOT`, with
`magnE_mean_all.csv` and `clinical/magnE_mean_clinical_master.csv` for the
default parcel mode and field. The configuration tables, `roi_labels.csv`, and
matching reports accompany the master.
`parcel_master_complete.txt` records successful completion and the exact master
path, which the launcher also prints. Use that path for a subsequent LMM run:

```bash
bash /projects/p32903/Alex2/ect-workflow/cli/hcp/submit_lmm.sh \
  hcp_360_models --master-path /path/to/new_extraction/clinical/magnE_mean_clinical_master.csv \
  --dry-run
```

Omit `--features` to model all 360 labeled parcels in that master. Original IDs
such as `lh.V1`, `rh.V1`, and `lh.7PL` remain the feature identifiers; they are
not replaced by cortex-group IDs. The adjacent `roi_labels.csv` provides the
readable HCP names and atlas metadata, for example `lh.V1` maps to
`Primary_Visual_Cortex_L`; `roi_org` is the original ROI ID and `x` is its
unscaled master column, such as `magnE_mean_lh.V1`. LMM outputs currently retain the original feature ID
in `feature_id` and `roi_name`; use the lookup to display readable labels.
Unknown `lh.???`/`rh.???` placeholders are excluded from the lookup and modeling.
The bundled label source is `atlases/hcp/HCP-MMP1_UniqueRegionList.csv`;
`HCP_REGION_LABELS_PATH` or preparation's `--region-labels` selects another file.

For multiple formulas, set the experiment JSON's `master_path` to this same
file. The preparation launcher stops after producing the master and its reports;
model preparation and fitting use the commands below.

## Run multiple formulas

For one Slurm job across a shared master registry, use
[`run_lmm_multiple.sh`](../runners/analysis/lmm_cgi_change_qoi/run_lmm_multiple.sh).
It reads the existing experiment JSON and runs each named formula for every
registered atlas/statistic master, with one bounded outer pool and one
report-compatible batch. See the [multi-formula usage](../runners/analysis/lmm_cgi_change_qoi/README.md#multiple-formulas-in-one-job)
for dry-run, link selection, per-experiment sex settings, and provenance.
The experiment driver below remains available for separate staged jobs.

Use `cli/hcp/formula_experiments.py` to describe several full/null formula pairs
in JSON and produce one independently named run per experiment. The checked-in
`resources/config/hcp_lmm_formula_experiments.json` contains eight explicit
fixed-sex examples covering baseline CGI on/off, `E:ef_sf` on/off, and
`age * C(sex)` on/off. The list is editable: arbitrary supported full/null
formulas can be added, rather than selecting only these eight combinations.

From the repository root, in the analysis environment:

```bash
export RESULTS_DIR=/projects/p32903/Alex2/results
python cli/hcp/formula_experiments.py \
  --config resources/config/hcp_lmm_formula_experiments.json \
  --analysis-prefix hcp_formulas_20261206 --submit
```

`--submit` queues a preparation Slurm job for each experiment in order. Each
experiment is submitted as soon as its lightweight path, name, and formula
checks pass. The driver does not preview every experiment's numerical designs
before scheduling the first job. Each queued preparation job validates its
source data and designs, fits the shared nulls, and schedules its model array
and dependent finalization.
An experiment named `baseline_on_ef_off_age_sex_on` gets the output name
`hcp_formulas_20261206_baseline_on_ef_off_age_sex_on` under `RESULTS_DIR/lmm/`.

Use `--dry-run` for full local previews of every experiment:

```bash
python cli/hcp/formula_experiments.py \
  --config resources/config/hcp_lmm_formula_experiments.json \
  --analysis-prefix hcp_formulas_preview_20261206 --dry-run
```

Preview is also the default when no execution mode is supplied. It validates
the JSON, formula syntax, source path, experiment names, and every planned
data/design through launcher dry runs. It prints a JSON plan with formulas,
resolved model specifications, output names, and exact command arrays, without
writing run files or submitting jobs.

Each experiment defines a name, sex backend, full formula, and null formula,
for example:

```json
{
  "name": "baseline_and_age_by_sex",
  "sex_effect": "fixed",
  "formula": "cgi_change ~ cgi_baseline + ef_sf + E + age * C(sex)",
  "null_formula": "cgi_change ~ cgi_baseline + ef_sf + age * C(sex)"
}
```

`cgi_baseline` aliases the saved `cgi_start` column. `age * C(sex)` expands to
age, categorical sex, and their interaction. Formula strings describe the
fixed part exactly; the core normalizes equivalent syntax for model identities.
With the default identity link, `sex_effect="fixed"` selects Gaussian OLS.
With log, it selects Gaussian/log ML. `"random"` adds the existing sex
variance component to the supplied fixed part. Patient effects are excluded.
Both formula strings must be supplied together. A shared null cannot contain
the parcel variables `E` or `E_x_ef_sf`.

The main `cli/postprocessing/lmm.py` interface and staged preparation also
accept `--fixed-formula`/`--fixed-null-formula` and
`--random-formula`/`--random-null-formula`. Each selected sex treatment uses its
own complete pair, otherwise the shared pair, otherwise the preset. Exact
resolved options are saved in `formula_options_by_sex`; the legacy shared
`formula_options` remains readable. Preparation retains the same treatment
courses across sex models and validates the union of required clinical
covariates without adding those covariates to another model's formula.

For random sex, validation rejects a fixed design that already spans every
sex-category intercept. An intercept plus `C(sex)`, `age*C(sex)`, or a complete
set of sex dummies conflicts with the random-sex intercept specification.
The ordinary fixed intercept alone is valid. The random age-sex interaction
preset is rejected; an explicit sex-specific slope formula can be supplied
when its actual design passes the guard. Fixed-sex interaction models remain
supported. Formula metadata from historical runs is still readable.

The top-level JSON provides `master_path`, `field_name`, `all_datasets: true`,
and `experiments`. Relative master paths resolve beside the JSON file. Optional
`features: ["lh.V1", "rh.V1"]` at the top level or within an experiment limits
the ROI list for a pilot. Omit it to use all labeled ROIs in the master
(360 parcels or 44 cortex groups with the bundled atlas). Duplicate
experiment names, unknown options, and malformed formulas are rejected during
configuration parsing. Each launcher checks its run name before scheduling;
source-content and numerical design validation occur in the preparation job.

The Python API exposes the same planning/execution split:

```python
import sys
sys.path.insert(0, "cli")
from hcp.formula_experiments import (
    load_experiment_config, build_experiment_plan, execute_experiment_plan,
)

config = load_experiment_config("resources/config/hcp_lmm_formula_experiments.json")
plan = build_experiment_plan(config, "hcp_formulas_20261206")
preview = execute_experiment_plan(plan)  # full local previews; no jobs or files

submit_plan = build_experiment_plan(config, "hcp_formulas_run_20261206", mode="submit")
submissions = execute_experiment_plan(submit_plan)  # queues each preparation job
```

`--prepare-only` runs each experiment's design preparation once on the current
host, exporting inputs and designs without fitting or jobs. `--submit` queues
the preparation jobs directly. Both modes are mutually exclusive with
`--dry-run`. Each experiment retains its own manifest, formula identities,
cohort hashes, and full/null results. Submission receipts retain accepted job
IDs if a later experiment fails to submit.

## Inputs and models

The default input is
`/projects/p32903/Alex2/results/hpc/hpc_20261202/clinical_20261203_033426/magnE_mean_clinical_master.csv`.
Its sibling configuration tables and matching/unassigned-series reports remain
the preparation record. The LMM workflow reuses this saved preparation directly;
it does not reread the raw ROI master, load a clinical workbook, or rematch scans.

The saved master contains the eligibility selection (`in_stim == True` and
`batch_num > 0`) and session-2 settings/placement for each
`(person_id, series_num)`. It retains the modeled scan, exact mesh path, source
dataset, and any conditional BL/BT fallback. ROI values and clinical covariates
are read from the saved CSV; referenced mesh, HDF5, and m2m assets are not opened.

`cgi_change = cgi_start - cgi_end`, so positive values indicate improvement.
The formula alias `cgi_baseline` refers to this same saved baseline column.
`E` is the unscaled ROI value saved by clinical preparation. By default this
is the raw parcel mean. Preparation with
`--normalization-column magnE_mean_brain_mean` instead saves `E_roi / divisor`
under the same ROI column names; the model uses that saved quotient directly.
The divisor can be any numeric non-ROI column using its final joined name,
including `_cgi`/`_stim` suffixes. Preparation records
`normalization_method=none|divide` and `normalization_column` in the master
and match summary. Its `magnE_mean_brain_mean` scalar is the area-weighted mean
over all left/right cortical surface nodes, including unknown and unassigned
nodes. It remains available as source metadata or a custom-formula covariate,
and is not added to the automatically selected ROI features. Older QOI tables
without the extracted `brain_mean` must be re-extracted before preparation.

`ef_sf` is the electric field scale factor,
`pulse_width_ms * frequency_hz * percent_charge`, using the recorded units.
The `E:ef_sf` term uses the product of these session-2 values. It represents
the parcel field multiplied by the saved electric field scale factor.

The default preset uses continuous age, baseline CGI, the scale-factor main
effect, E, and E by scale-factor interaction:

```text
Fixed-sex full (Gaussian OLS):
  cgi_change ~ cgi_start + ef_sf + E + E:ef_sf + age + C(sex)
Fixed-sex null (Gaussian OLS):
  cgi_change ~ cgi_start + ef_sf + age + C(sex)

Random-sex full (LMM):
  cgi_change ~ cgi_start + ef_sf + E + E:ef_sf + age + (1 | sex)
Random-sex null (LMM):
  cgi_change ~ cgi_start + ef_sf + age + (1 | sex)
```

Full and null models use the same course cohort and maximum likelihood for AIC.
Only the two E-related terms are removed from the null. The random-sex model
has two observed sex groups; variance estimates can lie at the boundary and
must be interpreted using the exported diagnostics.

Optional `--model-comparison auto` compares each fitted ROI with its matching
saved null on the identical course rows. Gaussian/identity with fixed sex uses
a partial F-test when the null design is a strict subspace of the full design,
or directional Davidson–MacKinnon J-tests when neither design contains the
other. The design matrices determine this relationship, rather than formula
text. Equivalent designs, reverse nesting, failed comparison checks, log links,
and random sex have explicit unavailable results. All four model variants are
still fitted when requested. The default `none` leaves comparisons disabled.

F uses the reduction in residual sum of squares divided by the number of added
independent columns, relative to `RSS_full / (n - rank_full)`. Existing ML
variance and normal-Wald coefficient inference are unchanged. Each J direction
adds the alternative model's fitted predictions to the maintained design and
tests that added coefficient with the auxiliary regression's residual degrees
of freedom. `full_into_null` tests the maintained null; `null_into_full` tests
the maintained full. Both or neither may reject. These classical OLS tests
assume independent, homoscedastic observations; the pipeline still has no
patient random effect. The J-test has asymptotic justification; its exported
p-values use the auxiliary regression's Student-t calculation.

Enabled runs save `model_comparisons.csv`, additive `comparison_*` fit-status
columns, and comparison artifact hashes in worker receipts. Comparison settings
are separate from model/cohort identity, coefficient inference, and AIC. The
two hard-coded submission wrappers and interpretation are documented in the
[runner guide](../runners/analysis/lmm_cgi_change_qoi/README.md#fullnull-hypothesis-comparisons).

Explicit formula pairs replace this preset. As an optional shorthand, an
experiment without `formula` and `null_formula` may set `include_baseline`
(default true), `include_ef_interaction` (true), and `age_sex_interaction` (false).
The launcher exposes the same controls as `--baseline`/`--no-baseline`,
`--ef-interaction`/`--no-ef-interaction`, and `--age-sex-interaction`.
Use the full/null pair interface for programmable formula lists; preset options
cannot be mixed with explicit formulas within one JSON experiment.

The launcher pools original and SynthSR datasets while retaining every other
configuration dimension. The saved master supplies 12 pooled configurations:
both skin models, `step_0` and `step_9`, and thresholds 80, 90, and 95 at `asf_5`.
The two unknown parcels, `lh.???` and `rh.???`, are excluded explicitly, leaving
360 parcels. The current cohort has 35 courses from 26 people: 16 courses from
11 people in the original dataset and 19 courses from 15 people in SynthSR.
Pooling requires nonoverlapping course keys across datasets. Dataset membership
is retained as provenance and is not an additional model covariate.

New HCP preparations record `roi_level="parcel"`; the specified saved master
uses legacy parcel semantics because that column is absent. Mixed parcel/cortex
inputs are rejected. This input contains parcels and does not generate cortex models.

## Prepare and submit

Set the existing results root and choose a fresh analysis name. Outputs are
created below `RESULTS_DIR/lmm/<analysis-name>/`; existing runs are refused.

```bash
export RESULTS_DIR=/projects/p32903/Alex2/results

# Validate inputs and preview the complete submission without files or jobs.
bash /projects/p32903/Alex2/ect-workflow/cli/hcp/submit_lmm.sh \
  hcp_session2_20261203 --dry-run

# Create clinical/design exports only, without fitting or submitting jobs.
bash /projects/p32903/Alex2/ect-workflow/cli/hcp/submit_lmm.sh \
  hcp_session2_design_20261203 --prepare-only

# Queue preparation, which fits shared nulls and schedules model fits and AIC.
bash /projects/p32903/Alex2/ect-workflow/cli/hcp/submit_lmm.sh \
  hcp_session2_20261203
```

The normal submission path performs lightweight checks and immediately queues
one preparation controller. It does not run a local numerical preview or fit
null models before submission. The Slurm preparation job validates the master
and all planned designs, creates the scientific run, and fits the shared nulls.
It then submits the model array and dependent finalization and exits without
waiting for those jobs. A preparation error is recorded in its controller
receipt and scheduler logs.

Use a separate name for design preparation and fitting. `--master-path`, `--field-name`, and
`--sex-effect fixed|random|both` override the input/model defaults.
For a single explicit formula pair, quote each formula as one argument:

```bash
bash cli/hcp/submit_lmm.sh hcp_single_formula_20261206 --sex-effect fixed \
  --formula 'cgi_change ~ cgi_baseline + ef_sf + E + age * C(sex)' \
  --null-formula 'cgi_change ~ cgi_baseline + ef_sf + age * C(sex)' \
  --dry-run
```

`--features lh.V1 rh.V1` selects an explicit parcel subset for a pilot;
use cortex identifiers such as `lh.cortex_1 rh.cortex_1` with a cortex master.
Omit it for all labeled ROIs in the master. The study launcher enables `--all-datasets`.

The launcher activates `simnibs_env` by default. Set `HCP_LMM_PYTHON` to an
explicit interpreter to bypass activation, or use `HCP_LMM_CONDA_SH` and
`HCP_LMM_CONDA_ENV` to select the Conda installation/environment. Optional
`HCP_LMM_MASTER_PATH` overrides the default clinical-master path. Relative input paths are
resolved from the caller's directory before submission.

The default single run with both sex specifications plans 24 array tasks:
one configuration and sex specification per task. Each fixed-sex example in the
eight-experiment file plans 12 tasks. Preparation, fitting, and finalization
jobs each use one CPU, 2 GB, and a one-hour limit on partition `short`, account
`p32903`. Each array task fits the selected parcels; at most four array tasks
run together.
Native math libraries use one thread per task. A dependent finalization job
runs only after the array exits successfully, combines outputs, and builds AIC
comparisons. Failed model fits or incomplete task outputs remain visible in
the exported status and diagnostics; finalization does not invent estimates.

The initial submitter reserves an operational directory at
`RESULTS_DIR/lmm/submission_logs/<analysis-name>/`. Its `submission.json`
records the preparation job ID and exact command; `controller_status.json`
records controller progress or errors. Preparation logs are
`logs/prepare_<job-id>.out` and `.err` in that directory. A frozen controller
source copy lives under its `runtime/`.

The scientific directory `RESULTS_DIR/lmm/<analysis-name>/` is created by
preparation. Its own `submission.json` records the accepted fit-array and
finalization job IDs, and its `logs/` directory holds their scheduler output.
If finalization submission fails after the array was accepted, that receipt
retains the array ID and error. Existing operational reservations and scientific
runs require a fresh analysis name.

## Outputs and checks

For the three-experiment E-field, dosage, placement, and interaction workflow,
see [Nested F-tests across all atlases](FSCORE_ANALYSIS.md).

The run contains `run.json`, `tasks.json`, `clinical/master.csv`, per-configuration
clinical CSVs, `null/<sex>/<cohort>/` outputs, and `fits/<sex>/<configuration>/`
outputs. Finalization writes combined `fit_status.csv`, `coefficients.csv`,
`null_results.csv`, `summary.json`, `aic/comparisons.csv`, and AIC plots.
Input hashes and matching provenance let
the prepared cohort and exposures be checked against the saved clinical master.
Preparation also freezes the required Python source and CLI workers under the
scientific run's `runtime/`. Both array fits and finalization execute that copy
and verify its hashes. The preparation controller uses the separate operational
snapshot described above, so checkout edits do not change queued preparation
or an already prepared run.
Design preparation exports the planned inputs and designs without parameter
estimation. The clinical master preserves every source configuration before
pooling; each fitted configuration has exactly one observation per course.

Review fit status, convergence, covariance/Hessian diagnostics, and boundary
flags before interpreting coefficients. Wald inference and AIC eligibility are
reported separately. A likelihood fit may remain eligible for AIC when Wald
standard errors are unavailable; such rankings carry their diagnostic caveats.
Nonfinite or invalid likelihood fits are excluded from AIC. Lower AIC is
preferred only among models with compatible outcomes, cohorts, and likelihood
definitions. AIC rankings do not establish statistical significance or causal
effects.

`delta_aic_vs_null` is candidate AIC minus null AIC, so negative values favor
the parcel model. Rankings and weights include the matching null reference
within each configuration and sex specification. A shared null is fitted once
per unique cohort and sex specification, then reused across compatible
configurations; this master needs two null fits.

The CLI also supports individual stages when diagnosing an existing prepared
run:

```bash
python "$RESULTS_DIR/lmm/hcp_session2_20261203/runtime/cli/hcp/lmm.py" \
  fit --analysis-name hcp_session2_20261203 --task-id 0
python "$RESULTS_DIR/lmm/hcp_session2_20261203/runtime/cli/hcp/lmm.py" \
  finalize --analysis-name hcp_session2_20261203
```

Run these with the same `RESULTS_DIR` and analysis environment. The `prepare`
command accepts the same explicit input/model arguments as the launcher; its
`--dry-run` returns a JSON task plan without output creation.
