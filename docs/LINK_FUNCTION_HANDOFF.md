# Handoff: add `link_function` to regression runs and reports

Prepared: **2026-12-10**, America/Chicago. The original handoff described future
work. The extension is implemented in the current checkout; the decisions
below are settled. Historical result directories and runtime snapshots remain
read-only inputs to compatibility review.

**2026-12-11 correction:** the single-job `run_lmm.sh` now supports explicit
fixed/random full/null override pairs and validates random designs before any
batch output is created. Custom formulas stay literal; a fixed design spanning
all sex-category intercepts is rejected for random sex. The affected saved
run used `C(sex)` in both sex treatments, plus the random-sex variance component;
it was not driven by the experiment JSON. New manifests save authoritative
`formula_options_by_sex` and shared cohort settings, preserving legacy fallback.

Gaussian/log backend version **2** adds a separately verified exact-zero-variance
candidate with regular Newton polishing, keeping the same score/integration
tolerances, nominal random parameter count, and unavailable boundary Wald
inference. Raw optimizer success and validated convergence are separate saved
diagnostics. Identity numerical methods and historical identities are preserved.
The unchanged report command reads old/new runs, resolves sex-specific formulas,
and separates unavailable inference by convergence status. See the
[runner examples](../runners/analysis/lmm_cgi_change_qoi/README.md) for the four
formula environment variables and submission command.

Correction validation: 98 core/workflow tests plus 32 subtests, 24 numerical
tests, 76 report tests including 14 JavaScript interaction cases, 88 launcher
tests, and 147 additional formula/identity compatibility tests passed. The
two real synthetic integration cases cover the legacy CLI and `run_lmm.sh`
with explicit sex pairs, frozen identity/log fits, and HTML/CSV/PDF generation
through the unchanged report command. No production jobs or historical-result
writes were used.

Implementation validation: **435 targeted tests passed across the validation
runs, plus 237 subtests**, including 10 production-JavaScript filter cases.
The final 75-test affected-suite run passed with a real frozen identity/log ×
fixed/random CLI workflow feeding the unchanged HTML/CSV/PDF report command.
All-failed analyses also generate reports with failed fits visible and empty,
headered coefficient exports. Legacy blank coefficient exports remain readable.
No production jobs, master regeneration, or historical-result edits were used.
See the runner README for the 35-course synthetic runtime benchmark and
allocation guidance; scheduler defaults are unchanged.

Repository: `/gpfs/projects/p32903/Alex2/ect-workflow`, also accessible as
`/projects/p32903/Alex2/ect-workflow`. Inspect the current checkout before editing:
many existing changes and essential new files are uncommitted/untracked. Preserve
them; do not reset the checkout or treat untracked workflow files as disposable.

## 1. User request and settled decisions

The user wants an additional regression configuration parameter,
**`link_function`**, retaining the current method and extending it with a
**log link**, confirmed by the user on 2026-12-10. The intended settings are
**`identity` (default)** and **`log` (additional method)**. Old and new methods
must be reviewable in the existing HTML report. Preserve its PDF/CSV exports
as well. The requested link is settled; do not substitute logit or another link.

The user approved these choices on 2026-12-10:

1. Retain **Gaussian** responses for both links. CGI change is a bounded score
   with genuine zeros and possible worsening, not an intrinsically positive
   continuous response. At baseline `s`, its support is `[s-7, s-1]`; globally
   it is -6–6. Gaussian fitting remains a working approximation to that support.
2. Support **both fixed-sex and random-sex** log models immediately.
3. Use a **Python-only NumPy/SciPy** log backend, named
   `scipy_gaussian_log_ml`, with serial globally mode-split adaptive marginal
   likelihood integration for random sex. No R dependency or Bayesian/PQL
   substitution. Use ML and observed-information normal-Wald coefficient
   inference where valid; boundary random variance retains verified likelihood
   and provisional AIC while coefficient inference is unavailable.

The saved review cohort has 35 courses, five genuine zeros, and changes from
0 to 5. These are observations, not a restriction on future supported data.
Prediction-bound diagnostics warn without clipping or altering outcomes.

The current/default link should be resolved explicitly as **`identity`**.
Calling existing commands without the new option must retain the current
formulas, numerical fitting path, model identities, and output layout. Both the
identity run and the new run must remain available for comparison.

### Link, response family, and backend are different

A link specifies `g(E[Y | X, b]) = X beta + Z b`. It transforms the conditional
mean, not the observed outcome. Fitting `log(cgi_change)`, clipping values,
adding a positive offset, dichotomizing CGI change, or silently dropping rows
would change the analysis and is not an implementation of this request.

For the requested log link, `log(mu) = eta` and `mu = exp(eta)`. Its conditional
mean is positive; this does not by itself require every observed response to
be positive. Validate finite inverse-link predictions and numerical overflow
without silently clipping the linear predictor.

`cgi_change = cgi_start - cgi_end` is treated as finite, continuous data. The
current validation does not require it to be positive. Response support is
family-specific; link-domain restrictions apply to the mean. For example,
Gamma/log needs positive observations, while a Gaussian/log model can admit
negative observations but constrains its conditional mean to be positive.
Do not claim that every negative outcome automatically rules out every log
link. Validate the actual selected family/link combination.
[Gaussian family reference](https://www.statsmodels.org/v0.14.6/generated/statsmodels.genmod.families.family.Gaussian.html),
[GLM reference](https://www.statsmodels.org/v0.14.6/glm.html).

The inspected analysis environment has **statsmodels 0.14.6**; the project pins
`statsmodels>=0.14.6,<0.15` in its LMM extras. Online `stable` documentation may
describe a newer release; use the installed API and versioned documentation.

## 2. What exists now and must remain intact

The main path reads wide clinical masters for Yeo2011, HCP parcels, and HCP
cortex groups. It is atlas-agnostic despite some internal `hcp_*` names.

| Selection | Current implementation |
| --- | --- |
| `sex_effect=fixed` | Custom analytic Gaussian OLS, using an SVD solution, ML dispersion `RSS/n`, and normal-Wald inference |
| `sex_effect=random` | Gaussian statsmodels `MixedLM`, with the existing sex variance component |
| Mean link | Implicit identity for both implementations |
| Outcome | Saved `cgi_change`, validated against `cgi_start - cgi_end` |
| Observation | Treatment course; `person_id, series_num` align rows |
| Repeated people | No patient random effect; do not introduce one as part of this task |
| Dataset mode | Main runner pools source datasets within simulation configurations |
| Regional predictor | Unscaled saved ROI value `E`, with stimulation handled through `ef_sf` and `E:ef_sf` |

Default fixed-sex formula:

```text
cgi_change ~ 1 + cgi_start + ef_sf + E + E:ef_sf + age + C(sex)
```

The random-sex preset uses the corresponding fixed part without `C(sex)` and
the existing sex random effect. Matching nulls omit the E predictors. Formula
switches and custom full/null formula pairs are already supported.

Do not replace the identity OLS implementation with `GLM(Gaussian(Identity()))`
merely to unify dispatch. Dispersion, covariance, inference, and AIC conventions
must remain compatible with the existing implementation.

`MixedLM` is a linear Gaussian mixed model, not an arbitrary-link GLMM API.
Passing it a link does not supply the requested generalized model.
[MixedLM API](https://www.statsmodels.org/v0.14.6/generated/statsmodels.regression.mixed_linear_model.MixedLM.html).
Statsmodels' separate GLMM implementation supports specific binomial/Poisson
models using Bayesian estimators; its posterior uncertainty and objectives
cannot simply be relabeled as the current ML/Wald/AIC outputs.
[GLMM documentation](https://www.statsmodels.org/v0.14.6/mixed_glm.html).

Resolve and record the family/backend alongside the link. This does not require
adding an unrestricted distribution menu if the requested extension keeps a
single family. Reject unsupported combinations clearly before creating outputs
or launching workers; do not fall back silently to identity or fixed-sex fits.

## 3. Entry points and implementation map

| File | What to inspect/change |
| --- | --- |
| [`cli/postprocessing/lmm.py`](../cli/postprocessing/lmm.py) | Main generic CLI; prepare once, run frozen fit tasks sequentially, finalize once. Add/validate the per-run link option. |
| [`runners/analysis/lmm_cgi_change_qoi/run_lmm.sh`](../runners/analysis/lmm_cgi_change_qoi/run_lmm.sh) | Main multi-master job, shared settings, output/log names, bounded parallelism. Preserve current resource edits. |
| [`src/series_models/model_spec.py`](../src/series_models/model_spec.py) | `get_model_spec()`, `resolve_formula_options()`, model IDs and custom-formula fingerprints. Resolve link/family/backend consistently. |
| [`src/series_models/fitting.py`](../src/series_models/fitting.py) | `FitSettings`, `_formula_settings()`, design validation, `_fit_fixed_model()`, `_fit_model()`, `fit_feature()`, `fit_null()`. Add actual supported numerical dispatch. |
| [`src/series_models/hcp_workflow.py`](../src/series_models/hcp_workflow.py) | `build_plan()`, `_settings()`, `prepare_run()`, `fit_task()`, `finalize_run()`, manifests and frozen runtime. |
| [`src/series_models/hcp_adapter.py`](../src/series_models/hcp_adapter.py) | Saved-master loading, predictor construction, unchanged clinical/cohort alignment. Avoid placing fitted-model settings into the source-master identity. |
| [`src/series_models/hcp_aic.py`](../src/series_models/hcp_aic.py) | Specification/status checks, parameter counts, eligible likelihoods, full/null pairing and ranking groups. |
| [`cli/hcp/lmm.py`](../cli/hcp/lmm.py), [`cli/hcp/submit_lmm.sh`](../cli/hcp/submit_lmm.sh) | Alternative staged prepare/fit/finalize interface; propagate options consistently if retained as a supported entry point. |
| [`cli/hcp/formula_experiments.py`](../cli/hcp/formula_experiments.py) | JSON schemas reject unknown keys. Explicitly allow, validate, inherit, and forward model settings. |
| [`resources/config/hcp_lmm_formula_experiments.json`](../resources/config/hcp_lmm_formula_experiments.json) | Existing example experiments; omitted link must continue to mean identity. |

The alternate legacy workflow also uses `src/series_models/run_layout.py`,
`cohort.py`, and `cli/run_lmm.py`. Inspect shared call sites before changing
settings signatures. Do not broaden this task into a rewrite of unrelated
legacy runners.

### Parallelism requirement

The user explicitly wanted multiprocessing **only around atlas/method analyses
in the shell runner**, not inside Python fitting loops. Preserve that rule.
The launcher uses `SLURM_NTASKS` as its concurrency limit and one-CPU `srun`
steps, with separate analysis logs, in one Slurm job. If link variants become
separate runs, an atlas/method/link run can be the same outer scheduling unit.
Do not add nested Python multiprocessing or submit child jobs from this runner.
This restriction does not prohibit the numerical code changes needed for a new
link; it concerns where parallelism is introduced.

## 4. Run architecture, identity, and matching nulls

**Implemented design:** one resolved `link_function` per independently
named model run. Keep identity names/paths unchanged by default; give additional
variants distinct names with single underscores, for example
`hcp_parcel_mean_log`. The runner-level setting
`LINK_FUNCTIONS="identity log"` requests both methods using the same source
masters. The per-run CLI option is `--link-function identity|log`.

One link per run keeps fit/null paths isolated. `analyses.tsv` records fitted
variants separately from the unchanged source-master registry. Optional
`--atlas` preserves explicit atlas provenance for standalone report discovery.

### Do not duplicate clinical master registry rows

The input `masters.tsv` describes **source clinical masters**, not fitted model
variants. [`cli/_master_registry.py`](../cli/_master_registry.py) rejects repeated
master paths, duplicate atlas/statistic pairs, and naming collisions. That
protection is deliberate. Do not disable it or copy rows to represent links.
Do not regenerate clinical masters for different links.

If each master produces several run directories, provide an explicit
**analysis-result registry**, preferably `analyses.tsv`, with fields such as:

```text
analysis, atlas, roi_statistic, link_function, distribution_family, master_path
```

Have report discovery prefer that registry and fall back to the existing result
`masters.tsv` for old runs. Preserve the original input registry separately.
Do not send the expanded analysis registry through the clinical-master reader.

### Every fitted identity must distinguish the model

Carry the resolved descriptor into specs/settings, `run.json`, tasks/receipts,
fit status, coefficients, null results, AIC tables, and summaries. Include family
and backend metadata where those choices affect the model. New nondefault
model fingerprints must include the new settings. Preserve historical identity
model IDs and formulas; adding default-valued fields to an existing hash input
must not accidentally rename all old models.

Current workflow assumptions that require attention:

- `models` and `fit_settings` in `run.json` are keyed only by sex treatment.
- Tasks currently partition configuration × sex, with consecutive integer IDs.
- Fit directories are `fits/<sex>/<configuration_id>/`.
- Shared nulls are `null/<sex>/<cohort_id>/`.
- Finalization reconciles configuration/sex/ROI identities and artifact hashes.

Separate per-link run directories isolate these paths naturally, but still
require explicit metadata and correct full/null settings. If several links live
inside one run, extend **all** these keys, paths, receipts, configuration lookups,
and completeness checks; adding a CSV column alone will cause collisions.

A cohort hash describes observations/outcomes/covariates. The same cohort can
serve several links, but its **fitted null is model-specific**. Keep data hashes
about data and key null-model caches by link/family/backend/specification too.
Never reuse an identity null for a different link because the cohort hash matches.

New backend modules must be included in `_snapshot_runtime()`. New fits must use
the exact frozen code saved during preparation. Do not edit runtime snapshots
inside historical result directories.

### Likelihood and inference

Full/null comparisons must use the matching family, link, cohort, outcome,
backend, and estimation convention. Existing AIC parameter counts assume the
current Gaussian variance parameters; they are not universal GLM counts.
Likelihood constants and estimated dispersion must be handled consistently.
Keep ordinary per-link full/null comparisons separate by default. Any broader
cross-link model ranking needs an explicit comparability check, not an automatic
mixture of existing AIC groups.

Retain independent fields for convergence, coefficient-inference validity,
AIC eligibility, and provisional AIC. Do not turn failed covariance/Hessian
checks into successful fits just to populate a new report. A Bayesian or
quasi-likelihood backend needs appropriate output semantics rather than invented
Wald p-values or ML AIC.

## 5. HTML/CSV/PDF compatibility: required changes

Main files:

- [`src/simnibs_parcel_analysis/analysis_report.py`](../src/simnibs_parcel_analysis/analysis_report.py)
- [`src/simnibs_parcel_analysis/report_template.html`](../src/simnibs_parcel_analysis/report_template.html)
- [`src/simnibs_parcel_analysis/analysis_report_pdf.py`](../src/simnibs_parcel_analysis/analysis_report_pdf.py)
- [`cli/postprocessing/report.py`](../cli/postprocessing/report.py)

Full CSV exports retain extra input fields, but the **compact HTML payload
explicitly selects its fields**. Merely adding `link_function` to fitted CSVs
will not make it visible, filterable, or safe to aggregate in the report.

| Layer | Required audit |
| --- | --- |
| Legacy normalization | Resolve missing legacy regression metadata as identity/Gaussian for the known existing backends. Do this in memory, without modifying source results. Conflicting explicit metadata must fail clearly. Spearman has no regression link. |
| Canonical data | Extend `CONFIG`/`VIEW_FIELDS`, `_canonical()`, and compact payload construction so the resolved link and relevant family/backend fields survive. |
| Joins and duplicate guards | Audit `FIT_KEY`, `_load_lmm()` fit/coefficient/AIC joins, cross-analysis duplicate detection, and FDR lookup keys. Different links for the same source/ROI/configuration must coexist; actual duplicates within a link must still fail. |
| Configuration lookup | `_load_lmm()` currently indexes manifest configurations by `configuration_id` alone. Use unique IDs or composite keys if multi-link records reuse IDs. |
| Source pairing | `_pair_sources()` must allow one Spearman analysis to pair with several regression link variants using the same master hash. Predictor-label/normalization enrichment should not require Spearman to have a link. |
| Discovery | `_Reader.analyses()` currently reads result `masters.tsv`. Extend discovery if analysis directories multiply. `_canonical()` strips only `_<roi_statistic>` from names; a new link suffix breaks standalone atlas inference. Prefer explicit atlas/statistic metadata. |
| Inventory | Extend Python `_overview()` and JS `overviewInventory()` grouping/columns. Both currently group by analysis and sex treatment; shared-analysis link variants would otherwise merge. |
| Stability | Extend `_stability()` grouping. Do not combine coefficients on identity, log, or other link scales into one effect range/median. |
| HTML matrix | Extend `configKeys`, `configuration()`, `configurationLabel()`, headings, and matrix CSV exports. Distinct links must never silently occupy one matrix cell. Use separate coefficient scales/facets for different links/families. |
| Details/exports | Include link/family in regression tables, `flatLmm()`, `detailTable()`, forest labels, ROI details, provenance, and filtered CSV exports. |
| PDF | Audit `FACET`/`CONFIG`, inventory, regression tables, matrix grouping/scales, and provenance. Preserve complete pagination, selected terms, and failed-fit visibility. |

### New selector must be regression-specific

Add a link selector analogous to regression sex treatment. Do **not** simply
add it to the HTML's shared `specs` list: `accept()` applies every shared spec
to Spearman too, and would hide correlations whose link is not applicable.
Enable the selector on Overview, Regression, and regression matrices; disable
it for Spearman and Provenance. A family selector needs the same care if exposed.

**Recent bug fix to preserve:** `Run inventory` on Overview now responds to
filters, including sex treatment, selected coefficient, cutoff input, and
**Show significant results only**. The latter restricts result counts and drops
empty groups; a cutoff change alone updates significance counts. Filtered
inventory CSV exports follow the visible selection. The new link selector must
refresh this inventory as well as result tables and matrices. Do not regress to
a static inventory while leaving sidebar controls enabled.

Provenance describes complete saved runs and disables filters. ROI dialogs
explicitly show all configurations for the chosen ROI. Saved CSVs/PDFs remain
generation-time outputs, independent of later browser filter selections.

### Preserve statistical interpretation and FDR scope

Coefficients and saved CIs from a nonidentity model generally describe the
linear predictor/link scale. For `log`, label this as the log-mean scale;
do not display it as CGI-point change or silently exponentiate it. For an untransformed E predictor
with the current interaction, the response-mean derivative is

```text
d mu / d E = (inverse_link)'(eta) * (beta_E + ef_sf * beta_E:ef_sf)
```

For a mixed model this is conditional on the specified random effects; it is
not automatically a population-marginal effect. Do not display a saved
link-scale coefficient or CI as an already computed response-scale effect.
Response-scale effect CIs require the appropriate covariance/prediction data.

Current optional regression FDR families are `(outcome, field_name, term)`
across the included model variants. Adding a tested link does not by itself
authorize splitting the family by link. Preserve this scope unless a different
multiple-testing policy is explicitly selected and documented. UI filtering
must never recompute q-values on just the displayed rows. Spearman's ordinary
and permutation families remain separate and unchanged.

## 6. Validation and definition of done

Use small synthetic fixtures for numerical checks and saved-output fixtures for
report integration. Do not submit production jobs just to validate the feature.

1. **Default compatibility:** omitted link and explicit identity use the current
   numerical path and reproduce its estimates, covariance, p-values, likelihood,
   AIC/BIC, diagnostics, sample alignment, and historical IDs within justified
   existing tolerances. Old manifests/settings/reports without the field work.
2. **Log link really fits:** compare the supported log-link model against an independent
   reference fit; check `exp(eta)` inverse-link predictions, domain/support validation,
   dispersion, parameter counts, null pairing, and interpretable coefficient
   scale. A descriptor-only change is not implementation.
3. **No hidden data changes:** preserve clinical rows, ROI names, source master
   hashes, pooling, ROI summary methods, normalization/scaling, age/sex handling,
   formulas, and the existing no-patient-effect policy. Reject unsupported data
   instead of shifting/clipping/filtering it implicitly.
4. **Coexistence:** same master/configuration/ROI under identity and the new link
   produces distinct fits/IDs/receipts with no cache, path, coefficient, AIC, or
   report collisions. Real same-link duplicates and mismatched metadata fail.
5. **Runner behavior:** old command/settings still work. Requesting both links
   schedules isolated analysis units through the existing bounded outer pool.
   Preserve one job, per-analysis logs, failure propagation, and fresh outputs.
6. **Report coverage:** full CSVs and embedded JSON contain the descriptor;
   source matching is one-to-many where appropriate. Test batch and standalone
   discovery, including analysis names ending in a link suffix.
7. **Interactive regression:** selecting a link updates Run inventory, regression
   tables, matrices and filtered exports; Spearman stays visible/unaffected.
   Exercise sex × link × coefficient × cutoff × significance-only combinations,
   reset, immediate numeric input, and switching views.
8. **Scale and failures:** separate coefficient scales/stability ranges by link;
   retain failed/unavailable inference and provisional AIC. PDF pages must show
   which link/family they represent, without silently truncating results.
9. **Frozen reproducibility:** new runs snapshot their backend/settings. Existing
   source results and historical frozen runtimes are left intact.

Important existing tests to extend:

```text
tests/test_series_models_baseline_dose.py
tests/test_series_models_formula_options.py
tests/test_hcp_lmm_workflow.py
tests/test_hcp_lmm_aic.py
tests/test_hcp_formula_experiments.py
tests/test_hcp_formula_workflow.py
tests/test_hcp_lmm_launcher.py
tests/test_lmm_master_runner.py
tests/test_master_registry.py
tests/test_master_registry_runners.py
tests/test_analysis_report.py
tests/test_analysis_report_pdf.py
tests/test_report_filters.js
tests/test_report_filters.py
tests/test_gaussian_log.py
tests/test_series_models_link_function.py
tests/test_link_report_integration.py
```

The last report-focused check before this handoff was **32 passing pytest
tests**, including the Node wrapper's seven filter-interaction cases. This is
context, not a claim that the new model feature has been tested.

Example targeted command for the implementation agent:

```bash
PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
/gpfs/home/vum3263/software/miniconda3/envs/simnibs_env/bin/python -B -m pytest \
  -q -p no:cacheprovider \
  tests/test_series_models_baseline_dose.py \
  tests/test_series_models_formula_options.py \
  tests/test_hcp_lmm_workflow.py tests/test_hcp_lmm_aic.py \
  tests/test_hcp_formula_experiments.py tests/test_hcp_formula_workflow.py \
  tests/test_hcp_lmm_launcher.py tests/test_lmm_master_runner.py \
  tests/test_master_registry.py tests/test_master_registry_runners.py \
  tests/test_analysis_report.py tests/test_analysis_report_pdf.py \
  tests/test_report_filters.py \
  tests/test_gaussian_log.py tests/test_series_models_link_function.py \
  tests/test_link_report_integration.py
```

Run from the repository root; inspect changed call sites and add focused new
tests rather than relying only on the old suite. Report validation does not
require rerunning numerical fits or regenerating clinical masters.

## 7. Real inputs and existing review artifacts

Shared clinical-master registry used for the discussed analyses:

```text
/projects/p32903/Alex2/results/clinical_masters/masters_20261208_122057_5572368/masters.tsv
```

Saved runs:

```text
/projects/p32903/Alex2/results/analysis/spearman_cgi_change_qoi/spearman_20261208_140516_5580307
/projects/p32903/Alex2/results/analysis/lmm_cgi_change_qoi/lmm_20261208_145425_5586176
```

Last shared HTML/PDF report directory:

```text
/projects/p32903/Alex2/results/analysis/reports/report_20261209_124858_995095
```

This extant report contains HTML/CSV; PDF was disabled. The earlier
`report_20261209_123544_029388` directory no longer exists. Check that paths
still exist; the user can remove or replace earlier reports.
These data are useful for read-only compatibility checks. Both analyses use
the same nine source masters. The reviewed run has 35 treatment courses from
26 people per configuration, 32,760 Spearman rows, and 32,760 regression fits.
The random-sex fits include many failed coefficient-inference diagnostics
despite convergence; this is an existing diagnostic outcome, not something to
hide while adding link support.

Existing reports embed their JavaScript and data. Updating the repository
template alone does **not** update already generated/downloaded HTML files.
Generate a fresh report, or use a deliberate backup-and-hash-aware HTML refresh.
The previous filter fix preserved embedded statistical data byte-for-byte,
created HTML/manifest backups, and updated the presentation hashes. Do not
mutate source analysis CSVs to retrofit legacy metadata.

Further context:

- [Model workflow](HCP_LMM_README.md)
- [Reporting guide](ANALYSIS_REPORT.md)
- [ROI summary methods](ROI_STATISTICS.md)
- [Main LMM launcher settings](../runners/analysis/lmm_cgi_change_qoi/README.md)

## 8. Suggested opening instruction for subsequent review

> Read `docs/LINK_FUNCTION_HANDOFF.md` and inspect the current checkout. Review
> the Gaussian identity/log implementation for both sex treatments and its
> Python-only adaptive marginal-ML backend. Verify separately identifiable
> runs, matching nulls, frozen settings, numerical diagnostics, and HTML/CSV/PDF
> compatibility. Preserve the historical identity fitting path, outer-runner
> parallelism, and live Run inventory filters. Use synthetic fixtures and saved
> outputs; do not modify historical results or rebuild masters.
