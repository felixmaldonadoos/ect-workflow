# Nested F-tests across all atlases

`runners/analysis/full/main_fscore.sh` runs three independent experiments on
the same clinical masters as `main.sh`. It uses fixed sex effects, a Gaussian
identity model, and classical nested OLS partial F-tests. It leaves `main.sh`
and previous results unchanged and does not run Spearman correlations.

Preview the registries, formulas, twelve model submissions, report dependency,
and destinations without creating output or submitting jobs:

```bash
bash /projects/p32903/Alex2/ect-workflow/runners/analysis/full/main_fscore.sh --dry-run
```

Submit the experiments and one report job:

```bash
bash /projects/p32903/Alex2/ect-workflow/runners/analysis/full/main_fscore.sh
```

Each invocation creates a fresh directory under
`/projects/p32903/Alex2/results/analysis/fscore/run_<timestamp>_<suffix>` and
prints its path. `jobs.tsv` records job IDs; `experiments.tsv` records each
block, age view, source family, and results directory. The report depends on
successful completion of all twelve model jobs. Each source batch retains all
its atlas/statistic masters and configurations. Both continuous and numeric
binned age are fitted, with raw and globally normalized fields by default.

The main overrides are `FSCORE_RESULTS_ROOT`, `PARTITION`, `MODEL_TIME`,
`MODEL_MEM`, `MODEL_NTASKS`, `REPORT_TIME`, and `REPORT_MEM`. Override source
registries with `STANDARD_MASTERS_TSV`, `BINNED_MASTERS_TSV`,
`CABNP_MASTERS_TSV`, and `BINNED_CABNP_MASTERS_TSV`.
`GLOBAL_FIELD_NORMALIZATION=raw|normalized|both` explicitly chooses field
variants; the default is `both`. The new workflow rejects `as-is` to keep each
analysis's field normalization explicit.

## The four contrasts

Every experiment has the same full model:

```text
cgi_change ~ cgi_start + age + C(sex) + C(electrode_placement) + E * ef_sf
```

Stored formulas expand `E * ef_sf` to `E + ef_sf + E:ef_sf`. Let
`B = cgi_start + age + C(sex)` and `P = C(electrode_placement)`.

| Tested block | Reduced predictors | Terms removed | Expected numerator df |
| --- | --- | --- | ---: |
| E-field | B + P + ef_sf | E, E:ef_sf | 2 |
| Dosage | B + P + E | ef_sf, E:ef_sf | 2 |
| Electrode placement | B + E + ef_sf + E:ef_sf | P | 1 |
| Interaction | B + P + E + ef_sf | E:ef_sf | 1 |

The interaction contrast is saved inside the E-field experiment and reuses
its full-model fit. Primary comparisons remain in the existing comparison
artifacts; `f_tests.csv` contains primary and additional contrasts. Analysis
names include block and age so repeated full models have distinct identities.

For ranks `p_full` and `p_reduced`, the test is

```text
F = ((RSS_reduced - RSS_full) / (p_full - p_reduced)) /
    (RSS_full / (n - p_full))
partial R² = (RSS_reduced - RSS_full) / RSS_reduced
Cohen's f² = (RSS_reduced - RSS_full) / RSS_full
           = F * df_num / df_den
```

With 35 complete courses and eight independent full-model columns, the
denominator df is 27. Actual design ranks and observation counts determine
each result. Validation compares these calculations with statsmodels'
[nested OLS F-test](https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.RegressionResults.compare_f_test.html).
These are conditional block tests: E-field and dosage both
include the interaction, so their partial R² values do not add up to a
partition of explained variance. A significant F-test supplies neither an
effect direction nor evidence of causality; inspect coefficients separately.

`comparison_cohens_f_squared` records the local effect size for each valid
nested comparison, including the separate interaction contrast. It uses RSS
directly, avoiding loss of precision when partial R² rounds to one. Valid zero
effects remain zero; unavailable, failed, unsupported, and nonnested
comparisons retain NaN. E-field and dosage f² values overlap because both
blocks include the interaction, and should not be added together.

## Missing data and reduced-model identity

Every comparison uses its full model's complete-case rows, including when the
reduced formula contains no E. Missing E cannot add observations back into a
reduced fit. Unavailable results retain their ROI/configuration rows with
explicit reasons and NaN statistics, including all-missing E, inadequate
residual df, equivalent model spaces, and deficient designs. A subset with one
observed placement level cannot provide a placement contrast. Dedicated F-test
rows also retain full/null fit statuses and errors so a generic comparison
failure can be traced to its underlying design or fitting problem.

`MODEL_COMPARISON=partial_f` requires a nested reduced design and never falls
back to a nonnested J-test. `COMPARISON_BLOCK` and `COMPARISON_AGE_VIEW` are
frozen in the prepared run; `INTERACTION_NULL_FORMULA` supplies the extra
contrast in E-field batches. CLI equivalents are `--model-comparison`,
`--comparison-block`, `--comparison-age-view`, and
`--interaction-null-formula`.

Clinical cohort hashes retain their original meaning. A separate
`null_reference_id` identifies the reduced formula, actual predictor values,
outcome and observation keys, normalization, link, and sex treatment. Reduced
inputs containing ROI-specific E are frozen and reused only for identical
reference identities. AIC and report joins use these identities for new runs;
legacy saved runs remain readable.

## Combined report and archive

The dependent report job produces:

```text
<run>/report_fscore/index.html
<run>/report_fscore/f_scores.csv
<run>/report_fscore/overview.csv
<run>/report_fscore/provenance.csv
<run>/report_fscore/manifest.json
<run>/report_fscore.tar.gz
```

The report includes adjusted q-values as `comparison_q_value` in
`f_scores.csv`, plus filters for tested block, age, atlas, statistic,
configuration, and normalization. Cohen's f² appears in the HTML table and
CSV as `comparison_cohens_f_squared`. When this column is absent from older
completed F-test tables, the report derives it from the saved full/reduced RSS
without refitting or modifying the saved analysis. It uses one pooled
Benjamini–Hochberg family across all four contrasts and every included
analysis variant. Unavailable p-values are excluded from adjustment. Filters
select already adjusted results and never recalculate q-values. The report
validates the saved experiment matrix and final result artifacts before
combining them. Tests check adjusted values against statsmodels'
[`multipletests(..., method="fdr_bh")`](https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html).

To regenerate a report for an existing completed F-score run in a fresh
output directory:

```bash
python3 -B /projects/p32903/Alex2/ect-workflow/cli/postprocessing/report_fscore.py \
    --run-dir /path/to/fscore/run \
    --output-dir /path/to/new/report_fscore
```

To run the standard report-and-archive worker after models have completed,
use `bash runners/analysis/full/fscore_run_report.sh /path/to/fscore/run` with
an unused standard report/archive destination.

## Interpretation limits

Courses are treated as independent. The current cohort has 35 courses from
26 people, with 32 BL and three RUL courses from two people. Placement tests
therefore have limited evidence, and neither these F-tests nor their pooled
q-values correct for repeated courses within a person. This workflow adds no
clustering, random effects, centering, or other transformations. Binned age
remains numeric.
